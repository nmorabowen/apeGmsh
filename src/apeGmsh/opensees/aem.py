"""Applied Element Method models on the bridge: ``ops.aem.blocks`` (ADR 0146).

One declaration turns 2D mesh regions into rigid blocks joined by spring
interfaces. Each block is a node with mass, each interface a
``LadrunoAEMInterface2D`` element, so loads, recorders and the analysis are
declared as in any other model::

    ops.model(ndm=2, ndf=3)
    wall = ops.aem.blocks(
        [AEMRegion("Wall", material="concrete", density=2400.0, thickness=0.2)],
        materials={"concrete": Concrete(E=30e9, G=12.5e9, ft=2.5e6, fc=30e6,
                                        Gf=100.0, w_sep=2e-3, tau0=3e6, mu=0.7)},
        supports={"Base": (1, 1, 1)})
    with ops.pattern.Plain(series=ramp) as p:
        for tag, force in wall.face_loads("Top", (0.0, -2e5)):
            p.load(node=tag, forces=force)

The deck comes with ``<deck stem>.aem.h5``, the block shapes the recorder
needs. Only the Ladruno fork has the element.
"""
from __future__ import annotations

import math
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from typing import TYPE_CHECKING

import numpy as np

from apeGmsh.mesh.aem import AEMBar, AEMRegion, BlockGraph, build_block_graph
from apeGmsh.mesh.aem._mesher2d import faces_on
from apeGmsh.mesh.aem._snapshot import fem_with_blocks, last_node_tag

from ._internal.tag_resolution import current_element_nodes, current_fem_element_id
from ._internal.types import AEM, Element, Primitive

if TYPE_CHECKING:
    from ..mesh.FEMData import FEMData
    from .apesees import apeSees
    from .emitter.base import Emitter

__all__ = ["AEMShearStrengthWarning", "ALL_AEM", "Blocks", "Concrete", "Elastic", "Steel"]


class AEMShearStrengthWarning(UserWarning):
    """Aligned blocks of this concrete crack in shear well above ``ft``."""


def _check(owner: object, positive: tuple[str, ...], not_negative: tuple[str, ...]) -> None:
    for f in fields(owner):  # type: ignore[arg-type]
        value = getattr(owner, f.name)
        where = f"{type(owner).__name__}.{f.name}"
        if f.type == "bool":
            if not isinstance(value, bool):
                raise ValueError(f"{where} must be True or False, got {value!r}")
            continue
        if value is None and f.default is None:
            continue
        if isinstance(value, (bool, str)) or not math.isfinite(value):
            raise ValueError(f"{where} must be a finite number, got {value!r}")
        if f.name in positive and value <= 0:
            raise ValueError(f"{where} must be > 0, got {value!r}")
        if f.name in not_negative and value < 0:
            raise ValueError(f"{where} must be >= 0, got {value!r}")


@dataclass(frozen=True, kw_only=True, slots=True)
class Elastic:
    """Linear springs that never crack. ``E`` and ``G`` are the moduli of the
    material; the faces of a grid of blocks take ``2 G`` by themselves."""

    E: float
    G: float

    def __post_init__(self) -> None:
        _check(self, ("E",), ("G",))


@dataclass(frozen=True, kw_only=True, slots=True)
class Concrete:
    """Springs that crack, crush and slide.

    ``Gf`` (fracture energy) and ``w_sep`` (the opening at which a face parts)
    are required: without them the fork measures both as strains, and the
    answer changes with the block size. ``E`` and ``G`` are as in ``Elastic``.

    ``tau0`` and ``mu`` are the Coulomb cohesion and friction, and
    ``residual_shear`` is the share of ``tau0`` a crack keeps. ``eps_c0`` and
    ``eps_cu`` are the strains at peak stress and at crushing. A spring that
    has failed keeps ``min_stiffness`` times its stiffness. ``GfII`` is the
    fracture energy in shear, ``Gf`` if left out.

    ``principal`` sets when a face cracks. False: on the straight line between
    ``ft`` in tension and ``tau0`` in shear. In uniform shear, blocks aligned
    with the load then crack at ``tau0``, so keep it near ``ft``. True: when the
    principal tension of the blocks beside the face reaches ``ft``, or its shear
    passes ``tau0 - mu * stress``, tension positive. That needs ``G > 0``,
    ``tau0 >= mu * ft`` and a Ladruno build with ``-principal``
    (nmorabowen/OpenSees#1489).
    """

    E: float
    G: float
    ft: float
    fc: float
    Gf: float
    w_sep: float
    tau0: float
    mu: float
    eps_c0: float = 0.002
    eps_cu: float = 0.006
    residual_shear: float = 0.25
    min_stiffness: float = 1.0e-4
    GfII: float | None = None
    principal: bool = False

    def __post_init__(self) -> None:
        _check(self, ("E", "ft", "fc", "Gf", "w_sep", "eps_c0", "GfII"),
               ("G", "tau0", "mu", "residual_shear", "min_stiffness"))
        if self.eps_cu < self.eps_c0:
            raise ValueError("Concrete.eps_cu must be at least eps_c0")
        if self.E * self.eps_c0 < self.fc * (1.0 - 1.0e-9):
            raise ValueError(
                f"Concrete cannot reach fc={self.fc:g} at eps_c0={self.eps_c0:g} with "
                f"E={self.E:g}: E * eps_c0 must be at least fc")
        if self.principal:
            if self.G <= 0 or self.tau0 <= 0:
                raise ValueError(
                    f"Concrete.principal needs G > 0 and tau0 > 0, got G={self.G:g} and "
                    f"tau0={self.tau0:g}: give both, or leave principal out")
            if self.tau0 < self.mu * self.ft * (1.0 - 1.0e-12):
                raise ValueError(
                    f"Concrete.principal needs tau0 >= mu * ft = {self.mu * self.ft:g}, got "
                    f"{self.tau0:g}: raise tau0 or lower mu, or friction cracks a face in "
                    "tension before ft")

    def longest_spring(self, *, grid: bool) -> float:
        """The spring length from which cracking snaps back, on a face in a grid
        or in a single row.

        The least over every mix of tension and shear that can crack the face,
        sampled as the fork does in ``p4aLongestSpringLength``.
        """
        G = self.G * (1 + grid)  # as -gridShear does
        if not G * self.tau0:
            return 2.0 * self.E * self.Gf / self.ft**2
        u = np.linspace(0.0, 1.0, 2001)
        s, t = self.ft * (1.0 - u), self.tau0 * u
        if self.principal:  # the friction line down to ft, then ft with less shear
            t = np.maximum(self.tau0 - self.mu * s, 0.0)
            s, t = np.append(s, np.full_like(s, self.ft)), np.append(t, t[0] * u)
        energy = self.Gf * s**2 + (self.GfII or self.Gf) * t**2
        return float(np.min(
            2.0 * energy / (self.ft * np.hypot(s, t) * (s**2 / self.E + t**2 / G))))


@dataclass(frozen=True, kw_only=True, slots=True)
class Steel:
    """Reinforcement. Across a face a bar is an axial spring ``E A / L`` and a
    dowel ``G A / L``.

    A bar ruptures at the strain ``eps_u``, or when the stress
    ``hypot(sigma, shear_weight * tau)`` reaches ``fu``. ``shear_weight`` has
    no effect on the stiffness. ``softening`` sets how fast a bar loses its
    force after rupture.
    """

    E: float
    G: float
    fy: float
    fu: float
    hardening: float = 0.01
    eps_u: float = 0.12
    shear_weight: float = 0.2
    softening: float = 0.1

    def __post_init__(self) -> None:
        _check(self, ("E", "fy", "fu", "eps_u"),
               ("G", "hardening", "shear_weight", "softening"))
        if self.hardening >= 1.0:
            raise ValueError(f"Steel.hardening must be < 1, got {self.hardening!r}")

    def row(self) -> tuple[float, ...]:
        """The eight values of ``-rebar`` and of Contract 1, in their order."""
        return (self.E, self.G, self.fy, self.fu, self.hardening, self.eps_u,
                self.shear_weight, self.softening)


@dataclass(frozen=True, kw_only=True, slots=True)
class Blocks(AEM):
    """The AEM part of a model; built by ``ops.aem.blocks``.

    ``graph`` holds the blocks and interfaces. Its ``block_tags`` are node tags
    of the model.
    """

    name: str
    regions: tuple[AEMRegion, ...]
    materials: Mapping[str, Elastic | Concrete | Steel]
    keep_bars: bool = False
    units: str | None = None
    graph: BlockGraph = field(repr=False, compare=False)
    fem: FEMData = field(repr=False, compare=False)

    def dependencies(self) -> tuple[Primitive, ...]:
        return ()

    def _emit(self, emitter: Emitter, tag: int) -> None:
        """Nothing: the nodes, masses, fixes and elements are the declaration."""

    def matrix(self, interface: int) -> Elastic | Concrete:
        """The material of one interface, by position in the graph."""
        label = self.graph.material_names[self.graph.interface_materials[interface]]
        return self.materials[label]  # type: ignore[return-value]

    def on(self, group: str) -> tuple[int, ...]:
        """Node tags of the blocks with a free face on ``group``, or in it."""
        held, _ = faces_on(self.fem, self.graph, group)
        return tuple(int(t) for t in self.graph.block_tags[np.unique(held)])

    def face_loads(
        self, group: str, traction: Sequence[float],
    ) -> list[tuple[int, tuple[float, float, float]]]:
        """A uniform traction (force per area) on the free faces that lie on
        ``group``, as ``(node tag, (Fx, Fy, Mz))`` about each block's centroid.

        A face that is bonded to another block over part of its length takes
        the traction on the rest of it only."""
        tx, ty = (float(v) for v in traction)
        held, faces = faces_on(self.fem, self.graph, group)
        if faces is None:
            raise ValueError(f"{group!r} is a group of cells; a traction needs a group of edges")
        area = np.linalg.norm(faces[:, 1] - faces[:, 0], axis=1) * self.graph.thickness[held]
        arm = faces.mean(axis=1) - self.graph.centroids[held]
        force = np.column_stack(
            [tx * area, ty * area, (arm[:, 0] * ty - arm[:, 1] * tx) * area])
        blocks, where = np.unique(held, return_inverse=True)
        total = np.zeros((len(blocks), 3))
        np.add.at(total, where, force)
        return [(int(t), (float(a), float(b), float(c)))
                for t, (a, b, c) in zip(self.graph.block_tags[blocks], total)]

    def weights(self, g: Sequence[float]) -> list[tuple[int, tuple[float, float, float]]]:
        """Each block's weight under the acceleration ``g = (gx, gy)``."""
        gx, gy = (float(v) for v in g)
        return [(int(t), (float(m * gx), float(m * gy), 0.0))
                for t, m in zip(self.graph.block_tags, self.graph.mass)]

    def time_step(self) -> float:
        """A safe explicit step for the uncracked, undamped blocks alone.

        Never above the exact limit ``2 / w_max`` of the block system. Other
        elements in the model, and damping, can make it smaller.
        """
        g = self.graph
        if not len(g.interface_tags):
            return math.inf
        k = np.zeros((len(g.interface_tags), 6, 6))
        i, j = g.interface_blocks.T
        n = g.normals
        t = np.column_stack([-n[:, 1], n[:, 0]])
        n_spring = int(g.interface_springs.max())
        s = (np.arange(n_spring) + 0.5) / n_spring
        E, G = (np.array([getattr(self.matrix(e), v) for e in range(len(n))]) for v in "EG")
        G = G * (1 + g.interface_grid)  # as -gridShear does; not the dowels
        size = np.linalg.norm(g.face_points[:, 1] - g.face_points[:, 0], axis=1)
        each = size * g.interface_thickness / (n_spring * g.lengths)

        def add(point: np.ndarray, axis: np.ndarray, stiff: np.ndarray, rows: np.ndarray) -> None:
            b = np.empty((len(rows), 6))
            for col, block, sign in ((0, i[rows], -1.0), (3, j[rows], 1.0)):
                arm = point - g.centroids[block]
                b[:, col:col + 2] = sign * axis
                b[:, col + 2] = sign * (arm[:, 0] * axis[:, 1] - arm[:, 1] * axis[:, 0])
            np.add.at(k, rows, stiff[:, None, None] * b[:, :, None] * b[:, None, :])

        every = np.arange(len(n))
        for x in s:
            p = g.face_points[:, 0] + x * (g.face_points[:, 1] - g.face_points[:, 0])
            add(p, n, E * each, every)
            add(p, t, G * each, every)
        if len(g.crossing_bars):
            rows = g.crossing_interfaces
            steel = [self.materials[g.bar_materials[b]] for b in g.crossing_bars]
            axial = np.array([m.E for m in steel]) * g.crossing_areas / g.lengths[rows]
            dowel = np.array([m.G for m in steel]) * g.crossing_areas / g.lengths[rows]
            a = g.crossing_axes
            add(g.crossing_points, a, axial, rows)
            add(g.crossing_points, np.column_stack([-a[:, 1], a[:, 0]]), dowel, rows)
        # Each interface takes the share of a block's mass that matches its
        # share of the stiffness there. The shares add up to the block, so no
        # element frequency is below the assembled one.
        mass = np.column_stack([g.mass, g.mass, g.inertia])
        diagonal = np.einsum("nii->ni", k)
        total = np.zeros_like(mass)
        np.add.at(total, i, diagonal[:, :3])
        np.add.at(total, j, diagonal[:, 3:])
        ends = np.concatenate([total[i], total[j]], axis=1)
        m = np.concatenate([mass[i], mass[j]], axis=1) * np.divide(
            diagonal, ends, out=np.ones_like(ends), where=ends > 0)
        free = np.concatenate([g.fixity[i], g.fixity[j]], axis=1) == 0
        root = np.sqrt(np.divide(1.0, m, out=np.zeros_like(m), where=free & (m > 0)))
        w2 = float(np.linalg.eigvalsh(k * root[:, :, None] * root[:, None, :])[:, -1].max())
        return 2.0 / math.sqrt(w2) if w2 > 0 else math.inf


@dataclass(frozen=True, kw_only=True, slots=True)
class _AEMInterface2D(Element):
    """``element LadrunoAEMInterface2D``, one per interface of ``blocks``."""

    pg: str
    blocks: Blocks

    def dependencies(self) -> tuple[Primitive, ...]:
        return (self.blocks,)

    def _emit(self, emitter: Emitter, tag: int) -> None:
        b, g = self.blocks, self.blocks.graph
        e = current_fem_element_id(emitter) - int(g.interface_tags[0])
        if not 0 <= e < len(g.interface_tags):
            raise ValueError(f"{self.pg!r}: element {tag} is not an interface of the block graph")
        # The face points run so that the element's normal goes from i to j.
        args: list[int | float | str] = [
            *current_element_nodes(emitter), *(float(v) for v in g.face_points[e].ravel()),
            float(g.interface_thickness[e]), int(g.interface_springs[e])]
        m = b.matrix(e)
        args += ["-E", m.E, "-G", m.G]
        if g.interface_grid[e]:
            args.append("-gridShear")  # the element doubles G itself
        if isinstance(m, Concrete):
            args += ["-concrete", m.ft, m.fc, m.eps_c0, m.eps_cu, m.tau0, m.mu,
                     m.residual_shear, *STRAIN_LIMITS, "-gf", m.Gf, "-wSep", m.w_sep,
                     "-minStiff", m.min_stiffness]
            if m.GfII is not None:
                args += ["-gfII", m.GfII]
            if m.principal:
                args += ["-principal", *(float(v) for v in g.volume[g.interface_blocks[e]])]
        if b.keep_bars:
            args.append("-keepRebarOnSep")
        lo, hi = np.searchsorted(g.crossing_interfaces, [e, e + 1])
        for c in range(lo, hi):
            steel = b.materials[g.bar_materials[g.crossing_bars[c]]]
            assert isinstance(steel, Steel)
            args += ["-rebar", *(float(v) for v in g.crossing_points[c]),
                     float(g.crossing_areas[c]), *(float(v) for v in g.crossing_axes[c]),
                     *steel.row()]
        note = getattr(emitter, "_aem_file", None)
        if note is not None:
            note.tags[e] = tag
        emitter.element("LadrunoAEMInterface2D", tag, *args)


#: ``epsSep`` and ``tSoftEps``: the parser wants both, and ``-wSep`` and
#: ``-gf`` override them.
STRAIN_LIMITS = (0.1, 0.002)

ALL_AEM: tuple[type[AEM], ...] = (Blocks,)


class _AEMNS:
    """``ops.aem``: the Applied Element Method part of a model."""

    __slots__ = ("_bridge",)

    def __init__(self, bridge: apeSees) -> None:
        self._bridge = bridge

    def blocks(
        self,
        regions: Iterable[AEMRegion],
        *,
        materials: Mapping[str, Elastic | Concrete | Steel],
        supports: Mapping[str, Sequence[int]] | None = None,
        bars: Iterable[AEMBar] = (),
        joints: Mapping[tuple[str, str], str] | None = None,
        springs: int = 10,
        bond_nonconforming: bool = True,
        keep_bars: bool = False,
        name: str = "aem",
    ) -> Blocks:
        """Turn the 2D cells of ``regions`` into rigid blocks and interfaces.

        ``materials`` gives every label used by ``regions``, ``joints`` and
        ``bars``. ``supports``, ``joints``, ``springs`` and
        ``bond_nonconforming`` are those of
        :func:`apeGmsh.mesh.aem.build_block_graph`. ``keep_bars`` lets bars
        still carry force across a face that has parted.

        The blocks are nodes from here on: ``name`` is a physical group that
        selects them, for example ``ops.recorder.Node(pg="aem", ...)``. The mesh
        nodes that only these cells used leave the model.
        """
        ops = self._bridge
        if ops._ndm != 2 or ops._ndf != 3:
            raise ValueError("ops.aem.blocks needs ops.model(ndm=2, ndf=3) first; 3D blocks are "
                             "a later slice of ADR 0146")
        if any(isinstance(p, Blocks) for p in ops._primitives):
            raise ValueError("this model already has AEM blocks; pass every region in one call")
        regions, bars = tuple(regions), tuple(bars)
        base = ops._fem
        if len(base.partitions) > 1:
            raise ValueError("AEM blocks run in one process; mesh the model unpartitioned")
        graph = build_block_graph(
            base, regions, springs=springs, supports=supports, bars=bars, joints=joints,
            bond_nonconforming=bond_nonconforming, first_block_tag=last_node_tag(base) + 1)
        if not len(graph.interface_tags):
            raise ValueError("these regions make no interface between blocks: refine the mesh")
        _check_materials(graph, materials)
        fem = fem_with_blocks(base, graph, name)

        used = {*graph.region_materials, *graph.material_names, *graph.bar_materials}
        prim = Blocks(name=name, regions=regions, keep_bars=bool(keep_bars), units=ops._units,
                      materials={k: v for k, v in materials.items() if k in used},
                      graph=graph, fem=base)
        ops._register(prim, name=name, alias=False)
        ops._fem = fem
        ops._register(_AEMInterface2D(pg=name, blocks=prim))
        mass = np.column_stack([graph.mass, graph.mass, graph.inertia])
        for values, tags in _alike(mass, graph.block_tags):
            ops.mass(nodes=tags, values=tuple(float(v) for v in values))
        for flags, tags in _alike(graph.fixity, graph.block_tags):
            if any(flags):
                ops.fix(nodes=tags, dofs=tuple(int(v) for v in flags))
        return prim


def _alike(rows: np.ndarray, tags: np.ndarray) -> list[tuple[np.ndarray, list[int]]]:
    """The distinct rows, each with the tags that carry it."""
    values, where = np.unique(rows, axis=0, return_inverse=True)
    where = where.reshape(-1)
    order = np.argsort(where, kind="stable")
    parts = np.split(tags[order], np.cumsum(np.bincount(where))[:-1])
    return [(v, [int(t) for t in p]) for v, p in zip(values, parts)]


def _check_materials(
    graph: BlockGraph, materials: Mapping[str, Elastic | Concrete | Steel],
) -> None:
    for labels, allowed, what in (
        ((*graph.region_materials, *graph.material_names), (Elastic, Concrete), "blocks"),
        (graph.bar_materials, (Steel,), "bars"),
    ):
        for label in dict.fromkeys(labels):
            if label not in materials:
                raise ValueError(f"materials= has no entry for {label!r}, used by the {what}")
            if not isinstance(materials[label], allowed):
                names = " or ".join(c.__name__ for c in allowed)
                raise TypeError(f"material {label!r} is used by the {what}, so it must be "
                                f"{names}, got {type(materials[label]).__name__}")
    for k, label in enumerate(graph.material_names):
        m = materials[label]
        if not isinstance(m, Concrete):
            continue
        faces = graph.interface_materials == k
        spring = graph.lengths[faces]
        limit = np.where(graph.interface_grid[faces], m.longest_spring(grid=True),
                         m.longest_spring(grid=False))
        if np.any(spring >= limit * (1.0 - 1.0e-9)):  # the fork's margin
            worst = int(np.argmax(spring / limit))
            tension = 2.0 * m.E * m.Gf / m.ft**2
            why, cure = (("2 E Gf / ft^2", "raise Gf") if limit[worst] >= tension * (1.0 - 1.0e-12)
                         else ("tension and shear together", "raise GfII, or lower tau0"))
            raise ValueError(
                f"AEM.SNAP_BACK: {label!r} has springs {spring[worst]:.3g} long, and cracking "
                f"snaps back from {limit[worst]:.3g} ({why}). Refine the mesh there, {cure}")
        if not m.principal and m.tau0 > 1.5 * m.ft:
            warnings.warn(
                f"AEM.SHEAR_STRENGTH: {label!r} has tau0 = {m.tau0 / m.ft:.3g} ft. In uniform "
                "shear, blocks aligned with the load crack at tau0 and not at ft, so their shear "
                "strength is too high by that factor. Set tau0 near ft, or principal=True where "
                "a web in shear governs", AEMShearStrengthWarning, stacklevel=3)
