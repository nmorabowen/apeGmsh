"""
_Adapt — the size field of an adaptive remesh (ADR 0136 D2).

Accessed via ``g.mesh.adapt``.  An adaptive study never remeshes a
session: it reads iteration *k*'s broker on one session, builds a
plain :class:`SizeField`, and applies it to a **fresh** session before
that session generates its mesh (ADR 0136 D1, INV-1)::

    # session k, after its broker exists (a read, not a mesh verb)
    sf = g_k.mesh.adapt.size_field(
        eta, p=1.0, budget=4000, h_min=0.01, h_max=0.5,
        r_min=0.25, r_max=4.0, grade=1.5,
    )

    # session k + 1, before generation
    g.mesh.adapt.apply(sf)
    g.mesh.generation.generate(3)
    g.mesh.adapt.optimize_slivers()
    g.mesh.adapt.check_quality()
    g.mesh.adapt.check_straight_order2()

The field is written as a gmsh **list-data** view (``"SS"`` scalar
tetrahedra in 3-D, ``"ST"`` scalar triangles in 2-D).  A model-data
view cannot be a background mesh once ``mesh.clear()`` runs, so one is
refused before gmsh sees it (INV-3).  The ``PostView`` field joins the
recipe's ``Min`` combiner; it never replaces it.

Sizing law (ADR 0136 D2, Amendment 1 R4)
----------------------------------------
For each element of the mesh dimension, with ``h_e`` its equivalent
regular-simplex edge (``(6√2 V_e)^(1/3)`` for a tetrahedron,
``(4 A_e / √3)^(1/2)`` for a triangle, ``A_e^(1/2)`` for a
quadrilateral)::

    h_new,e = clip(h_e · clip((η_target / η_e)^(1/p), r_min, r_max),
                   h_min, h_max)

Element sizes go to the vertices as a volume-weighted mean, then are
graded so that neighbouring vertex sizes differ by at most a factor
``grade`` (a Lipschitz bound in ``log h``, verified after grading).
``η_target`` is chosen so that the predicted count of the new mesh,
``f · Σ_e V_e / (c_d h_new,e^d)`` over the source elements, equals
``budget`` (``c_3 = 1/(6√2)``, ``c_2 = √3/4``).
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Union

import gmsh
import numpy as np
from numpy import ndarray

from ._element_types import TOPOLOGY_BY_CODE

if TYPE_CHECKING:
    from .Mesh import Mesh


__all__ = [
    "SizeField",
    "MeshAdaptError",
    "MeshQualityError",
    "AdaptBudgetWarning",
    "DEFAULT_QUALITY_FLOOR",
]


#: Regular-simplex measure per ``h^d``: a regular tetrahedron of edge
#: ``h`` has volume ``h³ / (6√2)``; an equilateral triangle has area
#: ``(√3/4) h²``.
_C_BY_DIM: dict[int, float] = {
    3: 1.0 / (6.0 * math.sqrt(2.0)),
    2: math.sqrt(3.0) / 4.0,
}

#: Default ``minSICN`` floor for :meth:`_Adapt.check_quality`.  Chosen by
#: measurement on the S2 box fixture (see the PR body of A136-S2): the
#: worst element of every adapted tet4 mesh after ``optimize_slivers``
#: sat well above it, and the deliberately unoptimised source meshes
#: (slivers left in) fell below it.
DEFAULT_QUALITY_FLOOR = 0.1

#: Straightness of an order-2 element is a relative gate: a mid-edge node
#: may sit at most this fraction of its edge length from the midpoint.
#: It is not a point-coincidence tolerance (no absolute length).
_STRAIGHT_REL = 1e-12

#: Bisection on ``log η_target``: relative count tolerance and step cap.
_BUDGET_RTOL = 1e-6
_BUDGET_MAX_ITER = 200

#: gmsh list-data types this module writes or accepts.
_SCALAR_LIST_TYPES = {"SS": 3, "ST": 2}
_TENSOR_LIST_TYPES = {"TT": 2}

#: gmsh's BAMG 2-D algorithm number (``Mesh.Algorithm``).
_BAMG = 7

#: gmsh's default ``Mesh.MeshSizeMax``: below it, a clamp is set.
_GMSH_SIZE_MAX_DEFAULT = 1e22

#: gmsh size sources besides the background field.  Each takes part in
#: the minimum gmsh meshes to, so each can cap the adapted field and miss
#: the budget with no report (Fable delta review of a8397c25, finding 1).
#: :meth:`_Adapt.apply` switches them off for the adapted mesh.
_OTHER_SIZE_SOURCES = (
    "Mesh.MeshSizeFromPoints",
    "Mesh.MeshSizeFromCurvature",
    "Mesh.MeshSizeExtendFromBoundary",
)

#: ``g.mesh`` directive kinds that :meth:`_Adapt.apply` cannot neutralise
#: and that can cap or override the adapted field.  Each warns
#: :class:`AdaptBudgetWarning` before anything is written (card amendment 3
#: of A136-S2); the value says how it binds.
_CAPPING_DIRECTIVES: dict[str, str] = {
    "set_size_callback": (
        "a size callback (g.mesh.sizing.set_size_callback) returns the size "
        "gmsh meshes to, whatever the background says"),
    "recipe_region_field": (
        "a recipe region field joins the background Min and caps the field "
        "wherever it is smaller"),
    "field_background": (
        "a background field set through g.mesh.field joins the Min and caps "
        "the field wherever it is smaller"),
    "adapt_apply": (
        "the field of an earlier apply stays in the Min and caps this one "
        "wherever it is smaller"),
    "recipe_structured": (
        "a structured recipe prescribes node counts, not sizes"),
    "transfinite_curve": "a transfinite curve prescribes its node count",
    "transfinite_surface": "a transfinite surface prescribes its node counts",
    "transfinite_volume": "a transfinite volume prescribes its node counts",
    "transfinite_automatic": "automatic transfinite meshing prescribes node counts",
    "recombine": "recombination changes the element shapes the count is made of",
}

#: Directive kinds whose sizes ``apply`` switches off
#: (``Mesh.MeshSizeFromPoints = 0``): they warn that they no longer count.
_DROPPED_DIRECTIVES = frozenset({"set_size", "set_size_all_points"})

#: Directive kinds that do not touch the size gmsh meshes to.  A kind in
#: none of these three tables warns: ``apply`` does not guess.
_NEUTRAL_DIRECTIVES = frozenset({
    "field_add",               # a field that is not the background
    "algorithm",               # the mesher (f is measured for Algorithm3D = 1)
    "smoothing",
    "recipe_unstructured",     # its sizes are a region field or the clamp
    "adapt_optimize_slivers",
})


class MeshAdaptError(RuntimeError):
    """``g.mesh.adapt`` cannot proceed (ADR 0136 D2).

    Raised for a model-data view handed to :meth:`_Adapt.apply` (INV-3),
    a mesh it cannot size (no simplices, mixed 3-D element types, a
    degenerate element), an order-2 mesh that is curved or curving, and
    a field whose dimension does not match the model.
    """


class MeshQualityError(MeshAdaptError):
    """An element of the mesh is below the shape-quality floor."""


class AdaptBudgetWarning(UserWarning):
    """A size bound binds, so the element count may miss the budget.

    It fires whenever a bound binds, with no threshold on the size of the
    miss: ``size_field`` when the budget is below the floor or above the
    ceiling that ``[h_min, h_max]`` and ``[r_min, r_max]`` allow;
    ``SizeField.rescaled`` when the ``[h_min, h_max]`` clip absorbs part
    of the rescale; ``apply`` for a size source it cannot neutralise (the
    global clamp, ``Mesh.MeshSizeFactor``, a size callback, recipe region
    fields, a background already set, a transfinite prescription).
    ``g.mesh.adapt`` does not promise the count: the driver measures it
    (ADR 0136 S3).

    The field is still returned (clipped at the bound it hit) or applied.

    Attributes
    ----------
    expected_count : float
        The element count the field is expected to give, as far as the
        warning site can tell: the predicted count at the floor or the
        ceiling, the measured count carried through the rescale, or the
        field's own prediction corrected for the clamp or the size factor.
        For a callback, a region field or a transfinite prescription the
        effect is not known to ``apply``, and this is the field's own
        ``predicted_count``.
    budget : int
        The budget.
    """

    def __init__(self, message: str, expected_count: float, budget: int) -> None:
        super().__init__(message)
        self.expected_count = float(expected_count)
        self.budget = int(budget)

    def __reduce__(self):
        return (type(self), (str(self), self.expected_count, self.budget))


# =====================================================================
# SizeField — plain data, crosses sessions by value
# =====================================================================

@dataclass(frozen=True, eq=False)
class SizeField:
    """A target-size field on the simplices of an old mesh.

    Frozen, picklable plain data: no gmsh tag survives in it, so it
    crosses from the session of iteration *k* to the fresh session of
    iteration *k + 1* by value.

    Attributes
    ----------
    dim : int
        2 (triangles, ``"ST"``) or 3 (tetrahedra, ``"SS"``).
    points : ndarray (n, 3)
        Vertex coordinates of the old mesh's simplices.
    simplices : ndarray (m, dim + 1)
        Rows into ``points``.  Quadrilaterals are split in two.
    sizes : ndarray (n,)
        Target size at each vertex, graded and inside ``[h_min, h_max]``.
        This is what the list-data view carries.
    element_sizes : ndarray (m,)
        The law's ``h_new,e`` on each simplex, before the vertex mean
        and the grading; ``predicted_count`` is computed from it.
    budget : int
        The element budget the field was solved for.
    predicted_count : float
        ``f · Σ_e V_e / (c_d h_new,e^d)`` (ADR 0136 R4).  Above
        ``budget`` when the budget is below the floor the bounds allow (see
        :class:`AdaptBudgetWarning`).
    f : float
        gmsh's elements per regular-simplex measure for the algorithm.
    h_min, h_max : float
        The size bounds (INV-5).
    grade : float
        The neighbouring-vertex size ratio bound.
    eta_target : float or None
        The error target the law used; ``None`` when every ``η_e`` is 0.
    """

    dim: int
    points: ndarray
    simplices: ndarray
    sizes: ndarray
    element_sizes: ndarray
    budget: int
    predicted_count: float
    f: float
    h_min: float
    h_max: float
    grade: float
    eta_target: "float | None"

    def __post_init__(self) -> None:
        pts = np.array(self.points, dtype=np.float64)
        sim = np.array(self.simplices, dtype=np.int64)
        siz = np.array(self.sizes, dtype=np.float64)
        esz = np.array(self.element_sizes, dtype=np.float64)
        if self.dim not in _C_BY_DIM:
            raise ValueError(f"SizeField: dim must be 2 or 3, got {self.dim}.")
        if (pts.ndim != 2 or pts.shape[1] != 3 or sim.ndim != 2
                or sim.shape[1] != self.dim + 1 or siz.shape != (pts.shape[0],)
                or esz.shape != (sim.shape[0],)):
            raise ValueError(
                f"SizeField: inconsistent shapes points={pts.shape}, "
                f"simplices={sim.shape}, sizes={siz.shape}, "
                f"element_sizes={esz.shape} for dim={self.dim}."
            )
        for arr in (pts, sim, siz, esz):
            arr.setflags(write=False)
        object.__setattr__(self, "points", pts)
        object.__setattr__(self, "simplices", sim)
        object.__setattr__(self, "sizes", siz)
        object.__setattr__(self, "element_sizes", esz)

    @property
    def n_vertices(self) -> int:
        return int(self.points.shape[0])

    def rescaled(self, count: int) -> "SizeField":
        """The one budget rescale (ADR 0136 D2).

        Multiplies every size by ``(count / budget)^(1/dim)``, the
        exponent that keeps ``count ∝ h^-dim``: ``(count / budget)^(1/3)``
        for tetrahedra.  Sizes are clipped back to ``[h_min, h_max]``
        (a uniform factor and a clip both keep the grading) and
        ``predicted_count`` is recomputed from the rescaled element sizes.

        ``predicted_count`` stays in this field's ``f``: without a clip it
        is ``predicted_count · budget / count``.

        Parameters
        ----------
        count : int
            The element count the field actually produced.

        Warns
        -----
        AdaptBudgetWarning
            Whenever the ``[h_min, h_max]`` clip binds on any vertex or
            element size, however little: the uniform rescale is then
            not uniform, and the count is not promised.  The warning's
            ``expected_count`` is ``count · N(rescaled) / N``, with
            ``N = Σ_s V_s · mean_v h_v^-dim`` the count integral of the
            vertex sizes the view carries (without a clip it would be
            ``budget``).
        """
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)):
            raise TypeError(
                f"SizeField.rescaled: count must be an int, got "
                f"{type(count).__name__}."
            )
        if count <= 0:
            raise ValueError(f"SizeField.rescaled: count must be > 0, got {count}.")
        factor = (float(count) / float(self.budget)) ** (1.0 / self.dim)
        scaled = self.sizes * factor
        scaled_elem = self.element_sizes * factor
        sizes = np.clip(scaled, self.h_min, self.h_max)
        elem = np.clip(scaled_elem, self.h_min, self.h_max)
        measures = _simplex_measures(self.points, self.simplices, self.dim)
        pred = _element_count(measures, elem, self.dim, self.f)
        # Where the clip binds, the rescale is not the uniform factor the
        # count law assumes (card amendment 3: no threshold).
        clipped = (scaled < self.h_min) | (scaled > self.h_max)
        clipped_elem = (scaled_elem < self.h_min) | (scaled_elem > self.h_max)
        if np.any(clipped) or np.any(clipped_elem):
            # The count this field measured, carried through the rescale
            # on the vertex sizes gmsh meshes to.
            expected = float(count) * (
                _vertex_count(measures, self.simplices, sizes, self.dim)
                / _vertex_count(measures, self.simplices, self.sizes, self.dim))
            bound, value, side = (
                ("h_max", self.h_max, "coarsen") if factor > 1.0
                else ("h_min", self.h_min, "refine"))
            warnings.warn(AdaptBudgetWarning(
                f"SizeField.rescaled: the field produced {count} elements "
                f"for budget {self.budget}, and the rescale by "
                f"{factor:.4g} saturates at {bound} ({value}) on "
                f"{int(clipped.sum())} of {clipped.size} vertices "
                f"({int(clipped_elem.sum())} of {clipped_elem.size} "
                f"elements): it cannot {side} them by the full factor. "
                f"Expected count after the rescale: {expected:.0f} "
                f"({expected / self.budget - 1.0:+.0%} of budget); the "
                f"count is not promised.",
                expected, self.budget,
            ), stacklevel=2)
        return SizeField(
            dim=self.dim, points=self.points, simplices=self.simplices,
            sizes=sizes, element_sizes=elem,
            budget=self.budget, predicted_count=pred,
            f=self.f, h_min=self.h_min, h_max=self.h_max,
            grade=self.grade, eta_target=self.eta_target,
        )

    def list_data(self) -> tuple[str, int, list[float]]:
        """``(data_type, n_elements, flat data)`` for ``gmsh.view.addListData``."""
        dtype = "SS" if self.dim == 3 else "ST"
        return (dtype, int(self.simplices.shape[0]),
                _list_rows(self.points, self.simplices, self.sizes[:, None]))

    def __repr__(self) -> str:
        return (
            f"SizeField(dim={self.dim}, vertices={self.n_vertices}, "
            f"simplices={self.simplices.shape[0]}, budget={self.budget}, "
            f"predicted={self.predicted_count:.0f}, f={self.f})"
        )


# =====================================================================
# Geometry kernels (numpy only)
# =====================================================================

def _simplex_measures(points: ndarray, simplices: ndarray, dim: int) -> ndarray:
    """Unsigned volume (tets) or area (triangles) of each simplex."""
    x = points[simplices]
    e1 = x[:, 1] - x[:, 0]
    e2 = x[:, 2] - x[:, 0]
    if dim == 3:
        e3 = x[:, 3] - x[:, 0]
        return np.abs(np.einsum("ij,ij->i", np.cross(e1, e2), e3)) / 6.0
    return 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)


def _element_count(measures: ndarray, h: ndarray, dim: int, f: float) -> float:
    """Predicted element count, ``f · Σ V / (c_d h^d)`` (ADR 0136 R4)."""
    return float(f * np.sum(measures / h ** float(dim)) / _C_BY_DIM[dim])


def _vertex_count(measures: ndarray, simplices: ndarray, sizes: ndarray,
                  dim: int) -> float:
    """``Σ_s V_s · mean_v h_v^-dim``: the count integral of a vertex field,
    up to the constant ``f / c_d`` (used only as a ratio)."""
    return float(np.sum(measures * np.mean(sizes[simplices] ** -float(dim), axis=1)))


def _list_rows(points: ndarray, simplices: ndarray, values: ndarray) -> list[float]:
    """gmsh list-data rows: all x, all y, all z, then the vertex values.

    ``values`` is ``(n, k)``: ``k = 1`` for a scalar, ``9`` for a tensor
    (row-major 3×3), per vertex.
    """
    x = points[simplices]                       # (m, nv, 3)
    coords = np.transpose(x, (0, 2, 1)).reshape(len(simplices), -1)
    vals = values[simplices].reshape(len(simplices), -1)
    return np.hstack([coords, vals]).ravel().tolist()


def _unique_edges(simplices: ndarray) -> ndarray:
    nv = simplices.shape[1]
    pairs = [(i, j) for i in range(nv) for j in range(i + 1, nv)]
    e = np.vstack([simplices[:, [i, j]] for i, j in pairs])
    e.sort(axis=1)
    return np.unique(e, axis=0)


def _grade(sizes: ndarray, edges: ndarray, grade: float) -> ndarray:
    """Smallest field ``≤ sizes`` with ``h_v ≤ grade · h_u`` on every edge.

    Min-plus relaxation in ``log h`` (Bellman–Ford with uniform edge
    weight ``log grade``): it only lowers sizes, so ``h_min`` holds, and
    it stops at the fixed point, which is the Lipschitz bound itself.
    """
    if edges.size == 0:
        return sizes.copy()
    src = np.concatenate([edges[:, 0], edges[:, 1]])
    dst = np.concatenate([edges[:, 1], edges[:, 0]])
    order = np.argsort(dst, kind="stable")
    src, dst = src[order], dst[order]
    starts = np.flatnonzero(np.r_[True, dst[1:] != dst[:-1]])
    targets = dst[starts]
    h = sizes.copy()
    # Each pass moves information one edge; the hop diameter bounds the
    # pass count, and the vertex count bounds the diameter.
    for _ in range(h.shape[0] + 1):
        cand = np.minimum.reduceat(grade * h[src], starts)
        new = h.copy()
        new[targets] = np.minimum(h[targets], cand)
        if np.array_equal(new, h):
            return h
        h = new
    raise MeshAdaptError("size grading did not reach its fixed point.")


def _max_edge_ratio(sizes: ndarray, edges: ndarray) -> float:
    if edges.size == 0:
        return 1.0
    a, b = sizes[edges[:, 0]], sizes[edges[:, 1]]
    return float(np.max(np.maximum(a, b) / np.minimum(a, b)))


# =====================================================================
# Source mesh from the broker
# =====================================================================

class _SourceMesh:
    """The mesh-dimension elements of a broker, as simplices.

    ``rows`` maps each mesh-dimension element to its position in the
    broker's element order (the order of ``eta``).
    """

    def __init__(self, fem) -> None:
        groups = list(fem.elements)
        if not groups:
            raise MeshAdaptError(
                "g.mesh.adapt.size_field: the broker has no elements."
            )
        dims = [g.element_type.dim for g in groups]
        dim = max(dims)
        if dim < 2:
            raise MeshAdaptError(
                "g.mesh.adapt.size_field: the mesh has no simplices "
                f"(highest element dimension is {dim}); a size field "
                "needs triangles (2-D) or tetrahedra (3-D)."
            )
        self.dim = dim
        self.n_total = int(sum(len(g) for g in groups))

        ids = np.asarray(fem.nodes.ids, dtype=np.int64)
        coords = np.asarray(fem.nodes.coords, dtype=np.float64)
        order = np.argsort(ids, kind="stable")
        sorted_ids = ids[order]

        def rows_of(node_ids: ndarray) -> ndarray:
            pos = np.searchsorted(sorted_ids, node_ids)
            pos = np.clip(pos, 0, len(sorted_ids) - 1)
            bad = sorted_ids[pos] != node_ids
            if np.any(bad):
                raise MeshAdaptError(
                    "g.mesh.adapt.size_field: element connectivity names "
                    f"node {int(node_ids[bad][0])}, which the broker's node "
                    "table does not hold."
                )
            return order[pos]

        simplices: list[ndarray] = []
        owner: list[ndarray] = []          # element position per simplex
        elem_rows: list[ndarray] = []      # broker position per element
        elem_kind: list[ndarray] = []      # 0 simplex, 1 quad
        offset = 0
        n_elem_seen = 0
        for g in groups:
            n = len(g)
            if g.element_type.dim != dim:
                offset += n
                continue
            code = int(g.element_type.code)
            alias = g.element_type.name
            topo = TOPOLOGY_BY_CODE.get(code)
            shape = alias.rstrip("0123456789")
            ok = (dim == 3 and shape == "tet") or (
                dim == 2 and shape in ("tri", "quad"))
            if topo is None or not ok:
                if dim == 3:
                    raise MeshAdaptError(
                        f"g.mesh.adapt.size_field: the 3-D mesh holds "
                        f"{alias!r} elements; v1 sizes tetrahedral meshes "
                        f"only (mixed tets with prisms, pyramids or hexes "
                        f"are refused)."
                    )
                raise MeshAdaptError(
                    f"g.mesh.adapt.size_field: the 2-D mesh holds "
                    f"{alias!r} elements; v1 sizes triangles and "
                    f"quadrilaterals only."
                )
            corners = rows_of(g.connectivity[:, : topo.n_corner].ravel()).reshape(
                n, topo.n_corner)
            local = np.arange(n_elem_seen, n_elem_seen + n)
            if shape == "quad":
                simplices += [corners[:, [0, 1, 2]], corners[:, [0, 2, 3]]]
                owner += [local, local]
                elem_kind.append(np.ones(n, dtype=np.int8))
            else:
                simplices.append(corners)
                owner.append(local)
                elem_kind.append(np.zeros(n, dtype=np.int8))
            elem_rows.append(np.arange(offset, offset + n))
            offset += n
            n_elem_seen += n

        sim = np.vstack(simplices)
        used, inverse = np.unique(sim.ravel(), return_inverse=True)
        self.points = coords[used]
        self.simplices = inverse.reshape(sim.shape).astype(np.int64)
        self.owner = np.concatenate(owner)
        self.elem_rows = np.concatenate(elem_rows)
        self.is_quad = np.concatenate(elem_kind).astype(bool)
        self.n_elem = n_elem_seen

        self.measures = _simplex_measures(self.points, self.simplices, dim)
        bad = np.flatnonzero(~(self.measures > 0.0))
        if bad.size:
            e = int(self.elem_rows[self.owner[bad[0]]])
            raise MeshAdaptError(
                f"g.mesh.adapt.size_field: element at broker position {e} "
                f"has zero {'volume' if dim == 3 else 'area'}; optimise the "
                f"source mesh (g.mesh.adapt.optimize_slivers) and check its "
                f"quality before reading a field from it."
            )
        self.elem_measure = np.bincount(
            self.owner, weights=self.measures, minlength=self.n_elem)
        if dim == 3:
            self.h_old = (6.0 * math.sqrt(2.0) * self.elem_measure) ** (1.0 / 3.0)
        else:
            self.h_old = np.where(
                self.is_quad,
                np.sqrt(self.elem_measure),
                np.sqrt(4.0 * self.elem_measure / math.sqrt(3.0)),
            )
        self.edges = _unique_edges(self.simplices)


# =====================================================================
# Argument checks
# =====================================================================

def _positive_finite(name: str, value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"g.mesh.adapt.size_field: {name} must be a number, got {value!r}.")
    v = float(value)
    if not (math.isfinite(v) and v > 0.0):
        raise ValueError(f"g.mesh.adapt.size_field: {name} must be finite and > 0, got {value!r}.")
    return v


def _check_eta(eta, n_total: int) -> ndarray:
    arr = np.asarray(eta, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(
            f"g.mesh.adapt.size_field: eta must be 1-D (one value per "
            f"element), got shape {arr.shape}."
        )
    if arr.shape[0] == 0:
        raise ValueError("g.mesh.adapt.size_field: eta is empty.")
    if arr.shape[0] != n_total:
        raise ValueError(
            f"g.mesh.adapt.size_field: eta has {arr.shape[0]} values; the "
            f"broker has {n_total} elements (one value per element, in "
            f"broker element order)."
        )
    nonfinite = np.flatnonzero(~np.isfinite(arr))
    if nonfinite.size:
        i = int(nonfinite[0])
        raise ValueError(
            f"g.mesh.adapt.size_field: eta[{i}] = {float(arr[i])!r} is not finite "
            f"({nonfinite.size} non-finite value(s))."
        )
    negative = np.flatnonzero(arr < 0.0)
    if negative.size:
        i = int(negative[0])
        raise ValueError(
            f"g.mesh.adapt.size_field: eta[{i}] = {float(arr[i])!r} is negative "
            f"({negative.size} negative value(s)); an error estimate is "
            f"non-negative."
        )
    return arr


def _scalar_view_range(view_tag: int) -> "tuple[float, float] | None":
    """``(min, max)`` of a scalar list view's first-step values; ``None``
    for a tensor view.  The view is one :meth:`_Adapt._check_list_view`
    accepted: list data of one kind, rows laid out as all x, all y, all z,
    then the values step by step (as :func:`_list_rows` writes them)."""
    types, counts, data = gmsh.view.getListData(view_tag)
    lo, hi = math.inf, -math.inf
    for t, n, d in zip(types, counts, data):
        if int(n) == 0:
            continue
        if t not in _SCALAR_LIST_TYPES:
            return None
        nv = _SCALAR_LIST_TYPES[t] + 1
        vals = np.asarray(d, dtype=np.float64).reshape(int(n), -1)[:, 3 * nv:4 * nv]
        lo, hi = min(lo, float(vals.min())), max(hi, float(vals.max()))
    return lo, hi


# =====================================================================
# The composite
# =====================================================================

class _Adapt:
    """Size field of an adaptive remesh (ADR 0136 D2).  ``g.mesh.adapt``."""

    def __init__(self, parent_mesh: "Mesh") -> None:
        self._mesh = parent_mesh

    def _guard(self, op: str, *, mutates: bool) -> None:
        """Refuse a session whose gmsh model is not this mesh's to use.

        A verb that mutates the mesh or its size sources is refused once
        the session has a broker (INV-1); every verb is refused on an
        ``apeGmsh.from_h5`` session, which has no gmsh model of its own.

        The one place this module imports the guards, and it does so
        lazily: a module-level import adds a ``mesh -> core`` edge
        (``tests/test_import_dag_polarity.py``), and one import per verb
        grows the lazy share (``tests/test_lazy_import_ratchet.py``).
        """
        from apeGmsh.core._compose_errors import (
            chain_phase_guard,
            raise_if_no_live_kernel,
        )
        parent = self._mesh._parent
        if mutates:
            chain_phase_guard(parent, f"g.mesh.adapt.{op}")
        raise_if_no_live_kernel(parent, f"g.mesh.adapt.{op}()")

    # ------------------------------------------------------------------
    # size_field — a read of iteration k's broker
    # ------------------------------------------------------------------

    def size_field(
        self,
        eta,
        *,
        p: float,
        budget: int,
        h_min: float,
        h_max: float,
        r_min: float,
        r_max: float,
        grade: float,
        eta_target: float | None = None,
        f: float = 0.45,
    ) -> SizeField:
        """Build the next mesh's size field from per-element estimates.

        Called on the session that holds iteration *k*'s mesh, after its
        broker exists.  It reads the broker and calls no gmsh function.

        Parameters
        ----------
        eta : array_like
            One non-negative, finite value per element of the broker, in
            broker element order (``fem.elements.ids``).  Values on
            elements below the mesh dimension (boundary lines and faces,
            points) are checked and not used.  An element with
            ``η_e = 0`` takes the ratio ``r_max``: its size becomes
            ``min(r_max · h_old, h_max)`` (``r_max = 1`` keeps it, so a
            refine-only study stays refine-only).
        p : float
            Convergence rate of the estimate in ``h`` (``η ∝ h^p``).
        budget : int
            Target element count of the new mesh (INV-5: required).
        h_min, h_max : float
            Size bounds (INV-5: required).
        r_min, r_max : float
            Bounds on the per-step ratio ``h_new / h_old``.  ``r_max = 1``
            refines only.
        grade : float
            Neighbouring vertex sizes differ by at most this factor (≥ 1).
        eta_target : float, optional
            Error target.  ``None`` solves it from ``budget``.  A given
            target is raised if it would exceed the budget (the budget is a
            cap).
        f : float, default 0.45
            gmsh's elements per regular-simplex measure.  0.45 is the
            3-D value for ``Algorithm3D = 1`` (ADR 0136 R4); a 2-D study
            passes its own (see the A136-S2 PR body for the measurement).

        Returns
        -------
        SizeField

        Warns
        -----
        AdaptBudgetWarning
            Whenever ``budget`` is outside what ``[h_min, h_max]`` and
            ``[r_min, r_max]`` can reach, however little (no threshold):
            the field is clipped at that floor or ceiling, and both
            ``predicted_count`` and the warning's ``expected_count``
            report it.
        """
        # ── arguments, before any read ───────────────────────────────
        p_ = _positive_finite("p", p)
        if isinstance(budget, bool) or not isinstance(budget, (int, np.integer)):
            raise TypeError(f"g.mesh.adapt.size_field: budget must be an int, got {budget!r}.")
        if budget <= 0:
            raise ValueError(f"g.mesh.adapt.size_field: budget must be > 0, got {budget}.")
        h_lo = _positive_finite("h_min", h_min)
        h_hi = _positive_finite("h_max", h_max)
        if h_lo > h_hi:
            raise ValueError(
                f"g.mesh.adapt.size_field: h_min ({h_min}) > h_max ({h_max})."
            )
        r_lo = _positive_finite("r_min", r_min)
        r_hi = _positive_finite("r_max", r_max)
        if r_lo > r_hi:
            raise ValueError(
                f"g.mesh.adapt.size_field: r_min ({r_min}) > r_max ({r_max})."
            )
        g_ = _positive_finite("grade", grade)
        if g_ < 1.0:
            raise ValueError(
                f"g.mesh.adapt.size_field: grade must be >= 1, got {grade}."
            )
        f_ = _positive_finite("f", f)
        t_given = None if eta_target is None else _positive_finite("eta_target", eta_target)

        fem = self._mesh._parent._fem
        if fem is None:
            raise MeshAdaptError(
                "g.mesh.adapt.size_field reads the session's broker; call "
                "g.mesh.queries.get_fem_data() first."
            )
        src = _SourceMesh(fem)
        eta_all = _check_eta(eta, src.n_total)
        eta_e = eta_all[src.elem_rows]
        dim = src.dim

        n_vert = src.points.shape[0]
        w_vert = np.bincount(
            src.simplices.ravel(),
            weights=np.repeat(src.measures, dim + 1),
            minlength=n_vert,
        )
        positive = eta_e > 0.0
        log_eta = np.where(positive, np.log(np.where(positive, eta_e, 1.0)), 0.0)
        log_r_lo, log_r_hi = math.log(r_lo), math.log(r_hi)

        def elem_sizes(log_t: float | None) -> ndarray:
            """The law, clipped: ``h_new,e`` per mesh-dimension element."""
            if log_t is None:
                log_r = np.full(src.n_elem, log_r_hi)
            else:
                log_r = np.where(positive, (log_t - log_eta) / p_, log_r_hi)
                log_r = np.clip(log_r, log_r_lo, log_r_hi)
            return np.clip(src.h_old * np.exp(log_r), h_lo, h_hi)

        def count(h_e: ndarray) -> float:
            """ADR 0136 R4: ``f · Σ_e V_e / (c h_new,e^d)``."""
            return _element_count(src.elem_measure, h_e, dim, f_)

        ceiling_hit = False
        if not np.any(positive):
            # Nothing to refine: every ratio goes to r_max (sizes to
            # min(r_max · h_old, h_max)); no division by zero.
            log_t: float | None = None
        else:
            lo = float(np.min(log_eta[positive])) + p_ * log_r_lo
            hi = float(np.max(log_eta[positive])) + p_ * log_r_hi
            n_lo, n_hi = count(elem_sizes(lo)), count(elem_sizes(hi))
            if t_given is not None and count(elem_sizes(math.log(t_given))) <= budget:
                log_t = math.log(t_given)
            elif budget >= n_lo:
                log_t = lo
                ceiling_hit = budget > n_lo * (1.0 + _BUDGET_RTOL)
            elif budget <= n_hi:
                log_t = hi
            else:
                a, b = lo, hi
                log_t = 0.5 * (a + b)
                for _ in range(_BUDGET_MAX_ITER):
                    log_t = 0.5 * (a + b)
                    n = count(elem_sizes(log_t))
                    if abs(n - budget) <= _BUDGET_RTOL * budget:
                        break
                    if n > budget:
                        a = log_t
                    else:
                        b = log_t
        h_e = elem_sizes(log_t)

        # Element → vertex (volume-weighted mean), then grade.
        h_s = h_e[src.owner]
        h_v = np.bincount(
            src.simplices.ravel(),
            weights=np.repeat(src.measures * h_s, dim + 1),
            minlength=n_vert,
        ) / w_vert
        sizes = _grade(np.clip(h_v, h_lo, h_hi), src.edges, g_)

        predicted = count(h_e)
        ratio = _max_edge_ratio(sizes, src.edges)
        if ratio > g_ * (1.0 + 1e-12):
            raise MeshAdaptError(
                f"g.mesh.adapt.size_field: grading left a neighbouring "
                f"vertex ratio of {ratio!r} > grade {g_!r}."
            )
        # Card amendment 3: a bound that binds always warns; no threshold.
        if predicted > budget * (1.0 + _BUDGET_RTOL):
            warnings.warn(AdaptBudgetWarning(
                f"g.mesh.adapt.size_field: budget {budget} is below the "
                f"floor the bounds allow: the coarsest field (h_max={h_hi}, "
                f"r_max={r_hi}, grade={g_}) predicts {predicted:.0f} elements "
                f"(f={f_}). The field is returned at that floor.",
                predicted, budget,
            ), stacklevel=2)
        elif ceiling_hit:
            warnings.warn(AdaptBudgetWarning(
                f"g.mesh.adapt.size_field: budget {budget} is above what the "
                f"bounds allow: the finest field (h_min={h_lo}, r_min={r_lo}) "
                f"predicts {predicted:.0f} elements (f={f_}). The field is "
                f"returned at that ceiling.",
                predicted, budget,
            ), stacklevel=2)

        sf = SizeField(
            dim=dim, points=src.points, simplices=src.simplices, sizes=sizes,
            element_sizes=h_s,
            budget=int(budget), predicted_count=predicted, f=f_,
            h_min=h_lo, h_max=h_hi, grade=g_,
            eta_target=None if log_t is None else math.exp(log_t),
        )
        self._mesh._log(f"adapt.size_field -> {sf!r}")
        return sf

    # ------------------------------------------------------------------
    # apply — on a fresh session, before generation
    # ------------------------------------------------------------------

    def apply(self, field: Union[SizeField, int]) -> int:
        """Make *field* the background size of this session's next mesh.

        Writes the list-data view, adds a ``PostView`` field on it, sets
        it as background and folds it into the recipe's ``Min`` combiner
        (a background set after the last recipe region joins the ``Min``,
        never replaces it).  Every check runs before the first gmsh write,
        and a failure part-way removes what was written.

        gmsh meshes to the smallest of its size sources, so a source
        other than the background can cap the field and miss the budget
        with no report.  ``apply`` switches those sources off for the
        adapted mesh: ``Mesh.MeshSizeFromPoints``,
        ``Mesh.MeshSizeFromCurvature`` and
        ``Mesh.MeshSizeExtendFromBoundary`` are set to 0 (BRep point
        sizes no longer count).  Turning one back on before generation
        brings the cap back.  The switch-off is process-wide gmsh state:
        when another session holds gmsh it reaches that session too, and
        ``apply`` warns.  The global clamp (``Mesh.MeshSizeMin/Max``),
        ``Mesh.MeshSizeFactor`` and every size source recorded in
        ``g.mesh``'s directives (a size callback, recipe region fields, a
        background already set, transfinite or recombine prescriptions)
        stay the user's; each one present warns before anything is
        written.  Raw gmsh calls are not recorded and are not seen.

        Parameters
        ----------
        field : SizeField or int
            A :class:`SizeField`, or the tag of a list-data view: a scalar
            view (``"SS"`` / ``"ST"``) or a 2-D tensor view (``"TT"``,
            BAMG; set ``Mesh.Algorithm = 7`` first).  A model-data view
            raises (INV-3).

        Returns
        -------
        int
            The ``PostView`` field tag.

        Raises
        ------
        ChainPhaseError
            The session already has a broker (INV-1).
        MeshAdaptError
            A model-data or unknown view, a field whose dimension is not
            the model's, or a tensor field that cannot be honoured (a
            tensor field must be the only background).

        Warns
        -----
        AdaptBudgetWarning
            For a :class:`SizeField`, whenever a size source ``apply``
            cannot neutralise is present: the global clamp cuts the
            field, ``Mesh.MeshSizeFactor ≠ 1``, or a directive that caps
            or overrides it (or one of a kind ``apply`` does not know).
            For a view tag the same cases warn ``UserWarning`` (a view
            carries no budget).  A scalar view's clamp check reads the
            view's values; ``apply`` does not read sizes from a tensor
            view, so there any clamp that is set warns.
        UserWarning
            Per-point sizes (``g.mesh.sizing.set_size`` /
            ``set_size_all_points``), which the switch-off drops; and
            another open session holding gmsh (an enclosing or nested
            session that has not ended).  Every warning fires before
            anything is written.
        """
        self._guard("apply", mutates=True)

        model_dim = int(gmsh.model.getDimension())
        recipe = self._mesh.recipe
        view_tag: int | None = None
        anisotropic = False
        if isinstance(field, SizeField):
            if field.dim != model_dim:
                raise MeshAdaptError(
                    f"g.mesh.adapt.apply: the SizeField is {field.dim}-D but "
                    f"the model is {model_dim}-D."
                )
        elif isinstance(field, (int, np.integer)) and not isinstance(field, bool):
            view_tag = int(field)
            anisotropic = self._check_list_view(view_tag, model_dim)
        else:
            raise TypeError(
                f"g.mesh.adapt.apply: field must be a SizeField or a view "
                f"tag, got {type(field).__name__}."
            )
        if self._mesh._background_field_tag in recipe._anisotropic_tags:
            # The mirror of the refusal below: a scalar field would fold
            # the tensor background into the Min (dropping its
            # anisotropy), and a second tensor field would replace it.
            raise MeshAdaptError(
                f"g.mesh.adapt.apply: the background is already an "
                f"anisotropic (\"TT\") field (field "
                f"{self._mesh._background_field_tag}). Another field can "
                f"neither join it (a Min keeps only the smallest size and "
                f"drops the anisotropy) nor replace it; v1 allows no "
                f"further apply once a tensor field is the background."
            )
        if anisotropic:
            if recipe._region_field_tags or recipe._folded_external_tags:
                raise MeshAdaptError(
                    "g.mesh.adapt.apply: an anisotropic (\"TT\") field cannot "
                    "join the recipe's Min combiner, which keeps only the "
                    "smallest size and drops the anisotropy. v1 refuses a "
                    "tensor field next to recipe region fields: it must be "
                    "the only background."
                )
            if self._mesh._background_field_tag is not None:
                # A tensor field becomes the background directly (a Min
                # would drop its anisotropy), so it would replace the
                # tracked background, which apply never does.
                raise MeshAdaptError(
                    f"g.mesh.adapt.apply: an anisotropic (\"TT\") field "
                    f"must be the only background, and this session "
                    f"already has one (field "
                    f"{self._mesh._background_field_tag}). It can neither "
                    f"replace it nor join it in a Min (which drops the "
                    f"anisotropy)."
                )
            if gmsh.option.getNumber("Mesh.Algorithm") != _BAMG:
                raise MeshAdaptError(
                    "g.mesh.adapt.apply: a tensor (\"TT\") field needs the "
                    "BAMG 2-D algorithm; set Mesh.Algorithm = 7 "
                    "(g.mesh.generation.set_algorithm) before apply."
                )
        # The warnings are checks too: under ``-W error`` they raise, so
        # they run before the first write (nothing half-registered).
        self._warn_before_write(field)

        # ── writes, with rollback ────────────────────────────────────
        snap_views = set(gmsh.view.getTags())
        snap_fields = set(gmsh.model.mesh.field.list())
        snap_bg = self._mesh._background_field_tag
        snap_dirs = len(self._mesh._directives)
        snap_folded = list(recipe._folded_external_tags)
        snap_min = recipe._min_field_tag
        snap_aniso = set(recipe._anisotropic_tags)
        snap_min_list = (
            None if snap_min is None
            else list(gmsh.model.mesh.field.getNumbers(snap_min, "FieldsList"))
        )
        snap_sources = {k: gmsh.option.getNumber(k) for k in _OTHER_SIZE_SOURCES}
        try:
            for k in _OTHER_SIZE_SOURCES:
                gmsh.option.setNumber(k, 0)
            if view_tag is None:
                assert isinstance(field, SizeField)
                dtype, n_el, data = field.list_data()
                view_tag = gmsh.view.add("adapt_size_field")
                gmsh.view.addListData(view_tag, dtype, n_el, data)
            ftag = self._mesh.field.post_view(view_tag)
            if anisotropic:
                recipe._anisotropic_tags.add(ftag)
                self._mesh.field.set_background(ftag)
            else:
                prev = self._mesh._background_field_tag
                if prev is not None and prev != recipe._min_field_tag:
                    # A user background that the recipe never folded joins
                    # the Min first, so apply does not replace it.
                    recipe._refresh_min_field()
                self._mesh.field.set_background(ftag)
                recipe._refresh_min_field()
        except BaseException:
            for t in set(gmsh.model.mesh.field.list()) - snap_fields:
                gmsh.model.mesh.field.remove(t)
            for t in set(gmsh.view.getTags()) - snap_views:
                gmsh.view.remove(t)
            if snap_min is not None and snap_min_list is not None:
                gmsh.model.mesh.field.setNumbers(snap_min, "FieldsList", snap_min_list)
            # gmsh keeps the background as a bare field id: with no prior
            # background, clear it (-1), or a later field that reuses the
            # removed tag would silently become the background.
            gmsh.model.mesh.field.setAsBackgroundMesh(
                -1 if snap_bg is None else snap_bg)
            self._mesh._background_field_tag = snap_bg
            del self._mesh._directives[snap_dirs:]
            recipe._folded_external_tags[:] = snap_folded
            recipe._min_field_tag = snap_min
            recipe._anisotropic_tags.clear()
            recipe._anisotropic_tags.update(snap_aniso)
            for k, v in snap_sources.items():
                gmsh.option.setNumber(k, v)
            raise

        self._mesh._directives.append({
            'kind': 'adapt_apply', 'view_tag': view_tag, 'field_tag': ftag,
            'anisotropic': anisotropic,
            'size_sources_off': dict(snap_sources),
        })
        self._mesh._log(
            f"adapt.apply(view={view_tag}) -> PostView field {ftag}"
            + (" (anisotropic background)" if anisotropic else " (in recipe Min)")
        )
        return ftag

    @staticmethod
    def _check_list_view(view_tag: int, model_dim: int) -> bool:
        """Validate a view tag for :meth:`apply`; return True if tensor."""
        if view_tag not in {int(t) for t in gmsh.view.getTags()}:
            raise MeshAdaptError(f"g.mesh.adapt.apply: no gmsh view has tag {view_tag}.")
        try:
            types, counts, _ = gmsh.view.getListData(view_tag)
        except Exception as exc:  # gmsh raises bare Exception
            raise MeshAdaptError(
                f"g.mesh.adapt.apply: view {view_tag} holds model data, not "
                f"list data. A model-data view cannot be a background mesh "
                f"once the mesh is cleared (INV-3); write it with "
                f"g.view.add_list_scalar / add_list_tensor, or pass a "
                f"SizeField. (gmsh: {exc})"
            ) from exc
        present = [t for t, n in zip(types, counts) if int(n) > 0]
        if not present:
            raise MeshAdaptError(f"g.mesh.adapt.apply: view {view_tag} holds no list data.")
        unknown = [t for t in present if t not in _SCALAR_LIST_TYPES
                   and t not in _TENSOR_LIST_TYPES]
        if unknown:
            raise MeshAdaptError(
                f"g.mesh.adapt.apply: view {view_tag} holds list data of "
                f"type(s) {unknown}; v1 accepts scalar "
                f"{sorted(_SCALAR_LIST_TYPES)} or the 2-D tensor "
                f"{sorted(_TENSOR_LIST_TYPES)}."
            )
        kinds = {t in _TENSOR_LIST_TYPES for t in present}
        if len(kinds) > 1:
            raise MeshAdaptError(
                f"g.mesh.adapt.apply: view {view_tag} mixes scalar and tensor "
                f"list data ({present})."
            )
        dims = {(_SCALAR_LIST_TYPES | _TENSOR_LIST_TYPES)[t] for t in present}
        if dims != {model_dim}:
            raise MeshAdaptError(
                f"g.mesh.adapt.apply: view {view_tag} is {sorted(dims)}-D "
                f"({present}) but the model is {model_dim}-D."
            )
        return kinds == {True}

    def _warn_before_write(self, field) -> None:
        """Every warning of :meth:`apply`, before its first write.

        Size sources ``apply`` cannot neutralise warn
        :class:`AdaptBudgetWarning` (a :class:`SizeField` carries the
        budget) or ``UserWarning`` (a view tag has none): the global
        clamp, ``Mesh.MeshSizeFactor``, and every ``g.mesh`` directive in
        ``_CAPPING_DIRECTIVES``.  Per-point sizes, which ``apply``
        switches off, and a gmsh held by another session warn
        ``UserWarning``.  Raw gmsh calls are not recorded, so they are
        not seen.
        """
        def budget_warning(message: str, expected: float | None = None) -> None:
            if isinstance(field, SizeField):
                warnings.warn(AdaptBudgetWarning(
                    message,
                    field.predicted_count if expected is None else expected,
                    field.budget,
                ), stacklevel=4)
            else:
                warnings.warn(message, UserWarning, stacklevel=4)

        lo = gmsh.option.getNumber("Mesh.MeshSizeMin")
        hi = gmsh.option.getNumber("Mesh.MeshSizeMax")
        factor = gmsh.option.getNumber("Mesh.MeshSizeFactor")
        if isinstance(field, SizeField):
            if lo > float(field.sizes.min()) or hi < float(field.sizes.max()):
                measures = _simplex_measures(field.points, field.simplices, field.dim)
                expected = field.predicted_count * (
                    _vertex_count(measures, field.simplices,
                                  np.clip(field.sizes, lo, hi), field.dim)
                    / _vertex_count(measures, field.simplices, field.sizes, field.dim))
                budget_warning(
                    f"g.mesh.adapt.apply: the global clamp [Mesh.MeshSizeMin, "
                    f"Mesh.MeshSizeMax] = [{lo}, {hi}] cuts the field's sizes "
                    f"[{field.sizes.min()}, {field.sizes.max()}]; the clamp "
                    f"wins. Expected count {expected:.0f} for budget "
                    f"{field.budget}.", expected)
            if factor != 1.0:
                expected = field.predicted_count * factor ** -field.dim
                budget_warning(
                    f"g.mesh.adapt.apply: Mesh.MeshSizeFactor = {factor} "
                    f"scales every size of the field, so the element count "
                    f"scales by about {factor ** -field.dim:.3g}. Expected "
                    f"count {expected:.0f} for budget {field.budget}.",
                    expected)
        else:
            # A view tag has no budget, so no count: the same two checks
            # warn UserWarning (through budget_warning).
            rng = _scalar_view_range(int(field))
            if rng is None:
                if lo > 0.0 or hi < _GMSH_SIZE_MAX_DEFAULT:
                    budget_warning(
                        f"g.mesh.adapt.apply: the global clamp "
                        f"[Mesh.MeshSizeMin, Mesh.MeshSizeMax] = [{lo}, {hi}] "
                        f"is set, and apply does not read sizes from a "
                        f"tensor view, so it cannot tell whether the clamp "
                        f"cuts the field; where it does, the clamp wins.")
            elif lo > rng[0] or hi < rng[1]:
                budget_warning(
                    f"g.mesh.adapt.apply: the global clamp [Mesh.MeshSizeMin, "
                    f"Mesh.MeshSizeMax] = [{lo}, {hi}] cuts the view's sizes "
                    f"[{rng[0]}, {rng[1]}]; the clamp wins.")
            if factor != 1.0:
                budget_warning(
                    f"g.mesh.adapt.apply: Mesh.MeshSizeFactor = {factor} "
                    f"scales every size of the view, so the element count "
                    f"is not the view's.")

        # The recipe's own Min and an earlier apply's field become the
        # background too; they are reported as their region fields and as
        # 'adapt_apply', so only a user's background counts here.
        reported = {self._mesh.recipe._min_field_tag} | {
            d.get("field_tag") for d in self._mesh._directives
            if d.get("kind") == "adapt_apply"}
        kinds: dict[str, int] = {}
        for d in self._mesh._directives:
            k = str(d.get("kind"))
            if k == "field_background" and d.get("field_tag") in reported:
                continue
            kinds[k] = kinds.get(k, 0) + 1
        for k, n in kinds.items():
            if k in _CAPPING_DIRECTIVES:
                budget_warning(
                    f"g.mesh.adapt.apply: this session has {n} '{k}' "
                    f"directive(s): {_CAPPING_DIRECTIVES[k]}. apply cannot "
                    f"neutralise it, so the element count is not the "
                    f"field's; the count is not promised.")
            elif k in _DROPPED_DIRECTIVES:
                warnings.warn(
                    f"g.mesh.adapt.apply: this session has {n} '{k}' "
                    f"directive(s), per-point sizes. apply switches "
                    f"Mesh.MeshSizeFromPoints off, so they no longer count; "
                    f"turning it back on before generation lets them cap "
                    f"the field.", UserWarning, stacklevel=3)
            elif k not in _NEUTRAL_DIRECTIVES:
                budget_warning(
                    f"g.mesh.adapt.apply: this session has {n} '{k}' "
                    f"directive(s), a kind apply does not know; it may cap "
                    f"or override the field, so the count is not promised.")

        # gmsh's options are process-wide: with another session holding
        # gmsh, the switch-off below outlives this session.  The session
        # refcount counts the sessions open now; the models gmsh lists do
        # not (an ended nested session or an inline Part leaves its model
        # behind; Fable review of 59c21f39, nit 1).
        from apeGmsh import _session
        holders = _session._GMSH_INIT_COUNT
        if holders > 1:
            warnings.warn(
                f"g.mesh.adapt.apply: {holders - 1} other open session(s) "
                f"hold gmsh. apply switches "
                f"{', '.join(_OTHER_SIZE_SOURCES)} off process-wide: the "
                f"switch-off reaches every session that shares gmsh until "
                f"gmsh is finalized. Restore them before ending this "
                f"session, or end the other sessions first.",
                UserWarning, stacklevel=3)

    # ------------------------------------------------------------------
    # After every rebuild (S3 calls these)
    # ------------------------------------------------------------------

    def optimize_slivers(self, *, niter: int = 5) -> "_Adapt":
        """Optimise flat tetrahedra away before a field is read.

        ``h_e`` from a near-zero ``V_e`` poisons the sizing law, so the
        mesh is optimised before :meth:`check_quality` and before any
        :meth:`size_field` reads it.  3-D only; on a 2-D mesh it does
        nothing.  Refuses an order-2 mesh: optimise, then raise the order.
        """
        self._guard("optimize_slivers", mutates=True)
        if isinstance(niter, bool) or not isinstance(niter, int) or niter < 1:
            raise ValueError(f"optimize_slivers: niter must be an int >= 1, got {niter!r}.")
        types, _, _ = gmsh.model.mesh.getElements(3)
        if not len(types):
            return self
        orders = {int(gmsh.model.mesh.getElementProperties(int(t))[2]) for t in types}
        if orders != {1}:
            raise MeshAdaptError(
                "g.mesh.adapt.optimize_slivers: the mesh is order "
                f"{sorted(orders)}; optimise the linear mesh, then raise the "
                "order (g.mesh.generation.set_order)."
            )
        gmsh.model.mesh.optimize("", niter=niter)
        self._mesh._directives.append({'kind': 'adapt_optimize_slivers', 'niter': niter})
        self._mesh._log(f"adapt.optimize_slivers(niter={niter})")
        return self

    def check_quality(self, floor: float = DEFAULT_QUALITY_FLOOR) -> float:
        """Raise if any mesh-dimension element is below ``floor`` (``minSICN``).

        Returns the worst value.  The error names the worst element and
        how many sit below the floor.
        """
        self._guard("check_quality", mutates=False)
        if isinstance(floor, bool) or not isinstance(floor, (int, float)):
            raise TypeError(f"check_quality: floor must be a number, got {floor!r}.")
        if not (0.0 < float(floor) <= 1.0):
            raise ValueError(f"check_quality: floor must be in (0, 1], got {floor!r}.")
        dim = int(gmsh.model.getDimension())
        _, tag_lists, _ = gmsh.model.mesh.getElements(dim)
        tags = np.concatenate([np.asarray(t, dtype=np.int64) for t in tag_lists]) \
            if len(tag_lists) else np.empty(0, dtype=np.int64)
        if tags.size == 0:
            raise MeshAdaptError(
                f"g.mesh.adapt.check_quality: the model has no {dim}-D elements; "
                f"generate the mesh first."
            )
        q = np.asarray(gmsh.model.mesh.getElementQualities(tags.tolist(), "minSICN"))
        i = int(np.argmin(q))
        worst = float(q[i])
        if worst < floor:
            below = int(np.count_nonzero(q < floor))
            raise MeshQualityError(
                f"g.mesh.adapt.check_quality: element {int(tags[i])} has "
                f"minSICN {worst:.4g} < floor {floor} ({below} of {tags.size} "
                f"elements below it). Optimise the mesh "
                f"(g.mesh.adapt.optimize_slivers) or relax the field."
            )
        self._mesh._log(f"adapt.check_quality(floor={floor}) -> worst {worst:.4g}")
        return worst

    def check_straight_order2(self) -> int:
        """Verify an order-2 simplex mesh is straight-sided (ADR 0136 R5).

        A curved request (``Mesh.HighOrderOptimize != 0``) raises.  Every
        mid-edge node of every ``tet10`` (3-D) or ``tri6`` (2-D) must sit
        at its edge midpoint to ``1e-12`` of the edge length.  A linear
        mesh has nothing to check.  Returns the number of mid-edge nodes
        checked.
        """
        self._guard("check_straight_order2", mutates=False)
        hoo = gmsh.option.getNumber("Mesh.HighOrderOptimize")
        if hoo != 0:
            raise MeshAdaptError(
                f"g.mesh.adapt.check_straight_order2: Mesh.HighOrderOptimize = "
                f"{hoo:g} requests curved high-order elements; an adaptive "
                f"study uses straight order-2 simplices only (set it to 0)."
            )
        dim = int(gmsh.model.getDimension())
        types, tag_lists, node_lists = gmsh.model.mesh.getElements(dim)
        ntags, xyz, _ = gmsh.model.mesh.getNodes()
        order = np.argsort(ntags)
        sorted_tags = np.asarray(ntags)[order]
        xyz = np.asarray(xyz).reshape(-1, 3)
        checked = 0
        worst = (0.0, -1, -1)
        for t, etags, enodes in zip(types, tag_lists, node_lists):
            t = int(t)
            name, edim, eorder, npe, ref, n_primary = (
                gmsh.model.mesh.getElementProperties(t))
            if int(eorder) == 1:
                continue
            simplex = (dim == 3 and npe == 10 and n_primary == 4) or (
                dim == 2 and npe == 6 and n_primary == 3)
            if not simplex:
                raise MeshAdaptError(
                    f"g.mesh.adapt.check_straight_order2: {name!r} elements; "
                    f"v1 checks straight tet10 (3-D) and tri6 (2-D) only."
                )
            ref = np.asarray(ref).reshape(npe, edim)
            pairs = []
            for k in range(n_primary, npe):
                for a in range(n_primary):
                    for b in range(a + 1, n_primary):
                        if np.array_equal(ref[k], 0.5 * (ref[a] + ref[b])):
                            pairs.append((k, a, b))
            if len(pairs) != npe - n_primary:
                raise MeshAdaptError(
                    f"g.mesh.adapt.check_straight_order2: cannot pair every "
                    f"high-order node of {name!r} with an edge."
                )
            conn = np.asarray(enodes, dtype=np.int64).reshape(-1, npe)
            rows = order[np.searchsorted(sorted_tags, conn)]
            x = xyz[rows]
            for k, a, b in pairs:
                mid = 0.5 * (x[:, a] + x[:, b])
                length = np.linalg.norm(x[:, b] - x[:, a], axis=1)
                off = np.linalg.norm(x[:, k] - mid, axis=1)
                rel = off / length
                j = int(np.argmax(rel))
                if rel[j] > worst[0]:
                    worst = (float(rel[j]), int(np.asarray(etags)[j]), int(conn[j, k]))
            checked += conn.shape[0] * len(pairs)
        if worst[0] > _STRAIGHT_REL:
            raise MeshAdaptError(
                f"g.mesh.adapt.check_straight_order2: node {worst[2]} of "
                f"element {worst[1]} sits {worst[0]:.3g} edge lengths off its "
                f"edge midpoint (limit {_STRAIGHT_REL:g}); the order-2 mesh is "
                f"curved. Use Mesh.SecondOrderLinear = 1 and "
                f"Mesh.HighOrderOptimize = 0."
            )
        self._mesh._log(f"adapt.check_straight_order2 -> {checked} mid-edge nodes")
        return checked

    def __repr__(self) -> str:
        return "<g.mesh.adapt>"
