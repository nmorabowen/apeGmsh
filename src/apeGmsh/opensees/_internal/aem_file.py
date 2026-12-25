"""``<stem>.aem.h5``: the block model beside a deck (Contract 1, ADR 0146 D4)."""
from __future__ import annotations

import os
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import h5py
import numpy as np

from .._mpm._particle_set import _attr_str
from .build.errors import BridgeError

if TYPE_CHECKING:
    from apeGmsh.mesh.FEMData import FEMData

    from ..aem import Blocks

SUFFIX = ".aem.h5"
FORMAT = "ladruno-aem-model"
GENERATOR = "apeGmsh"
#: Contract 1 wants a rebound factor for Mode F contact; 1 is elastic.
_REBOUND = 1.0


@dataclass
class AEMFile:
    """The model file of one emit.

    The interface element leaves its tag in ``tags`` as it is emitted, so the
    file and the deck cannot disagree. ``path`` is None on a live run until the
    first ``ladruno`` recorder names the folder.
    """

    blocks: Blocks
    path: Path | None
    units: tuple[str, str, str, str] | None
    session_id: str
    fem_hash: str
    tags: dict[int, int] = field(default_factory=dict)

    @classmethod
    def of(cls, blocks: Blocks, fem: FEMData, path: Path | None = None) -> AEMFile:
        from apeGmsh.units import unit_spec

        units = None
        if blocks.units is not None:
            u = unit_spec(blocks.units)
            units = (u.length_symbol, u.force_symbol, u.time_symbol, str(u.id))
        out = cls(blocks, None, units, str(fem.session_id), str(fem.snapshot_id))
        if path is not None:
            out.place(path)
        return out

    def place(self, path: Path) -> None:
        """Take ``path``, or refuse; writes nothing."""
        if self.units is None:
            raise BridgeError("the AEM model file needs unit symbols: construct the bridge with "
                              "units=, for example apeSees(fem, units='N_m_s')")
        if any(c in path.name for c in '{}"\\\n'):
            raise BridgeError(f"{path.name!r} cannot name an AEM model file: rename the deck")
        check_overwrite(path)
        self.path = path

    def write(self) -> None:
        """Write whole or not at all."""
        assert self.path is not None and self.units is not None
        check_overwrite(self.path)
        tmp = self.path.with_name(f"{self.path.name}.tmp-{uuid.uuid4().hex}")
        try:
            with h5py.File(tmp, "w", track_order=True) as f:
                self._fill(f)
            os.replace(tmp, self.path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    def _fill(self, f: h5py.File) -> None:
        from apeGmsh import __version__

        from ..aem import STRAIN_LIMITS, Concrete, Steel

        assert self.units is not None
        b, g = self.blocks, self.blocks.graph
        ni = len(g.interface_tags)
        if len(self.tags) != ni:
            raise BridgeError(f"the deck holds {len(self.tags)} of the {ni} AEM interfaces")
        _attrs(f, FORMAT=FORMAT, FORMAT_VERSION=np.int32(1), GENERATOR=GENERATOR,
               SET_ID=str(uuid.uuid4()), UNIT_LENGTH=self.units[0], UNIT_FORCE=self.units[1],
               UNIT_TIME=self.units[2], UNIT_SYSTEM=self.units[3], NDM=np.int32(2),
               NUM_BLOCKS=np.int64(len(g.block_tags)), NUM_INTERFACES=np.int64(ni),
               PLANE_STRAIN_THICKNESS=np.float64(g.thickness.max()))
        _attrs(f.create_group("PROVENANCE"), session_id=self.session_id,
               apegmsh_version=str(__version__), apegmsh_commit="unknown",
               fem_hash=self.fem_hash)

        group = f.create_group("BLOCKS")
        contact = []
        for label in g.region_materials:
            m: Any = b.materials[label]
            contact.append([m.E, m.G, getattr(m, "mu", 0.0), _REBOUND])
        offsets = np.asarray(g.vertex_offsets)
        _data(group, "ID", g.block_tags, "<i4")
        _data(group, "CENTROID", g.centroids)
        _data(group, "MASS", g.mass)
        _data(group, "INERTIA", g.inertia)
        _data(group, "THICKNESS", g.thickness)
        _data(group, "FIXED_DOFS", g.fixity, "u1")
        _data(group, "CONTACT_PROPS", np.array(contact)[g.block_regions])
        _data(group, "VERTEX_OFFSETS", offsets, "<i8")
        # In the model's axes: the recorder takes the centroid away itself.
        _data(group, "VERTICES", g.vertices)

        group = f.create_group("INTERFACES")
        rows = []
        for label in g.material_names:
            m = b.materials[label]
            if isinstance(m, Concrete):
                rows.append([1, m.E, m.G, m.ft, m.fc, m.eps_c0, m.eps_cu, m.tau0, m.mu,
                             m.residual_shear, STRAIN_LIMITS[0], m.min_stiffness,
                             STRAIN_LIMITS[1], m.Gf, m.w_sep, m.GfII or 0.0, m.principal])
            else:
                # The limits are unused by elastic springs but must be valid.
                rows.append([0, m.E, m.G, 0.0, 1.0, 0.002, 0.006, 0.0, 0.0, 0.0,
                             STRAIN_LIMITS[0], 1.0e-4, STRAIN_LIMITS[1], 0.0, 0.0, 0.0, 0])
        table = np.array(rows).reshape(-1, 17)[g.interface_materials]
        shear_energy, principal = table[:, 15], table[:, 16]
        _data(group, "ID", [self.tags[e] for e in range(ni)], "<i4")
        _data(group, "BLOCK_PAIRS", g.interface_blocks, "<i4")
        _data(group, "FACE_SEGMENTS", np.asarray(g.face_points).reshape(ni, 4))
        _data(group, "NUM_SPRINGS", g.interface_springs, "<i4")
        _data(group, "MAT_KIND", table[:, 0], "<i4")
        _data(group, "MAT_PARAMS", table[:, 1:15])
        # Bits of Contract 1: 2 cuts the bars of a parted face, 4 is -gridShear,
        # 8 is -gfII, with its value in GF_II, and 16 is -principal.
        _data(group, "FLAGS", (0 if b.keep_bars else 2) + 4 * g.interface_grid
              + 8 * (shear_energy > 0) + 16 * principal, "<u4")
        if shear_energy.any():
            _data(group, "GF_II", shear_energy)
        if len(g.crossing_bars):
            steel = []
            for label in g.bar_materials:
                m = b.materials[label]
                assert isinstance(m, Steel)
                steel.append(m.row())
            group = group.create_group("REBARS")
            _data(group, "IFACE_IDX", g.crossing_interfaces, "<i4")
            _data(group, "GEOM",
                  np.column_stack([g.crossing_points, g.crossing_areas, g.crossing_axes]))
            _data(group, "MAT_PARAMS", np.array(steel)[g.crossing_bars])


def _attrs(where: Any, **values: Any) -> None:
    for name, v in values.items():
        if isinstance(v, str):
            v = np.bytes_(v.encode("utf-8"))
        where.attrs[name] = np.array([v])


def _data(group: h5py.Group, name: str, values: Any, dtype: str = "<f8") -> None:
    a = np.asarray(values, dtype=dtype)
    group.create_dataset(name, data=a, **(
        {"compression": "gzip", "compression_opts": 1, "shuffle": True} if a.size else {}))


def file_for(deck: str | os.PathLike[str]) -> Path:
    """``runs/case.tcl`` gives ``runs/case.aem.h5``."""
    p = Path(deck)
    return p.with_name(p.stem + SUFFIX)


def check_overwrite(path: Path) -> None:
    """Refuse to replace a file that no apeGmsh emit wrote."""
    if not os.path.lexists(path):
        return
    try:
        with h5py.File(path, "r") as f:
            found = (_attr_str(f.attrs, "FORMAT"), _attr_str(f.attrs, "GENERATOR"))
    except OSError:
        found = None
    if found != (FORMAT, GENERATOR):
        raise BridgeError(f"refusing to overwrite {str(path)!r}: apeGmsh did not write it as an "
                          "AEM model file. Move it, or give the deck another name")
