"""The ``.ladruno`` AEM block and interface groups (ADR 0142 D3 and D4).

At ``INFO/FORMAT_MINOR_VERSION >= 3``, the Ladruno OpenSees fork writes
Applied Element Method (AEM) results inside ``MODEL_STAGE[*]``:

* ``MODEL/AEM_BLOCKS`` and ``RESULTS/ON_AEM_BLOCKS``;
* ``MODEL/AEM_INTERFACES`` and ``RESULTS/ON_AEM_INTERFACES``.

What this module enforces, by the fork's Contract 2 specification
(``Ladruno_scripts/ladruno_recorder_tests/ladruno_format.py`` and
``tests/aem_contracts.py``):

* handles the fork's attribute encodings (scalar or 1-element array,
  fixed-length ``NULLTERM`` strings, absent empty strings) and exact dtypes;
* ``int64`` ids within ``±(2**53 - 1)`` (JS/h5wasm safe integer bound);
* refuses an AEM group in a file below minor 3 (``C2-AEM-MINOR``), a half
  group missing its MODEL or RESULTS partner (``C2-AEM-PAIR``), and a part
  file carrying AEM groups (``C2-AEM-PART``, serial v1 driver);
* probes every optional HDF5 child with ``name in group``, never
  ``group.get(...)`` (guarded by ``tests/test_results_mpco_get_hazard.py``);
* reads outputs lazily by hyperslab indexed by ``STEP`` / output index,
  never keyed by ``TIME``;
* in 3D (``SPATIAL_DIM = 3``), ``DISPLACEMENT[:, :, 3:6]`` stores the total
  spatial rotation vector ``theta = Log(R)`` from ``q_0 = I``; readers
  reconstruct ``R = exp([theta]_x)`` directly per frame and never linearly
  interpolate ``Log(R)`` across frames.
"""
from __future__ import annotations

import re
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy import ndarray

from .._slabs import (
    AemBlockSlab,
    AemContactSlab,
    AemConversionLog,
    AemInterfaceSlab,
    AemRebarSlab,
)

if TYPE_CHECKING:
    import h5py


#: The first ``INFO/FORMAT_MINOR_VERSION`` that may hold AEM groups (ADR 0142 D3).
FORMAT_MINOR_VERSION_AEM = 3
#: Widened Domain-native / mixed FE+AEM Contract 2 minor version (ADR 0142 Slice 5).
FORMAT_MINOR_VERSION_AEM_V4 = 4

#: ``int64`` ids a browser reads exactly (contract §0).
SAFE_INTEGER = 2 ** 53 - 1

_STAGE_PREFIX = "MODEL_STAGE["
_PART_FILE_RE = re.compile(r"\.part-\d+\.ladruno$", re.IGNORECASE)


class AemFormatError(ValueError):
    """A ``.ladruno`` AEM group the fork's Contract 2 refuses.

    The message names the file, stage, and rule code (``C2-AEM-…``).
    """


class AemSynthesizedGeometryWarning(UserWarning):
    """Minor-4 AEM stage carries ``GEOMETRY_SOURCE = "synthesized"`` (Round 14 Y2).

    ``LadrunoRecorder`` synthesized 2D block outlines from incident interface
    faces because ``-aemModel <path.aem.h5>`` was not supplied. Pass
    ``-aemModel`` to record exact Contract 1 block polygons.
    """


# ---------------------------------------------------------------------
# Attribute and dataset helpers (fork encodings; no .get("...") probes)
# ---------------------------------------------------------------------

def _text(value: Any) -> str:
    """Decode a scalar or 1-element string attribute, stripping NULs."""
    if isinstance(value, np.ndarray):
        if value.size != 1:
            raise AemFormatError(f"expected one string, got shape {value.shape}")
        value = value.reshape(-1)[0]
    if isinstance(value, (bytes, np.bytes_)):
        value = bytes(value).decode("utf-8")
    return str(value).rstrip("\x00")


def _attr_number(attrs: Any, name: str, where: str) -> Any:
    """Read a required numeric scalar attribute (scalar or 1-element array)."""
    if name not in attrs:
        raise AemFormatError(f"{where}: attribute {name!r} is missing (C2-AEM-ATTR).")
    v = np.asarray(attrs[name])
    if v.size != 1:
        raise AemFormatError(
            f"{where}: attribute {name!r} has shape {v.shape}; "
            "expected a scalar or 1-element array (C2-AEM-ATTR)."
        )
    return v.reshape(-1)[0]


def _attr_int(attrs: Any, name: str, where: str, *, default: int | None = None) -> int:
    if name not in attrs:
        if default is not None:
            return default
        raise AemFormatError(f"{where}: attribute {name!r} is missing (C2-AEM-ATTR).")
    val = _attr_number(attrs, name, where)
    if np.issubdtype(np.asarray(val).dtype, np.floating):
        raise AemFormatError(
            f"{where}: attribute {name!r} is float ({val!r}), expected integer "
            "(C2-AEM-ATTR)."
        )
    return int(val)


def _attr_str(
    attrs: Any, name: str, where: str, *, required: bool = False, non_empty: bool = False,
) -> str | None:
    if name not in attrs:
        if required:
            raise AemFormatError(f"{where}: attribute {name!r} is missing (C2-AEM-ATTR).")
        return None
    s = _text(attrs[name]).strip()
    if non_empty and not s:
        raise AemFormatError(f"{where}: attribute {name!r} is empty (C2-AEM-ATTR).")
    return s


def _dataset(
    group: h5py.Group,
    name: str,
    where: str,
    dtypes: Sequence[str],
    ndim: int,
) -> h5py.Dataset:
    """Return ``group[name]`` verified for exact dtype and rank."""
    import h5py

    if name not in group or not isinstance(group[name], h5py.Dataset):
        raise AemFormatError(f"{where}: dataset {name!r} is missing (C2-AEM-DS).")
    ds = group[name]
    if not any(ds.dtype == np.dtype(d) for d in dtypes):
        raise AemFormatError(
            f"{where}/{name} has dtype {ds.dtype}; Contract 2 expects "
            f"{' or '.join(str(np.dtype(d)) for d in dtypes)} (C2-AEM-DTYPE)."
        )
    if ds.ndim != ndim:
        raise AemFormatError(
            f"{where}/{name} has rank {ds.ndim}, expected {ndim} (C2-AEM-SHAPE)."
        )
    return ds


def _require_safe_ids(ids: ndarray, where: str) -> None:
    if ids.size and (int(ids.max()) > SAFE_INTEGER or int(ids.min()) < -SAFE_INTEGER):
        raise AemFormatError(
            f"{where}: id outside ±(2**53 - 1) safe integer bound (C2-AEM-ID)."
        )


def require_aem_reader(reader: Any, where: str) -> Any:
    """Return ``reader`` when it is a one-file ``LadrunoReader`` (ADR 0142 D3)."""
    from ._ladruno import LadrunoReader

    if not isinstance(reader, LadrunoReader):
        raise ValueError(  # noqa: TRY004
            f"results.aem reads the AEM groups of a single .ladruno file "
            f"(ADR 0142 D3); these Results read {where} through "
            f"{type(reader).__name__}, which carries no AEM results "
            f"(a native or MPCO file, a partitioned .ladruno set, or a "
            f"to_units view)."
        )
    return reader


# ---------------------------------------------------------------------
# SO(3) Rodrigues exponential map (ADR 0142 D3)
# ---------------------------------------------------------------------

def rodrigues_matrices(rotvecs: ndarray) -> ndarray:
    """Exact ``R = exp([theta]_x)`` for spatial rotation vectors ``(..., 3)``.

    Never linearly interpolates ``Log(R)``; reconstructs each frame's
    rotation matrix directly from its stored ``theta = Log(R)``.
    """
    rv = np.asarray(rotvecs, dtype=np.float64)
    orig_shape = rv.shape[:-1]
    v = rv.reshape(-1, 3)
    n = v.shape[0]
    th = np.linalg.norm(v, axis=1)

    c1 = np.empty(n, dtype=np.float64)
    c2 = np.empty(n, dtype=np.float64)
    small = th < 1.0e-6
    if np.any(small):
        t2 = th[small] * th[small]
        c1[small] = 1.0 - t2 / 6.0 + (t2 * t2) / 120.0
        c2[small] = 0.5 - t2 / 24.0 + (t2 * t2) / 720.0
    if np.any(~small):
        ts = th[~small]
        c1[~small] = np.sin(ts) / ts
        c2[~small] = (1.0 - np.cos(ts)) / (ts * ts)

    wx, wy, wz = v[:, 0], v[:, 1], v[:, 2]
    R = np.empty((n, 3, 3), dtype=np.float64)
    R[:, 0, 0] = 1.0 - c2 * (wy * wy + wz * wz)
    R[:, 0, 1] = -c1 * wz + c2 * wx * wy
    R[:, 0, 2] = c1 * wy + c2 * wx * wz
    R[:, 1, 0] = c1 * wz + c2 * wx * wy
    R[:, 1, 1] = 1.0 - c2 * (wx * wx + wz * wz)
    R[:, 1, 2] = -c1 * wx + c2 * wy * wz
    R[:, 2, 0] = -c1 * wy + c2 * wx * wz
    R[:, 2, 1] = c1 * wx + c2 * wy * wz
    R[:, 2, 2] = 1.0 - c2 * (wx * wx + wy * wy)
    return R.reshape((*orig_shape, 3, 3))


# ---------------------------------------------------------------------
# File-level scan (run when LadrunoReader opens)
# ---------------------------------------------------------------------

def scan_aem_stages(h5: h5py.File, path: Path) -> frozenset[str]:
    """Return ``MODEL_STAGE`` group names holding AEM groups.

    Refuses half-groups (``C2-AEM-PAIR``), AEM groups in minor < 3 or
    minor-4-only groups in minor < 4 (``C2-AEM-MINOR``), and partitioned
    AEM files (``C2-AEM-PART``).
    """
    names: list[str] = []
    v4_only_names: list[str] = []
    for name in h5:
        if not name.startswith(_STAGE_PREFIX):
            continue
        grp = h5[name]
        has_mb = "MODEL" in grp and "AEM_BLOCKS" in grp["MODEL"]
        has_rb = "RESULTS" in grp and "ON_AEM_BLOCKS" in grp["RESULTS"]
        has_mi = "MODEL" in grp and "AEM_INTERFACES" in grp["MODEL"]
        has_ri = "RESULTS" in grp and "ON_AEM_INTERFACES" in grp["RESULTS"]
        has_mr = "MODEL" in grp and "AEM_REBARS" in grp["MODEL"]
        has_rr = "RESULTS" in grp and "ON_AEM_REBARS" in grp["RESULTS"]
        has_rc = "RESULTS" in grp and "ON_AEM_CONTACTS" in grp["RESULTS"]
        if has_mb != has_rb:
            present, absent = (
                ("MODEL/AEM_BLOCKS", "RESULTS/ON_AEM_BLOCKS") if has_mb
                else ("RESULTS/ON_AEM_BLOCKS", "MODEL/AEM_BLOCKS")
            )
            raise AemFormatError(
                f"{path.name} {name}: {present} is present but {absent} is "
                "missing; both must be present together (C2-AEM-PAIR)."
            )
        if has_mi != has_ri:
            present, absent = (
                ("MODEL/AEM_INTERFACES", "RESULTS/ON_AEM_INTERFACES") if has_mi
                else ("RESULTS/ON_AEM_INTERFACES", "MODEL/AEM_INTERFACES")
            )
            raise AemFormatError(
                f"{path.name} {name}: {present} is present but {absent} is "
                "missing; both must be present together (C2-AEM-PAIR)."
            )
        if has_mr != has_rr:
            present, absent = (
                ("MODEL/AEM_REBARS", "RESULTS/ON_AEM_REBARS") if has_mr
                else ("RESULTS/ON_AEM_REBARS", "MODEL/AEM_REBARS")
            )
            raise AemFormatError(
                f"{path.name} {name}: {present} is present but {absent} is "
                "missing; both must be present together (C2-AEM-PAIR)."
            )
        if has_mi and not has_mb:
            raise AemFormatError(
                f"{path.name} {name}: MODEL/AEM_INTERFACES is present without "
                "MODEL/AEM_BLOCKS (C2-AEM-PAIR)."
            )
        if has_mr and not has_mi:
            raise AemFormatError(
                f"{path.name} {name}: MODEL/AEM_REBARS is present without "
                "MODEL/AEM_INTERFACES (C2-AEM-PAIR)."
            )
        if has_rc and not has_mb:
            raise AemFormatError(
                f"{path.name} {name}: RESULTS/ON_AEM_CONTACTS is present without "
                "MODEL/AEM_BLOCKS (C2-AEM-PAIR)."
            )
        if has_mr or has_rc or (has_rb and "ACTIVE" in grp["RESULTS"]["ON_AEM_BLOCKS"]):
            v4_only_names.append(name)
        if has_mb:
            names.append(name)
    if not names:
        return frozenset()
    _check_aem_file(h5, path, names, v4_only_names=v4_only_names)
    return frozenset(names)


def _check_aem_file(
    h5: h5py.File, path: Path, names: list[str], *, v4_only_names: Sequence[str] = (),
) -> None:
    """Enforce minor >= 3 (and >= 4 for minor-4 groups, ``C2-AEM-MINOR``) and serial-only (``C2-AEM-PART``)."""
    info = h5["INFO"]
    minor = _attr_int(info.attrs, "FORMAT_MINOR_VERSION", f"{path.name} INFO", default=0)
    if minor < FORMAT_MINOR_VERSION_AEM:
        raise AemFormatError(
            f"{path.name}: {', '.join(sorted(names))} hold AEM groups, but "
            f"INFO/FORMAT_MINOR_VERSION is {minor}; AEM requires minor >= "
            f"{FORMAT_MINOR_VERSION_AEM} (C2-AEM-MINOR)."
        )
    if v4_only_names and minor < FORMAT_MINOR_VERSION_AEM_V4:
        raise AemFormatError(
            f"{path.name}: {', '.join(sorted(v4_only_names))} hold minor-4 AEM "
            f"groups (ACTIVE/AEM_REBARS/ON_AEM_CONTACTS), but "
            f"INFO/FORMAT_MINOR_VERSION is {minor}; requires minor >= "
            f"{FORMAT_MINOR_VERSION_AEM_V4} (C2-AEM-MINOR)."
        )
    partitioned = _attr_int(info.attrs, "PARTITIONED", f"{path.name} INFO", default=0)
    if partitioned == 1 or _PART_FILE_RE.search(path.name):
        raise AemFormatError(
            f"{path.name} is a part file of a partitioned run and holds AEM "
            f"groups ({', '.join(sorted(names))}). AEM is serial in v1, "
            "and a part file with AEM groups is refused (C2-AEM-PART, ADR 0142 D3)."
        )


# ---------------------------------------------------------------------
# Registries & Stage wrapper
# ---------------------------------------------------------------------

@dataclass(frozen=True)
class AemBlockRegistry:
    """Static block metadata from ``MODEL/AEM_BLOCKS`` (2D or 3D)."""

    ids: ndarray                 # (nb,) int64 (minor 3) or int32 (minor >= 4)
    centroids0: ndarray          # (nb, ndm) float64
    mass: ndarray                # (nb,) float64
    inertia: ndarray             # (nb,) in 2D or (nb, 3) in 3D float64
    local_verts: ndarray         # (nV, ndm) float64
    vertex_offsets: ndarray      # (nb + 1,) int64
    spatial_dim: int             # 2 or 3
    fixed_dofs: ndarray | None = None             # (nb, ndof) uint8 when present
    thickness: ndarray | None = None              # (nb,) float64 in 2D, None in 3D
    face_offsets: ndarray | None = None           # (nb + 1,) int64 in 3D
    face_vert_offsets: ndarray | None = None      # (nF + 1,) int64 in 3D
    face_verts: ndarray | None = None             # (nFV,) int64 in 3D
    unit_length: str | None = None                # minor >= 4 required attr
    unit_force: str | None = None                 # minor >= 4 required attr
    unit_time: str | None = None                  # minor >= 4 required attr
    unit_system: str | None = None                # minor >= 4 optional attr
    source_set_id: str | None = None              # minor >= 4 optional uuid4 attr
    geometry_source: str | None = None            # minor >= 4: "contract1" | "synthesized"

    @property
    def n_blocks(self) -> int:
        return int(self.ids.size)

    def block_local_vertices(self, index: int) -> ndarray:
        """Local vertices ``(nv, ndm)`` for block at positional ``index``."""
        a = int(self.vertex_offsets[index])
        b = int(self.vertex_offsets[index + 1])
        return self.local_verts[a:b]


@dataclass(frozen=True)
class AemInterfaceRegistry:
    """Static dual-interface metadata from ``MODEL/AEM_INTERFACES`` (2D or 3D)."""

    ids: ndarray                 # (ni,) int64 (minor 3) or int32 (minor >= 4)
    block_pairs: ndarray         # (ni, 2) int64 (minor 3) or int32 (minor >= 4)
    num_springs: ndarray         # (ni,) int32
    spatial_dim: int             # 2 or 3
    face_segments: ndarray | None = None   # (ni, 4) float64 in 2D
    face_quads: ndarray | None = None      # (ni, 12) float64 in 3D

    @property
    def n_interfaces(self) -> int:
        return int(self.ids.size)


@dataclass(frozen=True)
class AemRebarRegistry:
    """Static reinforcement-bar metadata from ``MODEL/AEM_REBARS`` (minor >= 4)."""

    ids: ndarray                 # (nr,) int32
    iface_index: ndarray         # (nr,) int32 (0-based index into MODEL/AEM_INTERFACES)
    anchor0: ndarray             # (nr, ndm) float64
    axis0: ndarray               # (nr, ndm) float64
    area: ndarray                # (nr,) float64
    spatial_dim: int             # 2 or 3

    @property
    def n_rebars(self) -> int:
        return int(self.ids.size)


# Stored & derived component catalogs by spatial dimension
_BLOCK_COMPONENTS_2D = (
    "DISPLACEMENT",
    "VELOCITY",
    "ux", "uy", "rz", "|u|", "|rot|",
    "vx", "vy", "wz", "|v|",
    "KE", "is_debris",
)
_BLOCK_COMPONENTS_3D = (
    "DISPLACEMENT",
    "VELOCITY",
    "ux", "uy", "uz", "rx", "ry", "rz", "|u|", "|rot|",
    "vx", "vy", "vz", "wx", "wy", "wz", "|v|",
    "KE", "is_debris",
)

_BLOCK_DISP_COL_2D = {"ux": 0, "uy": 1, "rz": 2}
_BLOCK_VEL_COL_2D = {"vx": 0, "vy": 1, "wz": 2}
_BLOCK_DISP_COL_3D = {"ux": 0, "uy": 1, "uz": 2, "rx": 3, "ry": 4, "rz": 5}
_BLOCK_VEL_COL_3D = {"vx": 0, "vy": 1, "vz": 2, "wx": 3, "wy": 4, "wz": 5}


class AemStage:
    """One ``MODEL_STAGE`` group holding AEM block and interface results."""

    def __init__(self, grp: h5py.Group, *, where: str) -> None:
        self._grp = grp
        self._where = where
        self._spatial_dim: int | None = None
        self._minor_version: int | None = None
        self._block_reg: AemBlockRegistry | None = None
        self._iface_reg: AemInterfaceRegistry | None = None
        self._rebar_reg: AemRebarRegistry | None = None
        self._validated = False

    @property
    def format_minor_version(self) -> int:
        if self._minor_version is None:
            info = self._grp.file["INFO"]
            self._minor_version = _attr_int(
                info.attrs, "FORMAT_MINOR_VERSION", f"{self._where} INFO", default=0,
            )
        return self._minor_version

    @property
    def spatial_dim(self) -> int:
        if self._spatial_dim is None:
            info = self._grp.file["INFO"]
            ndm = _attr_int(info.attrs, "SPATIAL_DIM", f"{self._where} INFO")
            if ndm not in (2, 3):
                raise AemFormatError(
                    f"{self._where}: INFO/SPATIAL_DIM is {ndm}, expected 2 or 3 "
                    "(C2-AEM-NDM)."
                )
            self._spatial_dim = ndm
        return self._spatial_dim

    def validate(self) -> None:
        """Validate stage metadata and datasets before caching/reading."""
        if self._validated:
            return
        ndm = self.spatial_dim
        ndof = 3 if ndm == 2 else 6
        minor = self.format_minor_version
        is_v4 = minor >= FORMAT_MINOR_VERSION_AEM_V4
        id_dtypes = ("int32",) if is_v4 else ("int64",)
        mb = self._grp["MODEL"]["AEM_BLOCKS"]
        rb = self._grp["RESULTS"]["ON_AEM_BLOCKS"]

        ids = np.asarray(_dataset(mb, "ID", f"{self._where} MODEL/AEM_BLOCKS", id_dtypes, 1)[...])
        _require_safe_ids(ids, f"{self._where} MODEL/AEM_BLOCKS/ID")
        nb = int(ids.size)
        if np.unique(ids).size != nb:
            raise AemFormatError(f"{self._where}: duplicate block IDs (C2-AEM-ID).")
        if is_v4 and nb > 0:
            if int(ids.min()) < 0 or (nb > 1 and not bool(np.all(np.diff(ids) > 0))):
                raise AemFormatError(
                    f"{self._where}: minor-4 MODEL/AEM_BLOCKS/ID must be >= 0 and "
                    "strictly increasing Domain node tags (C2-AEM-ID)."
                )
            # C2-AEM-NODETAG: every minor-4 block ID must exist in MODEL/NODES/ID
            # when MODEL/NODES/ID is non-empty (EMPTY_PARTITION absent or 0).
            empty_part = _attr_int(self._grp.attrs, "EMPTY_PARTITION", self._where, default=0)
            if empty_part == 0 and "NODES" in self._grp["MODEL"] and "ID" in self._grp["MODEL"]["NODES"]:
                node_ids = np.asarray(self._grp["MODEL"]["NODES"]["ID"][...]).ravel()
                if node_ids.size > 0:
                    missing_tags = np.setdiff1d(ids, node_ids)
                    if missing_tags.size > 0:
                        raise AemFormatError(
                            f"{self._where}: MODEL/AEM_BLOCKS/ID tag(s) "
                            f"{missing_tags[:8].tolist()} are not in MODEL/NODES/ID "
                            "(C2-AEM-NODETAG)."
                        )

        if is_v4:
            _attr_str(mb.attrs, "UNIT_LENGTH", f"{self._where} MODEL/AEM_BLOCKS", required=True, non_empty=True)
            _attr_str(mb.attrs, "UNIT_FORCE", f"{self._where} MODEL/AEM_BLOCKS", required=True, non_empty=True)
            _attr_str(mb.attrs, "UNIT_TIME", f"{self._where} MODEL/AEM_BLOCKS", required=True, non_empty=True)
            geom_src = _attr_str(
                mb.attrs, "GEOMETRY_SOURCE", f"{self._where} MODEL/AEM_BLOCKS",
                required=True, non_empty=True,
            )
            if geom_src not in ("contract1", "synthesized"):
                raise AemFormatError(
                    f"{self._where}: MODEL/AEM_BLOCKS@GEOMETRY_SOURCE is {geom_src!r}, "
                    "expected 'contract1' or 'synthesized' (C2-AEM-GEOM)."
                )
            if geom_src == "synthesized":
                warnings.warn(
                    f"{self._where}: AEM block outlines were synthesized from incident "
                    "interface faces (GEOMETRY_SOURCE='synthesized'); pass -aemModel "
                    "<path.aem.h5> to LadrunoRecorder for exact Contract 1 block geometry.",
                    AemSynthesizedGeometryWarning,
                    stacklevel=3,
                )

        c0_ds = _dataset(mb, "CENTROID0", f"{self._where} MODEL/AEM_BLOCKS", ("float64",), 2)
        if c0_ds.shape != (nb, ndm):
            raise AemFormatError(
                f"{self._where}: CENTROID0 shape {c0_ds.shape} != ({nb}, {ndm}) (C2-AEM-SHAPE)."
            )
        mass_ds = _dataset(mb, "MASS", f"{self._where} MODEL/AEM_BLOCKS", ("float64",), 1)
        if mass_ds.shape != (nb,):
            raise AemFormatError(
                f"{self._where}: MASS shape {mass_ds.shape} != ({nb},) (C2-AEM-SHAPE)."
            )
        if ndm == 2:
            iner_ds = _dataset(mb, "INERTIA", f"{self._where} MODEL/AEM_BLOCKS", ("float64",), 1)
            if iner_ds.shape != (nb,):
                raise AemFormatError(
                    f"{self._where}: 2D INERTIA shape {iner_ds.shape} != ({nb},) (C2-AEM-SHAPE)."
                )
            thk_ds = _dataset(mb, "THICKNESS", f"{self._where} MODEL/AEM_BLOCKS", ("float64",), 1)
            if thk_ds.shape != (nb,):
                raise AemFormatError(
                    f"{self._where}: 2D THICKNESS shape {thk_ds.shape} != ({nb},) (C2-AEM-SHAPE)."
                )
        else:
            iner_ds = _dataset(mb, "INERTIA", f"{self._where} MODEL/AEM_BLOCKS", ("float64",), 2)
            if iner_ds.shape != (nb, 3):
                raise AemFormatError(
                    f"{self._where}: 3D INERTIA shape {iner_ds.shape} != ({nb}, 3) (C2-AEM-SHAPE)."
                )

        if "FIXED_DOFS" in mb:
            fd_ds = _dataset(mb, "FIXED_DOFS", f"{self._where} MODEL/AEM_BLOCKS", ("uint8",), 2)
            if fd_ds.shape != (nb, ndof):
                raise AemFormatError(
                    f"{self._where}: FIXED_DOFS shape {fd_ds.shape} != ({nb}, {ndof}) (C2-AEM-SHAPE)."
                )
        vo_ds = _dataset(mb, "VERTEX_OFFSETS", f"{self._where} MODEL/AEM_BLOCKS", ("int64",), 1)
        lv_ds = _dataset(mb, "LOCAL_VERTICES", f"{self._where} MODEL/AEM_BLOCKS", ("float64",), 2)
        if vo_ds.shape != (nb + 1,) or lv_ds.shape[1] != ndm:
            raise AemFormatError(
                f"{self._where}: invalid VERTEX_OFFSETS/LOCAL_VERTICES shape (C2-AEM-SHAPE)."
            )

        # Validate ON_AEM_BLOCKS required datasets
        _dataset(rb, "STEP", f"{self._where} RESULTS/ON_AEM_BLOCKS", ("int32", "int64"), 1)
        _dataset(rb, "TIME", f"{self._where} RESULTS/ON_AEM_BLOCKS", ("float64",), 1)
        disp_ds = _dataset(rb, "DISPLACEMENT", f"{self._where} RESULTS/ON_AEM_BLOCKS", ("float64",), 3)
        vel_ds = _dataset(rb, "VELOCITY", f"{self._where} RESULTS/ON_AEM_BLOCKS", ("float64",), 3)
        if disp_ds.shape[1:] != (nb, ndof) or vel_ds.shape[1:] != (nb, ndof):
            raise AemFormatError(
                f"{self._where}: DISPLACEMENT/VELOCITY trailing shape must be ({nb}, {ndof}) "
                "(C2-AEM-SHAPE)."
            )
        if is_v4:
            if "ENERGY" in rb or "ENERGY_BALANCE" in rb:
                raise AemFormatError(
                    f"{self._where}: minor-4 ON_AEM_BLOCKS must not carry ENERGY or "
                    "ENERGY_BALANCE; use canonical RESULTS/ON_DOMAIN/energyBalance "
                    "(C2-AEM-ENERGY)."
                )
            act_ds = _dataset(rb, "ACTIVE", f"{self._where} RESULTS/ON_AEM_BLOCKS", ("uint8",), 2)
            if act_ds.shape[1] != nb:
                raise AemFormatError(
                    f"{self._where}: ON_AEM_BLOCKS/ACTIVE width {act_ds.shape[1]} != {nb} "
                    "(C2-AEM-SHAPE)."
                )
            n_blk_commit = min(
                int(rb["STEP"].shape[0]),
                int(rb["TIME"].shape[0]),
                int(disp_ds.shape[0]),
                int(vel_ds.shape[0]),
                int(act_ds.shape[0]),
            )
            if n_blk_commit > 0 and nb > 0:
                act_vals = np.asarray(act_ds[:n_blk_commit], dtype=np.uint8)
                if np.any(act_vals > 1):
                    raise AemFormatError(
                        f"{self._where}: ON_AEM_BLOCKS/ACTIVE must be strictly in {{0, 1}} "
                        "(C2-AEM-ACTIVE)."
                    )

        ni = 0
        if "AEM_INTERFACES" in self._grp["MODEL"]:
            mi = self._grp["MODEL"]["AEM_INTERFACES"]
            ri = self._grp["RESULTS"]["ON_AEM_INTERFACES"]
            i_ids = np.asarray(
                _dataset(mi, "ID", f"{self._where} MODEL/AEM_INTERFACES", id_dtypes, 1)[...]
            )
            _require_safe_ids(i_ids, f"{self._where} MODEL/AEM_INTERFACES/ID")
            ni = int(i_ids.size)
            if np.unique(i_ids).size != ni:
                raise AemFormatError(f"{self._where}: duplicate interface IDs (C2-AEM-ID).")
            if is_v4 and ni > 0:
                if int(i_ids.min()) < 0 or (ni > 1 and not bool(np.all(np.diff(i_ids) > 0))):
                    raise AemFormatError(
                        f"{self._where}: minor-4 MODEL/AEM_INTERFACES/ID must be >= 0 and "
                        "strictly increasing Domain element tags (C2-AEM-ID)."
                    )
            bp_ds = _dataset(mi, "BLOCK_PAIRS", f"{self._where} MODEL/AEM_INTERFACES", id_dtypes, 2)
            if bp_ds.shape != (ni, 2):
                raise AemFormatError(
                    f"{self._where}: BLOCK_PAIRS shape {bp_ds.shape} != ({ni}, 2) (C2-AEM-SHAPE)."
                )
            if ni > 0:
                bp_vals = np.asarray(bp_ds[...], dtype=np.int64)
                if np.any(bp_vals < 0) or np.any(bp_vals >= nb):
                    raise AemFormatError(
                        f"{self._where}: BLOCK_PAIRS stores 0-based block positions in "
                        f"[0, {nb}), found out-of-range index (C2-AEM-BLOCK-PAIRS)."
                    )
            _dataset(mi, "NUM_SPRINGS", f"{self._where} MODEL/AEM_INTERFACES", ("int32", "int64"), 1)
            _dataset(ri, "STEP", f"{self._where} RESULTS/ON_AEM_INTERFACES", ("int32", "int64"), 1)
            _dataset(ri, "TIME", f"{self._where} RESULTS/ON_AEM_INTERFACES", ("float64",), 1)
            dmg_ds = _dataset(ri, "DAMAGE", f"{self._where} RESULTS/ON_AEM_INTERFACES", ("float64",), 2)
            sep_ds = _dataset(ri, "SEPARATED", f"{self._where} RESULTS/ON_AEM_INTERFACES", ("uint8",), 2)
            if dmg_ds.shape[1] != ni or sep_ds.shape[1] != ni:
                raise AemFormatError(
                    f"{self._where}: DAMAGE/SEPARATED width must match ni={ni} (C2-AEM-SHAPE)."
                )
            if is_v4:
                cw_ds = _dataset(ri, "CRACK_WIDTH", f"{self._where} RESULTS/ON_AEM_INTERFACES", ("float64",), 2)
                frc_ds = _dataset(ri, "FORCE", f"{self._where} RESULTS/ON_AEM_INTERFACES", ("float64",), 3)
                sc_ds = _dataset(ri, "STATE_CODE", f"{self._where} RESULTS/ON_AEM_INTERFACES", ("uint8",), 2)
                n_fcomp = 3 if ndm == 2 else 6
                if cw_ds.shape[1] != ni or sc_ds.shape[1] != ni or frc_ds.shape[1:] != (ni, n_fcomp):
                    raise AemFormatError(
                        f"{self._where}: minor-4 ON_AEM_INTERFACES diagnostic shapes must "
                        f"match ni={ni} and nForce={n_fcomp} (C2-AEM-SHAPE)."
                    )
                n_ifc_commit = min(
                    int(ri["STEP"].shape[0]),
                    int(ri["TIME"].shape[0]),
                    int(dmg_ds.shape[0]),
                    int(sep_ds.shape[0]),
                    int(cw_ds.shape[0]),
                    int(frc_ds.shape[0]),
                    int(sc_ds.shape[0]),
                )
                if n_ifc_commit > 0 and ni > 0:
                    sc_vals = np.asarray(sc_ds[:n_ifc_commit], dtype=np.uint8)
                    sep_vals = np.asarray(sep_ds[:n_ifc_commit], dtype=np.uint8)
                    if np.any(sc_vals > 4):
                        raise AemFormatError(
                            f"{self._where}: ON_AEM_INTERFACES/STATE_CODE must be in 0..4 "
                            "(C2-AEM-STATE)."
                        )
                    if not bool(np.array_equal(sc_vals == 4, sep_vals == 1)):
                        raise AemFormatError(
                            f"{self._where}: ON_AEM_INTERFACES (STATE_CODE == 4) must "
                            "equal (SEPARATED == 1) (C2-AEM-STATE)."
                        )

        if "AEM_REBARS" in self._grp["MODEL"]:
            mr = self._grp["MODEL"]["AEM_REBARS"]
            rr = self._grp["RESULTS"]["ON_AEM_REBARS"]
            r_ids = np.asarray(_dataset(mr, "ID", f"{self._where} MODEL/AEM_REBARS", ("int32",), 1)[...])
            nr = int(r_ids.size)
            if nr > 0 and (int(r_ids.min()) < 0 or (nr > 1 and not bool(np.all(np.diff(r_ids) > 0)))):
                raise AemFormatError(
                    f"{self._where}: MODEL/AEM_REBARS/ID must be >= 0 and strictly increasing "
                    "(C2-AEM-REBAR)."
                )
            r_idx = np.asarray(_dataset(mr, "IFACE_INDEX", f"{self._where} MODEL/AEM_REBARS", ("int32",), 1)[...])
            if r_idx.shape != (nr,) or (nr > 0 and (int(r_idx.min()) < 0 or int(r_idx.max()) >= ni)):
                raise AemFormatError(
                    f"{self._where}: MODEL/AEM_REBARS/IFACE_INDEX out of [0, {ni}) "
                    "(C2-AEM-REBAR)."
                )
            anc_ds = _dataset(mr, "ANCHOR0", f"{self._where} MODEL/AEM_REBARS", ("float64",), 2)
            ax_ds = _dataset(mr, "AXIS0", f"{self._where} MODEL/AEM_REBARS", ("float64",), 2)
            area_ds = _dataset(mr, "AREA", f"{self._where} MODEL/AEM_REBARS", ("float64",), 1)
            if anc_ds.shape != (nr, ndm) or ax_ds.shape != (nr, ndm) or area_ds.shape != (nr,):
                raise AemFormatError(
                    f"{self._where}: MODEL/AEM_REBARS geometry shape mismatch for nr={nr} "
                    "(C2-AEM-REBAR)."
                )
            _dataset(rr, "STEP", f"{self._where} RESULTS/ON_AEM_REBARS", ("int32", "int64"), 1)
            _dataset(rr, "TIME", f"{self._where} RESULTS/ON_AEM_REBARS", ("float64",), 1)
            eps_ds = _dataset(rr, "STRAIN", f"{self._where} RESULTS/ON_AEM_REBARS", ("float64",), 2)
            sig_ds = _dataset(rr, "STRESS", f"{self._where} RESULTS/ON_AEM_REBARS", ("float64",), 2)
            rsc_ds = _dataset(rr, "STATE_CODE", f"{self._where} RESULTS/ON_AEM_REBARS", ("uint8",), 2)
            if eps_ds.shape[1] != nr or sig_ds.shape[1] != nr or rsc_ds.shape[1] != nr:
                raise AemFormatError(
                    f"{self._where}: ON_AEM_REBARS width must match nr={nr} (C2-AEM-REBAR)."
                )

        if "ON_AEM_CONTACTS" in self._grp["RESULTS"]:
            rc = self._grp["RESULTS"]["ON_AEM_CONTACTS"]
            _dataset(rc, "STEP", f"{self._where} RESULTS/ON_AEM_CONTACTS", ("int32", "int64"), 1)
            _dataset(rc, "TIME", f"{self._where} RESULTS/ON_AEM_CONTACTS", ("float64",), 1)
            _dataset(rc, "OFFSETS", f"{self._where} RESULTS/ON_AEM_CONTACTS", ("int64",), 1)
            pts_ds = _dataset(rc, "POINTS", f"{self._where} RESULTS/ON_AEM_CONTACTS", ("float64",), 2)
            frc_ds = _dataset(rc, "FORCE", f"{self._where} RESULTS/ON_AEM_CONTACTS", ("float64",), 2)
            pid_ds = _dataset(rc, "PAIR_IDS", f"{self._where} RESULTS/ON_AEM_CONTACTS", ("int32",), 2)
            if pts_ds.shape[1] != ndm or frc_ds.shape[1] != ndm or pid_ds.shape[1] != 2:
                raise AemFormatError(
                    f"{self._where}: ON_AEM_CONTACTS column widths must match ndm={ndm} "
                    "(C2-AEM-CONTACTS)."
                )

        self._validated = True

    def committed_block_steps(self) -> tuple[ndarray, ndarray]:
        """Return crash-safe committed ``(step (T',), time (T',))`` for blocks."""
        rb = self._grp["RESULTS"]["ON_AEM_BLOCKS"]
        lens = [
            int(rb["STEP"].shape[0]),
            int(rb["TIME"].shape[0]),
            int(rb["DISPLACEMENT"].shape[0]),
            int(rb["VELOCITY"].shape[0]),
        ]
        if "ENERGY" in rb:
            lens.append(int(rb["ENERGY"].shape[0]))
        if "ENERGY_BALANCE" in rb:
            lens.append(int(rb["ENERGY_BALANCE"].shape[0]))
        if "ACTIVE_CONTACTS" in rb:
            lens.append(int(rb["ACTIVE_CONTACTS"].shape[0]))
        if "ACTIVE" in rb:
            lens.append(int(rb["ACTIVE"].shape[0]))
        n = min(lens) if lens else 0
        steps = np.asarray(rb["STEP"][:n], dtype=np.int64)
        times = np.asarray(rb["TIME"][:n], dtype=np.float64)
        return steps, times

    def committed_interface_steps(self) -> tuple[ndarray, ndarray]:
        """Return crash-safe committed ``(step (T',), time (T',))`` for interfaces."""
        if "ON_AEM_INTERFACES" not in self._grp["RESULTS"]:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
        ri = self._grp["RESULTS"]["ON_AEM_INTERFACES"]
        lens = [
            int(ri["STEP"].shape[0]),
            int(ri["TIME"].shape[0]),
            int(ri["DAMAGE"].shape[0]),
            int(ri["SEPARATED"].shape[0]),
        ]
        for opt in ("CRACK_WIDTH", "FORCE", "STATE_CODE"):
            if opt in ri:
                lens.append(int(ri[opt].shape[0]))
        n = min(lens) if lens else 0
        steps = np.asarray(ri["STEP"][:n], dtype=np.int64)
        times = np.asarray(ri["TIME"][:n], dtype=np.float64)
        return steps, times

    def committed_rebar_steps(self) -> tuple[ndarray, ndarray]:
        """Return crash-safe committed ``(step (T',), time (T',))`` for rebars."""
        if "ON_AEM_REBARS" not in self._grp["RESULTS"]:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
        rr = self._grp["RESULTS"]["ON_AEM_REBARS"]
        n = min(
            int(rr["STEP"].shape[0]),
            int(rr["TIME"].shape[0]),
            int(rr["STRAIN"].shape[0]),
            int(rr["STRESS"].shape[0]),
            int(rr["STATE_CODE"].shape[0]),
        )
        return np.asarray(rr["STEP"][:n], dtype=np.int64), np.asarray(rr["TIME"][:n], dtype=np.float64)

    def committed_contact_steps(self) -> tuple[ndarray, ndarray]:
        """Return crash-safe committed ``(step (T',), time (T',))`` for CSR contacts (Round 10 N10)."""
        if "ON_AEM_CONTACTS" not in self._grp["RESULTS"]:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
        rc = self._grp["RESULTS"]["ON_AEM_CONTACTS"]
        max_rows = min(
            int(rc["STEP"].shape[0]),
            int(rc["TIME"].shape[0]),
            max(0, int(rc["OFFSETS"].shape[0]) - 1),
        )
        if max_rows == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
        cap = min(int(rc["POINTS"].shape[0]), int(rc["FORCE"].shape[0]), int(rc["PAIR_IDS"].shape[0]))
        offs = np.asarray(rc["OFFSETS"][: max_rows + 1], dtype=np.int64)
        n = max_rows
        while n > 0 and int(offs[n]) > cap:
            n -= 1
        return np.asarray(rc["STEP"][:n], dtype=np.int64), np.asarray(rc["TIME"][:n], dtype=np.float64)

    def block_registry(self) -> AemBlockRegistry:
        """Read and cache ``MODEL/AEM_BLOCKS`` metadata."""
        if self._block_reg is None:
            self.validate()
            mb = self._grp["MODEL"]["AEM_BLOCKS"]
            ndm = self.spatial_dim
            fixed_dofs = np.asarray(mb["FIXED_DOFS"][...], dtype=np.uint8) if "FIXED_DOFS" in mb else None
            thickness = np.asarray(mb["THICKNESS"][...], dtype=np.float64) if "THICKNESS" in mb else None
            face_offsets = np.asarray(mb["FACE_OFFSETS"][...], dtype=np.int64) if "FACE_OFFSETS" in mb else None
            face_vert_offsets = (
                np.asarray(mb["FACE_VERT_OFFSETS"][...], dtype=np.int64)
                if "FACE_VERT_OFFSETS" in mb else None
            )
            face_verts = np.asarray(mb["FACE_VERTS"][...], dtype=np.int64) if "FACE_VERTS" in mb else None
            id_dtype = np.int32 if self.format_minor_version >= FORMAT_MINOR_VERSION_AEM_V4 else np.int64
            self._block_reg = AemBlockRegistry(
                ids=np.asarray(mb["ID"][...], dtype=id_dtype),
                centroids0=np.asarray(mb["CENTROID0"][...], dtype=np.float64),
                mass=np.asarray(mb["MASS"][...], dtype=np.float64),
                inertia=np.asarray(mb["INERTIA"][...], dtype=np.float64),
                local_verts=np.asarray(mb["LOCAL_VERTICES"][...], dtype=np.float64),
                vertex_offsets=np.asarray(mb["VERTEX_OFFSETS"][...], dtype=np.int64),
                spatial_dim=ndm,
                fixed_dofs=fixed_dofs,
                thickness=thickness,
                face_offsets=face_offsets,
                face_vert_offsets=face_vert_offsets,
                face_verts=face_verts,
                unit_length=_attr_str(mb.attrs, "UNIT_LENGTH", f"{self._where} MODEL/AEM_BLOCKS"),
                unit_force=_attr_str(mb.attrs, "UNIT_FORCE", f"{self._where} MODEL/AEM_BLOCKS"),
                unit_time=_attr_str(mb.attrs, "UNIT_TIME", f"{self._where} MODEL/AEM_BLOCKS"),
                unit_system=_attr_str(mb.attrs, "UNIT_SYSTEM", f"{self._where} MODEL/AEM_BLOCKS"),
                source_set_id=_attr_str(mb.attrs, "SOURCE_SET_ID", f"{self._where} MODEL/AEM_BLOCKS"),
                geometry_source=_attr_str(mb.attrs, "GEOMETRY_SOURCE", f"{self._where} MODEL/AEM_BLOCKS"),
            )
        return self._block_reg

    def interface_registry(self) -> AemInterfaceRegistry:
        """Read and cache ``MODEL/AEM_INTERFACES`` metadata."""
        if self._iface_reg is None:
            self.validate()
            ndm = self.spatial_dim
            id_dtype = np.int32 if self.format_minor_version >= FORMAT_MINOR_VERSION_AEM_V4 else np.int64
            if "AEM_INTERFACES" not in self._grp["MODEL"]:
                self._iface_reg = AemInterfaceRegistry(
                    ids=np.empty(0, dtype=id_dtype),
                    block_pairs=np.empty((0, 2), dtype=id_dtype),
                    num_springs=np.empty(0, dtype=np.int32),
                    spatial_dim=ndm,
                )
            else:
                mi = self._grp["MODEL"]["AEM_INTERFACES"]
                segs = (
                    np.asarray(mi["FACE_SEGMENTS"][...], dtype=np.float64)
                    if "FACE_SEGMENTS" in mi else None
                )
                quads = (
                    np.asarray(mi["FACE_QUADS"][...], dtype=np.float64)
                    if "FACE_QUADS" in mi else None
                )
                self._iface_reg = AemInterfaceRegistry(
                    ids=np.asarray(mi["ID"][...], dtype=id_dtype),
                    block_pairs=np.asarray(mi["BLOCK_PAIRS"][...], dtype=id_dtype),
                    num_springs=np.asarray(mi["NUM_SPRINGS"][...], dtype=np.int32),
                    spatial_dim=ndm,
                    face_segments=segs,
                    face_quads=quads,
                )
        return self._iface_reg

    def rebar_registry(self) -> AemRebarRegistry:
        """Read and cache ``MODEL/AEM_REBARS`` metadata (empty when absent)."""
        if self._rebar_reg is None:
            self.validate()
            ndm = self.spatial_dim
            if "AEM_REBARS" not in self._grp["MODEL"]:
                self._rebar_reg = AemRebarRegistry(
                    ids=np.empty(0, dtype=np.int32),
                    iface_index=np.empty(0, dtype=np.int32),
                    anchor0=np.empty((0, ndm), dtype=np.float64),
                    axis0=np.empty((0, ndm), dtype=np.float64),
                    area=np.empty(0, dtype=np.float64),
                    spatial_dim=ndm,
                )
            else:
                mr = self._grp["MODEL"]["AEM_REBARS"]
                self._rebar_reg = AemRebarRegistry(
                    ids=np.asarray(mr["ID"][...], dtype=np.int32),
                    iface_index=np.asarray(mr["IFACE_INDEX"][...], dtype=np.int32),
                    anchor0=np.asarray(mr["ANCHOR0"][...], dtype=np.float64),
                    axis0=np.asarray(mr["AXIS0"][...], dtype=np.float64),
                    area=np.asarray(mr["AREA"][...], dtype=np.float64),
                    spatial_dim=ndm,
                )
        return self._rebar_reg

    def rebar_components(self) -> list[str]:
        """Available rebar components (empty when stage has no rebars)."""
        self.validate()
        if "ON_AEM_REBARS" not in self._grp["RESULTS"]:
            return []
        rr = self._grp["RESULTS"]["ON_AEM_REBARS"]
        return [c for c in ("STRAIN", "STRESS", "STATE_CODE") if c in rr]

    def block_components(self) -> list[str]:
        """Available stored and derived block components."""
        self.validate()
        base = list(_BLOCK_COMPONENTS_2D if self.spatial_dim == 2 else _BLOCK_COMPONENTS_3D)
        rb = self._grp["RESULTS"]["ON_AEM_BLOCKS"]
        if "ACTIVE" in rb:
            base.append("ACTIVE")
        return base

    def interface_components(self) -> list[str]:
        """Available interface components."""
        self.validate()
        if "ON_AEM_INTERFACES" not in self._grp["RESULTS"]:
            return []
        ri = self._grp["RESULTS"]["ON_AEM_INTERFACES"]
        out = ["DAMAGE", "SEPARATED"]
        for opt in ("CRACK_WIDTH", "FORCE", "STATE_CODE"):
            if opt in ri:
                out.append(opt)
        return out

    # -- lazy hyperslab helpers ---------------------------------------

    @staticmethod
    def _read_rows(ds: h5py.Dataset, out_idx: ndarray) -> ndarray:
        """Read selected leading-axis indices lazily via h5py hyperslabs."""
        if out_idx.size == 0:
            return np.empty((0, *ds.shape[1:]), dtype=ds.dtype)
        if out_idx.size == 1:
            k = int(out_idx[0])
            return np.asarray(ds[k : k + 1])
        # Contiguous slice fast path (hyperslab)
        if int(out_idx[-1] - out_idx[0]) == out_idx.size - 1 and bool(np.all(np.diff(out_idx) == 1)):
            return np.asarray(ds[int(out_idx[0]) : int(out_idx[-1]) + 1])
        # Non-contiguous indices: read each requested output row lazily
        rows = [np.asarray(ds[int(k)]) for k in out_idx]
        return np.stack(rows, axis=0)

    def _resolve_block_indices(self, ids: ndarray | None) -> tuple[ndarray, ndarray]:
        reg = self.block_registry()
        if ids is None:
            return np.arange(reg.n_blocks, dtype=np.int64), reg.ids
        id_to_pos = {int(bid): pos for pos, bid in enumerate(reg.ids)}
        missing = [int(x) for x in ids if int(x) not in id_to_pos]
        if missing:
            raise KeyError(
                f"{self._where}: AEM block id(s) {missing[:10]} are not in the "
                f"stage registry ({reg.n_blocks} blocks)."
            )
        pos = np.asarray([id_to_pos[int(x)] for x in ids], dtype=np.int64)
        return pos, reg.ids[pos]

    def _resolve_interface_indices(self, ids: ndarray | None) -> tuple[ndarray, ndarray, ndarray]:
        reg = self.interface_registry()
        if ids is None:
            return np.arange(reg.n_interfaces, dtype=np.int64), reg.ids, reg.block_pairs
        id_to_pos = {int(iid): pos for pos, iid in enumerate(reg.ids)}
        missing = [int(x) for x in ids if int(x) not in id_to_pos]
        if missing:
            raise KeyError(
                f"{self._where}: AEM interface id(s) {missing[:10]} are not in the "
                f"stage registry ({reg.n_interfaces} interfaces)."
            )
        pos = np.asarray([id_to_pos[int(x)] for x in ids], dtype=np.int64)
        return pos, reg.ids[pos], reg.block_pairs[pos]

    # -- block reads --------------------------------------------------

    def read_blocks(
        self,
        component: str,
        *,
        ids: ndarray | None = None,
        outputs: ndarray | None = None,
    ) -> AemBlockSlab:
        """Read one stored or derived block component lazily."""
        self.validate()
        ndm = self.spatial_dim
        rb = self._grp["RESULTS"]["ON_AEM_BLOCKS"]
        steps_all, times_all = self.committed_block_steps()
        out_idx = (
            np.arange(steps_all.size, dtype=np.int64)
            if outputs is None else np.asarray(outputs, dtype=np.int64)
        )
        steps = steps_all[out_idx]
        times = times_all[out_idx]
        b_pos, b_ids = self._resolve_block_indices(ids)
        reg = self.block_registry()

        disp_cols = _BLOCK_DISP_COL_2D if ndm == 2 else _BLOCK_DISP_COL_3D
        vel_cols = _BLOCK_VEL_COL_2D if ndm == 2 else _BLOCK_VEL_COL_3D

        if component == "DISPLACEMENT":
            raw = self._read_rows(rb["DISPLACEMENT"], out_idx)[:, b_pos, :]
            labels = ("ux", "uy", "rz") if ndm == 2 else ("ux", "uy", "uz", "rx", "ry", "rz")
            return AemBlockSlab(component, raw, b_ids, steps, times, labels)

        if component == "VELOCITY":
            raw = self._read_rows(rb["VELOCITY"], out_idx)[:, b_pos, :]
            labels = ("vx", "vy", "wz") if ndm == 2 else ("vx", "vy", "vz", "wx", "wy", "wz")
            return AemBlockSlab(component, raw, b_ids, steps, times, labels)

        if component == "ACTIVE":
            if "ACTIVE" not in rb:
                raise KeyError(
                    f"{self._where}: ON_AEM_BLOCKS/ACTIVE is not present "
                    "(requires Contract 2 minor >= 4, ADR 0142 D6)."
                )
            raw = self._read_rows(rb["ACTIVE"], out_idx)[:, b_pos]
            return AemBlockSlab(component, raw, b_ids, steps, times, ("ACTIVE",))

        if component in disp_cols:
            col = disp_cols[component]
            raw = self._read_rows(rb["DISPLACEMENT"], out_idx)[:, b_pos, col]
            return AemBlockSlab(component, raw, b_ids, steps, times, (component,))

        if component in vel_cols:
            col = vel_cols[component]
            raw = self._read_rows(rb["VELOCITY"], out_idx)[:, b_pos, col]
            return AemBlockSlab(component, raw, b_ids, steps, times, (component,))

        if component == "|u|":
            raw = self._read_rows(rb["DISPLACEMENT"], out_idx)[:, b_pos, :ndm]
            mag = np.linalg.norm(raw, axis=-1)
            return AemBlockSlab(component, mag, b_ids, steps, times, ("|u|",))

        if component == "|rot|":
            raw = self._read_rows(rb["DISPLACEMENT"], out_idx)[:, b_pos, ndm:]
            mag = np.abs(raw[..., 0]) if ndm == 2 else np.linalg.norm(raw, axis=-1)
            return AemBlockSlab(component, mag, b_ids, steps, times, ("|rot|",))

        if component == "|v|":
            raw = self._read_rows(rb["VELOCITY"], out_idx)[:, b_pos, :ndm]
            mag = np.linalg.norm(raw, axis=-1)
            return AemBlockSlab(component, mag, b_ids, steps, times, ("|v|",))

        if component == "KE":
            vel = self._read_rows(rb["VELOCITY"], out_idx)[:, b_pos, :]
            m = reg.mass[b_pos][None, :]
            v_lin = vel[:, :, :ndm]
            ke_trans = 0.5 * m * np.sum(v_lin * v_lin, axis=-1)
            if ndm == 2:
                iz = reg.inertia[b_pos][None, :]
                wz = vel[:, :, 2]
                ke_rot = 0.5 * iz * wz * wz
            else:
                # Exact spatial rotational KE: 0.5 * w_body^T I_body w_body,
                # where w_body = R^T w_spatial and R = exp([Log(R)]_x).
                rotvecs = self._read_rows(rb["DISPLACEMENT"], out_idx)[:, b_pos, 3:6]
                R = rodrigues_matrices(rotvecs)
                w_sp = vel[:, :, 3:6]
                w_body = np.einsum("tbji,tbj->tbi", R, w_sp)
                I_body = reg.inertia[b_pos][None, :, :]
                ke_rot = 0.5 * np.sum(I_body * w_body * w_body, axis=-1)
            return AemBlockSlab(component, ke_trans + ke_rot, b_ids, steps, times, ("KE",))

        if component == "is_debris":
            debris_all = self._compute_is_debris(out_idx)
            return AemBlockSlab(component, debris_all[:, b_pos], b_ids, steps, times, ("is_debris",))

        raise KeyError(
            f"{self._where}: unknown AEM block component {component!r}; "
            f"available: {self.block_components()}."
        )

    def _compute_is_debris(self, out_idx: ndarray) -> ndarray:
        """Detached-debris mask ``(T, nb)`` bool (ADR 0142 D4).

        ``True`` iff the block has **at least one** touching interface and
        **all** of its touching interfaces are separated. A block with zero
        interfaces is never vacuously marked as debris.
        """
        b_reg = self.block_registry()
        i_reg = self.interface_registry()
        n_out = int(out_idx.size)
        nb = b_reg.n_blocks
        if i_reg.n_interfaces == 0 or "ON_AEM_INTERFACES" not in self._grp["RESULTS"]:
            return np.zeros((n_out, nb), dtype=bool)

        ri = self._grp["RESULTS"]["ON_AEM_INTERFACES"]
        sep = self._read_rows(ri["SEPARATED"], out_idx) != 0  # (T, ni)

        # Contract 2 BLOCK_PAIRS stores 0-based block index positions into
        # MODEL/AEM_BLOCKS (validated in [0, nb) by validate()), not block IDs.
        touching: list[list[int]] = [[] for _ in range(nb)]
        for i_idx, (bi, bj) in enumerate(i_reg.block_pairs):
            touching[int(bi)].append(i_idx)
            touching[int(bj)].append(i_idx)

        out = np.zeros((n_out, nb), dtype=bool)
        for b_idx, ifc_list in enumerate(touching):
            if not ifc_list:
                continue
            out[:, b_idx] = np.all(sep[:, ifc_list], axis=1)
        # ADR 0142 A3: inactive blocks (ACTIVE == 0) are never marked as debris.
        rb = self._grp["RESULTS"]["ON_AEM_BLOCKS"]
        if "ACTIVE" in rb:
            act = self._read_rows(rb["ACTIVE"], out_idx) != 0
            out &= act
        return out

    # -- interface reads ----------------------------------------------

    def read_interfaces(
        self,
        component: str,
        *,
        ids: ndarray | None = None,
        outputs: ndarray | None = None,
    ) -> AemInterfaceSlab:
        """Read one interface component lazily."""
        self.validate()
        if "ON_AEM_INTERFACES" not in self._grp["RESULTS"]:
            raise ValueError(f"{self._where}: stage has no ON_AEM_INTERFACES group.")
        ri = self._grp["RESULTS"]["ON_AEM_INTERFACES"]
        steps_all, times_all = self.committed_interface_steps()
        out_idx = (
            np.arange(steps_all.size, dtype=np.int64)
            if outputs is None else np.asarray(outputs, dtype=np.int64)
        )
        steps = steps_all[out_idx]
        times = times_all[out_idx]
        i_pos, i_ids, i_pairs = self._resolve_interface_indices(ids)

        if component not in ri:
            raise KeyError(
                f"{self._where}: interface component {component!r} is not present; "
                f"available: {self.interface_components()}."
            )
        ds = ri[component]
        raw = self._read_rows(ds, out_idx)
        sel = raw[:, i_pos] if raw.ndim == 2 else raw[:, i_pos, :]
        if raw.ndim == 2:
            labels = (component,)
        else:
            n_comp = int(sel.shape[-1])
            if "COMPONENTS" in ds.attrs:
                parsed = tuple(c.strip() for c in _text(ds.attrs["COMPONENTS"]).split(",") if c.strip())
                labels = parsed if len(parsed) == n_comp else tuple(f"{component}_{k}" for k in range(n_comp))
            elif component == "FORCE" and n_comp == 3:
                labels = ("N", "V", "M")
            elif component == "FORCE" and n_comp == 6:
                labels = ("N", "V1", "V2", "T", "M1", "M2")
            else:
                labels = tuple(f"{component}_{k}" for k in range(n_comp))
        return AemInterfaceSlab(component, sel, i_ids, i_pairs, steps, times, labels)

    # -- rebar, contact, and conversion reads (minor >= 4) ------------

    def _resolve_rebar_indices(self, ids: ndarray | None) -> tuple[ndarray, ndarray, ndarray]:
        reg = self.rebar_registry()
        if ids is None:
            return np.arange(reg.n_rebars, dtype=np.int64), reg.ids, reg.iface_index
        id_to_pos = {int(rid): pos for pos, rid in enumerate(reg.ids)}
        missing = [int(x) for x in ids if int(x) not in id_to_pos]
        if missing:
            raise KeyError(
                f"{self._where}: AEM rebar id(s) {missing[:10]} are not in the "
                f"stage registry ({reg.n_rebars} rebars)."
            )
        pos = np.asarray([id_to_pos[int(x)] for x in ids], dtype=np.int64)
        return pos, reg.ids[pos], reg.iface_index[pos]

    def read_rebars(
        self,
        component: str,
        *,
        ids: ndarray | None = None,
        outputs: ndarray | None = None,
    ) -> AemRebarSlab:
        """Read one rebar component (``STRAIN``, ``STRESS``, ``STATE_CODE``) lazily."""
        self.validate()
        if "ON_AEM_REBARS" not in self._grp["RESULTS"]:
            raise ValueError(f"{self._where}: stage has no ON_AEM_REBARS group.")
        rr = self._grp["RESULTS"]["ON_AEM_REBARS"]
        steps_all, times_all = self.committed_rebar_steps()
        out_idx = (
            np.arange(steps_all.size, dtype=np.int64)
            if outputs is None else np.asarray(outputs, dtype=np.int64)
        )
        steps = steps_all[out_idx]
        times = times_all[out_idx]
        r_pos, r_ids, r_ifaces = self._resolve_rebar_indices(ids)
        if component not in rr:
            raise KeyError(
                f"{self._where}: rebar component {component!r} is not present; "
                f"available: {self.rebar_components()}."
            )
        raw = self._read_rows(rr[component], out_idx)[:, r_pos]
        return AemRebarSlab(component, raw, r_ids, r_ifaces, steps, times, (component,))

    def read_contacts(self, *, outputs: ndarray | None = None) -> AemContactSlab:
        """Read CSR active contacts from ``RESULTS/ON_AEM_CONTACTS`` (empty when absent)."""
        self.validate()
        ndm = self.spatial_dim
        if "ON_AEM_CONTACTS" not in self._grp["RESULTS"]:
            return AemContactSlab(
                points=np.empty((0, ndm), dtype=np.float64),
                force=np.empty((0, ndm), dtype=np.float64),
                pair_ids=np.empty((0, 2), dtype=np.int32),
                offsets=np.zeros(1, dtype=np.int64),
                step=np.empty(0, dtype=np.int64),
                time=np.empty(0, dtype=np.float64),
            )
        rc = self._grp["RESULTS"]["ON_AEM_CONTACTS"]
        steps_all, times_all = self.committed_contact_steps()
        out_idx = (
            np.arange(steps_all.size, dtype=np.int64)
            if outputs is None else np.asarray(outputs, dtype=np.int64)
        )
        steps = steps_all[out_idx]
        times = times_all[out_idx]
        if out_idx.size == 0:
            return AemContactSlab(
                points=np.empty((0, ndm), dtype=np.float64),
                force=np.empty((0, ndm), dtype=np.float64),
                pair_ids=np.empty((0, 2), dtype=np.int32),
                offsets=np.zeros(1, dtype=np.int64),
                step=steps,
                time=times,
            )
        full_offs = np.asarray(rc["OFFSETS"][: steps_all.size + 1], dtype=np.int64)
        # Contiguous slice fast path
        if out_idx.size == 1 or (
            int(out_idx[-1] - out_idx[0]) == out_idx.size - 1
            and bool(np.all(np.diff(out_idx) == 1))
        ):
            k0, k1 = int(out_idx[0]), int(out_idx[-1]) + 1
            c0, c1 = int(full_offs[k0]), int(full_offs[k1])
            pts = np.asarray(rc["POINTS"][c0:c1], dtype=np.float64)
            frc = np.asarray(rc["FORCE"][c0:c1], dtype=np.float64)
            pids = np.asarray(rc["PAIR_IDS"][c0:c1], dtype=np.int32)
            offs = full_offs[k0 : k1 + 1] - c0
            return AemContactSlab(pts, frc, pids, offs, steps, times)
        pts_list, frc_list, pid_list = [], [], []
        offs_out = np.zeros(out_idx.size + 1, dtype=np.int64)
        cur = 0
        for i, k in enumerate(out_idx):
            c0, c1 = int(full_offs[int(k)]), int(full_offs[int(k) + 1])
            if c1 > c0:
                pts_list.append(np.asarray(rc["POINTS"][c0:c1], dtype=np.float64))
                frc_list.append(np.asarray(rc["FORCE"][c0:c1], dtype=np.float64))
                pid_list.append(np.asarray(rc["PAIR_IDS"][c0:c1], dtype=np.int32))
            cur += c1 - c0
            offs_out[i + 1] = cur
        pts = np.vstack(pts_list) if pts_list else np.empty((0, ndm), dtype=np.float64)
        frc = np.vstack(frc_list) if frc_list else np.empty((0, ndm), dtype=np.float64)
        pids = np.vstack(pid_list) if pid_list else np.empty((0, 2), dtype=np.int32)
        return AemContactSlab(pts, frc, pids, offs_out, steps, times)

    def read_conversions(self) -> AemConversionLog:
        """Read reserved Stage-2 CSR conversion log from ``RESULTS/ON_DOMAIN/CONVERSIONS``."""
        self.validate()
        res = self._grp["RESULTS"]
        if "ON_DOMAIN" not in res or "CONVERSIONS" not in res["ON_DOMAIN"]:
            return AemConversionLog(
                event_step=np.empty(0, dtype=np.int32),
                event_time=np.empty(0, dtype=np.float64),
                direction=np.empty(0, dtype=np.uint8),
                fe_offsets=np.zeros(1, dtype=np.int64),
                fe_element_ids=np.empty(0, dtype=np.int32),
                block_offsets=np.zeros(1, dtype=np.int64),
                block_ids=np.empty(0, dtype=np.int32),
                iface_offsets=np.zeros(1, dtype=np.int64),
                iface_ids=np.empty(0, dtype=np.int32),
                energy_delta=np.empty(0, dtype=np.float64),
            )
        cg = res["ON_DOMAIN"]["CONVERSIONS"]
        return AemConversionLog(
            event_step=np.asarray(cg["EVENT_STEP"][...], dtype=np.int32),
            event_time=np.asarray(cg["EVENT_TIME"][...], dtype=np.float64),
            direction=np.asarray(cg["DIRECTION"][...], dtype=np.uint8),
            fe_offsets=np.asarray(cg["FE_OFFSETS"][...], dtype=np.int64),
            fe_element_ids=np.asarray(cg["FE_ELEMENT_IDS"][...], dtype=np.int32),
            block_offsets=np.asarray(cg["BLOCK_OFFSETS"][...], dtype=np.int64),
            block_ids=np.asarray(cg["BLOCK_IDS"][...], dtype=np.int32),
            iface_offsets=np.asarray(cg["IFACE_OFFSETS"][...], dtype=np.int64),
            iface_ids=np.asarray(cg["IFACE_IDS"][...], dtype=np.int32),
            energy_delta=np.asarray(cg["ENERGY_DELTA"][...], dtype=np.float64),
        )

    # -- geometry & diagnostics ---------------------------------------

    def deformed_vertices(self, output_index: int) -> list[ndarray]:
        """Exact deformed world vertices for every block at ``output_index``.

        2D uses exact planar rotation ``R(rz)``; 3D uses exact Rodrigues
        ``R = exp([Log(R)]_x)`` (ADR 0142 D3).
        """
        self.validate()
        steps, _ = self.committed_block_steps()
        n = int(steps.size)
        if not -n <= output_index < n:
            raise IndexError(
                f"{self._where}: output index {output_index} out of range ({n} outputs)."
            )
        k = output_index % n
        reg = self.block_registry()
        rb = self._grp["RESULTS"]["ON_AEM_BLOCKS"]
        disp = np.asarray(rb["DISPLACEMENT"][k], dtype=np.float64)  # (nb, ndof)

        out: list[ndarray] = []
        if reg.spatial_dim == 2:
            for b in range(reg.n_blocks):
                lv = reg.block_local_vertices(b)
                ux, uy, rz = float(disp[b, 0]), float(disp[b, 1]), float(disp[b, 2])
                c, s = np.cos(rz), np.sin(rz)
                rot = np.array([[c, -s], [s, c]], dtype=np.float64)
                pos = reg.centroids0[b] + np.array([ux, uy], dtype=np.float64)
                out.append(lv @ rot.T + pos)
        else:
            R_all = rodrigues_matrices(disp[:, 3:6])
            for b in range(reg.n_blocks):
                lv = reg.block_local_vertices(b)
                pos = reg.centroids0[b] + disp[b, :3]
                out.append(lv @ R_all[b].T + pos)
        return out

    def debris_counts(self) -> ndarray:
        """Number of detached-debris blocks at each committed output ``(T,)``."""
        steps, _ = self.committed_block_steps()
        out_idx = np.arange(steps.size, dtype=np.int64)
        mask = self._compute_is_debris(out_idx)
        return np.sum(mask, axis=1, dtype=np.int64)

    def active_contacts(self) -> ndarray:
        """Active contact count at each committed output ``(T,)``."""
        self.validate()
        rb = self._grp["RESULTS"]["ON_AEM_BLOCKS"]
        steps, _ = self.committed_block_steps()
        n = int(steps.size)
        if "ACTIVE_CONTACTS" not in rb:
            return np.zeros(n, dtype=np.int32)
        return np.asarray(rb["ACTIVE_CONTACTS"][:n], dtype=np.int32)

    # -- energy balance (ADR 0142 D4 & Round 7 N1) --------------------

    def read_raw_energy(self) -> tuple[list[str], ndarray, ndarray]:
        """Read AEM energy history: ``ON_DOMAIN/energyBalance`` on minor >= 4, else minor-3 ``ENERGY``."""
        self.validate()
        res = self._grp["RESULTS"]
        if self.format_minor_version >= FORMAT_MINOR_VERSION_AEM_V4:
            if "ON_DOMAIN" in res and "energyBalance" in res["ON_DOMAIN"]:
                eg = res["ON_DOMAIN"]["energyBalance"]
                cols = [c.strip() for c in _text(eg.attrs["COMPONENTS"]).split(",") if c.strip()]
                n = min(int(eg["TIME"].shape[0]), int(eg["DATA"].shape[0]), int(eg["STEP"].shape[0]))
                times = np.asarray(eg["TIME"][:n], dtype=np.float64).ravel()
                vals = np.asarray(eg["DATA"][:n, 0, :], dtype=np.float64)
                return cols, vals, times
            raise ValueError(
                f"{self._where}: minor-4 AEM stage has no RESULTS/ON_DOMAIN/energyBalance "
                "(recorded automatically on transient AEM stages or with '-G energy')."
            )
        rb = res["ON_AEM_BLOCKS"]
        if "ENERGY" not in rb:
            raise ValueError(f"{self._where}: ON_AEM_BLOCKS/ENERGY is not present.")
        steps, times = self.committed_block_steps()
        n = int(steps.size)
        e4 = np.asarray(rb["ENERGY"][:n], dtype=np.float64)
        cols = ["kinetic", "internal", "gravity_work", "contact_work"]
        if "ENERGY_BALANCE" in rb:
            eb = np.asarray(rb["ENERGY_BALANCE"][:n], dtype=np.float64)
            cols.extend(["damping_work", "removed_energy", "initial_ke", "residual"])
            return cols, np.concatenate([e4, eb], axis=1), times
        return cols, e4, times

    def read_canonical_energy(self) -> tuple[list[str], ndarray, ndarray]:
        """Map minor-3 AEM energy onto canonical ``Results.energy()`` columns.

        Mapping (ADR 0142 D4, matching ``EnergyBalanceRecorder`` sign):

        * ``KE`` = ``ENERGY[:, 0]`` (kinetic)
        * ``IE`` = ``ENERGY[:, 1] + ENERGY[:, 3]`` (internal + contact work)
        * ``DW`` = ``ENERGY_BALANCE[:, 0]`` (damping work)
        * ``ULW`` = ``ENERGY[:, 2] + ENERGY_BALANCE[:, 2]`` (gravity work + initial KE)
        * ``RES`` = ``ULW - (KE + IE + DW + removed_energy) = -ENERGY_BALANCE[:, 3]``
        * ``ERR`` = ``100.0 * RES / E_ref`` with ``E_ref = running max(|KE|+|IE|+|DW|+|ULW|)``
        * extra columns: ``contact_work``, ``removed_energy``, ``initial_ke``.

        Note (Round 7 N1): ``RES`` subtracts ``removed_energy`` (an extra
        column outside the four primary ``KE/IE/DW/ULW`` columns), and in
        minor 3 ``removedEnergy`` records removed-block kinetic energy only
        (excluding stored elastic energy of removed interfaces/blocks).
        Minor-3 ``ERR`` therefore closes only on runs with
        ``removed_energy == 0`` until minor 4 emits canonical
        ``RESULTS/ON_DOMAIN/energyBalance`` (ADR 0142 D6).
        """
        self.validate()
        rb = self._grp["RESULTS"]["ON_AEM_BLOCKS"]
        if "ENERGY" not in rb or "ENERGY_BALANCE" not in rb:
            raise ValueError(
                f"{self._where}: Results.energy() on a minor-3 AEM stage "
                "requires both ON_AEM_BLOCKS/ENERGY and "
                "ON_AEM_BLOCKS/ENERGY_BALANCE (ADR 0142 D4). Use "
                "results.aem.energy() for the raw 4-column table."
            )
        steps, times = self.committed_block_steps()
        n = int(steps.size)
        e4 = np.asarray(rb["ENERGY"][:n], dtype=np.float64)
        eb = np.asarray(rb["ENERGY_BALANCE"][:n], dtype=np.float64)

        ke = e4[:, 0]
        ie = e4[:, 1] + e4[:, 3]
        dw = eb[:, 0]
        ulw = e4[:, 2] + eb[:, 2]
        contact_work = e4[:, 3]
        removed_energy = eb[:, 1]
        initial_ke = eb[:, 2]
        res = -eb[:, 3]  # == ULW - (KE + IE + DW + removed_energy)

        e_tot = np.abs(ke) + np.abs(ie) + np.abs(dw) + np.abs(ulw)
        e_ref = np.maximum.accumulate(e_tot) if n else e_tot
        err = np.where(e_ref > 0.0, 100.0 * res / np.where(e_ref > 0.0, e_ref, 1.0), 0.0)

        cols = [
            "KE", "IE", "DW", "ULW", "RES", "ERR",
            "contact_work", "removed_energy", "initial_ke",
        ]
        vals = np.column_stack([ke, ie, dw, ulw, res, err, contact_work, removed_energy, initial_ke])
        return cols, vals, times
