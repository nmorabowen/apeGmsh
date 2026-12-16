"""The ``/building`` zone of ``model.h5`` (ADR 0143 Amendment 1).

Writes and reads ``FEMData.building``. The layout (1.0), all strings
variable-length UTF-8 and no integers, so a browser reader never meets a
BigInt (``architecture/h5-schema.md``, "/building")::

    /meta      @building_schema_version "1.0.0"     present iff /building is
    /building  @up str ("+z") · @tol f8 (finite, > 0)
      /levels  name str (L,) · elevation f8 (L,)     L = 0 or L >= 2
      /grids   name str (G,) · family str (G,) · p0 f8 (G,2) · p1 f8 (G,2)

Both tables are always written, zero-length when empty; a snapshot without a
registration writes neither the group nor the key, so its file is the file
it was before the zone existed. No hash reads the zone: ``read_fem_h5``
reads it, never ``read_neutral_zone_from_group``, so ``snapshot_id``,
``fem_hash`` and ``model_hash`` cannot see it.

A refusal takes the whole zone. The writer raises :class:`BuildingError`
before the file is opened; the reader raises ``SchemaVersionError`` for a
version outside the range and ``MalformedH5Error`` for everything else, each
chained from a :class:`BuildingError` whose ``reason`` is one of
:data:`~apeGmsh._kernel.building.REASONS`.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from .._kernel.building import (
    BuildingError,
    BuildingRegistration,
    build_registration,
    check_registration,
)

if TYPE_CHECKING:
    from .FEMData import FEMData

__all__ = [
    "BUILDING_GROUP",
    "building_of",
    "decode_building",
    "read_building",
    "write_building",
    "write_building_tables",
]

#: The root group of the zone.
BUILDING_GROUP = "building"

#: Table -> its columns, in the order they are written.
_TABLES: dict[str, tuple[str, ...]] = {
    "levels": ("name", "elevation"),
    "grids": ("name", "family", "p0", "p1"),
}


# ---------------------------------------------------------------------------
# Write
# ---------------------------------------------------------------------------


def building_of(fem: "FEMData | Any") -> BuildingRegistration | None:
    """``fem``'s registration, checked again, or ``None`` when it carries
    none (or is not a :class:`FEMData`: the bridge's stub snapshot).

    Writers call it before they open the file, so a refused registration
    leaves nothing written.
    """
    from .FEMData import FEMData

    if not isinstance(fem, FEMData):
        return None
    reg = fem.building
    if reg is None:
        return None
    if not isinstance(reg, BuildingRegistration):
        raise TypeError(
            f"FEMData.building must be a BuildingRegistration or None; got "
            f"{type(reg).__name__}.")
    check_registration(reg)
    return reg


def write_building_tables(parent: Any, reg: BuildingRegistration) -> None:
    """Write the ``/building`` group of ``reg`` under ``parent`` (no key).

    ``content_hash`` writes this alone into its in-memory file, which has no
    ``/meta``; :func:`write_building` also stamps the key.
    """
    import h5py

    str_dt = h5py.string_dtype(encoding="utf-8")

    def strings(values: "tuple[str, ...] | list[str]") -> Any:
        return np.array(list(values), dtype=object).reshape(-1)

    grp = parent.create_group(BUILDING_GROUP)
    grp.attrs["up"] = str(reg.up)
    grp.attrs["tol"] = np.float64(reg.tol)
    levels = grp.create_group("levels")
    levels.create_dataset("name", data=strings(reg.names), dtype=str_dt)
    levels.create_dataset(
        "elevation", data=np.asarray(reg.levels, dtype=np.float64).reshape(-1))
    grids = grp.create_group("grids")
    grids.create_dataset(
        "name", data=strings([g.name for g in reg.grids]), dtype=str_dt)
    grids.create_dataset(
        "family", data=strings([g.family for g in reg.grids]), dtype=str_dt)
    for col in ("p0", "p1"):
        grids.create_dataset(
            col,
            data=np.asarray([getattr(g, col) for g in reg.grids],
                            dtype=np.float64).reshape(-1, 2))


def write_building(f: Any, reg: BuildingRegistration) -> None:
    """Write ``/building`` and stamp ``/meta@building_schema_version``."""
    from apeGmsh.opensees._internal.schema_version import (
        BUILDING_KEY,
        BUILDING_SCHEMA_VERSION,
    )

    write_building_tables(f, reg)
    f["meta"].attrs[BUILDING_KEY] = BUILDING_SCHEMA_VERSION


# ---------------------------------------------------------------------------
# Read
# ---------------------------------------------------------------------------


def read_building(parent: Any, label: str) -> BuildingRegistration | None:
    """The registration stored under ``parent``, or ``None`` when the file
    carries neither ``/building`` nor its key.

    Raises ``SchemaVersionError`` when the zone's version is outside this
    reader's range and ``MalformedH5Error`` for every other refusal; both
    name the reason and chain the :class:`BuildingError` that carries it.
    """
    from apeGmsh.opensees._internal.schema_version import SchemaVersionError
    from apeGmsh.opensees.emitter.h5_reader import MalformedH5Error

    try:
        return decode_building(parent)
    except BuildingError as exc:
        message = f"{label}: /building refused ({exc.reason}): {exc}"
        if isinstance(exc.__cause__, SchemaVersionError):
            raise SchemaVersionError(message) from exc
        raise MalformedH5Error(message) from exc


def decode_building(parent: Any) -> BuildingRegistration | None:
    """:func:`read_building` without the error mapping: every refusal is a
    :class:`BuildingError` (a version outside the range is chained from the
    ``SchemaVersionError`` that found it)."""
    import h5py

    from apeGmsh.opensees._internal.schema_version import (
        BUILDING,
        BUILDING_KEY,
        SchemaVersionError,
        read_zone_version,
        reader_version,
        validate_zone_version,
    )

    meta_attrs = parent["meta"].attrs if "meta" in parent else {}
    has_group = BUILDING_GROUP in parent
    has_key = BUILDING_KEY in meta_attrs
    if not has_group and not has_key:
        return None
    if has_group and not has_key:
        raise BuildingError(
            "version", f"/building is present but /meta carries no {BUILDING_KEY}.")
    if has_key and not has_group:
        raise BuildingError(
            "version", f"/meta carries {BUILDING_KEY} but the file has no /building.")
    try:
        version = read_zone_version(meta_attrs, BUILDING)
    except ValueError as exc:
        raise BuildingError(
            "version", f"{BUILDING_KEY} is not a version: {exc}") from exc
    if version is None:
        raise BuildingError("version", f"{BUILDING_KEY} is empty.")
    try:
        validate_zone_version(version, reader_version(BUILDING), zone=BUILDING)
    except SchemaVersionError as exc:
        raise BuildingError("version", str(exc)) from exc

    try:
        grp = parent[BUILDING_GROUP]
    except KeyError as exc:  # h5py's `in` lists a dangling link; opening it fails
        raise BuildingError(
            "columns", "/building is a link that resolves to no object.") from exc
    if not isinstance(grp, h5py.Group):
        raise BuildingError("columns", "/building is not a group.")
    cols: dict[str, dict[str, Any]] = {}
    for table, names in _TABLES.items():
        sub = grp.get(table, getclass=True) if table in grp else None
        if sub is not h5py.Group:
            raise BuildingError("columns", f"/building/{table} is missing or not a group.")
        cols[table] = {name: _column(grp[table], table, name) for name in names}
        lengths = {len(v) for v in cols[table].values()}
        if len(lengths) > 1:
            raise BuildingError(
                "columns", f"/building/{table} columns differ in length.")
    up = _attr_up(grp)
    tol = _attr_tol(grp)
    lv, gr = cols["levels"], cols["grids"]
    # Built through build_registration so the rules run in the documented
    # order (up, tol, empty, levels, names, then each grid line): a zone
    # with several faults names the same first reason everywhere.
    return build_registration(
        levels=tuple(float(v) for v in lv["elevation"]),
        names=tuple(lv["name"]),
        grids=tuple(
            (n, fam, (float(a[0]), float(a[1])), (float(b[0]), float(b[1])))
            for n, fam, a, b in zip(gr["name"], gr["family"], gr["p0"], gr["p1"])),
        tol=tol,
        up=up,
    )


def _column(table: Any, table_name: str, name: str) -> Any:
    """One column: a list of ``str`` for a string column, a float64 array
    (``(n,)`` or ``(n, 2)``) otherwise; anything else is ``columns``."""
    import h5py

    path = f"/building/{table_name}/{name}"
    if name not in table or table.get(name, getclass=True) is not h5py.Dataset:
        raise BuildingError("columns", f"{path} is missing or not a dataset.")
    ds = table[name]
    if name in ("name", "family"):
        info = h5py.check_string_dtype(ds.dtype)
        if (info is None or info.encoding != "utf-8" or info.length is not None
                or ds.ndim != 1):
            raise BuildingError(
                "columns",
                f"{path} must be a 1-D variable-length UTF-8 string column; "
                f"got dtype {ds.dtype}, shape {ds.shape}.")
        try:
            return [str(v) for v in ds.asstr()[()]]
        except UnicodeDecodeError as exc:
            raise BuildingError("columns", f"{path} is not valid UTF-8.") from exc
    shape_ok = ds.ndim == 1 if name == "elevation" else (
        ds.ndim == 2 and ds.shape[1] == 2)
    if ds.dtype.kind != "f" or ds.dtype.itemsize != 8 or not shape_ok:
        want = "(L,)" if name == "elevation" else "(G, 2)"
        raise BuildingError(
            "columns",
            f"{path} must be float64 of shape {want}; got dtype {ds.dtype}, "
            f"shape {ds.shape}.")
    return np.asarray(ds[()], dtype=np.float64)


def _attr_up(grp: Any) -> str:
    if "up" not in grp.attrs:
        raise BuildingError("bad-up", "/building@up is missing.")
    raw = grp.attrs["up"]
    if not isinstance(raw, str):
        raise BuildingError(
            "bad-up", f"/building@up must be a UTF-8 string; got {raw!r}.")
    return raw


def _attr_tol(grp: Any) -> float:
    if "tol" not in grp.attrs:
        raise BuildingError("bad-tol", "/building@tol is missing.")
    raw = np.asarray(grp.attrs["tol"])
    if raw.shape != () or raw.dtype.kind != "f" or raw.dtype.itemsize != 8:
        raise BuildingError(
            "bad-tol",
            f"/building@tol must be a float64 scalar; got {raw.dtype} {raw.shape}.")
    return float(raw)
