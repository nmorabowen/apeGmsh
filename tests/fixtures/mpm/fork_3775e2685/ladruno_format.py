"""Ladruno (.ladruno) reader + schema-v1 validator + canonical normalizers.

This module is the **executable form of the schema spec** (ladruno_schema_v1.md).
Three jobs:

1. ``LadrunoReader`` -- walk a .ladruno HDF5 file per schema v1.
2. ``validate`` -- assert every structural invariant the spec promises (L2 of the test
   plan). Returns a list of problems; empty == conformant.
3. ``normalize_nodal`` / ``normalize_element`` -- flatten results to canonical
   ``{(locator...): value}`` dicts so the L1 parity gate can diff a .ladruno against a
   legacy .mpco *by information, not layout*.

Pure h5py + numpy. No OpenSees, no build. When the C++ recorder emits its first file,
this validates it immediately.
"""

from __future__ import annotations

import json
import re
import sys
from typing import Any

import h5py
import numpy as np

import ladruno_basis

GENERATOR = "Ladruno"
FORMAT_VERSION = 1
# WP-232a: INFO/FORMAT_MINOR_VERSION 2 = minor 1 (schema §2a) + the MPM particle group
# (MODEL/PARTICLES + RESULTS/ON_PARTICLES, Ladruno_implementation/232a_mpm_contracts.md §2).
# Additive: FORMAT_VERSION stays 1. A file with a particle group must write minor >= 2.
FORMAT_MINOR_VERSION_PARTICLES = 2
# AEM (Applied Element Method): INFO/FORMAT_MINOR_VERSION 3 = minor 2 + AEM rigid-block
# and interface groups (MODEL/AEM_BLOCKS, MODEL/AEM_INTERFACES, RESULTS/ON_AEM_BLOCKS,
# RESULTS/ON_AEM_INTERFACES). Additive: FORMAT_VERSION stays 1.
FORMAT_MINOR_VERSION_AEM = 3
# Widened AEM minor 4 (Ladruno_implementation/aem_contracts_v1_minor4.md): written by
# LadrunoRecorder for Domain-native (Mode A) and mixed FE+AEM stages, plus FE -active
# masks (int32 Domain node-tag IDs, shuffle+deflate ACTIVE masks on blocks & FE elements,
# CRACK_WIDTH/FORCE/STATE_CODE, optional AEM_REBARS/ON_AEM_CONTACTS/ON_DOMAIN/CONVERSIONS,
# and canonical ON_DOMAIN/energyBalance). Additive: FORMAT_VERSION stays 1.
FORMAT_MINOR_VERSION_AEM_V4 = 4
# WP-309: INFO/FORMAT_MINOR_VERSION 5 = minor 4 + the particle stage's RESULTS/ON_DOMAIN
# global series (Ladruno_implementation/309_mpm_output_gaps.md §2; 232a §2.5a). Below 5 a
# particle-only stage's ON_DOMAIN stays empty (C2-EMPTY). Additive: FORMAT_VERSION stays 1.
FORMAT_MINOR_VERSION_MPM_GLOBALS = 5

# COLUMN_MAP/LEVELS path codes (schema §7.2)
LEVEL_ELEMENT, LEVEL_GAUSS, LEVEL_SECTION, LEVEL_FIBER, LEVEL_MATERIAL = 0, 1, 2, 3, 4


def _attr(obj: h5py.HLObject, name: str) -> Any:
    v = obj.attrs[name]
    if isinstance(v, bytes):
        return v.decode("utf-8")
    if isinstance(v, np.ndarray):
        if v.dtype.kind == "S":
            decoded = [x.decode("utf-8") for x in v.reshape(-1)]
            return decoded[0] if v.size == 1 else decoded
        # The MPCO-style h5 wrapper writes "scalar" int/double attributes as
        # 1-element 1-D arrays. Squeeze those back to a Python scalar so callers
        # can int()/float() them; keep genuine vectors (size>1) as arrays.
        if v.size == 1:
            return v.reshape(-1)[0].item()
    return v


def _decode_lines(raw: Any) -> list[str]:
    """COMP_NAMES is newline-separated, one line per COLUMN_MAP block."""
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    return [ln for ln in str(raw).split("\n")]


# ---------------------------------------------------------------------------
# Reader
# ---------------------------------------------------------------------------


class LadrunoReader:
    """Minimal schema-v1 reader. Open with a path; use as a context manager.

    Opens by the reader rule (schema §7b.2, ``open_ladruno``): a killed run's file
    opens in SWMR-read mode. ``committed_steps(stage)`` is the crash rule's T'; the
    per-step iterators cut every result to it."""

    def __init__(self, path: str):
        self.path = path
        self.f = open_ladruno(path)
        self.killed = superblock_flags(path) not in (None, 0)

    def committed_steps(self, stage: str) -> int | None:
        """Schema §7b.2 crash rule for a KILLED file (superblock flags set): the steps
        of ``stage`` every streaming result holds in DATA, TIME and STEP. None for a
        closed file (no cut: each result is read whole) or a stage with no streaming
        result."""
        return committed_steps(self.f[stage]) if self.killed else None

    def __enter__(self) -> "LadrunoReader":
        return self

    def __exit__(self, *exc) -> None:
        self.f.close()

    # -- INFO --
    def info(self) -> dict:
        g = self.f["INFO"]
        out = {k: _attr(g, k) for k in g.attrs}
        return out

    def stored_precision(self) -> str:
        """On-disk precision of the per-step result DATA: "f64" (lossless, the
        default — and what older files implicitly are) or "f32" (opt-in
        `-precision f32` lossy mode). Consumers MUST NOT diff an "f32" file
        against an f64 oracle at 1e-12 — use a bounded-error check instead."""
        return str(self.info().get("STORED_PRECISION", "f64"))

    # -- stages --
    def stages(self) -> list[str]:
        return [k for k in self.f if k.startswith("MODEL_STAGE")]

    def stage_attrs(self, stage: str) -> dict:
        g = self.f[stage]
        return {k: _attr(g, k) for k in g.attrs}

    # -- model --
    def nodes(self, stage: str) -> tuple[np.ndarray, np.ndarray]:
        g = self.f[f"{stage}/MODEL/NODES"]
        return g["ID"][...], g["COORDINATES"][...]

    def element_groups(self, stage: str) -> dict[str, dict]:
        """name -> {connectivity, topology, family, order, param_domain, rational,
        num_ctrl, ndir, num_gp, gp_param, gp_weight, ctrl_weight?, global_gp_coords?}.

        QUADRATURE-TOLERANT: a group whose integration rule is not tabulated emits
        no QUADRATURE child -- then gp_param/gp_weight/num_gp/ndir are None (the
        caller warns, it is not an error). NDIR (schema-v1 D4) is authoritative for
        the parametric dimension, decoupled from len(ORDER); it falls back to the
        GP_PARAM column count for older files that predate the attribute.
        GLOBAL_GP_COORDS (D2) is optional, stored 2-D [nElem x (NUM_GP*ndim)]."""
        out: dict[str, dict] = {}
        base = self.f[f"{stage}/MODEL/ELEMENTS"]
        for name in base:
            grp = base[name]
            # Schema §3.4 (WP-226): a class whose elements carry different node
            # counts (RBE3/RBE2 footprints) is CSR — ID + CONNECTIVITY_OFFSETS +
            # CONNECTIVITY_NODES, NUM_CTRL=-1, no rectangular CONNECTIVITY.
            # ``connectivity`` is then None and ``rows`` lists (tag, nodes) pairs.
            csr = _attr(grp, "CONNECTIVITY_LAYOUT") == "csr" if "CONNECTIVITY_LAYOUT" in grp.attrs else False
            if csr:
                ids = np.asarray(grp["ID"][...]).reshape(-1)
                offsets = np.asarray(grp["CONNECTIVITY_OFFSETS"][...]).reshape(-1)
                nodes = np.asarray(grp["CONNECTIVITY_NODES"][...]).reshape(-1)
                conn = None
            else:
                conn = grp["CONNECTIVITY"][...]
            d = {
                "layout": "csr" if csr else "rect",
                "connectivity": conn,
                "topology": _attr(grp, "TOPOLOGY"),
                "family": _attr(grp, "FAMILY"),
                "order": tuple(int(x) for x in np.atleast_1d(_attr(grp, "ORDER")))
                if "ORDER" in grp.attrs else (),
                "param_domain": _attr(grp, "PARAM_DOMAIN"),
                "rational": int(_attr(grp, "RATIONAL")),
                "num_ctrl": int(_attr(grp, "NUM_CTRL")),
            }
            if csr:
                d["ids"] = ids
                d["offsets"] = offsets
                d["nodes"] = nodes
                d["rows"] = [
                    (int(ids[e]), nodes[int(offsets[e]):int(offsets[e + 1])])
                    for e in range(ids.shape[0])
                ] if offsets.shape[0] == ids.shape[0] + 1 else []
            if "QUADRATURE/GP_PARAM" in grp:
                gp_param = grp["QUADRATURE/GP_PARAM"][...]
                d["gp_param"] = gp_param
                d["num_gp"] = (int(_attr(grp, "NUM_GP")) if "NUM_GP" in grp.attrs
                               else gp_param.shape[0])
                d["ndir"] = (int(_attr(grp, "NDIR")) if "NDIR" in grp.attrs
                             else gp_param.shape[1])
                d["gp_weight"] = (grp["QUADRATURE/GP_WEIGHT"][...]
                                  if "QUADRATURE/GP_WEIGHT" in grp else None)
            else:
                d["gp_param"] = None
                d["num_gp"] = None
                d["ndir"] = None
                d["gp_weight"] = None
            if "CTRL_WEIGHT" in grp:
                d["ctrl_weight"] = grp["CTRL_WEIGHT"][...]
            if "GLOBAL_GP_COORDS" in grp:
                d["global_gp_coords"] = grp["GLOBAL_GP_COORDS"][...]
            out[name] = d
        return out

    def local_axes(self, stage: str) -> dict[str, dict]:
        out: dict[str, dict] = {}
        path = f"{stage}/MODEL/LOCAL_AXES"
        if path not in self.f:
            return out
        for name in self.f[path]:
            grp = self.f[path][name]
            out[name] = {"id": grp["ID"][...], "frame": grp["FRAME"][...]}
        return out

    def envelopes(self, stage: str) -> dict[str, dict]:
        """family -> {name -> {id, min, max, absmax, arg_step[, components, columns]}}
        for RESULTS/ENVELOPES (ADR D7). Empty when the recorder ran in time-series
        (non-envelope) mode.

        Node/domain envelopes are flat (ENVELOPES/<fam>/<name>); element envelopes
        nest under the result display group (ENVELOPES/ON_ELEMENTS/<display>/<bucket>),
        so leaves are found by walking to groups that carry the MIN accumulator. The
        returned name is the family-relative path ("<display>/<bucket>" for elements).
        Element leaves also carry the structured per-column COLUMN_MAP (decoded into
        `columns`); the result-level COMPONENTS attr is empty for element results."""
        out: dict[str, dict] = {}
        path = f"{stage}/RESULTS/ENVELOPES"
        if path not in self.f:
            return out
        for fam in self.f[path]:
            fam_grp = self.f[path][fam]
            out[fam] = {}
            for name, g in _iter_envelope_leaves(fam_grp):
                d = {
                    "id": g["ID"][...], "min": g["MIN"][...], "max": g["MAX"][...],
                    "absmax": g["ABSMAX"][...], "arg_step": g["ARG_STEP"][...],
                }
                if "COMPONENTS" in g.attrs:
                    d["components"] = [c for c in _attr(g, "COMPONENTS").split(",") if c]
                if "COLUMN_MAP" in g:
                    d["columns"] = decode_columns(g["COLUMN_MAP"])
                out[fam][name] = d
        return out

    # -- MPM particles (WP-232a, contract 2) --
    def particle_stages(self) -> list[str]:
        """Stages that carry a particle group, in numeric stage-id order."""
        out = [s for s in self.stages() if f"{s}/MODEL/PARTICLES" in self.f]
        return sorted(out, key=_stage_id)

    def particle_output(self, stage: str, field: str, k: int) -> tuple[np.ndarray, np.ndarray]:
        """(ids [n], values [n x nComp]) of output ``k`` of ``field`` (232a §2.5)."""
        g = self.f[f"{stage}/RESULTS/ON_PARTICLES"]
        off = np.asarray(g["OFFSETS"][...]).reshape(-1)
        a, b = int(off[k]), int(off[k + 1])
        return np.asarray(g["ID"][a:b]), np.asarray(g[field]["DATA"][a:b])

    # -- AEM rigid blocks / interfaces (contract 2, minor 3) --
    def aem_stages(self) -> list[str]:
        """Stages that carry MODEL/AEM_BLOCKS or RESULTS/ON_AEM_BLOCKS, in numeric stage-id order."""
        out = [
            s for s in self.stages()
            if f"{s}/MODEL/AEM_BLOCKS" in self.f or f"{s}/RESULTS/ON_AEM_BLOCKS" in self.f
        ]
        return sorted(out, key=_stage_id)

    def section_assignments(self, stage: str) -> dict[str, dict]:
        out: dict[str, dict] = {}
        path = f"{stage}/MODEL/SECTION_ASSIGNMENTS"
        if path not in self.f:
            return out
        for name in self.f[path]:
            grp = self.f[path][name]
            d = {"kind": _attr(grp, "KIND"), "assignment": grp["ASSIGNMENT"][...]}
            if "FIBER_DATA" in grp:
                d["fiber_data"] = grp["FIBER_DATA"][...]
                d["fiber_materials"] = grp["FIBER_MATERIALS"][...]
            out[name] = d
        return out


# ---------------------------------------------------------------------------
# COLUMN_MAP decode (schema §7.2)
# ---------------------------------------------------------------------------


def decode_columns(cmap_grp: h5py.Group) -> list[dict]:
    """Expand COLUMN_MAP into a flat per-column list:
    [{col, gauss_id, section_tag, fiber_id, comp}].

    A block i covers MULTIPLICITY[i] consecutive items (incrementing FIBER_ID, or
    GAUSS_ID if no fiber level) each with NUM_COMP[i] components named in COMP_NAMES[i].
    """
    levels = cmap_grp["LEVELS"][...]
    # The real recorder writes these per-block scalar arrays as 2-D [k x 1]
    # (createAndWrite(vec, k, 1)); make_synthetic writes them 1-D [k]. Coerce to 1-D
    # so int(...) works under numpy 2.x for both. (LEVELS may legitimately be 2-D
    # [k x ncodes]; it is consumed via np.atleast_1d below, so leave it as-is.)
    gauss = np.asarray(cmap_grp["GAUSS_ID"][...]).reshape(-1)
    sect = np.asarray(cmap_grp["SECTION_TAG"][...]).reshape(-1)
    fiber = np.asarray(cmap_grp["FIBER_ID"][...]).reshape(-1)
    ncomp = np.asarray(cmap_grp["NUM_COMP"][...]).reshape(-1)
    mult = np.asarray(cmap_grp["MULTIPLICITY"][...]).reshape(-1)
    names = _decode_lines(_attr(cmap_grp, "COMP_NAMES"))

    cols: list[dict] = []
    col = 0
    for i in range(len(ncomp)):
        comp_names = [c for c in names[i].split(",") if c]
        has_fiber = LEVEL_FIBER in np.atleast_1d(levels[i]) if levels.ndim > 1 else (
            int(levels[i]) == LEVEL_FIBER
        )
        for m in range(int(mult[i])):
            fib = int(fiber[i]) + m if int(fiber[i]) >= 0 else -1
            gp = int(gauss[i]) + (m if (not _has_fiber(levels, i) and int(gauss[i]) >= 0) else 0)
            for c in range(int(ncomp[i])):
                cols.append(
                    {
                        "col": col,
                        "gauss_id": gp,
                        "section_tag": int(sect[i]),
                        "fiber_id": fib,
                        "comp": comp_names[c] if c < len(comp_names) else f"c{c}",
                    }
                )
                col += 1
    return cols


def _has_fiber(levels: np.ndarray, i: int) -> bool:
    row = levels[i]
    return LEVEL_FIBER in np.atleast_1d(row)


def _iter_envelope_leaves(grp, prefix: str = ""):
    """Yield (family_relative_name, leaf_group) for every envelope leaf under a
    family group. A leaf is a group that carries the MIN accumulator; element
    envelopes nest one level (ENVELOPES/ON_ELEMENTS/<display>/<bucket>) while
    node/domain envelopes are flat, so recurse through intermediate groups."""
    for name in grp:
        child = grp[name]
        if not isinstance(child, h5py.Group):
            continue
        rel = f"{prefix}{name}"
        if "MIN" in child:
            yield rel, child
        else:
            yield from _iter_envelope_leaves(child, f"{rel}/")


# ---------------------------------------------------------------------------
# Opening a .ladruno, and what a killed run keeps (schema §7b.2, WP-233 #1082)
# ---------------------------------------------------------------------------
#
# Both writers (``recorder ladruno`` since WP-233, ``mpm output`` since WP-232c) write
# the latest HDF5 format and keep the file in SWMR-write mode except while a layout
# is being written. A clean close clears the superblock's consistency flags; a killed
# run leaves them set:
#   0x05 (WRITE_ACCESS | SWMR_WRITE): killed while SWMR was armed (almost always);
#   0x01 (WRITE_ACCESS only): killed during a layout step (a stage opening, a KIND
#        rewrite, a modes snapshot, an envelope created late).
# The reader rule:
#   1. open plainly;
#   2. on "already open for write" / "truncated file": open with swmr=True (never
#      h5clear first: the stored end-of-allocation lags the data);
#   3. if that refuses and the flags are 0x01: recover a COPY (repair_copy) and open
#      the copy plainly. Only the stage being laid out may be torn.
# A reader that cannot open in SWMR-read mode (e.g. h5wasm) may apply step 3's repair
# to a copy of ANY file step 1 refuses (flags 0x05 included).

#: version-2/3 superblock (8-byte offsets): flags at 11, end-of-file address at 28,
#: lookup3 over bytes 0..43 stored at 44
_SB_SIG = b"\x89HDF\r\n\x1a\n"


class WriterBusyError(OSError):
    """A LIVE writer holds a lock on the file (schema §7b.2): the open failed with
    "unable to lock file", or (Windows) a raw read was refused. A killed process holds
    no locks, so this is never a killed file. A reader with HDF5 file locking on (the
    default) meets it for as long as the run is live (the recorder's guard lock). Wait,
    or read the live file with locking OFF (h5py ``locking=False``) and ``swmr=True``, as
    the live monitor does. Never repair or copy a file in this state."""


def _busy(e) -> bool:
    return isinstance(e, PermissionError) or "unable to lock file" in str(e)


class StageLayoutKilledError(OSError):
    """A .ladruno killed while a layout was being written (schema §7b.2, reader rule
    step 3): both the plain and the SWMR-read open refuse it. Recover a copy with
    ``repair_copy`` (or ``recover_ladruno``)."""


def lookup3(data: bytes, initval: int = 0) -> int:
    """HDF5's metadata checksum, ``H5_checksum_lookup3`` (Bob Jenkins' hashlittle)."""
    m32 = 0xFFFFFFFF

    def rot(x, k):
        return ((x << k) | (x >> (32 - k))) & m32

    n = len(data)
    a = b = c = (0xDEADBEEF + n + initval) & m32
    k = 0
    while n > 12:
        a = (a + int.from_bytes(data[k:k + 4], "little")) & m32
        b = (b + int.from_bytes(data[k + 4:k + 8], "little")) & m32
        c = (c + int.from_bytes(data[k + 8:k + 12], "little")) & m32
        a = (a - c) & m32; a ^= rot(c, 4); c = (c + b) & m32
        b = (b - a) & m32; b ^= rot(a, 6); a = (a + c) & m32
        c = (c - b) & m32; c ^= rot(b, 8); b = (b + a) & m32
        a = (a - c) & m32; a ^= rot(c, 16); c = (c + b) & m32
        b = (b - a) & m32; b ^= rot(a, 19); a = (a + c) & m32
        c = (c - b) & m32; c ^= rot(b, 4); b = (b + a) & m32
        n -= 12
        k += 12
    if n == 0:
        return c
    tail = bytes(data[k:k + n]) + b"\0" * (12 - n)
    a = (a + int.from_bytes(tail[0:4], "little")) & m32
    b = (b + int.from_bytes(tail[4:8], "little")) & m32
    c = (c + int.from_bytes(tail[8:12], "little")) & m32
    c ^= b; c = (c - rot(b, 14)) & m32
    a ^= c; a = (a - rot(c, 11)) & m32
    b ^= a; b = (b - rot(a, 25)) & m32
    c ^= b; c = (c - rot(b, 16)) & m32
    a ^= c; a = (a - rot(c, 4)) & m32
    b ^= a; b = (b - rot(a, 14)) & m32
    c ^= b; c = (c - rot(b, 24)) & m32
    return c


def set_superblock(path, flags: int | None = None, eoa: int | None = None) -> tuple[int, int]:
    """Rewrite a v2/v3 superblock's consistency flags and/or stored end-of-allocation,
    and re-checksum it. Returns the (flags, eoa) it held. Refuses any other layout."""
    with open(path, "r+b") as fh:
        sb = bytearray(fh.read(48))
        if bytes(sb[:8]) != _SB_SIG or sb[8] not in (2, 3) or sb[9] != 8:
            raise ValueError(f"{path}: not a version-2/3 superblock with 8-byte offsets")
        if lookup3(bytes(sb[:44])) != int.from_bytes(sb[44:48], "little"):
            raise ValueError(f"{path}: superblock checksum mismatch")
        old = (sb[11], int.from_bytes(sb[28:36], "little"))
        if flags is not None:
            sb[11] = flags
        if eoa is not None:
            sb[28:36] = int(eoa).to_bytes(8, "little")
        sb[44:48] = lookup3(bytes(sb[:44])).to_bytes(4, "little")
        fh.seek(0)
        fh.write(sb)
    return old


def superblock_flags(path) -> int | None:
    """The consistency flags of a v2/v3 superblock (0 after a clean close), or None
    for any other layout (a v0 superblock from a pre-WP-233 recorder)."""
    with open(path, "rb") as fh:
        sb = fh.read(12)
    return sb[11] if len(sb) == 12 and sb[:8] == _SB_SIG and sb[8] in (2, 3) else None


def open_ladruno(path) -> h5py.File:
    """Open a .ladruno read-only by the reader rule (schema §7b.2), steps 1-2.

    A live writer in a layout step holds the file's lock: raises ``WriterBusyError``
    (retry later). Step 3 (flags 0x01, both opens refuse, no lock) raises
    ``StageLayoutKilledError``; recover a copy with ``repair_copy`` /
    ``recover_ladruno``. The file itself is never repaired here. Any other refusal
    re-raises the plain open's error. No ``HDF5_USE_FILE_LOCKING=FALSE`` is needed after
    a kill (measured, Windows)."""
    try:
        return h5py.File(path, "r")
    except OSError as e:
        if _busy(e):
            raise WriterBusyError(f"{path}: a live writer holds the file (a layout step); "
                                  "open it again in a moment") from e
        if "already open for write" not in str(e) and "truncated file" not in str(e):
            raise
        plain = e
    try:
        return h5py.File(path, "r", swmr=True)
    except OSError as e:
        if _busy(e):
            raise WriterBusyError(f"{path}: a live writer holds the file (a layout step); "
                                  "open it again in a moment") from e
        try:
            flags = superblock_flags(path)
        except PermissionError as e2:
            raise WriterBusyError(f"{path}: a live writer holds the file (a layout "
                                  "step); open it again in a moment") from e2
        if "not already open for SWMR writing" not in str(e) or flags != 0x01:
            raise plain from e
        raise StageLayoutKilledError(
            f"{path}: the run was killed while a layout was being written (superblock "
            "flags hold WRITE_ACCESS only, which neither a plain nor an SWMR-read open "
            "accepts); recover a copy with repair_copy(src, dst), or for a particle file "
            "recover_particle_file(src, dst) (schema section 7b.2 / 232a section 2.5, "
            "reader rule step 3)") from e


def repair_copy(src, dst) -> None:
    """Reader rule step 3 (schema §7b.2) on a COPY; ``src`` is never modified.

    Copy ``src`` to ``dst``; set the superblock consistency flags to 0x00; set the
    stored end-of-allocation to max(stored EOA, file size); pad the copy with zeros up
    to the stored EOA when the file is shorter; re-checksum the superblock. The copy
    then opens plainly. Works for every killed file (flags 0x05 too), so a reader
    without SWMR-read support can read any killed file through it."""
    import shutil
    from pathlib import Path
    if Path(src).resolve() == Path(dst).resolve():
        raise ValueError("repair_copy repairs a copy: dst must differ from src")
    shutil.copyfile(src, dst)
    size = Path(dst).stat().st_size
    with open(dst, "rb") as fh:
        stored_eoa = int.from_bytes(fh.read(48)[28:36], "little")
    eoa = max(stored_eoa, size)
    set_superblock(dst, flags=0x00, eoa=eoa)
    if size < eoa:
        with open(dst, "ab") as fh:
            fh.write(b"\0" * (eoa - size))


def _streaming_results(stage_grp):
    """Every streaming result group of a stage: a group holding a DATA *dataset* and
    TIME / STEP (ON_NODES, ON_DOMAIN, ON_REGIONS, ON_ELEMENTS/<display>/<bucket>)."""
    res = stage_grp.get("RESULTS")
    if res is None:
        return
    for fam in ("ON_NODES", "ON_ELEMENTS", "ON_DOMAIN", "ON_REGIONS"):
        if fam not in res:
            continue
        stack = [res[fam]]
        while stack:
            g = stack.pop()
            for name in g:
                item = g[name]
                if not isinstance(item, h5py.Group):
                    continue
                cls = item.get("DATA", getclass=True)
                if cls is h5py.Dataset and "STEP" in item and "TIME" in item:
                    yield item
                elif cls is None:              # ON_ELEMENTS/<display>: descend
                    stack.append(item)         # (a modes result's DATA is a group)


def committed_steps(stage_grp) -> int | None:
    """The steps of a stage a reader may use from a KILLED file (schema §7b.2 crash
    rule): the recorder appends one row to every streaming result of a stage at each
    recorded step, so T' = min over them of min(len DATA, len TIME, len STEP); rows
    past T' are ignored. A killed file can leave them ragged (DATA, TIME and STEP are
    separate datasets, and SWMR orders only each dataset's own writes). Apply it to a
    killed file (``superblock_flags`` not 0); a closed file is read as it is. None when
    the stage has no streaming result (envelope or modes only)."""
    n = None
    for g in _streaming_results(stage_grp):
        m = min(g["DATA"].shape[0], g["TIME"].shape[0], g["STEP"].shape[0])
        n = m if n is None else min(n, m)
    return n


def stage_report(f, swmr_armed: bool | None = None) -> list[dict]:
    """Schema §7b.2 for every MODEL_STAGE of a file opened by the reader rule, in order:
    ``{"stage": name, "committed": T'}`` (``committed_steps``; None for a stage with no
    streaming result), or ``{"stage": name, "torn": True, "error": msg}`` for the LAST
    stage when it will not open or read.

    That torn last stage is accepted only after step 1 (a plain open) or step 3 (the
    repaired copy of a 0x01 file): a kill fell while the stage was being laid out, and it
    holds no committed step. A file that needed step 2 (``swmr_armed``: flags 0x05; by
    default ``f.swmr_mode``, the SWMR-read open) was killed with SWMR armed, after its last
    layout completed: there every stage, the last included, must read (as 232a §2.5 for
    the particle file). Any stage that will not open where the rule does not allow it is
    corruption: raises ``ValueError``."""
    if swmr_armed is None:
        swmr_armed = bool(getattr(f, "swmr_mode", False))
    report = []
    names = sorted((k for k in f if k.startswith("MODEL_STAGE[")), key=_stage_id)
    for i, name in enumerate(names):
        try:
            report.append({"stage": name, "committed": committed_steps(f[name])})
        except Exception as e:  # noqa: BLE001
            if swmr_armed:
                raise ValueError(f"{f.filename}: {name} will not open in a file killed with "
                                 f"SWMR armed (no layout was running): corruption ({e})") from e
            if i < len(names) - 1:
                raise ValueError(f"{f.filename}: {name} will not open but is not the last "
                                 f"stage: corruption ({e})") from e
            report.append({"stage": name, "torn": True, "error": str(e).splitlines()[0]})
    return report


def recover_ladruno(src, dst) -> list[dict]:
    """Reader rule step 3 for a recorder file: ``repair_copy(src, dst)``, then the
    ``stage_report`` of the copy."""
    flags = superblock_flags(src)
    repair_copy(src, dst)
    with h5py.File(dst, "r") as f:
        # a repaired copy of a file killed with SWMR armed (0x05, the h5wasm path) is a
        # step-2 file: no stage may be torn
        return stage_report(f, swmr_armed=(flags == 0x05))


def iter_step_slices(grp, n: int | None = None):
    """Yield (step_id:int, arr2d[nIds×nComp]) for a result/bucket group, handling
    BOTH layouts transparently:

    * chunked (schema D3, .ladruno): DATA is a single [T×nIds×nComp] dataset with
      a sibling STEP[T] axis giving each slab's commit/step id;
    * legacy (frozen .mpco): DATA is a group of per-step STEP_<k> datasets, each
      carrying a scalar STEP attribute.

    This lets every reader/checker diff a chunked .ladruno against a per-step
    .mpco with one code path.

    Chunked layout: yields at most ``n`` steps (the stage's ``committed_steps``), and
    never past the shortest of DATA / STEP / TIME (schema §7b.2 crash rule)."""
    data = grp["DATA"]
    if isinstance(data, h5py.Dataset):
        full = np.asarray(data[...])
        steps = (np.asarray(grp["STEP"][...]).reshape(-1) if "STEP" in grp
                 else np.arange(full.shape[0]))
        T = min(full.shape[0], steps.shape[0])
        if "TIME" in grp:
            T = min(T, grp["TIME"].shape[0])
        if n is not None:
            T = min(T, n)
        for t in range(T):
            yield int(steps[t]), np.atleast_2d(full[t])
    else:
        for sname in data:
            ds = data[sname]
            yield int(_attr(ds, "STEP")), np.atleast_2d(ds[...])


def _check_data_shape(grp, n_rows: int, n_cols: int, err, ctx: str) -> None:
    """Validate the DATA payload shape for both layouts."""
    data = grp["DATA"]
    if isinstance(data, h5py.Dataset):
        if data.ndim != 3 or tuple(data.shape[1:]) != (n_rows, n_cols):
            err(f"{ctx}: DATA {data.shape} != (T, {n_rows}, {n_cols})")
        T = data.shape[0]
        for ax in ("STEP", "TIME"):
            if ax in grp and np.asarray(grp[ax][...]).reshape(-1).shape[0] != T:
                err(f"{ctx}: {ax} length != T={T}")
    else:
        for sn in data:
            item = data[sn]
            if isinstance(item, h5py.Group):
                # modal layout (modesOfVibration): DATA/STEP_<step>/MODE_<k>, each
                # MODE_<k> a [n_rows x n_cols] eigenvector dataset (mirrors frozen MPCO).
                for mn in item:
                    md = item[mn]
                    if isinstance(md, h5py.Dataset) and md.shape != (n_rows, n_cols):
                        err(f"{ctx}/{sn}/{mn}: {md.shape} != ({n_rows}, {n_cols})")
            elif item.shape != (n_rows, n_cols):
                err(f"{ctx}/{sn}: {item.shape} != ({n_rows}, {n_cols})")


# ---------------------------------------------------------------------------
# Canonical normalizers (for the L1 parity diff)
# ---------------------------------------------------------------------------


def normalize_nodal(reader: LadrunoReader, stage: str) -> dict[tuple, float]:
    """{(node_tag, component_name, step): value} over all ON_NODES results."""
    out: dict[tuple, float] = {}
    base_path = f"{stage}/RESULTS/ON_NODES"
    if base_path not in reader.f:
        return out
    base = reader.f[base_path]
    for rname in base:
        grp = base[rname]
        ids = np.asarray(grp["ID"][...]).reshape(-1)
        comps = [c for c in _attr(grp, "COMPONENTS").split(",") if c]
        for k, arr in iter_step_slices(grp, reader.committed_steps(stage)):
            for r, tag in enumerate(ids):
                for c, cn in enumerate(comps):
                    out[(int(tag), f"{rname}:{cn}", k)] = float(arr[r, c])
    return out


def normalize_element(reader: LadrunoReader, stage: str) -> dict[tuple, float]:
    """{(elem_tag, gauss_id, section_tag, fiber_id, component, step): value}."""
    out: dict[tuple, float] = {}
    base_path = f"{stage}/RESULTS/ON_ELEMENTS"
    if base_path not in reader.f:
        return out
    base = reader.f[base_path]
    for rname in base:
        rgrp = base[rname]
        for bname in rgrp:
            bucket = rgrp[bname]
            if "COLUMN_MAP" not in bucket:  # e.g. LOCAL_AXES time series -> skip here
                continue
            cols = decode_columns(bucket["COLUMN_MAP"])
            ids = np.asarray(bucket["ID"][...]).reshape(-1)
            for k, arr in iter_step_slices(bucket, reader.committed_steps(stage)):
                for r, tag in enumerate(ids):
                    for cd in cols:
                        out[
                            (
                                int(tag),
                                cd["gauss_id"],
                                cd["section_tag"],
                                cd["fiber_id"],
                                f"{rname}:{cd['comp']}",
                                k,
                            )
                        ] = float(arr[r, cd["col"]])
    return out


# ---------------------------------------------------------------------------
# Validator (L2) -- the executable spec
# ---------------------------------------------------------------------------


def validate(path: str) -> list[str]:
    """Return a list of schema-v1 violations. Empty list == conformant file."""
    problems: list[str] = []

    def err(msg: str) -> None:
        problems.append(msg)

    with LadrunoReader(path) as r:
        # WP-233: the validator checks CLOSED files. A killed run's file opens (the
        # reader rule) and reads by the crash rule, but it is not conformant.
        if r.killed:
            err("FILE-KILLED: the superblock consistency flags are set (the writer was "
                "killed, not closed); read it by the crash rule (schema §7b.2), do not "
                "validate it")
        info = r.info()
        if info.get("GENERATOR") != GENERATOR:
            err(f"INFO/GENERATOR must be {GENERATOR!r}, got {info.get('GENERATOR')!r}")
        if int(info.get("FORMAT_VERSION", -1)) != FORMAT_VERSION:
            err(f"INFO/FORMAT_VERSION must be {FORMAT_VERSION}, got {info.get('FORMAT_VERSION')}")
        ndim = int(info.get("SPATIAL_DIM", 0))
        if ndim not in (1, 2, 3):
            err(f"INFO/SPATIAL_DIM must be 1|2|3, got {ndim}")

        # Partition manifest (parallel output). Only present/meaningful when this is
        # one ".part-N.ladruno" of a partitioned set; PARTITION_ID must index into
        # the 0-based-contiguous NUM_PARTITIONS the apeGmsh stitcher globs for.
        if int(info.get("PARTITIONED", 0)):
            pid = int(info.get("PARTITION_ID", -1))
            nparts = int(info.get("NUM_PARTITIONS", 0))
            if not (0 <= pid < nparts):
                err(f"INFO: PARTITION_ID {pid} not in [0, NUM_PARTITIONS={nparts})")

        stages = r.stages()
        if not stages:
            err("no MODEL_STAGE[*] group present")

        for stage in stages:
            sa = r.stage_attrs(stage)
            if sa.get("KIND") not in ("transient", "static", "eigen"):
                err(f"{stage}: KIND must be transient|static|eigen, got {sa.get('KIND')!r}")

            nid, ncoord = r.nodes(stage)
            if ncoord.shape[0] != nid.shape[0]:
                err(f"{stage}: NODES COORDINATES rows {ncoord.shape[0]} != ID {nid.shape[0]}")
            if ncoord.ndim != 2 or ncoord.shape[1] != ndim:
                err(f"{stage}: NODES COORDINATES must be [n x {ndim}], got {ncoord.shape}")

            # element groups: BASIS + QUADRATURE invariants
            groups = r.element_groups(stage)
            for name, g in groups.items():
                if g["layout"] == "csr":
                    # §3.4: OFFSETS [nElem+1] starts at 0, never decreases, ends at
                    # len(NODES); NUM_CTRL=-1; no basis-dependent data (QUADRATURE /
                    # GLOBAL_GP_COORDS / CTRL_WEIGHT) since the node count varies.
                    off, nel = g["offsets"], g["ids"].shape[0]
                    if off.shape[0] != nel + 1:
                        err(f"{stage}/{name}: CONNECTIVITY_OFFSETS len {off.shape[0]} != nElem+1 ({nel + 1})")
                    elif nel and (off[0] != 0 or np.any(np.diff(off) < 0)
                                  or off[-1] != g["nodes"].shape[0]):
                        err(f"{stage}/{name}: CONNECTIVITY_OFFSETS not 0..len(NODES) non-decreasing")
                    if g["num_ctrl"] != -1:
                        err(f"{stage}/{name}: CSR group needs NUM_CTRL=-1, got {g['num_ctrl']}")
                    if "global_gp_coords" in g or g["rational"]:
                        err(f"{stage}/{name}: CSR group carries GLOBAL_GP_COORDS/RATIONAL")
                    continue
                if g["connectivity"].shape[1] != 1 + g["num_ctrl"]:
                    err(f"{stage}/{name}: CONNECTIVITY cols {g['connectivity'].shape[1]} "
                        f"!= 1+NUM_CTRL ({1 + g['num_ctrl']})")
                if g["gp_param"] is None:
                    # QUADRATURE-tolerant (schema-v1 decision): an untabulated rule
                    # legitimately emits no QUADRATURE. Warn (stderr), do not fail.
                    print(f"WARN {stage}/{name}: no QUADRATURE group (untabulated "
                          f"rule); skipping GP checks", file=sys.stderr)
                else:
                    # NDIR is authoritative for the parametric dim (D4), NOT len(ORDER)
                    # -- simplices have ndir 2/3 while ORDER stays total-degree.
                    ndir = g["ndir"]
                    if g["gp_param"].shape != (g["num_gp"], ndir):
                        err(f"{stage}/{name}: GP_PARAM {g['gp_param'].shape} != "
                            f"(NUM_GP={g['num_gp']}, NDIR={ndir})")
                    if g["param_domain"] == "bary" and ndir not in (2, 3):
                        err(f"{stage}/{name}: bary PARAM_DOMAIN needs NDIR in (2,3), got {ndir}")
                    if g["gp_weight"] is not None and g["gp_weight"].shape[0] != g["num_gp"]:
                        err(f"{stage}/{name}: GP_WEIGHT len {g['gp_weight'].shape[0]} != NUM_GP")
                    # GLOBAL_GP_COORDS (D2) optional; if present, [nElem x NUM_GP*ndim].
                    if "global_gp_coords" in g:
                        nelem = g["connectivity"].shape[0]
                        want = (nelem, g["num_gp"] * ndim)
                        if g["global_gp_coords"].shape != want:
                            err(f"{stage}/{name}: GLOBAL_GP_COORDS {g['global_gp_coords'].shape}"
                                f" != (nElem, NUM_GP*ndim)={want}")
                if g["topology"] not in (
                    "line", "tri", "quad", "tet", "hex", "wedge", "pyramid", "custom"
                ):
                    err(f"{stage}/{name}: unknown TOPOLOGY {g['topology']!r}")
                if g["rational"]:
                    if "ctrl_weight" not in g:
                        err(f"{stage}/{name}: RATIONAL=1 but no CTRL_WEIGHT")
                    elif g["ctrl_weight"].shape != (
                        g["connectivity"].shape[0], g["num_ctrl"]
                    ):
                        err(f"{stage}/{name}: CTRL_WEIGHT {g['ctrl_weight'].shape} != "
                            f"(nElem, NUM_CTRL)")

            # local axes alignment
            for name, la in r.local_axes(stage).items():
                if la["frame"].shape != (la["id"].shape[0], 4):
                    err(f"{stage}/LOCAL_AXES/{name}: FRAME {la['frame'].shape} != (nE, 4)")

            # section assignments
            for name, s in r.section_assignments(stage).items():
                if s["kind"] not in ("fiber", "resultant"):
                    err(f"{stage}/SECTION_ASSIGNMENTS/{name}: KIND must be fiber|resultant")
                if s["kind"] == "fiber":
                    if "fiber_data" not in s:
                        err(f"{stage}/SECTION_ASSIGNMENTS/{name}: fiber kind needs FIBER_DATA")
                    elif s["fiber_data"].shape[0] != s["fiber_materials"].shape[0]:
                        err(f"{stage}/SECTION_ASSIGNMENTS/{name}: FIBER_DATA rows != "
                            f"FIBER_MATERIALS")

            _validate_element_results(r, stage, err)
            _validate_element_active(r, stage, info, err)
            _validate_conversions(r, stage, info, err)
            _validate_nodal_results(r, stage, err)
            _validate_envelopes(r, stage, err)
            _validate_partition_reduction(r, stage, err, bool(int(info.get("PARTITIONED", 0))))

        _validate_particles(r, info, ndim, err)
        _validate_aem(r, info, ndim, err)

    return problems


PARTITION_REDUCTIONS = ("NONE", "SUM", "UNSUPPORTED")


def _validate_partition_reduction(r: LadrunoReader, stage: str, err, partitioned: bool) -> None:
    """PARTITION_REDUCTION (WP-126, schema §7.1): how a reader combines a result across
    partition files. Optional (files written before WP-126 lack it); when present it must
    be NONE|SUM|UNSUPPORTED. In a PARTITIONED file an envelope group must be NONE: the
    recorder refuses to envelope a partial, because a per-partition extreme cannot be
    recombined."""
    path = f"{stage}/RESULTS"
    if path not in r.f:
        return

    def visit(name, obj):
        if not hasattr(obj, "attrs") or "PARTITION_REDUCTION" not in obj.attrs:
            return
        val = _attr(obj, "PARTITION_REDUCTION")
        ctx = f"{path}/{name}"
        if val not in PARTITION_REDUCTIONS:
            err(f"{ctx}: PARTITION_REDUCTION {val!r} not in {PARTITION_REDUCTIONS}")
        elif partitioned and name.startswith("ENVELOPES/") and val != "NONE":
            err(f"{ctx}: envelope of a {val} result in a partitioned file "
                f"(a per-partition extreme of a partial is unrecoverable)")

    r.f[path].visititems(visit)


def _validate_envelopes(r: LadrunoReader, stage: str, err) -> None:
    """ENVELOPES/<family>/<name>/{ID,MIN,MAX,ABSMAX,ARG_STEP} (ADR D7): the four
    accumulators are [nIds x nComp], and componentwise MIN<=MAX with
    ABSMAX==max(|MIN|,|MAX|) (the abs-extreme over time equals the larger magnitude
    of the running min/max)."""
    path = f"{stage}/RESULTS/ENVELOPES"
    if path not in r.f:
        return
    for fam in r.f[path]:
        for name, g in _iter_envelope_leaves(r.f[path][fam]):
            ctx = f"{stage}/ENVELOPES/{fam}/{name}"
            missing = [d for d in ("ID", "MIN", "MAX", "ABSMAX", "ARG_STEP") if d not in g]
            if missing:
                err(f"{ctx}: missing {missing}")
                continue
            n = g["ID"].shape[0]
            mn, mx, am = g["MIN"][...], g["MAX"][...], g["ABSMAX"][...]
            for dname, arr in (("MIN", mn), ("MAX", mx), ("ABSMAX", am),
                               ("ARG_STEP", g["ARG_STEP"][...])):
                if arr.ndim != 2 or arr.shape[0] != n:
                    err(f"{ctx}/{dname}: shape {arr.shape} rows != nIds {n}")
            if mn.shape == mx.shape == am.shape:
                if np.any(mn > mx + 1e-12):
                    err(f"{ctx}: MIN > MAX somewhere")
                if not np.allclose(am, np.maximum(np.abs(mn), np.abs(mx)), atol=1e-9):
                    err(f"{ctx}: ABSMAX != max(|MIN|,|MAX|)")
            # self-describing component names (finding (h)): if present, COMPONENTS
            # count must equal the number of columns (nComp).
            if "COMPONENTS" in g.attrs and mn.ndim == 2:
                comps = [c for c in _attr(g, "COMPONENTS").split(",") if c]
                if comps and len(comps) != mn.shape[1]:
                    err(f"{ctx}: COMPONENTS count {len(comps)} != nComp {mn.shape[1]}")
            # Element envelopes carry the structured per-column COLUMN_MAP (the
            # authoritative gauss/section/fiber column map, since COMPONENTS is empty
            # for element results). Validate it the same way the time-series
            # ON_ELEMENTS path is validated, and that it spans every column.
            if "COLUMN_MAP" in g and mn.ndim == 2:
                _validate_column_map(g["COLUMN_MAP"], mn.shape[1], ctx, err)


# ---------------------------------------------------------------------------
# Round-trip ORACLE (D5) -- the write-time geometry self-check
# ---------------------------------------------------------------------------


def round_trip_oracle(path: str, tol: float = 1e-12) -> list[str]:
    """Mandatory write->read->reconstruct geometry check (schema-v1 D5).

    For every element group that carries BOTH a GP_PARAM table and the static
    ``GLOBAL_GP_COORDS`` (the belt-and-suspenders D2 dataset), independently
    reconstruct ``x(GP_PARAM[k]) = sum_i N_i(xi_k) X_i`` from the file's own
    MODEL/NODES + CONNECTIVITY using ``ladruno_basis.shape_functions`` and compare
    to ``GLOBAL_GP_COORDS[k]`` (<= ``tol``). This catches GP-ordering and basis
    bugs *at write time*: if the recorder's C++ ``computeGlobalGP`` and this
    independent Python basis disagree, one is wrong.

    Groups with no GLOBAL_GP_COORDS or no QUADRATURE are skipped (nothing to
    cross-check); a topology the oracle basis does not cover (e.g. a custom-rule
    bernstein/IGA element whose own gate validates it) is warned and skipped, not
    failed. Returns a list of problems; empty == oracle-clean.
    """
    problems: list[str] = []
    with LadrunoReader(path) as r:
        ndim = int(r.info().get("SPATIAL_DIM", 0))
        for stage in r.stages():
            nid, ncoord = r.nodes(stage)
            nid = np.asarray(nid).reshape(-1)
            coord_of = {int(t): np.asarray(ncoord[i], dtype=float) for i, t in enumerate(nid)}
            for name, g in r.element_groups(stage).items():
                if (g.get("global_gp_coords") is None or g["gp_param"] is None
                        or g["layout"] == "csr"):
                    continue
                topo = g["topology"]
                conn = g["connectivity"]
                num_gp = g["num_gp"]
                nelem = conn.shape[0]
                num_nodes = conn.shape[1] - 1
                ggp = np.asarray(g["global_gp_coords"], dtype=float)
                if ggp.size != nelem * num_gp * ndim:
                    problems.append(
                        f"{stage}/{name}: GLOBAL_GP_COORDS size {ggp.size} != "
                        f"nElem*NUM_GP*ndim ({nelem}*{num_gp}*{ndim})")
                    continue
                ggp3 = ggp.reshape(nelem, num_gp, ndim)
                max_err = 0.0
                try:
                    for e in range(nelem):
                        X = np.array([coord_of[int(t)][:ndim] for t in conn[e, 1:]])
                        for k in range(num_gp):
                            N = ladruno_basis.shape_functions(topo, num_nodes, g["gp_param"][k])
                            x_rec = N @ X
                            max_err = max(max_err, float(np.max(np.abs(x_rec - ggp3[e, k]))))
                except ValueError as exc:
                    print(f"WARN {stage}/{name}: oracle skipped ({exc})", file=sys.stderr)
                    continue
                if max_err > tol:
                    problems.append(
                        f"{stage}/{name}: round-trip x(GP_PARAM) vs GLOBAL_GP_COORDS "
                        f"max_err={max_err:.3e} > tol {tol:.0e}")
    return problems


def _validate_nodal_results(r: LadrunoReader, stage: str, err) -> None:
    path = f"{stage}/RESULTS/ON_NODES"
    if path not in r.f:
        return
    for rname in r.f[path]:
        grp = r.f[path][rname]
        ids = grp["ID"][...]
        ncomp = len([c for c in _attr(grp, "COMPONENTS").split(",") if c])
        _check_data_shape(grp, ids.shape[0], ncomp, err, f"{stage}/ON_NODES/{rname}")


def _validate_column_map(cm, num_cols: int, ctx: str, err) -> None:
    """Validate a COLUMN_MAP group (schema §7.2), shared by the time-series
    ON_ELEMENTS path and the element ENVELOPES path: every per-block array has the
    same length k, COMP_NAMES carries k lines, and sum(MULTIPLICITY*NUM_COMP) spans
    exactly num_cols (the result's flat column count)."""
    mult = cm["MULTIPLICITY"][...]
    ncomp = cm["NUM_COMP"][...]
    k = len(ncomp)
    for arr_name in ("LEVELS", "GAUSS_ID", "SECTION_TAG", "FIBER_ID", "MULTIPLICITY"):
        if len(cm[arr_name][...]) != k:
            err(f"{ctx}: COLUMN_MAP/{arr_name} len != {k}")
    if len(_decode_lines(_attr(cm, "COMP_NAMES"))) != k:
        err(f"{ctx}: COMP_NAMES lines != {k} blocks")
    expect = int(np.sum(mult * ncomp))
    if expect != num_cols:
        err(f"{ctx}: NUM_COLUMNS {num_cols} != sum(MULT*NUM_COMP) {expect}")


def _validate_element_results(r: LadrunoReader, stage: str, err) -> None:
    path = f"{stage}/RESULTS/ON_ELEMENTS"
    if path not in r.f:
        return
    for rname in r.f[path]:
        if rname == "ACTIVE":
            continue
        rgrp = r.f[path][rname]
        if not isinstance(rgrp, h5py.Group):
            continue
        for bname in rgrp:
            bucket = rgrp[bname]
            if not isinstance(bucket, h5py.Group) or "COLUMN_MAP" not in bucket:
                continue
            num_cols = int(_attr(bucket, "NUM_COLUMNS"))
            ctx = f"{stage}/ON_ELEMENTS/{rname}/{bname}"
            _validate_column_map(bucket["COLUMN_MAP"], num_cols, ctx, err)
            ids = bucket["ID"][...]
            _check_data_shape(bucket, ids.shape[0], num_cols, err,
                              f"{stage}/ON_ELEMENTS/{rname}/{bname}")
            if "SECTION_MAP" in bucket:
                # SECTION_MAP is [nElem x NUM_GP]; resolve NUM_GP from the model group
                sm = bucket["SECTION_MAP"][...]
                if sm.shape[0] != ids.shape[0]:
                    err(f"{stage}/ON_ELEMENTS/{rname}/{bname}: SECTION_MAP rows "
                        f"{sm.shape[0]} != nElem {ids.shape[0]}")


# ---------------------------------------------------------------------------
# MPM particle group (WP-232a, contract 2) -- FORMAT_MINOR_VERSION 2
# ---------------------------------------------------------------------------
# The rules are Ladruno_implementation/232a_mpm_contracts.md §2; every message starts
# with the rule's code (C2-...), so a test can name the rule it expects to fire.

H5Z_ALLOWED_FILTERS = {1: "deflate", 2: "shuffle", 3: "fletcher32"}  # H5Z_FILTER_* ids

PARTICLE_INDEX = ("STEP", "TIME", "OFFSETS", "ID")
# WP-309 (C2-GLOB): the particle stage's ON_DOMAIN series -> (COMPONENTS for ndm 2 / 3, or
# None for gridvelForce's per-gridvel labels; DIMENSION; DATA_TYPE). Each equals an engine
# query at the output (309 §2).
_XYZ = ("x", "y", "z")
PARTICLE_GLOBAL_SERIES = {
    "kineticEnergy": (lambda nd: ["KE"], "F*L", 0),
    "momentum": (lambda nd: [f"P{a}" for a in _XYZ[:nd]], "F*t", 1),
    "maxSpeed": (lambda nd: ["vmax"], "L/t", 0),
    "gridvelForce": (None, "F", 1),
    "contactCounts": (lambda nd: ["nRows", "accepted", "nPair", "nApproach", "nStick",
                                  "nZeroNormal", "nRefused", "nSteps", "nApproach2",
                                  "nGapOpen"], "", 0),
    "contactImpulse": (lambda nd: ["Jn", "Jt", "JnCum", "JtCum"], "F*t", 0),
    "contactWork": (lambda nd: ["W", "WCum"], "F*L", 0),
}
PARTICLE_GLOBALS_ALWAYS = ("kineticEnergy", "momentum", "maxSpeed")
PARTICLE_GLOBALS_CONTACT = ("contactCounts", "contactImpulse", "contactWork")
PARTICLE_FIELD_NAME = re.compile(r"^(?:[A-Z][A-Z0-9_]*|STATE_[A-Za-z0-9_]+)$")
UUID4 = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")
MAX_SAFE_ID = 2**53 - 1

#: reserved field -> (COMPONENTS for ndm 2, COMPONENTS for ndm 3)  (232a §2.6)
PARTICLE_FIELDS = {
    "POSITION": ("x,y", "x,y,z"),
    "VELOCITY": ("Vx,Vy", "Vx,Vy,Vz"),
    "ACCELERATION": ("Ax,Ay", "Ax,Ay,Az"),
    "STRESS": ("sigma11,sigma22,sigma12",
               "sigma11,sigma22,sigma33,sigma12,sigma23,sigma13"),
    "STRESS33": ("sigma33", None),          # plane strain only; in 3D it is in STRESS
    "STRAIN": ("eps11,eps22,gamma12", "eps11,eps22,eps33,gamma12,gamma23,gamma13"),
    "VOLUME": ("V", "V"),
    "GIMP_HALF_LENGTH": ("lx,ly", "lx,ly,lz"),
    "DEFORMATION_GRADIENT": ("F11,F12,F21,F22", "F11,F12,F13,F21,F22,F23,F31,F32,F33"),
    "PORE_PRESSURE": ("p", "p"),   # WP-232l (P12): additive, compression positive
}
FIELD_ATTRS = ("DISPLAY_NAME", "COMPONENTS", "TYPE", "DATA_TYPE", "PARTITION_REDUCTION")
#: MODE -> the stage KIND it runs under (232a §2.3)
MODE_KIND = {"explicit": "transient", "implicit": "transient", "quasi-static": "static"}
#: the empty FE skeleton of a particle-only stage, as LadrunoRecorder writes it (WP-165 MP-8)
EMPTY_RESULT_GROUPS = ("ON_NODES", "ON_ELEMENTS", "ON_DOMAIN", "ON_REGIONS")


def int_attr_ok(obj, name: str, width: int = 4) -> bool:
    """An integer attribute of the stated width (int32 unless the contract says int64)."""
    v = np.asarray(obj.attrs[name])
    return v.dtype.kind in "iu" and v.dtype.itemsize == width and v.size >= 1


def _stage_id(name: str) -> int:
    """MODEL_STAGE[<id>] -> id (stages sort numerically, schema §2a)."""
    return int(name[name.index("[") + 1:name.index("]")])


def _dtype_is(ds, *want: str) -> bool:
    return any(ds.dtype == np.dtype(w) for w in want)


def filters_of(ds) -> list[int]:
    """HDF5 filter ids on a dataset's creation plist (empty for contiguous)."""
    dcpl = ds.id.get_create_plist()
    return [dcpl.get_filter(i)[0] for i in range(dcpl.get_nfilters())]


def check_filters(ds, ctx: str, err, code: str) -> None:
    """Only shuffle / deflate / fletcher32: what h5wasm and the fork's HDF5 both read."""
    bad = [f for f in filters_of(ds) if f not in H5Z_ALLOWED_FILTERS]
    if bad:
        err(f"{code}: {ctx}: filters {bad} outside shuffle/deflate/fletcher32")


def str_dataset(ds) -> list[str]:
    """A string dataset, fixed- or variable-length, as a list of str."""
    return [str(x) for x in ds.asstr()[...].reshape(-1)]


def _validate_particles(r: LadrunoReader, info: dict, ndim: int, err) -> None:
    for stage in r.stages():
        has_model = f"{stage}/MODEL/PARTICLES" in r.f
        has_res = f"{stage}/RESULTS/ON_PARTICLES" in r.f
        if has_model != has_res:
            err(f"C2-PAIR: {stage}: MODEL/PARTICLES and RESULTS/ON_PARTICLES must come together")
    stages = [s for s in r.particle_stages() if f"{s}/RESULTS/ON_PARTICLES" in r.f]
    if not stages:
        return
    minor = int(info.get("FORMAT_MINOR_VERSION", 0))
    if minor < FORMAT_MINOR_VERSION_PARTICLES:
        err(f"C2-MINOR: INFO/FORMAT_MINOR_VERSION is {minor}; a file with a particle "
            f"group needs >= {FORMAT_MINOR_VERSION_PARTICLES}")
    if int(info.get("PARTITIONED", 0)):
        err("C2-PART: a partitioned part file carries a particle group (serial only)")
    if ndim not in (2, 3):
        err(f"C2-NDM: INFO/SPATIAL_DIM {ndim} must be 2 or 3 for particles")
        return
    removed: set[int] = set()      # ids that left the epoch: never seen again (C2-REUSE)
    alive: set[int] = set()
    epoch = None
    for stage in stages:
        sg = r.f[stage]
        if "PARTICLE_EPOCH" not in sg.attrs or not int_attr_ok(sg, "PARTICLE_EPOCH"):
            err(f"C2-EPOCH: {stage}: PARTICLE_EPOCH (int32) missing")
            ep = epoch if epoch is not None else 0
        else:
            ep = int(_attr(sg, "PARTICLE_EPOCH"))
            if ep < 0 or (epoch is not None and ep < epoch):
                err(f"C2-EPOCH: {stage}: PARTICLE_EPOCH {ep} is negative or decreases")
        if ep != epoch:            # `mpm reset` starts a new epoch: the id rules restart
            alive, removed = set(), set()
        epoch = ep
        alive, removed = _validate_particle_stage(r, stage, ndim, err, alive, removed, minor)


def _validate_particle_model(r, stage, ndim, err):
    """MODEL/PARTICLES: attributes, GRID, BODIES, registry. Returns (grid lo, hi, ids)."""
    mp = r.f[f"{stage}/MODEL/PARTICLES"]
    ctx = f"{stage}/MODEL/PARTICLES"
    a = {k: _attr(mp, k) for k in mp.attrs}

    sid = a.get("SOURCE_SET_ID")     # optional: absent when no contract-1 file was loaded
    if sid is not None and (not isinstance(sid, str) or not UUID4.match(sid)):
        err(f"C2-SRC: {ctx}: SOURCE_SET_ID {sid!r} is not a canonical uuid4")
    if "SOURCE_SET_IDS" in a:
        try:
            ok = isinstance(json.loads(a["SOURCE_SET_IDS"]), list)
        except (TypeError, ValueError):
            ok = False
        if not ok:
            err(f"C2-SRC: {ctx}: SOURCE_SET_IDS is not a JSON array")
    if "PATTERN_TAG" not in a or not int_attr_ok(mp, "PATTERN_TAG"):
        err(f"C2-PATTERN: {ctx}: PATTERN_TAG (int32) missing")
    if a.get("MODE") not in MODE_KIND:
        err(f"C2-MODE: {ctx}: MODE {a.get('MODE')!r} not explicit|implicit|quasi-static")
    else:
        kind = r.stage_attrs(stage).get("KIND")
        if kind in ("transient", "static") and MODE_KIND[a["MODE"]] != kind:
            err(f"C2-MODEKIND: {ctx}: MODE {a['MODE']} runs under KIND "
                f"{MODE_KIND[a['MODE']]}, the stage says {kind}")
    thk = a.get("PLANE_STRAIN_THICKNESS")
    if ndim == 2 and (thk is None or not np.isfinite(thk) or thk <= 0):
        err(f"C2-THK: {ctx}: PLANE_STRAIN_THICKNESS must be > 0 when SPATIAL_DIM = 2")
    if ndim == 3 and thk is not None:
        err(f"C2-THK: {ctx}: PLANE_STRAIN_THICKNESS present in 3D")
    for u in ("UNIT_LENGTH", "UNIT_FORCE", "UNIT_TIME"):
        if not isinstance(a.get(u), str) or not a[u]:
            err(f"C2-UNIT: {ctx}: {u} missing or empty")

    lo = hi = None
    if "GRID" not in mp:
        err(f"C2-GRID: {ctx}: GRID group missing")
    else:
        lo, hi = check_grid(mp["GRID"], ndim, f"{ctx}/GRID", err, "C2-GRID", bases=C2_BASES)

    body_ids: set[int] = set()
    if "BODIES" not in mp or "ID" not in mp["BODIES"] or "NAME" not in mp["BODIES"]:
        err(f"C2-BODY: {ctx}: BODIES/ID and BODIES/NAME are required")
    else:
        body_ids = check_bodies(mp["BODIES"], f"{ctx}/BODIES", err, "C2-BODY")

    reg_ids = np.zeros(0, dtype=np.int64)
    want = {"ID": "<i8", "BODY_ID": "<i4", "MATERIAL_TAG": "<i4", "MASS": "<f8"}
    missing = [k for k in want if k not in mp]
    if missing:
        err(f"C2-REG: {ctx}: registry datasets missing {missing}")
        return lo, hi, reg_ids
    for k, dt in want.items():
        if not _dtype_is(mp[k], dt):
            err(f"C2-REG: {ctx}/{k} dtype {mp[k].dtype} != {np.dtype(dt)}")
    shapes = {mp[k].shape for k in want}
    if len(shapes) != 1 or len(next(iter(shapes))) != 1:
        err(f"C2-REG: {ctx}: registry datasets must be 1-D and of one length")
        return lo, hi, reg_ids
    reg_ids = np.asarray(mp["ID"][...])
    if np.any(np.diff(reg_ids) <= 0):
        err(f"C2-REG: {ctx}/ID not strictly increasing")
    if reg_ids.size and (reg_ids.min() < 0 or reg_ids.max() > MAX_SAFE_ID):
        err(f"C2-REG: {ctx}/ID outside [0, 2^53-1]")
    if body_ids and not set(np.asarray(mp["BODY_ID"][...]).tolist()) <= body_ids:
        err(f"C2-REG: {ctx}/BODY_ID names a body not in BODIES/ID")
    if np.any(np.asarray(mp["MATERIAL_TAG"][...]) <= 0):
        err(f"C2-REG: {ctx}/MATERIAL_TAG must be > 0")
    m = np.asarray(mp["MASS"][...])
    if np.any(~np.isfinite(m)) or np.any(m <= 0):
        err(f"C2-REG: {ctx}/MASS must be finite and > 0")
    return lo, hi, reg_ids


# The allowed GRID/BASIS values per contract (WP-232i, 232a_mpm_contracts.md):
# Contract 1 is unchanged (K2: a new value would be a FORMAT_VERSION bump);
# Contract 2's C2-GRID was amended to add the B-spline bases, with no minor bump.
C1_BASES = ("gimp", "linear")
C2_BASES = ("gimp", "linear", "bspline2", "bspline3")


def check_grid(g, ndim: int, ctx: str, err, code: str, basis_code: str | None = None,
               bases: tuple = C1_BASES):
    """GRID attributes (contract 1 §1.2 == contract 2 §2.4). Returns the box (lo, hi)."""
    lo = hi = None
    try:
        org = np.atleast_1d(np.asarray(_attr(g, "ORIGIN"), dtype=float))
        h = np.atleast_1d(np.asarray(_attr(g, "CELL_SIZE"), dtype=float))
        nc = np.atleast_1d(np.asarray(_attr(g, "NUM_CELLS")))
    except KeyError as exc:
        err(f"{code}: {ctx}: missing attribute {exc}")
        org = h = nc = None
    if org is not None:
        if not (org.shape == h.shape == nc.shape == (ndim,)):
            err(f"{code}: {ctx}: ORIGIN/CELL_SIZE/NUM_CELLS must each be [{ndim}]")
        elif nc.dtype.kind not in "iu":
            err(f"{code}: {ctx}: NUM_CELLS must be integer")
        elif not np.all(np.isfinite(org)) or not np.all(np.isfinite(h)) or np.any(h <= 0) \
                or np.any(nc < 1):
            err(f"{code}: {ctx}: non-finite origin, CELL_SIZE <= 0 or NUM_CELLS < 1")
        else:
            lo, hi = org, org + nc * h
    if "BASIS" not in g.attrs or _attr(g, "BASIS") not in bases:
        err(f"{basis_code or code}: {ctx}: BASIS must be {'|'.join(bases)}")
    return lo, hi


def check_bodies(bg, ctx: str, err, code: str) -> set[int]:
    """BODIES/{ID int32, NAME str}: one length >= 1, unique ids, unique non-empty names."""
    bid = bg["ID"]
    names = str_dataset(bg["NAME"])
    if not _dtype_is(bid, "<i4"):
        err(f"{code}: {ctx}/ID dtype {bid.dtype} != int32")
    vals = np.asarray(bid[...]).reshape(-1)
    if len(vals) != len(names) or len(vals) < 1:
        err(f"{code}: {ctx}: ID and NAME lengths differ or are empty")
    if (len(set(vals.tolist())) != len(vals) or len(set(names)) != len(names)
            or "" in names or np.any(vals < 0)):
        err(f"{code}: {ctx}: ids (>= 0) and names must be unique, names non-empty")
    return set(vals.tolist())


def _validate_particle_stage(r, stage, ndim, err, alive, removed,
                             minor=FORMAT_MINOR_VERSION_PARTICLES):
    kind = r.stage_attrs(stage).get("KIND")
    if kind not in ("transient", "static"):
        err(f"C2-KIND: {stage}: KIND {kind!r} must be transient|static for particles")
    lo, hi, reg_ids = _validate_particle_model(r, stage, ndim, err)
    globals_ok = minor >= FORMAT_MINOR_VERSION_MPM_GLOBALS
    _validate_particle_only_stage(r, stage, ndim, err, globals_ok)

    op = r.f[f"{stage}/RESULTS/ON_PARTICLES"]
    octx = f"{stage}/RESULTS/ON_PARTICLES"
    if "PARTITION_REDUCTION" not in op.attrs or _attr(op, "PARTITION_REDUCTION") != "NONE":
        err(f"C2-RED: {octx}: PARTITION_REDUCTION must be NONE")
    miss = [k for k in PARTICLE_INDEX if k not in op or not isinstance(op[k], h5py.Dataset)]
    if miss:
        err(f"C2-AXES: {octx}: index datasets missing {miss}")
        return alive, removed
    for k, dt, code in (("STEP", "<i4", "C2-AXES"), ("TIME", "<f8", "C2-AXES"),
                        ("OFFSETS", "<i8", "C2-OFF"), ("ID", "<i8", "C2-ID")):
        ds = op[k]
        if not _dtype_is(ds, dt):
            err(f"{code}: {octx}/{k} dtype {ds.dtype} != {np.dtype(dt)}")
        if ds.ndim != 1:
            err(f"{code}: {octx}/{k} must be 1-D")
        check_filters(ds, f"{octx}/{k}", err, "C2-FILTER")
    steps = np.asarray(op["STEP"][...]).reshape(-1)
    times = np.asarray(op["TIME"][...]).reshape(-1)
    offs = np.asarray(op["OFFSETS"][...]).reshape(-1)
    ids = np.asarray(op["ID"][...]).reshape(-1)
    T = steps.shape[0]
    if T < 1 or times.shape[0] != T:
        err(f"C2-AXES: {octx}: need T >= 1 outputs, STEP and TIME of one length")
        return alive, removed
    if np.any(np.diff(steps) <= 0):
        err(f"C2-AXES: {octx}/STEP not strictly increasing")
    # TIME may restart inside a stage (`loadConst -time 0`, `setTime`), as on ON_NODES;
    # readers key outputs by index / STEP, never by TIME.
    if np.any(~np.isfinite(times)):
        err(f"C2-AXES: {octx}/TIME not finite")
    if globals_ok:
        _validate_particle_globals(r, stage, ndim, steps, times, err)
    if (offs.shape[0] != T + 1 or offs[0] != 0 or np.any(np.diff(offs) < 0)
            or offs[-1] != ids.shape[0]):
        err(f"C2-OFF: {octx}/OFFSETS must be [T+1], start at 0, never decrease, end at len(ID)")
        return alive, removed
    S = ids.shape[0]
    reg_set = set(reg_ids.tolist())
    for k in range(T):
        out = ids[offs[k]:offs[k + 1]]
        if np.any(np.diff(out) <= 0):
            err(f"C2-ID: {octx}: output {k} ids not strictly increasing (repeated or unsorted)")
        cur = set(out.tolist())
        if not cur <= reg_set:
            err(f"C2-ID: {octx}: output {k} has ids not in the registry {sorted(cur - reg_set)[:5]}")
        back = cur & removed
        if back:
            err(f"C2-REUSE: {octx}: output {k} reuses removed ids {sorted(back)[:5]}")
        removed |= alive - cur
        alive = cur

    if "POSITION" not in op:
        err(f"C2-POS: {octx}: POSITION is required")
    for name in op:
        if name in PARTICLE_INDEX:
            continue
        _validate_particle_field(op[name], name, f"{octx}/{name}", ndim, S, lo, hi, err)
    return alive, removed


def _validate_particle_only_stage(r, stage, ndim, err, globals_ok=False) -> None:
    """C2-EMPTY (232a §2.3): a particle stage with no FE nodes is written exactly as
    LadrunoRecorder writes an empty stage (LadrunoRecorder.cpp, writeModel + the WP-165
    MP-8 branch of writeModelNodes): EMPTY_PARTITION = 1, NODES/ID int32 [0 x 1],
    NODES/COORDINATES float64 [0 x ndm], an empty MODEL/ELEMENTS, and empty
    RESULTS/ON_NODES, ON_ELEMENTS, ON_DOMAIN, ON_REGIONS. Today's readers skip it as an
    empty stage. A stage with nodes must not claim EMPTY_PARTITION. WP-309: at minor >= 5
    ON_DOMAIN may hold the global series (C2-GLOB checks them)."""
    sg = r.f[stage]
    nodes = r.f.get(f"{stage}/MODEL/NODES")
    if nodes is None or "ID" not in nodes or "COORDINATES" not in nodes:
        err(f"C2-EMPTY: {stage}: MODEL/NODES/ID and COORDINATES are required")
        return
    n = nodes["ID"].shape[0] if nodes["ID"].ndim else 0
    empty = "EMPTY_PARTITION" in sg.attrs and int(_attr(sg, "EMPTY_PARTITION")) == 1
    if n > 0:
        if empty:
            err(f"C2-EMPTY: {stage}: EMPTY_PARTITION = 1 on a stage with {n} nodes")
        return
    probs = []
    if not empty:
        probs.append("EMPTY_PARTITION = 1 missing")
    if nodes["ID"].shape != (0, 1) or nodes["ID"].dtype != np.dtype("<i4"):
        probs.append(f"NODES/ID {nodes['ID'].dtype} {nodes['ID'].shape} != int32 (0, 1)")
    if nodes["COORDINATES"].shape != (0, ndim):
        probs.append(f"NODES/COORDINATES {nodes['COORDINATES'].shape} != (0, {ndim})")
    el = r.f.get(f"{stage}/MODEL/ELEMENTS")
    if el is None or len(el):
        probs.append("MODEL/ELEMENTS missing or not empty")
    for g in EMPTY_RESULT_GROUPS:
        grp = r.f.get(f"{stage}/RESULTS/{g}")
        if g == "ON_DOMAIN" and globals_ok and grp is not None:
            continue
        if grp is None or len(grp):
            probs.append(f"RESULTS/{g} missing or not empty")
    if probs:
        err(f"C2-EMPTY: {stage}: particle-only stage is not the recorder's empty stage: "
            + "; ".join(probs))


def _validate_particle_globals(r, stage, ndim, steps, times, err) -> None:
    """C2-GLOB (WP-309, minor >= 5): RESULTS/ON_DOMAIN/<series> of a particle stage, the
    recorder's ON_DOMAIN layout (schema §7.0 / §7.1): result-group attrs, ID int32 [[0]],
    DATA float64 [T x 1 x nComp] finite, STEP int32 / TIME float64 equal to ON_PARTICLES's.
    The three summary series are required; the contact series come together. In a
    particle-only stage every ON_DOMAIN member is a series of the catalogue."""
    path = f"{stage}/RESULTS/ON_DOMAIN"
    od = r.f.get(path)
    if od is None:
        err(f"C2-GLOB: {path} missing")
        return
    nodes = r.f.get(f"{stage}/MODEL/NODES/ID")
    particle_only = nodes is None or nodes.shape[0] == 0
    T = steps.shape[0]
    for name in PARTICLE_GLOBALS_ALWAYS:
        if name not in od:
            err(f"C2-GLOB: {path}/{name} missing (required at minor >= {FORMAT_MINOR_VERSION_MPM_GLOBALS})")
    have_contact = [n for n in PARTICLE_GLOBALS_CONTACT if n in od]
    if have_contact and len(have_contact) != len(PARTICLE_GLOBALS_CONTACT):
        err(f"C2-GLOB: {path}: the contact series come together, found only {have_contact}")
    for name in od:
        ctx = f"{path}/{name}"
        if name not in PARTICLE_GLOBAL_SERIES:
            if particle_only:
                err(f"C2-GLOB: {ctx}: not a particle-stage global series")
            continue
        g = od[name]
        if not isinstance(g, h5py.Group):
            err(f"C2-GLOB: {ctx}: must be a group")
            continue
        comps_of, dim, dtype_code = PARTICLE_GLOBAL_SERIES[name]
        miss = [k for k in ("DISPLAY_NAME", "COMPONENTS", "TYPE", "DATA_TYPE", "PARTITION_REDUCTION")
                if k not in g.attrs]
        if miss:
            err(f"C2-GLOB: {ctx}: attributes missing {miss}")
            continue
        if not str(_attr(g, "DISPLAY_NAME")):
            err(f"C2-GLOB: {ctx}: DISPLAY_NAME is empty")
        if _attr(g, "PARTITION_REDUCTION") != "NONE":
            err(f"C2-GLOB: {ctx}: PARTITION_REDUCTION must be NONE")
        if int(_attr(g, "TYPE")) != 0 or int(_attr(g, "DATA_TYPE")) != dtype_code:
            err(f"C2-GLOB: {ctx}: TYPE must be 0 and DATA_TYPE {dtype_code}")
        got_dim = str(_attr(g, "DIMENSION")) if "DIMENSION" in g.attrs else ""
        if got_dim != dim:
            err(f"C2-GLOB: {ctx}: DIMENSION {got_dim!r} != {dim!r}")
        comps = str(_attr(g, "COMPONENTS")).split(",")
        if any(not c for c in comps) or len(set(comps)) != len(comps):
            err(f"C2-GLOB: {ctx}: COMPONENTS {comps!r} has an empty or repeated label")
        if comps_of is not None:
            if comps != comps_of(ndim):
                err(f"C2-GLOB: {ctx}: COMPONENTS {comps!r} != {comps_of(ndim)!r}")
        else:                       # gridvelForce: <label>.F<axis> per gridvel, axes in order
            want = [f".F{a}" for a in _XYZ[:ndim]]
            if len(comps) % ndim or any(
                    not comps[i].endswith(want[i % ndim])
                    or comps[i][:-3] != comps[i - i % ndim][:-3] for i in range(len(comps))):
                err(f"C2-GLOB: {ctx}: COMPONENTS {comps!r} must be <name>.F{'/'.join(_XYZ[:ndim])} per gridvel")
        miss = [k for k in ("ID", "DATA", "STEP", "TIME") if k not in g or not isinstance(g[k], h5py.Dataset)]
        if miss:
            err(f"C2-GLOB: {ctx}: datasets missing {miss}")
            continue
        for k in ("ID", "DATA", "STEP", "TIME"):
            check_filters(g[k], f"{ctx}/{k}", err, "C2-FILTER")
        if not _dtype_is(g["ID"], "<i4") or g["ID"].shape != (1, 1) or int(g["ID"][0, 0]) != 0:
            err(f"C2-GLOB: {ctx}/ID must be int32 [[0]]")
        d = g["DATA"]
        if not _dtype_is(d, "<f8") or d.shape != (T, 1, len(comps)):
            err(f"C2-GLOB: {ctx}/DATA must be float64 ({T}, 1, {len(comps)}), got {d.dtype} {d.shape}")
        elif d.size and not np.all(np.isfinite(d[...])):
            err(f"C2-GLOB: {ctx}/DATA has non-finite values")
        gs = np.asarray(g["STEP"][...]).reshape(-1)
        gt = np.asarray(g["TIME"][...]).reshape(-1)
        if not _dtype_is(g["STEP"], "<i4") or not np.array_equal(gs, steps):
            err(f"C2-GLOB: {ctx}/STEP must be int32 and equal ON_PARTICLES/STEP")
        if not _dtype_is(g["TIME"], "<f8") or not np.array_equal(gt, times):
            err(f"C2-GLOB: {ctx}/TIME must be float64 and equal ON_PARTICLES/TIME")


def _validate_particle_field(item, name, fctx, ndim, S, lo, hi, err) -> None:
    if not isinstance(item, h5py.Group):
        err(f"C2-UNKNOWN: {fctx}: unexpected dataset in ON_PARTICLES")
        return
    if not PARTICLE_FIELD_NAME.match(name):
        err(f"C2-NAME: {fctx}: field name breaks the naming rule")
    fa = {k: _attr(item, k) for k in item.attrs}
    lacking = [k for k in FIELD_ATTRS if k not in fa]
    if lacking:
        err(f"C2-ATTR: {fctx}: attributes missing {lacking}")
    if fa.get("PARTITION_REDUCTION", "NONE") != "NONE":
        err(f"C2-RED: {fctx}: PARTITION_REDUCTION must be NONE")
    raw = str(fa.get("COMPONENTS", ""))
    comps = raw.split(",") if raw else []
    if not comps or "" in comps or len(set(comps)) != len(comps):
        err(f"C2-COMP: {fctx}: COMPONENTS {raw!r} has no, an empty or a repeated label")
    if name in PARTICLE_FIELDS:
        expect = PARTICLE_FIELDS[name][ndim - 2]
        if expect is None:
            err(f"C2-CAT: {fctx}: {name} is a plane-strain field; in 3D it is part of STRESS")
        elif ",".join(comps) != expect:
            err(f"C2-CAT: {fctx}: COMPONENTS {','.join(comps)!r} != {expect!r}")
    if "DATA" not in item or not isinstance(item["DATA"], h5py.Dataset):
        err(f"C2-DATA: {fctx}: DATA dataset missing")
        return
    data = item["DATA"]
    check_filters(data, f"{fctx}/DATA", err, "C2-FILTER")
    if name == "POSITION":
        if not _dtype_is(data, "<f8"):
            err(f"C2-DTYPE: {fctx}/DATA dtype {data.dtype}: POSITION is float64 only")
    elif not _dtype_is(data, "<f8", "<f4"):
        err(f"C2-DTYPE: {fctx}/DATA dtype {data.dtype} not float64|float32")
    if data.ndim != 2 or data.shape[0] != S:
        err(f"C2-DATA: {fctx}/DATA shape {data.shape} is not [S={S}, nComp]")
        return
    if data.shape[1] != len(comps):
        err(f"C2-COMP: {fctx}: {len(comps)} COMPONENTS for {data.shape[1]} DATA columns")
        return
    vals = np.asarray(data[...])
    # NaN is allowed only in STATE_* (the material does not answer the token)
    bad = np.isinf(vals) if name.startswith("STATE_") else ~np.isfinite(vals)
    if np.any(bad):
        err(f"C2-FINITE: {fctx}/DATA has non-finite values")
    if name == "POSITION" and lo is not None and vals.shape[1] == ndim:
        tol = 1e-9 * float(np.max(hi - lo))
        if np.any(vals < lo - tol) or np.any(vals > hi + tol):
            err(f"C2-POS: {fctx}: a position lies outside the grid box")


# ---------------------------------------------------------------------------
# AEM rigid-block / interface groups (contract 2) -- FORMAT_MINOR_VERSION 3 & 4
# ---------------------------------------------------------------------------

H5Z_FILTER_DEFLATE = 1
H5Z_FILTER_SHUFFLE = 2
MAX_INT32_ID = 2**31 - 1


def _minor_int(info: dict) -> int | None:
    raw = info.get("FORMAT_MINOR_VERSION")
    if raw is None or isinstance(raw, bool) or not isinstance(raw, (int, np.integer)):
        return None
    return int(raw)


def _check_required_active_compression(ds: h5py.Dataset, ctx: str, err, code: str) -> None:
    """Round 13 X2: dense ACTIVE masks MUST carry both shuffle (2) and deflate (1)."""
    check_filters(ds, ctx, err, "C2-AEM-FILTER")
    if ds.size == 0:
        return
    fids = set(filters_of(ds))
    if H5Z_FILTER_SHUFFLE not in fids or H5Z_FILTER_DEFLATE not in fids:
        err(f"{code}: {ctx} must use shuffle + deflate compression (got filters {sorted(fids)})")


def _stage_element_tags(r: LadrunoReader, stage: str) -> set[int]:
    """All FE element tags present in MODEL/ELEMENTS/* of ``stage``."""
    tags: set[int] = set()
    for g in r.element_groups(stage).values():
        if g["layout"] == "csr":
            tags.update(int(x) for x in np.asarray(g["ids"]).reshape(-1))
        else:
            conn = np.asarray(g["connectivity"])
            if conn.ndim == 2 and conn.shape[0] > 0:
                tags.update(int(x) for x in conn[:, 0].reshape(-1))
    return tags


def _validate_element_active(r: LadrunoReader, stage: str, info: dict, err) -> None:
    """RESULTS/ON_ELEMENTS/ACTIVE (minor >= 4, C2-ELEM-ACTIVE, Round 13 X2)."""
    path = f"{stage}/RESULTS/ON_ELEMENTS/ACTIVE"
    if path not in r.f:
        return
    minor = _minor_int(info)
    if minor is None or minor < FORMAT_MINOR_VERSION_AEM_V4:
        err(f"C2-AEM-MINOR: {path} requires INFO/FORMAT_MINOR_VERSION >= {FORMAT_MINOR_VERSION_AEM_V4}, "
            f"got {info.get('FORMAT_MINOR_VERSION')!r}")
    ag = r.f[path]
    if not isinstance(ag, h5py.Group):
        err(f"C2-ELEM-ACTIVE: {path} must be a group")
        return

    fe_tags = _stage_element_tags(r, stage)
    empty_part = "EMPTY_PARTITION" in r.f[stage].attrs and int(_attr(r.f[stage], "EMPTY_PARTITION")) == 1
    if empty_part or not fe_tags:
        err(f"C2-ELEM-ACTIVE: {path} is forbidden when MODEL/ELEMENTS is empty or EMPTY_PARTITION=1")
        return

    if "PARTITION_REDUCTION" not in ag.attrs or _attr(ag, "PARTITION_REDUCTION") != "NONE":
        err(f"C2-ELEM-ACTIVE: {path}: PARTITION_REDUCTION must be NONE")

    req = ("ID", "STEP", "TIME", "DATA")
    missing = [k for k in req if k not in ag or not isinstance(ag[k], h5py.Dataset)]
    if missing:
        err(f"C2-ELEM-ACTIVE: {path}: missing datasets {missing}")
        return

    for name in ("ID", "STEP", "TIME"):
        check_filters(ag[name], f"{path}/{name}", err, "C2-AEM-FILTER")

    ds_id = ag["ID"]
    if not _dtype_is(ds_id, "<i4") or ds_id.ndim != 1:
        err(f"C2-ELEM-ACTIVE: {path}/ID must be 1-D int32, got {ds_id.dtype} {ds_id.shape}")
        return
    eids = np.asarray(ds_id[...])
    ne = int(eids.shape[0])
    if ne >= 2 and np.any(np.diff(eids) <= 0):
        err(f"C2-ELEM-ACTIVE: {path}/ID not strictly increasing")
    if set(int(x) for x in eids.tolist()) != fe_tags:
        err(f"C2-ELEM-ACTIVE: {path}/ID must match MODEL/ELEMENTS tags exactly "
            f"(got {ne}, model has {len(fe_tags)})")

    ds_step = ag["STEP"]
    if not _dtype_is(ds_step, "<i4") or ds_step.ndim != 1:
        err(f"C2-ELEM-ACTIVE: {path}/STEP must be 1-D int32, got {ds_step.dtype} {ds_step.shape}")
        return
    steps = np.asarray(ds_step[...])
    T = int(steps.shape[0])
    if T < 1:
        err(f"C2-ELEM-ACTIVE: {path}/STEP must hold T >= 1 outputs")
        return
    if np.any(np.diff(steps) <= 0):
        err(f"C2-ELEM-ACTIVE: {path}/STEP not strictly increasing")

    ds_time = ag["TIME"]
    if not _dtype_is(ds_time, "<f8") or ds_time.shape != (T,):
        err(f"C2-ELEM-ACTIVE: {path}/TIME must be float64 ({T},), got {ds_time.dtype} {ds_time.shape}")
    elif not np.all(np.isfinite(ds_time[...])):
        err(f"C2-ELEM-ACTIVE: {path}/TIME has non-finite values")

    ds_data = ag["DATA"]
    _check_required_active_compression(ds_data, f"{path}/DATA", err, "C2-ELEM-ACTIVE")
    if not _dtype_is(ds_data, "<u1") or ds_data.shape != (T, ne):
        err(f"C2-ELEM-ACTIVE: {path}/DATA must be uint8 ({T}, {ne}), got {ds_data.dtype} {ds_data.shape}")
    elif ds_data.size > 0:
        av = np.asarray(ds_data[...])
        if not np.all((av == 0) | (av == 1)):
            err(f"C2-ELEM-ACTIVE: {path}/DATA values must be in {{0, 1}}")


def _validate_conversions(r: LadrunoReader, stage: str, info: dict, err) -> None:
    """Reserved Stage-2 RESULTS/ON_DOMAIN/CONVERSIONS CSR event log (minor >= 4, C2-CONV)."""
    path = f"{stage}/RESULTS/ON_DOMAIN/CONVERSIONS"
    if path not in r.f:
        return
    minor = _minor_int(info)
    if minor is None or minor < FORMAT_MINOR_VERSION_AEM_V4:
        err(f"C2-AEM-MINOR: {path} requires INFO/FORMAT_MINOR_VERSION >= {FORMAT_MINOR_VERSION_AEM_V4}, "
            f"got {info.get('FORMAT_MINOR_VERSION')!r}")
    cg = r.f[path]
    if not isinstance(cg, h5py.Group):
        err(f"C2-CONV: {path} must be a group")
        return
    if "PARTITION_REDUCTION" not in cg.attrs or _attr(cg, "PARTITION_REDUCTION") != "NONE":
        err(f"C2-CONV: {path}: PARTITION_REDUCTION must be NONE")

    req = (
        "EVENT_STEP", "EVENT_TIME", "DIRECTION",
        "FE_OFFSETS", "FE_ELEMENT_IDS",
        "BLOCK_OFFSETS", "BLOCK_IDS",
        "IFACE_OFFSETS", "IFACE_IDS",
        "ENERGY_DELTA",
    )
    missing = [k for k in req if k not in cg or not isinstance(cg[k], h5py.Dataset)]
    if missing:
        err(f"C2-CONV: {path}: missing datasets {missing}")
        return
    for name in req:
        check_filters(cg[name], f"{path}/{name}", err, "C2-AEM-FILTER")

    ds_es = cg["EVENT_STEP"]
    if not _dtype_is(ds_es, "<i4") or ds_es.ndim != 1:
        err(f"C2-CONV: {path}/EVENT_STEP must be 1-D int32")
        return
    es = np.asarray(ds_es[...])
    E = int(es.shape[0])
    if E >= 2 and np.any(np.diff(es) < 0):
        err(f"C2-CONV: {path}/EVENT_STEP must be non-decreasing")

    ds_et = cg["EVENT_TIME"]
    if not _dtype_is(ds_et, "<f8") or ds_et.shape != (E,):
        err(f"C2-CONV: {path}/EVENT_TIME must be float64 ({E},)")
    elif E > 0 and not np.all(np.isfinite(ds_et[...])):
        err(f"C2-CONV: {path}/EVENT_TIME has non-finite values")

    ds_dir = cg["DIRECTION"]
    if not _dtype_is(ds_dir, "<u1") or ds_dir.shape != (E,):
        err(f"C2-CONV: {path}/DIRECTION must be uint8 ({E},)")
    elif E > 0 and not np.all(np.asarray(ds_dir[...]) == 0):
        err(f"C2-CONV: {path}/DIRECTION values must be in {{0}} (FE_TO_AEM)")

    ds_ed = cg["ENERGY_DELTA"]
    if not _dtype_is(ds_ed, "<f8") or ds_ed.shape != (E,):
        err(f"C2-CONV: {path}/ENERGY_DELTA must be float64 ({E},)")
    elif E > 0 and not np.all(np.isfinite(ds_ed[...])):
        err(f"C2-CONV: {path}/ENERGY_DELTA has non-finite values")

    fe_tags = _stage_element_tags(r, stage)
    blk_tags = (
        set(int(x) for x in np.asarray(r.f[f"{stage}/MODEL/AEM_BLOCKS/ID"][...]).reshape(-1))
        if f"{stage}/MODEL/AEM_BLOCKS/ID" in r.f else set()
    )
    ifc_tags = (
        set(int(x) for x in np.asarray(r.f[f"{stage}/MODEL/AEM_INTERFACES/ID"][...]).reshape(-1))
        if f"{stage}/MODEL/AEM_INTERFACES/ID" in r.f else set()
    )

    for off_name, id_name, valid_set in (
        ("FE_OFFSETS", "FE_ELEMENT_IDS", fe_tags),
        ("BLOCK_OFFSETS", "BLOCK_IDS", blk_tags),
        ("IFACE_OFFSETS", "IFACE_IDS", ifc_tags),
    ):
        ds_off = cg[off_name]
        ds_ids = cg[id_name]
        if not _dtype_is(ds_off, "<i8") or ds_off.shape != (E + 1,):
            err(f"C2-CONV: {path}/{off_name} must be int64 ({E + 1},)")
            continue
        if not _dtype_is(ds_ids, "<i4") or ds_ids.ndim != 1:
            err(f"C2-CONV: {path}/{id_name} must be 1-D int32")
            continue
        ov = np.asarray(ds_off[...])
        iv = np.asarray(ds_ids[...])
        if ov[0] != 0 or np.any(np.diff(ov) < 0) or ov[-1] != iv.shape[0]:
            err(f"C2-CONV: {path}/{off_name} invalid CSR offsets for {id_name}")
        elif iv.size > 0:
            bad = set(int(x) for x in iv.tolist()) - valid_set
            if bad:
                err(f"C2-CONV: {path}/{id_name} references unknown tags {sorted(bad)[:5]}")


def _check_aem_group_filters(grp: h5py.Group, prefix: str, err) -> None:
    """Every dataset under MODEL/AEM_* or RESULTS/ON_AEM_* must use h5wasm-safe filters."""
    def visit(name, obj):
        if isinstance(obj, h5py.Dataset):
            check_filters(obj, f"{prefix}/{name}", err, "C2-AEM-FILTER")

    grp.visititems(visit)


def _has_minor4_aem_artifacts(r: LadrunoReader, stage: str) -> bool:
    if f"{stage}/MODEL/AEM_REBARS" in r.f or f"{stage}/RESULTS/ON_AEM_REBARS" in r.f:
        return True
    if f"{stage}/RESULTS/ON_AEM_CONTACTS" in r.f:
        return True
    if f"{stage}/RESULTS/ON_AEM_BLOCKS/ACTIVE" in r.f:
        return True
    for k in ("CRACK_WIDTH", "FORCE", "STATE_CODE"):
        if f"{stage}/RESULTS/ON_AEM_INTERFACES/{k}" in r.f:
            return True
    return False


def _validate_aem(r: LadrunoReader, info: dict, ndim: int, err) -> None:
    stages = r.aem_stages()
    # Also check orphan MODEL/AEM_INTERFACES or MODEL/AEM_REBARS on stages without AEM_BLOCKS
    any_aem = bool(stages)
    for stage in r.stages():
        for p in (
            f"{stage}/MODEL/AEM_INTERFACES", f"{stage}/RESULTS/ON_AEM_INTERFACES",
            f"{stage}/MODEL/AEM_REBARS", f"{stage}/RESULTS/ON_AEM_REBARS",
            f"{stage}/RESULTS/ON_AEM_CONTACTS",
        ):
            if p in r.f:
                any_aem = True
    if not any_aem:
        return

    minor = _minor_int(info)
    if minor is None or minor < FORMAT_MINOR_VERSION_AEM:
        err(f"C2-AEM-MINOR: INFO/FORMAT_MINOR_VERSION is {info.get('FORMAT_MINOR_VERSION')!r}; "
            f"a file with AEM groups needs int >= {FORMAT_MINOR_VERSION_AEM}")
        minor_eff = 0
    else:
        minor_eff = minor

    for stage in r.stages():
        if _has_minor4_aem_artifacts(r, stage) and minor_eff < FORMAT_MINOR_VERSION_AEM_V4:
            err(f"C2-AEM-MINOR: {stage}: minor-4 AEM groups/datasets require "
                f"INFO/FORMAT_MINOR_VERSION >= {FORMAT_MINOR_VERSION_AEM_V4}, got {minor_eff}")

        has_mb = f"{stage}/MODEL/AEM_BLOCKS" in r.f
        has_rb = f"{stage}/RESULTS/ON_AEM_BLOCKS" in r.f
        if has_mb != has_rb:
            err(f"C2-AEM-PAIR: {stage}: MODEL/AEM_BLOCKS and RESULTS/ON_AEM_BLOCKS "
                "must come together")
        has_mi = f"{stage}/MODEL/AEM_INTERFACES" in r.f
        has_ri = f"{stage}/RESULTS/ON_AEM_INTERFACES" in r.f
        if has_mi != has_ri:
            err(f"C2-AEM-PAIR: {stage}: MODEL/AEM_INTERFACES and RESULTS/ON_AEM_INTERFACES "
                "must come together")
        if (has_mi or has_ri) and not has_mb:
            err(f"C2-AEM-PAIR: {stage}: AEM_INTERFACES present without AEM_BLOCKS")
        has_mr = f"{stage}/MODEL/AEM_REBARS" in r.f
        has_rr = f"{stage}/RESULTS/ON_AEM_REBARS" in r.f
        if has_mr != has_rr:
            err(f"C2-AEM-PAIR: {stage}: MODEL/AEM_REBARS and RESULTS/ON_AEM_REBARS "
                "must come together")
        if (has_mr or has_rr) and not has_mi:
            err(f"C2-AEM-PAIR: {stage}: AEM_REBARS present without AEM_INTERFACES")

        model_grp = r.f.get(f"{stage}/MODEL")
        if isinstance(model_grp, h5py.Group):
            for name in model_grp:
                if name.startswith("AEM_") and isinstance(model_grp[name], h5py.Group):
                    _check_aem_group_filters(model_grp[name], f"{stage}/MODEL/{name}", err)
        res_grp = r.f.get(f"{stage}/RESULTS")
        if isinstance(res_grp, h5py.Group):
            for name in res_grp:
                if name.startswith("ON_AEM_") and isinstance(res_grp[name], h5py.Group):
                    _check_aem_group_filters(res_grp[name], f"{stage}/RESULTS/{name}", err)

    if ndim not in (2, 3):
        err(f"C2-AEM-MODEL: INFO/SPATIAL_DIM {ndim} must be 2 or 3 for AEM")
        return

    for stage in stages:
        kind = r.stage_attrs(stage).get("KIND", "transient")
        node_ids = np.asarray(r.f[f"{stage}/MODEL/NODES/ID"][...]).reshape(-1) if f"{stage}/MODEL/NODES/ID" in r.f else np.zeros((0,), dtype="<i4")
        nb = None
        block_ids: set[int] = set()
        if f"{stage}/MODEL/AEM_BLOCKS" in r.f:
            nb, block_ids = _validate_aem_blocks_model(
                r.f[f"{stage}/MODEL/AEM_BLOCKS"], f"{stage}/MODEL/AEM_BLOCKS",
                ndim, minor_eff, kind, node_ids, err
            )
        ni = None
        if f"{stage}/MODEL/AEM_INTERFACES" in r.f:
            ni = _validate_aem_interfaces_model(
                r.f[f"{stage}/MODEL/AEM_INTERFACES"], f"{stage}/MODEL/AEM_INTERFACES",
                ndim, minor_eff, nb, err
            )
        nr = None
        if f"{stage}/MODEL/AEM_REBARS" in r.f:
            nr = _validate_aem_rebars_model(
                r.f[f"{stage}/MODEL/AEM_REBARS"], f"{stage}/MODEL/AEM_REBARS",
                ndim, ni, err
            )
        t_blocks = None
        b_steps = None
        b_times = None
        act_contacts = None
        if f"{stage}/RESULTS/ON_AEM_BLOCKS" in r.f:
            t_blocks, b_steps, b_times, act_contacts = _validate_aem_blocks_results(
                r.f[f"{stage}/RESULTS/ON_AEM_BLOCKS"], f"{stage}/RESULTS/ON_AEM_BLOCKS",
                ndim, minor_eff, nb, err
            )
        if f"{stage}/RESULTS/ON_AEM_INTERFACES" in r.f:
            _validate_aem_interfaces_results(
                r.f[f"{stage}/RESULTS/ON_AEM_INTERFACES"], f"{stage}/RESULTS/ON_AEM_INTERFACES",
                ndim, minor_eff, ni, t_blocks, err
            )
        if f"{stage}/RESULTS/ON_AEM_REBARS" in r.f:
            _validate_aem_rebars_results(
                r.f[f"{stage}/RESULTS/ON_AEM_REBARS"], f"{stage}/RESULTS/ON_AEM_REBARS",
                nr, t_blocks, b_steps, err
            )
        if f"{stage}/RESULTS/ON_AEM_CONTACTS" in r.f:
            _validate_aem_contacts_results(
                r.f[f"{stage}/RESULTS/ON_AEM_CONTACTS"], f"{stage}/RESULTS/ON_AEM_CONTACTS",
                ndim, t_blocks, b_steps, act_contacts, block_ids, err
            )
        if minor_eff >= FORMAT_MINOR_VERSION_AEM_V4:
            _validate_aem_domain_energy(r, stage, kind, t_blocks, b_steps, err)


def _validate_aem_blocks_model(
    mb: h5py.Group, ctx: str, ndim: int, minor: int, kind: str, node_ids: np.ndarray, err
) -> tuple[int | None, set[int]]:
    req = ["ID", "CENTROID0", "MASS", "INERTIA", "VERTEX_OFFSETS", "LOCAL_VERTICES"]
    if ndim == 2:
        req.append("THICKNESS")
    missing = [k for k in req if k not in mb or not isinstance(mb[k], h5py.Dataset)]
    if missing:
        err(f"C2-AEM-MODEL: {ctx}: missing datasets {missing}")
        return None, set()

    v4 = minor >= FORMAT_MINOR_VERSION_AEM_V4
    id_code = "C2-AEM-ID" if v4 else "C2-AEM-MODEL"
    want_id_dt = "<i4" if v4 else "<i8"
    max_id = MAX_INT32_ID if v4 else MAX_SAFE_ID

    ds_id = mb["ID"]
    if not _dtype_is(ds_id, want_id_dt) or ds_id.ndim != 1:
        err(f"{id_code}: {ctx}/ID must be 1-D {np.dtype(want_id_dt)}, got {ds_id.dtype} {ds_id.shape}")
        return None, set()
    ids = np.asarray(ds_id[...])
    nb = int(ids.shape[0])
    if nb < 1:
        err(f"C2-AEM-MODEL: {ctx}/ID must hold >= 1 block, got {nb}")
        return None, set()
    if np.any(np.diff(ids) <= 0):
        err(f"{id_code}: {ctx}/ID not strictly increasing")
    if ids.min() < 0 or ids.max() > max_id:
        err(f"{id_code}: {ctx}/ID outside [0, {max_id}]")
    block_id_set = set(int(x) for x in ids.tolist())

    if v4:
        if node_ids.size > 0:
            node_set = set(int(x) for x in node_ids.tolist())
            missing_nodes = block_id_set - node_set
            if missing_nodes:
                err(f"C2-AEM-NODETAG: {ctx}/ID contains block tags absent from MODEL/NODES/ID: "
                    f"{sorted(missing_nodes)[:5]}")
        attrs = {k: _attr(mb, k) for k in mb.attrs}
        for u in ("UNIT_LENGTH", "UNIT_FORCE", "UNIT_TIME"):
            if not isinstance(attrs.get(u), str) or not attrs[u]:
                err(f"C2-AEM-UNIT: {ctx}: required attribute {u} missing or empty")
        if "UNIT_SYSTEM" in attrs and (not isinstance(attrs["UNIT_SYSTEM"], str) or not attrs["UNIT_SYSTEM"]):
            err(f"C2-AEM-UNIT: {ctx}: UNIT_SYSTEM is empty")
        if "SOURCE_SET_ID" in attrs:
            sid = attrs["SOURCE_SET_ID"]
            if not isinstance(sid, str) or not UUID4.match(sid):
                err(f"C2-AEM-SRC: {ctx}: SOURCE_SET_ID {sid!r} is not a canonical uuid4")
        gsrc = attrs.get("GEOMETRY_SOURCE")
        if gsrc not in ("contract1", "synthesized"):
            err(f"C2-AEM-GEOM: {ctx}: GEOMETRY_SOURCE must be 'contract1' or 'synthesized', got {gsrc!r}")
        elif ndim == 3 and gsrc != "contract1":
            err(f"C2-AEM-GEOM: {ctx}: 3D minor-4 AEM blocks require GEOMETRY_SOURCE='contract1', got {gsrc!r}")

    c0 = mb["CENTROID0"]
    if not _dtype_is(c0, "<f8") or c0.shape != (nb, ndim):
        err(f"C2-AEM-MODEL: {ctx}/CENTROID0 must be float64 ({nb}, {ndim}), "
            f"got {c0.dtype} {c0.shape}")
    elif not np.all(np.isfinite(c0[...])):
        err(f"C2-AEM-MODEL: {ctx}/CENTROID0 has non-finite values")

    allow_zero_mass = v4 and kind == "static"
    mass = mb["MASS"]
    if not _dtype_is(mass, "<f8") or mass.shape != (nb,):
        err(f"C2-AEM-MODEL: {ctx}/MASS must be float64 ({nb},), got {mass.dtype} {mass.shape}")
    else:
        mv = np.asarray(mass[...])
        bad_m = np.any(mv < 0) if allow_zero_mass else np.any(mv <= 0)
        if not np.all(np.isfinite(mv)) or bad_m:
            op = ">= 0" if allow_zero_mass else "> 0"
            err(f"C2-AEM-MODEL: {ctx}/MASS must be finite and {op}")

    inertia = mb["INERTIA"]
    want_i = (nb,) if ndim == 2 else (nb, 3)
    if not _dtype_is(inertia, "<f8") or inertia.shape != want_i:
        err(f"C2-AEM-MODEL: {ctx}/INERTIA must be float64 {want_i}, "
            f"got {inertia.dtype} {inertia.shape}")
    else:
        iv = np.asarray(inertia[...])
        bad_i = np.any(iv < 0) if allow_zero_mass else np.any(iv <= 0)
        if not np.all(np.isfinite(iv)) or bad_i:
            op = ">= 0" if allow_zero_mass else "> 0"
            err(f"C2-AEM-MODEL: {ctx}/INERTIA must be finite and {op}")

    if ndim == 2:
        thk = mb["THICKNESS"]
        if not _dtype_is(thk, "<f8") or thk.shape != (nb,):
            err(f"C2-AEM-MODEL: {ctx}/THICKNESS must be float64 ({nb},), "
                f"got {thk.dtype} {thk.shape}")
        else:
            tv = np.asarray(thk[...])
            if not np.all(np.isfinite(tv)) or np.any(tv <= 0):
                err(f"C2-AEM-MODEL: {ctx}/THICKNESS must be finite and > 0")

    lverts = mb["LOCAL_VERTICES"]
    n_verts = None
    if not _dtype_is(lverts, "<f8") or lverts.ndim != 2 or lverts.shape[1] != ndim:
        err(f"C2-AEM-MODEL: {ctx}/LOCAL_VERTICES must be float64 [nVerts, {ndim}], "
            f"got {lverts.dtype} {lverts.shape}")
    else:
        n_verts = int(lverts.shape[0])
        if not np.all(np.isfinite(lverts[...])):
            err(f"C2-AEM-MODEL: {ctx}/LOCAL_VERTICES has non-finite values")

    voff = mb["VERTEX_OFFSETS"]
    if not _dtype_is(voff, "<i8") or voff.shape != (nb + 1,):
        err(f"C2-AEM-MODEL: {ctx}/VERTEX_OFFSETS must be int64 ({nb + 1},), "
            f"got {voff.dtype} {voff.shape}")
    else:
        ov = np.asarray(voff[...])
        diffs = np.diff(ov)
        if (
            ov[0] != 0
            or np.any(diffs < 0)
            or np.any(diffs < 3)
            or (n_verts is not None and ov[-1] != n_verts)
        ):
            err(f"C2-AEM-MODEL: {ctx}/VERTEX_OFFSETS must start at 0, be non-decreasing "
                f"with >= 3 verts/block, and end at len(LOCAL_VERTICES)={n_verts}")

    return nb, block_id_set


def _validate_aem_interfaces_model(
    mi: h5py.Group, ctx: str, ndim: int, minor: int, nb: int | None, err
) -> int | None:
    req = ["ID", "BLOCK_PAIRS", "NUM_SPRINGS"]
    if ndim == 2:
        req.append("FACE_SEGMENTS")
    missing = [k for k in req if k not in mi or not isinstance(mi[k], h5py.Dataset)]
    if missing:
        err(f"C2-AEM-MODEL: {ctx}: missing datasets {missing}")
        return None

    v4 = minor >= FORMAT_MINOR_VERSION_AEM_V4
    id_code = "C2-AEM-ID" if v4 else "C2-AEM-MODEL"
    want_dt = "<i4" if v4 else "<i8"
    max_id = MAX_INT32_ID if v4 else MAX_SAFE_ID

    ds_id = mi["ID"]
    if not _dtype_is(ds_id, want_dt) or ds_id.ndim != 1:
        err(f"{id_code}: {ctx}/ID must be 1-D {np.dtype(want_dt)}, got {ds_id.dtype} {ds_id.shape}")
        return None
    iids = np.asarray(ds_id[...])
    ni = int(iids.shape[0])
    if ni >= 2 and np.any(np.diff(iids) <= 0):
        err(f"{id_code}: {ctx}/ID not strictly increasing")
    if ni >= 1 and (iids.min() < 0 or iids.max() > max_id):
        err(f"{id_code}: {ctx}/ID outside [0, {max_id}]")

    bp = mi["BLOCK_PAIRS"]
    if not _dtype_is(bp, want_dt) or bp.shape != (ni, 2):
        err(f"{id_code}: {ctx}/BLOCK_PAIRS must be {np.dtype(want_dt)} ({ni}, 2), got {bp.dtype} {bp.shape}")
    elif ni > 0 and nb is not None:
        bpv = np.asarray(bp[...])
        if np.any(bpv < 0) or np.any(bpv >= nb) or np.any(bpv[:, 0] == bpv[:, 1]):
            err(f"{id_code}: {ctx}/BLOCK_PAIRS must satisfy 0 <= b < {nb} and bi != bj")

    if ndim == 2:
        fs = mi["FACE_SEGMENTS"]
        if not _dtype_is(fs, "<f8") or fs.shape != (ni, 4):
            err(f"C2-AEM-MODEL: {ctx}/FACE_SEGMENTS must be float64 ({ni}, 4), "
                f"got {fs.dtype} {fs.shape}")
        elif ni > 0 and not np.all(np.isfinite(fs[...])):
            err(f"C2-AEM-MODEL: {ctx}/FACE_SEGMENTS has non-finite values")
    elif ndim == 3 and "FACE_QUADS" in mi:
        fq = mi["FACE_QUADS"]
        if not isinstance(fq, h5py.Dataset) or not _dtype_is(fq, "<f8") or fq.shape != (ni, 12):
            err(f"C2-AEM-MODEL: {ctx}/FACE_QUADS must be float64 ({ni}, 12), "
                f"got {getattr(fq, 'dtype', None)} {getattr(fq, 'shape', None)}")
        elif ni > 0 and not np.all(np.isfinite(fq[...])):
            err(f"C2-AEM-MODEL: {ctx}/FACE_QUADS has non-finite values")

    ns = mi["NUM_SPRINGS"]
    if not _dtype_is(ns, "<i4") or ns.shape != (ni,):
        err(f"C2-AEM-MODEL: {ctx}/NUM_SPRINGS must be int32 ({ni},), got {ns.dtype} {ns.shape}")
    elif ni > 0 and np.any(np.asarray(ns[...]) < 1):
        err(f"C2-AEM-MODEL: {ctx}/NUM_SPRINGS must be >= 1")

    return ni


def _validate_aem_rebars_model(
    mr: h5py.Group, ctx: str, ndim: int, ni: int | None, err
) -> int | None:
    req = ("ID", "IFACE_INDEX", "ANCHOR0", "AXIS0", "AREA")
    missing = [k for k in req if k not in mr or not isinstance(mr[k], h5py.Dataset)]
    if missing:
        err(f"C2-AEM-REBAR: {ctx}: missing datasets {missing}")
        return None
    ds_id = mr["ID"]
    if not _dtype_is(ds_id, "<i4") or ds_id.ndim != 1:
        err(f"C2-AEM-REBAR: {ctx}/ID must be 1-D int32")
        return None
    rids = np.asarray(ds_id[...])
    nr = int(rids.shape[0])
    if nr < 1:
        err(f"C2-AEM-REBAR: {ctx}/ID must hold >= 1 rebar when group is present")
        return None
    if nr >= 2 and np.any(np.diff(rids) <= 0):
        err(f"C2-AEM-REBAR: {ctx}/ID not strictly increasing")
    if rids.min() < 0 or rids.max() > MAX_INT32_ID:
        err(f"C2-AEM-REBAR: {ctx}/ID outside [0, {MAX_INT32_ID}]")

    ds_idx = mr["IFACE_INDEX"]
    if not _dtype_is(ds_idx, "<i4") or ds_idx.shape != (nr,):
        err(f"C2-AEM-REBAR: {ctx}/IFACE_INDEX must be int32 ({nr},)")
    elif ni is not None:
        iv = np.asarray(ds_idx[...])
        if np.any(iv < 0) or np.any(iv >= ni):
            err(f"C2-AEM-REBAR: {ctx}/IFACE_INDEX out of [0, {ni})")

    ds_anc = mr["ANCHOR0"]
    if not _dtype_is(ds_anc, "<f8") or ds_anc.shape != (nr, ndim):
        err(f"C2-AEM-REBAR: {ctx}/ANCHOR0 must be float64 ({nr}, {ndim})")
    elif not np.all(np.isfinite(ds_anc[...])):
        err(f"C2-AEM-REBAR: {ctx}/ANCHOR0 has non-finite values")

    ds_ax = mr["AXIS0"]
    if not _dtype_is(ds_ax, "<f8") or ds_ax.shape != (nr, ndim):
        err(f"C2-AEM-REBAR: {ctx}/AXIS0 must be float64 ({nr}, {ndim})")
    else:
        axv = np.asarray(ds_ax[...])
        if not np.all(np.isfinite(axv)):
            err(f"C2-AEM-REBAR: {ctx}/AXIS0 has non-finite values")
        else:
            norms = np.linalg.norm(axv, axis=1)
            if np.any(np.abs(norms - 1.0) > 1.0e-5):
                err(f"C2-AEM-REBAR: {ctx}/AXIS0 must be unit vectors (|norm - 1| <= 1e-5)")

    ds_area = mr["AREA"]
    if not _dtype_is(ds_area, "<f8") or ds_area.shape != (nr,):
        err(f"C2-AEM-REBAR: {ctx}/AREA must be float64 ({nr},)")
    else:
        av = np.asarray(ds_area[...])
        if not np.all(np.isfinite(av)) or np.any(av <= 0.0):
            err(f"C2-AEM-REBAR: {ctx}/AREA must be finite and > 0")

    return nr


def _validate_aem_blocks_results(
    rb: h5py.Group, ctx: str, ndim: int, minor: int, nb: int | None, err
) -> tuple[int | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    if "PARTITION_REDUCTION" not in rb.attrs or _attr(rb, "PARTITION_REDUCTION") != "NONE":
        err(f"C2-AEM-RED: {ctx}: PARTITION_REDUCTION must be NONE")

    v4 = minor >= FORMAT_MINOR_VERSION_AEM_V4
    req = ["STEP", "TIME", "DISPLACEMENT", "VELOCITY", "ACTIVE_CONTACTS"]
    if not v4:
        req.append("ENERGY")
    missing = [k for k in req if k not in rb or not isinstance(rb[k], h5py.Dataset)]
    if missing:
        err(f"C2-AEM-RES: {ctx}: missing datasets {missing}")
        return None, None, None, None

    ds_step = rb["STEP"]
    if not _dtype_is(ds_step, "<i4") or ds_step.ndim != 1:
        err(f"C2-AEM-RES: {ctx}/STEP must be 1-D int32, got {ds_step.dtype} {ds_step.shape}")
        return None, None, None, None
    steps = np.asarray(ds_step[...])
    T = int(steps.shape[0])
    if T < 1:
        err(f"C2-AEM-RES: {ctx}/STEP must hold T >= 1 outputs")
        return None, None, None, None
    if np.any(np.diff(steps) <= 0):
        err(f"C2-AEM-RES: {ctx}/STEP not strictly increasing")

    ds_time = rb["TIME"]
    times = None
    if not _dtype_is(ds_time, "<f8") or ds_time.shape != (T,):
        err(f"C2-AEM-RES: {ctx}/TIME must be float64 ({T},), got {ds_time.dtype} {ds_time.shape}")
    else:
        times = np.asarray(ds_time[...])
        if not np.all(np.isfinite(times)):
            err(f"C2-AEM-RES: {ctx}/TIME has non-finite values")

    ndof = 3 if ndim == 2 else 6
    for name in ("DISPLACEMENT", "VELOCITY"):
        ds = rb[name]
        shape_ok = (
            ds.shape == (T, nb, ndof) if nb is not None
            else (ds.ndim == 3 and ds.shape[0] == T and ds.shape[2] == ndof)
        )
        if not _dtype_is(ds, "<f8") or not shape_ok:
            want = (T, nb, ndof) if nb is not None else (T, "nb", ndof)
            err(f"C2-AEM-RES: {ctx}/{name} must be float64 {want}, got {ds.dtype} {ds.shape}")
        elif not np.all(np.isfinite(ds[...])):
            err(f"C2-AEM-RES: {ctx}/{name} has non-finite values")
        raw_comp = str(_attr(ds, "COMPONENTS")) if "COMPONENTS" in ds.attrs else ""
        comps = raw_comp.split(",") if raw_comp else []
        if len(comps) != ndof or "" in comps or len(set(comps)) != len(comps):
            err(f"C2-AEM-RES: {ctx}/{name}: COMPONENTS {raw_comp!r} must name {ndof} "
                "unique non-empty components")

    if "ENERGY" in rb:
        if v4:
            err(f"C2-AEM-ENERGY: {ctx}/ENERGY is forbidden in minor >= 4 (use RESULTS/ON_DOMAIN/energyBalance)")
        else:
            ds_en = rb["ENERGY"]
            if not isinstance(ds_en, h5py.Dataset) or not _dtype_is(ds_en, "<f8") or ds_en.shape != (T, 4):
                err(f"C2-AEM-RES: {ctx}/ENERGY must be float64 ({T}, 4), "
                    f"got {getattr(ds_en, 'dtype', None)} {getattr(ds_en, 'shape', None)}")
            elif not np.all(np.isfinite(ds_en[...])):
                err(f"C2-AEM-RES: {ctx}/ENERGY has non-finite values")

    if "ENERGY_BALANCE" in rb:
        if v4:
            err(f"C2-AEM-ENERGY: {ctx}/ENERGY_BALANCE is forbidden in minor >= 4 (use RESULTS/ON_DOMAIN/energyBalance)")
        else:
            ds_eb = rb["ENERGY_BALANCE"]
            if not isinstance(ds_eb, h5py.Dataset) or not _dtype_is(ds_eb, "<f8") or ds_eb.shape != (T, 4):
                err(f"C2-AEM-RES: {ctx}/ENERGY_BALANCE must be float64 ({T}, 4), "
                    f"got {getattr(ds_eb, 'dtype', None)} {getattr(ds_eb, 'shape', None)}")
            elif not np.all(np.isfinite(ds_eb[...])):
                err(f"C2-AEM-RES: {ctx}/ENERGY_BALANCE has non-finite values")

    ds_ac = rb["ACTIVE_CONTACTS"]
    act_contacts = None
    if not _dtype_is(ds_ac, "<i4") or ds_ac.shape != (T,):
        err(f"C2-AEM-RES: {ctx}/ACTIVE_CONTACTS must be int32 ({T},), "
            f"got {ds_ac.dtype} {ds_ac.shape}")
    else:
        act_contacts = np.asarray(ds_ac[...])
        if np.any(act_contacts < 0):
            err(f"C2-AEM-RES: {ctx}/ACTIVE_CONTACTS must be >= 0")

    if v4:
        if "ACTIVE" not in rb or not isinstance(rb["ACTIVE"], h5py.Dataset):
            err(f"C2-AEM-ACTIVE: {ctx}/ACTIVE missing (required in minor >= 4)")
        else:
            ds_act = rb["ACTIVE"]
            _check_required_active_compression(ds_act, f"{ctx}/ACTIVE", err, "C2-AEM-ACTIVE")
            act_ok = (
                ds_act.shape == (T, nb) if nb is not None
                else (ds_act.ndim == 2 and ds_act.shape[0] == T)
            )
            if not _dtype_is(ds_act, "<u1") or not act_ok:
                want = (T, nb) if nb is not None else (T, "nb")
                err(f"C2-AEM-ACTIVE: {ctx}/ACTIVE must be uint8 {want}, got {ds_act.dtype} {ds_act.shape}")
            elif ds_act.size > 0:
                av = np.asarray(ds_act[...])
                if not np.all((av == 0) | (av == 1)):
                    err(f"C2-AEM-ACTIVE: {ctx}/ACTIVE values must be in {{0, 1}}")

    return T, steps, times, act_contacts


def _validate_aem_interfaces_results(
    ri: h5py.Group, ctx: str, ndim: int, minor: int, ni: int | None, t_blocks: int | None, err
) -> None:
    if "PARTITION_REDUCTION" not in ri.attrs or _attr(ri, "PARTITION_REDUCTION") != "NONE":
        err(f"C2-AEM-RED: {ctx}: PARTITION_REDUCTION must be NONE")

    req = ("STEP", "TIME", "DAMAGE", "SEPARATED")
    missing = [k for k in req if k not in ri or not isinstance(ri[k], h5py.Dataset)]
    if missing:
        err(f"C2-AEM-RES: {ctx}: missing datasets {missing}")
        return

    ds_step = ri["STEP"]
    if not _dtype_is(ds_step, "<i4") or ds_step.ndim != 1:
        err(f"C2-AEM-RES: {ctx}/STEP must be 1-D int32, got {ds_step.dtype} {ds_step.shape}")
        return
    steps = np.asarray(ds_step[...])
    T = int(steps.shape[0])
    if T < 1:
        err(f"C2-AEM-RES: {ctx}/STEP must hold T >= 1 outputs")
        return
    if np.any(np.diff(steps) <= 0):
        err(f"C2-AEM-RES: {ctx}/STEP not strictly increasing")
    if t_blocks is not None and T != t_blocks:
        err(f"C2-AEM-RES: {ctx}/STEP len {T} != ON_AEM_BLOCKS T={t_blocks}")

    ds_time = ri["TIME"]
    if not _dtype_is(ds_time, "<f8") or ds_time.shape != (T,):
        err(f"C2-AEM-RES: {ctx}/TIME must be float64 ({T},), got {ds_time.dtype} {ds_time.shape}")
    elif not np.all(np.isfinite(ds_time[...])):
        err(f"C2-AEM-RES: {ctx}/TIME has non-finite values")

    ds_dmg = ri["DAMAGE"]
    dmg_ok = (
        ds_dmg.shape == (T, ni) if ni is not None
        else (ds_dmg.ndim == 2 and ds_dmg.shape[0] == T)
    )
    if not _dtype_is(ds_dmg, "<f8") or not dmg_ok:
        want = (T, ni) if ni is not None else (T, "ni")
        err(f"C2-AEM-RES: {ctx}/DAMAGE must be float64 {want}, got {ds_dmg.dtype} {ds_dmg.shape}")
    elif ds_dmg.size > 0:
        dv = np.asarray(ds_dmg[...])
        if not np.all(np.isfinite(dv)) or np.any(dv < 0.0) or np.any(dv > 1.0):
            err(f"C2-AEM-RES: {ctx}/DAMAGE must be finite and in [0, 1]")

    ds_sep = ri["SEPARATED"]
    sep_arr = None
    sep_ok = (
        ds_sep.shape == (T, ni) if ni is not None
        else (ds_sep.ndim == 2 and ds_sep.shape[0] == T)
    )
    if not _dtype_is(ds_sep, "<u1") or not sep_ok:
        want = (T, ni) if ni is not None else (T, "ni")
        err(f"C2-AEM-RES: {ctx}/SEPARATED must be uint8 {want}, got {ds_sep.dtype} {ds_sep.shape}")
    elif ds_sep.size > 0:
        sep_arr = np.asarray(ds_sep[...])
        if not np.all((sep_arr == 0) | (sep_arr == 1)):
            err(f"C2-AEM-RES: {ctx}/SEPARATED values must be in {{0, 1}}")

    if minor >= FORMAT_MINOR_VERSION_AEM_V4:
        for k in ("CRACK_WIDTH", "FORCE", "STATE_CODE"):
            if k not in ri or not isinstance(ri[k], h5py.Dataset):
                err(f"C2-AEM-IFACE-DIAG: {ctx}/{k} missing (required in minor >= 4)")
        if "CRACK_WIDTH" in ri and isinstance(ri["CRACK_WIDTH"], h5py.Dataset):
            ds_cw = ri["CRACK_WIDTH"]
            cw_ok = (ds_cw.shape == (T, ni)) if ni is not None else (ds_cw.ndim == 2 and ds_cw.shape[0] == T)
            if not _dtype_is(ds_cw, "<f8") or not cw_ok:
                err(f"C2-AEM-IFACE-DIAG: {ctx}/CRACK_WIDTH bad dtype/shape {ds_cw.dtype} {ds_cw.shape}")
            elif ds_cw.size > 0:
                cw = np.asarray(ds_cw[...])
                if not np.all(np.isfinite(cw)) or np.any(cw < 0.0):
                    err(f"C2-AEM-IFACE-DIAG: {ctx}/CRACK_WIDTH must be finite and >= 0")
        if "FORCE" in ri and isinstance(ri["FORCE"], h5py.Dataset):
            ds_f = ri["FORCE"]
            nf = 3 if ndim == 2 else 6
            want_comp = "N,V,M" if ndim == 2 else "N,V1,V2,T,M1,M2"
            f_ok = (ds_f.shape == (T, ni, nf)) if ni is not None else (ds_f.ndim == 3 and ds_f.shape[0] == T and ds_f.shape[2] == nf)
            if not _dtype_is(ds_f, "<f8") or not f_ok:
                err(f"C2-AEM-IFACE-DIAG: {ctx}/FORCE bad dtype/shape {ds_f.dtype} {ds_f.shape}")
            elif ds_f.size > 0 and not np.all(np.isfinite(ds_f[...])):
                err(f"C2-AEM-IFACE-DIAG: {ctx}/FORCE has non-finite values")
            got_comp = str(_attr(ds_f, "COMPONENTS")) if "COMPONENTS" in ds_f.attrs else ""
            if got_comp != want_comp:
                err(f"C2-AEM-IFACE-DIAG: {ctx}/FORCE COMPONENTS {got_comp!r} != {want_comp!r}")
        if "STATE_CODE" in ri and isinstance(ri["STATE_CODE"], h5py.Dataset):
            ds_sc = ri["STATE_CODE"]
            sc_ok = (ds_sc.shape == (T, ni)) if ni is not None else (ds_sc.ndim == 2 and ds_sc.shape[0] == T)
            if not _dtype_is(ds_sc, "<u1") or not sc_ok:
                err(f"C2-AEM-IFACE-DIAG: {ctx}/STATE_CODE bad dtype/shape {ds_sc.dtype} {ds_sc.shape}")
            elif ds_sc.size > 0:
                sc = np.asarray(ds_sc[...])
                if np.any(sc > 4):
                    err(f"C2-AEM-STATE: {ctx}/STATE_CODE values must be in 0..4")
                elif sep_arr is not None and sc.shape == sep_arr.shape:
                    if not np.array_equal(sc == 4, sep_arr == 1):
                        err(f"C2-AEM-STATE: {ctx}: (STATE_CODE == 4) must match (SEPARATED == 1)")


def _validate_aem_rebars_results(
    rr: h5py.Group, ctx: str, nr: int | None, t_blocks: int | None, b_steps: np.ndarray | None, err
) -> None:
    if "PARTITION_REDUCTION" not in rr.attrs or _attr(rr, "PARTITION_REDUCTION") != "NONE":
        err(f"C2-AEM-REBAR: {ctx}: PARTITION_REDUCTION must be NONE")
    req = ("STEP", "TIME", "STRAIN", "STRESS", "STATE_CODE")
    missing = [k for k in req if k not in rr or not isinstance(rr[k], h5py.Dataset)]
    if missing:
        err(f"C2-AEM-REBAR: {ctx}: missing datasets {missing}")
        return
    ds_step = rr["STEP"]
    if not _dtype_is(ds_step, "<i4") or ds_step.ndim != 1:
        err(f"C2-AEM-REBAR: {ctx}/STEP must be 1-D int32")
        return
    steps = np.asarray(ds_step[...])
    T = int(steps.shape[0])
    if T < 1 or np.any(np.diff(steps) <= 0):
        err(f"C2-AEM-REBAR: {ctx}/STEP must have T >= 1 strictly increasing entries")
    if t_blocks is not None and T != t_blocks:
        err(f"C2-AEM-REBAR: {ctx}/STEP len {T} != ON_AEM_BLOCKS T={t_blocks}")
    elif b_steps is not None and b_steps.shape == steps.shape and not np.array_equal(steps, b_steps):
        err(f"C2-AEM-REBAR: {ctx}/STEP values differ from ON_AEM_BLOCKS/STEP")

    ds_time = rr["TIME"]
    if not _dtype_is(ds_time, "<f8") or ds_time.shape != (T,) or not np.all(np.isfinite(ds_time[...])):
        err(f"C2-AEM-REBAR: {ctx}/TIME must be finite float64 ({T},)")

    for name in ("STRAIN", "STRESS"):
        ds = rr[name]
        ok_shape = (ds.shape == (T, nr)) if nr is not None else (ds.ndim == 2 and ds.shape[0] == T)
        if not _dtype_is(ds, "<f8") or not ok_shape:
            err(f"C2-AEM-REBAR: {ctx}/{name} bad dtype/shape {ds.dtype} {ds.shape}")
        elif ds.size > 0 and not np.all(np.isfinite(ds[...])):
            err(f"C2-AEM-REBAR: {ctx}/{name} has non-finite values")

    ds_sc = rr["STATE_CODE"]
    ok_sc = (ds_sc.shape == (T, nr)) if nr is not None else (ds_sc.ndim == 2 and ds_sc.shape[0] == T)
    if not _dtype_is(ds_sc, "<u1") or not ok_sc:
        err(f"C2-AEM-REBAR: {ctx}/STATE_CODE bad dtype/shape {ds_sc.dtype} {ds_sc.shape}")
    elif ds_sc.size > 0 and np.any(np.asarray(ds_sc[...]) > 2):
        err(f"C2-AEM-REBAR: {ctx}/STATE_CODE values must be in {{0, 1, 2}}")


def _validate_aem_contacts_results(
    rc: h5py.Group, ctx: str, ndim: int, t_blocks: int | None,
    b_steps: np.ndarray | None, act_contacts: np.ndarray | None,
    block_ids: set[int], err,
) -> None:
    if "PARTITION_REDUCTION" not in rc.attrs or _attr(rc, "PARTITION_REDUCTION") != "NONE":
        err(f"C2-AEM-CONTACTS: {ctx}: PARTITION_REDUCTION must be NONE")
    req = ("STEP", "TIME", "OFFSETS", "POINTS", "FORCE", "PAIR_IDS")
    missing = [k for k in req if k not in rc or not isinstance(rc[k], h5py.Dataset)]
    if missing:
        err(f"C2-AEM-CONTACTS: {ctx}: missing datasets {missing}")
        return
    ds_step = rc["STEP"]
    if not _dtype_is(ds_step, "<i4") or ds_step.ndim != 1:
        err(f"C2-AEM-CONTACTS: {ctx}/STEP must be 1-D int32")
        return
    steps = np.asarray(ds_step[...])
    T = int(steps.shape[0])
    if T < 1 or np.any(np.diff(steps) <= 0):
        err(f"C2-AEM-CONTACTS: {ctx}/STEP must have T >= 1 strictly increasing entries")
    if t_blocks is not None and T != t_blocks:
        err(f"C2-AEM-CONTACTS: {ctx}/STEP len {T} != ON_AEM_BLOCKS T={t_blocks}")
    elif b_steps is not None and b_steps.shape == steps.shape and not np.array_equal(steps, b_steps):
        err(f"C2-AEM-CONTACTS: {ctx}/STEP values differ from ON_AEM_BLOCKS/STEP")

    ds_time = rc["TIME"]
    if not _dtype_is(ds_time, "<f8") or ds_time.shape != (T,) or not np.all(np.isfinite(ds_time[...])):
        err(f"C2-AEM-CONTACTS: {ctx}/TIME must be finite float64 ({T},)")

    ds_off = rc["OFFSETS"]
    if not _dtype_is(ds_off, "<i8") or ds_off.shape != (T + 1,):
        err(f"C2-AEM-CONTACTS: {ctx}/OFFSETS must be int64 ({T + 1},)")
        return
    ov = np.asarray(ds_off[...])
    diffs = np.diff(ov)
    if ov[0] != 0 or np.any(diffs < 0):
        err(f"C2-AEM-CONTACTS: {ctx}/OFFSETS must start at 0 and be non-decreasing")
        return
    C = int(ov[-1])
    if act_contacts is not None and act_contacts.shape == diffs.shape and not np.array_equal(diffs, act_contacts):
        err(f"C2-AEM-CONTACTS: {ctx}/OFFSETS diff != ON_AEM_BLOCKS/ACTIVE_CONTACTS")

    ds_pts = rc["POINTS"]
    if not _dtype_is(ds_pts, "<f8") or ds_pts.shape != (C, ndim):
        err(f"C2-AEM-CONTACTS: {ctx}/POINTS must be float64 ({C}, {ndim})")
    elif C > 0 and not np.all(np.isfinite(ds_pts[...])):
        err(f"C2-AEM-CONTACTS: {ctx}/POINTS has non-finite values")

    ds_f = rc["FORCE"]
    want_comp = "Fx,Fy" if ndim == 2 else "Fx,Fy,Fz"
    if not _dtype_is(ds_f, "<f8") or ds_f.shape != (C, ndim):
        err(f"C2-AEM-CONTACTS: {ctx}/FORCE must be float64 ({C}, {ndim})")
    elif C > 0 and not np.all(np.isfinite(ds_f[...])):
        err(f"C2-AEM-CONTACTS: {ctx}/FORCE has non-finite values")
    got_comp = str(_attr(ds_f, "COMPONENTS")) if "COMPONENTS" in ds_f.attrs else ""
    if got_comp != want_comp:
        err(f"C2-AEM-CONTACTS: {ctx}/FORCE COMPONENTS {got_comp!r} != {want_comp!r}")

    ds_p = rc["PAIR_IDS"]
    if not _dtype_is(ds_p, "<i4") or ds_p.shape != (C, 2):
        err(f"C2-AEM-CONTACTS: {ctx}/PAIR_IDS must be int32 ({C}, 2)")
    elif C > 0 and block_ids:
        pv = np.asarray(ds_p[...])
        if np.any(pv[:, 0] == pv[:, 1]):
            err(f"C2-AEM-CONTACTS: {ctx}/PAIR_IDS has self-contact pair")
        bad0 = set(int(x) for x in pv[:, 0].tolist()) - block_ids
        bad1 = set(int(x) for x in pv[:, 1].tolist()) - (block_ids | {-1})
        if bad0 or bad1:
            err(f"C2-AEM-CONTACTS: {ctx}/PAIR_IDS references unknown block tag")


def _validate_aem_domain_energy(
    r: LadrunoReader, stage: str, kind: str,
    t_blocks: int | None, b_steps: np.ndarray | None, err,
) -> None:
    path = f"{stage}/RESULTS/ON_DOMAIN/energyBalance"
    if path not in r.f:
        if kind == "transient":
            err(f"C2-AEM-ENERGY: {path} missing (required on transient minor-4 AEM stage)")
        return
    eg = r.f[path]
    if not isinstance(eg, h5py.Group):
        err(f"C2-AEM-ENERGY: {path} must be a group")
        return
    if "PARTITION_REDUCTION" not in eg.attrs or _attr(eg, "PARTITION_REDUCTION") not in ("NONE", "UNSUPPORTED"):
        err(f"C2-AEM-ENERGY: {path}: PARTITION_REDUCTION must be NONE or UNSUPPORTED")
    raw_comp = str(_attr(eg, "COMPONENTS")) if "COMPONENTS" in eg.attrs else ""
    comps = [c.strip() for c in raw_comp.split(",") if c.strip()]
    if comps[:6] != ["KE", "IE", "DW", "ULW", "RES", "ERR"]:
        err(f"C2-AEM-ENERGY: {path}: COMPONENTS {comps!r} must start with KE,IE,DW,ULW,RES,ERR")
    req = ("ID", "STEP", "TIME", "DATA")
    missing = [k for k in req if k not in eg or not isinstance(eg[k], h5py.Dataset)]
    if missing:
        err(f"C2-AEM-ENERGY: {path}: missing datasets {missing}")
        return
    for name in req:
        check_filters(eg[name], f"{path}/{name}", err, "C2-AEM-FILTER")
    ids = np.asarray(eg["ID"][...]).reshape(-1)
    if ids.shape != (1,) or int(ids[0]) != 0:
        err(f"C2-AEM-ENERGY: {path}/ID must be [[0]] (synthetic domain id 0)")
    steps = np.asarray(eg["STEP"][...]).reshape(-1)
    T = int(steps.shape[0])
    if t_blocks is not None and T != t_blocks:
        err(f"C2-AEM-ENERGY: {path}/STEP len {T} != ON_AEM_BLOCKS T={t_blocks}")
    elif b_steps is not None and b_steps.shape == steps.shape and not np.array_equal(steps, b_steps):
        err(f"C2-AEM-ENERGY: {path}/STEP values differ from ON_AEM_BLOCKS/STEP")
    ds_data = eg["DATA"]
    ncomp = len(comps)
    if not _dtype_is(ds_data, "<f8") or ds_data.shape != (T, 1, ncomp):
        err(f"C2-AEM-ENERGY: {path}/DATA must be float64 ({T}, 1, {ncomp}), got {ds_data.dtype} {ds_data.shape}")
    elif ds_data.size > 0 and not np.all(np.isfinite(ds_data[...])):
        err(f"C2-AEM-ENERGY: {path}/DATA has non-finite values")
