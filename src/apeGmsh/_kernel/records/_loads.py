"""Load records — post-mesh resolved nodal/element loads.

These dataclasses carry the concrete output of
:class:`~apeGmsh.mesh._load_resolver.LoadResolver` after meshing.
Records are solver-agnostic — any adapter (OpenSees, Abaqus,
Code_Aster, …) can consume them.

The corresponding pre-mesh :class:`LoadDef` definitions live in
:mod:`apeGmsh._kernel.defs.loads`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar


@dataclass
class LoadRecord:
    """Base class for all resolved load records."""
    kind: str
    pattern: str = "default"
    name: str | None = None

    # ADR 0038 §"Tag-reference rewrite checklist" — Phase 3B.2a
    # rewrite cover-set declaration.  Subclasses override.
    tag_rewrite_spec: ClassVar[dict] = {
        "tag_fields_scalar": (),
        "tag_fields_array": (),
        "name_fields": (),
    }


@dataclass
class NodalLoadRecord(LoadRecord):
    """Force and/or moment at a single node.

    ``force_xyz`` and ``moment_xyz`` are pure 3D spatial vectors (or
    ``None`` when absent). The record is DOF-agnostic — mapping onto
    a solver's DOF space is the caller's responsibility.

    ``basis`` (ADR 0091) records which shape-function family a
    **consistent** reduction integrated against — ``"lagrange"`` or
    ``"bernstein"`` — so the OpenSees bridge can warn when e.g. a
    Lagrange-consistent surface load is imported onto Bézier
    control-value elements (the TIMs T2 mechanism). ``None`` for every
    basis-insensitive record: point loads, tributary lumping (the
    gravity/volume equal split included), resultants, and consistent
    gravity/volume loads on degree-1 elements, where the bases coincide.

    ``source`` (#1338) is the ``kind`` of the pre-mesh definition the
    record was reduced from, one of
    :class:`~apeGmsh._kernel.records._kinds.NodalLoadSource` — so a
    consumer can tell a reduced self-weight (``"gravity"`` /
    ``"body"``) from a reduced line or surface load after the
    definitions are gone. ``None`` means unknown: a record synthesized
    without a definition (the bridge's moment-tensor pairs), or one
    read from a file older than neutral schema 2.35.0. A consumer that
    discriminates on it must treat ``None`` as "could be either".
    """
    kind: str = field(init=False, default="nodal")
    node_id: int = 0
    force_xyz: tuple[float, float, float] | None = None
    moment_xyz: tuple[float, float, float] | None = None
    basis: str | None = None
    source: str | None = None

    # ADR 0038 §"Tag-reference rewrite checklist" — node_id is a tag
    # reference.  ``name`` is the optional caller label and gets
    # namespace-prefixed.  ``pattern`` is FILTER-verdict (host owns
    # pattern names; load-patterns themselves don't survive compose
    # per ADR 0038 §"Merge semantics") — leaving it un-namespaced lets
    # module loads reference the host's pattern names directly.
    tag_rewrite_spec: ClassVar[dict] = {
        "tag_fields_scalar": ("node_id",),
        "tag_fields_array": (),
        "name_fields": ("name",),
    }


@dataclass
class ElementLoadRecord(LoadRecord):
    """Element-level load command (e.g. ``eleLoad -beamUniform``)."""
    kind: str = field(init=False, default="element")
    element_id: int = 0
    load_type: str = ""             # "beamUniform", "surfacePressure", "bodyForce", ...
    params: dict = field(default_factory=dict)

    # ADR 0038 §"Tag-reference rewrite checklist" — element_id is a
    # tag reference; ``name`` is namespaced; ``pattern`` is host-owned
    # (FILTER-verdict per ADR 0038 §"Merge semantics").
    tag_rewrite_spec: ClassVar[dict] = {
        "tag_fields_scalar": ("element_id",),
        "tag_fields_array": (),
        "name_fields": ("name",),
    }


@dataclass
class SPRecord(LoadRecord):
    """Single-point constraint: prescribed displacement or homogeneous fix.

    One record per DOF per node.  When ``is_homogeneous`` is ``True``
    the downstream emitter can use ``ops.fix()``; otherwise it must use
    ``ops.sp(node, dof, value)``.
    """
    kind: str = field(init=False, default="sp")
    node_id: int = 0
    dof: int = 1                    # 1-based DOF index
    value: float = 0.0
    is_homogeneous: bool = True

    # ADR 0038 §"Tag-reference rewrite checklist" — node_id is a tag
    # reference; ``name`` is namespaced; ``pattern`` is host-owned
    # (FILTER-verdict per ADR 0038 §"Merge semantics").
    tag_rewrite_spec: ClassVar[dict] = {
        "tag_fields_scalar": ("node_id",),
        "tag_fields_array": (),
        "name_fields": ("name",),
    }


__all__ = [
    "LoadRecord",
    "NodalLoadRecord",
    "ElementLoadRecord",
    "SPRecord",
]
