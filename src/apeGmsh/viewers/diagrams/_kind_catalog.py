"""Kind catalog — what diagram kinds are available for a Results file.

Replaces the topology-first ``_family_catalog`` with a kind-first
walker. The user's mental model is to **stack layers** (contour +
vector glyph + line force + …); each layer is identified by its
*kind*, and the data that feeds it is a secondary choice inside the
creation form.

The catalog is read once per viewer session. Each :class:`KindEntry`
records the data options the kind can render against this particular
file — empty options means the kind has no recordings to draw, so the
UI greys it out with a tooltip.

Kinds with ``requires_data=False`` (e.g. Constraints) have no Data
dropdown — the UI skips that row in the creation form. The Loads
kind uses ``requires_data=True`` with the data combo bound to load
pattern names rather than canonical components.

Note: deformation is not a catalog kind. It is per-geometry state
(``set_deformation`` → ``☐ Deform`` + scale on a geometry) that warps
that geometry's ``scene.grid.points`` at every step; every layer that
paints on the substrate inherits the deformed shape. (The legacy
``deformed_shape`` diagram was retired in ADR 0058 S4.)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Iterable, Optional

from ...opensees._response_catalog import split_canonical_component
from ._kinds import all_kinds

if TYPE_CHECKING:
    from ._director import ResultsDirector


# ---------------------------------------------------------------------
# Catalog rows
# ---------------------------------------------------------------------

@dataclass(frozen=True)
class KindEntry:
    """One catalog row — a diagram kind with its data options for this file.

    Attributes
    ----------
    kind_id
        Diagram-class registry key (``"contour"``, ``"vector_glyph"``, …).
    label
        User-facing display name in the Kind dropdown.
    requires_data
        Whether the creation form needs a Data combo. Loads /
        Constraints / Gauss markers don't pick a component.
    data_options
        Component / prefix names this kind can render. For
        ``vector_glyph`` these are *prefixes* (``"displacement"``)
        because the kind reads x/y/z together; for everything else
        these are full canonical names (``"stress_xx"``).
        Empty = nothing in this file feeds the kind → the UI disables
        the row.
    default_data
        Pre-selected entry in the Data combo. ``None`` for kinds with
        ``requires_data=False`` or empty ``data_options``.
    topology_hint
        Optional topology to set on the diagram's style at construction
        time (``"gauss"`` for Contour against gauss data, etc.).
        ``None`` lets the diagram class decide.
    enabled
        Mirror of ``bool(data_options) or not requires_data`` — kept
        as an explicit attribute so UI code reads it directly.
    """
    kind_id: str
    label: str
    requires_data: bool
    data_options: tuple[str, ...]
    default_data: Optional[str] = None
    topology_hint: Optional[str] = None
    enabled: bool = True


# ---------------------------------------------------------------------
# Component prefix helpers
# ---------------------------------------------------------------------

# Canonical axis ordering for sorting components within a family.
_AXIS_ORDER: dict[str, int] = {
    "x":  0, "y":  1, "z":  2,
    "xx": 10, "yy": 11, "zz": 12, "xy": 13, "yz": 14, "xz": 15,
}


def _component_sort_key(name: str) -> tuple[int, str]:
    parts = split_canonical_component(name)
    if parts is None:
        return (999, name)
    return (_AXIS_ORDER.get(parts[1], 99), name)


def _vector_prefixes(components: Iterable[str]) -> list[str]:
    """Return prefixes that have ≥ 1 axis component in the iterable.

    A vector glyph reads x/y/z together but the diagram tolerates
    missing axes (they stay zero in ``_vec``), so a prefix with even
    one recorded axis is renderable. Per-axis catalog entries handle
    the single-component case naturally — picking ``displacement_x``
    on a file that only recorded x produces the same diagram as
    picking the prefix.
    """
    by_prefix: dict[str, set[str]] = {}
    for name in components:
        parts = split_canonical_component(name)
        if parts is None:
            continue
        prefix, suf = parts
        # Skip tensor suffixes — vectors are x/y/z only.
        if suf not in {"x", "y", "z"}:
            continue
        by_prefix.setdefault(prefix, set()).add(suf)
    return sorted(by_prefix.keys())


def resolve_vector_prefix(component: str) -> str:
    """Return the prefix half of a vector-glyph data selection.

    The selection is either a bare prefix (``"displacement"``) or one
    of its canonical axes (``"displacement_z"``); either way, return
    ``"displacement"``. Used to derive ``VectorGlyphStyle.components``
    so the diagram reads the right field whether the user picked the
    resultant or a single axis.
    """
    parts = split_canonical_component(component)
    if parts is not None and parts[1] in {"x", "y", "z"}:
        return parts[0]
    return component


# ---------------------------------------------------------------------
# Available-components per topology (mirrors the Add Diagram routing)
# ---------------------------------------------------------------------

def _available_components(scoped: object, topology: str) -> list[str]:
    """Pull ``available_components()`` from the right composite."""
    try:
        if topology == "nodes":
            return sorted(scoped.nodes.available_components())
        if topology == "elements":
            return sorted(scoped.elements.nodal_forces.available_components())
        if topology == "gauss":
            return sorted(scoped.elements.gauss.available_components())
        if topology == "line_stations":
            return sorted(
                scoped.elements.line_stations.available_components()
            )
        if topology == "fibers":
            return sorted(scoped.elements.fibers.available_components())
        if topology == "layers":
            return sorted(scoped.elements.layers.available_components())
        if topology == "springs":
            return sorted(scoped.elements.springs.available_components())
    except Exception:
        return []
    return []


def _load_patterns_with_forces(director: "ResultsDirector") -> list[str]:
    """Return load pattern names that have at least one non-zero force.

    Patterns with only moments are excluded — the LoadsDiagram draws
    forces only, so a moments-only pattern would attach to nothing.
    Data source is ``director.fem.nodes.loads`` (FEM-side records),
    not the Results composite.
    """
    fem = getattr(director, "fem", None)
    if fem is None:
        return []
    try:
        ns_loads = fem.nodes.loads
    except Exception:
        return []
    out: list[str] = []
    try:
        patterns = list(ns_loads.patterns())
    except Exception:
        return []
    for p in patterns:
        try:
            records = ns_loads.by_pattern(p)
        except Exception:
            continue
        for r in records:
            f = getattr(r, "force_xyz", None)
            if f is None:
                continue
            if any(abs(float(v)) > 0.0 for v in f):
                out.append(p)
                break
    return out


def _union_across_stages(
    director: "ResultsDirector", topology: str,
) -> list[str]:
    """Union ``available_components()`` for ``topology`` across every stage."""
    out: set[str] = set()
    try:
        stages = list(director.stages())
    except Exception:
        return []
    for s in stages:
        sid = getattr(s, "id", None)
        if sid is None:
            continue
        try:
            scoped = director.results.stage(sid)
        except Exception:
            continue
        for comp in _available_components(scoped, topology):
            out.add(comp)
    return sorted(out)


# ---------------------------------------------------------------------
# Public — build the catalog for a Results
# ---------------------------------------------------------------------


def build_catalog(director: "ResultsDirector") -> list[KindEntry]:
    """Walk the file once and emit one :class:`KindEntry` per kind.

    Kinds and their order come from the declarative kind registry
    (:mod:`._kinds`, ADR 0058 S0) — entries registered with
    ``in_catalog=False`` (``section_cut``) are
    skipped. Disabled kinds (no data feeds them) are still returned —
    the UI greys them out rather than hiding them, so the user can see
    what *isn't* in the file.
    """
    out: list[KindEntry] = []
    for kdef in all_kinds():
        if not kdef.in_catalog:
            continue
        kind_id = kdef.kind_id
        label = kdef.label
        requires_data = kdef.requires_data
        primary = kdef.data_topology or ""
        # Compute the candidate Data list for each kind.
        if kind_id == "contour":
            # Union of nodes + gauss scalars; sorted by canonical axis.
            comps = sorted(
                set(_union_across_stages(director, "nodes"))
                | set(_union_across_stages(director, "gauss")),
                key=_component_sort_key,
            )
            data_options = tuple(comps)
            topology_hint = None
        elif kind_id == "vector_glyph":
            # For every recorded vector prefix, expose the prefix
            # (resultant) plus the per-axis canonical names that are
            # actually recorded. The resultant entry tolerates
            # partially-recorded vectors — missing axes stay zero in
            # ``_vec`` — so a file with only ``displacement_x`` still
            # offers a usable ``displacement`` resultant entry that
            # renders an x-aligned arrow.
            nodal = _union_across_stages(director, "nodes")
            nodal_set = set(nodal)
            opts: list[str] = []
            for prefix in _vector_prefixes(nodal):
                opts.append(prefix)
                for axis in ("x", "y", "z"):
                    comp = f"{prefix}_{axis}"
                    if comp in nodal_set:
                        opts.append(comp)
            data_options = tuple(opts)
            topology_hint = "nodes"
        elif kind_id == "layer_cracks":
            # Needs the whole per-layer crack vector set; the one Data
            # entry is the opening it colours by.
            from apeGmsh.results._layer_cracks import LAYER_CRACK_COMPONENTS
            lay = set(_union_across_stages(director, "layers"))
            ok = all(c in lay for c in LAYER_CRACK_COMPONENTS)
            data_options = ("crack_width",) if ok else ()
            topology_hint = None
        elif kind_id == "hinge_marker":
            # The per-end hinge channels (hinge_*, chord_rotation_*).
            from apeGmsh.results.readers._ladruno_element_io import (
                HINGE_STATION_COMPONENTS,
            )
            ls = set(_union_across_stages(director, "line_stations"))
            data_options = tuple(sorted(
                (c for c in ls if c in HINGE_STATION_COMPONENTS),
                key=_component_sort_key,
            ))
            topology_hint = None
        elif kind_id == "loads":
            # Pattern names that have at least one record with a
            # non-zero force vector. Moments-only patterns are hidden
            # since the diagram only renders forces today.
            data_options = tuple(_load_patterns_with_forces(director))
            topology_hint = None
        elif kind_id == "reactions":
            # Reactions Data combo: ``reactions`` (resultant) is offered
            # iff the file carries any reaction recording at all; the
            # per-axis options are pruned to axes that actually have a
            # ``reaction_force_<axis>`` slab. Moments contribute to the
            # resultant entry but never to per-axis ones.
            # (This branch sat *below* the generic ``requires_data``
            # branch until ADR 0058 S0 and was unreachable — reactions
            # listed every nodal component instead of these options.)
            nodal = set(_union_across_stages(director, "nodes"))
            any_reaction = any(
                comp in nodal for comp in (
                    "reaction_force_x",
                    "reaction_force_y",
                    "reaction_force_z",
                    "reaction_moment_x",
                    "reaction_moment_y",
                    "reaction_moment_z",
                )
            )
            opts: list[str] = []
            if any_reaction:
                opts.append("reactions")
            for option, force_comp in (
                ("reaction_x", "reaction_force_x"),
                ("reaction_y", "reaction_force_y"),
                ("reaction_z", "reaction_force_z"),
            ):
                if force_comp in nodal:
                    opts.append(option)
            out.append(KindEntry(
                kind_id=kind_id, label=label,
                requires_data=True,
                data_options=tuple(opts),
                default_data=opts[0] if opts else None,
                topology_hint=None,
                enabled=bool(opts),
            ))
            continue
        elif requires_data:
            # All other data-bound kinds use their primary topology
            # only — no fallback. Primary topology empty → kind
            # disabled.
            comps = sorted(
                _union_across_stages(director, primary),
                key=_component_sort_key,
            )
            data_options = tuple(comps)
            topology_hint = None
        else:
            # No-data kinds (gauss markers): "enabled" iff their
            # primary topology has *any* recordings (so we don't show
            # a Gauss-points marker layer for a file with no gauss
            # data).
            primary_has_data = bool(
                _union_across_stages(director, primary)
            )
            data_options = ()
            topology_hint = None
            out.append(KindEntry(
                kind_id=kind_id, label=label,
                requires_data=False,
                data_options=(),
                default_data=None,
                topology_hint=topology_hint,
                enabled=primary_has_data,
            ))
            continue

        default = data_options[0] if data_options else None
        out.append(KindEntry(
            kind_id=kind_id, label=label,
            requires_data=True,
            data_options=data_options,
            default_data=default,
            topology_hint=topology_hint,
            enabled=bool(data_options),
        ))
    return out
