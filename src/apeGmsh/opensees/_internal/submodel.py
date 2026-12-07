"""``OpenSeesModel.submodel``: a region of an archived model, every tag kept.

The cut runs on the archived records, so nothing is re-planned: a node, a
FEM element, a minted ``CorotTruss`` and a reinforce tie keep the tag the
full build gave them, and a history recorded on the full model maps onto
the submodel one to one.

Rules (the caller names the *inside* nodes):

* an element stays when at least one of its nodes is inside; the nodes of
  the kept elements are the kept nodes;
* a reinforce tie stays when its rebar node, its hosts and its bar nodes
  are all kept;
* the *boundary* is the kept nodes that are not inside. It becomes a
  node label (``boundary_name``) and carries no SP: the caller drives it;
* a fix, a nodal load or an SP stays when its node is kept; recorders are
  dropped (the caller declares the submodel's own);
* the neutral zone is cut to match (:func:`~apeGmsh.mesh._fem_subset.fem_subset`).

What the cut does not know how to restrict refuses by name.
"""
from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..opensees_model import OpenSeesModel


def _tie_nodes(args: "tuple[Any, ...]") -> list[int]:
    """The node tags of one ``LadrunoEmbeddedRebar`` argument row."""
    rebar, nhost = int(args[0]), int(args[1])
    nodes = [rebar, *(int(a) for a in args[2:2 + nhost])]
    rest = list(args[2 + nhost:])
    if "-barNodes" in rest:
        k = rest.index("-barNodes") + 1
        while k < len(rest) and not isinstance(rest[k], str):
            nodes.append(int(rest[k]))
            k += 1
    return nodes


_STAGE_EMPTY = (
    "fixes", "masses", "recorders", "owned_element_ids", "owned_node_ids",
    "activated_pgs", "remove_elements", "remove_sps", "equal_dofs", "rigid_links",
    "rigid_diaphragms", "embedded_nodes", "equation_constraints", "regions",
    "initial_stress", "rayleighs", "update_parameters", "update_material_stages",
)


def _cut_pattern(p: Any, kn: set[int], ke: set[int]) -> "tuple[Any, list[bool]]":
    loads = [int(ld.target) in kn for ld in p.loads]
    if p.sps or p.sp_holds:
        raise NotImplementedError("submodel: a load pattern with sp rows cannot be cut yet")
    eles = [all(int(t) in ke for t in _ele_targets(el)) for el in p.ele_loads]
    if not all(eles):
        raise NotImplementedError("submodel: a pattern whose element loads reach cut elements cannot be cut yet")
    new = dataclasses.replace(p, loads=tuple(ld for ld, k in zip(p.loads, loads) if k))
    return new, loads


def _ele_targets(el: Any) -> Iterable[int]:
    t = getattr(el, "targets", None) or getattr(el, "elements", None) or ()
    return t


def submodel(
    model: "OpenSeesModel",
    inside: Iterable[int],
    *,
    boundary_name: str = "Cut",
    stages: str = "keep",
) -> "OpenSeesModel":
    from ...mesh._fem_subset import fem_subset

    if stages not in ("keep", "patterns"):
        raise ValueError(f"submodel: stages={stages!r}; expected 'keep' or 'patterns'")
    if stages == "patterns" and len(model._stages) > 1:
        raise NotImplementedError(
            "submodel(stages='patterns'): a model with more than one stage cannot be "
            "flattened; its stages run in sequence, with loadConst between them")

    inside_set = {int(i) for i in inside}
    fem_ids = {int(i) for i in model.fem.nodes.ids}
    if not inside_set:
        raise ValueError("submodel: no node is inside")
    if not inside_set <= fem_ids:
        raise ValueError("submodel: inside nodes must be FEM nodes")
    for what in ("_mp_constraints", "_masses", "_patterns", "_regions", "_partitions",
                 "_initial_stress", "_commands", "_dampings"):
        if getattr(model, what):
            raise NotImplementedError(f"submodel: a model with {what.lstrip('_')} cannot be cut yet")

    els = model._elements
    cell_conn = {int(eid): tuple(int(n) for n in conn)
                 for g in model.fem.elements for eid, conn in zip(g.ids, g.connectivity)}

    def conn_of(r: Any) -> "tuple[int, ...]":
        # A FEM-backed record's nodes are its cell's; a minted one carries its own.
        if int(r.fem_eid) >= 0:
            return cell_conn[int(r.fem_eid)]
        if not r.connectivity:
            raise NotImplementedError(
                f"submodel: element {r.tag} ({r.type_token}) has no nodes to place it by")
        return tuple(int(n) for n in r.connectivity)

    conns = [conn_of(r) for r in els]
    keep_el = [any(n in inside_set for n in c) for c in conns]
    kn: set[int] = set()
    for c, k in zip(conns, keep_el):
        if k:
            kn.update(c)
    ke_tags = {int(r.tag) for r, k in zip(els, keep_el) if k}

    keep_tie = [all(n in kn for n in _tie_nodes(t.args)) for t in model._embedded_rebars]
    keep_fix = [int(f.tag) in kn for f in model._fixes]
    boundary = kn - inside_set

    # Neutral cells: those an archived element emits follow it; a cell no
    # element emits (a face or line group) stays when all its nodes stay.
    emitted = {int(r.fem_eid): k for r, k in zip(els, keep_el) if int(r.fem_eid) >= 0}
    keep_cells: set[int] = set()
    for g in model.fem.elements:
        for eid, conn in zip(g.ids, g.connectivity):
            eid = int(eid)
            if eid in emitted:
                if emitted[eid]:
                    keep_cells.add(eid)
            elif all(int(n) in kn for n in conn):
                keep_cells.add(eid)
    fem = fem_subset(model.fem, kn, keep_cells, boundary=boundary,
                     boundary_name=boundary_name)

    stages_out = []
    load_masks: dict[tuple[int, int], list[bool]] = {}
    for si, st in enumerate(model._stages):
        for f in _STAGE_EMPTY:
            if getattr(st, f, ()):
                raise NotImplementedError(f"submodel: a stage with {f} cannot be cut yet")
        pats = []
        for pi, p in enumerate(st.patterns):
            newp, mask = _cut_pattern(p, kn, ke_tags)
            load_masks[(si, pi)] = mask
            pats.append(newp)
        stages_out.append(dataclasses.replace(st, patterns=tuple(pats)))

    if model._recorders:
        warnings.warn(
            f"submodel: the {len(model._recorders)} recorder(s) of the full model are "
            "dropped; declare the submodel's own.", stacklevel=3)

    masks = {
        "element": keep_el, "fix": keep_fix, "embedded_rebar": keep_tie,
        "mp_constraint_comment": keep_tie,
    }
    program = model._program
    global_patterns: tuple[Any, ...] = ()
    if stages == "patterns":
        # The stage's patterns become model-level ones and its analysis goes:
        # the deck builds the model and declares the loads, and the caller's
        # driver constrains the boundary and runs the analysis itself.
        global_patterns = tuple(p for st in stages_out for p in st.patterns)
        stages_out = []
        load_masks = {(-1, pi): m for (_si, pi), m in load_masks.items()}
        program = _flatten_stage(program)

    program = _remap_program(program, masks, load_masks, n_nodes=len(kn))

    decls = _cut_declarations(model._declarations, keep_fix=keep_fix, kept_tags=ke_tags,
                              drop_kinds=_CHAIN_KINDS if stages == "patterns" else ())

    return dataclasses.replace(
        model,
        _declarations=decls,
        _fem=fem,
        _snapshot_id=fem.snapshot_id,
        _elements=tuple(r for r, k in zip(els, keep_el) if k),
        _fixes=tuple(f for f, k in zip(model._fixes, keep_fix) if k),
        _embedded_rebars=tuple(t for t, k in zip(model._embedded_rebars, keep_tie) if k),
        _recorders=(),
        _stages=tuple(stages_out),
        _patterns=global_patterns,
        _nodes_ndf={n: d for n, d in model._nodes_ndf.items() if int(n) in kn},
        _program=program,
    )


def _remap_program(
    program: "tuple[Any, ...]",
    masks: "dict[str, list[bool]]",
    load_masks: "dict[tuple[int, int], list[bool]]",
    *,
    n_nodes: int,
) -> "tuple[Any, ...]":
    """The call log with each filtered store's runs re-indexed (and dropped
    where nothing of them stays), and the emit indexes renumbered."""
    def new_index(mask: list[bool]) -> list[int]:
        out, k = [], 0
        for m in mask:
            out.append(k)
            k += m
        return out

    idx = {m: new_index(v) for m, v in masks.items()}
    lidx = {k: new_index(v) for k, v in load_masks.items()}
    pattern_seen: dict[int, int] = {}
    cur: "tuple[int, int] | None" = None
    out = []
    nxt = program[0].first if program else 1
    for run in program:
        m = run.method
        row, count = run.row, run.count
        if m == "recorder":
            continue
        if m == "node":
            count = n_nodes
        elif m in masks:
            sl = masks[m][row:row + count]
            if not any(sl):
                continue
            first_kept = row + sl.index(True)
            row, count = idx[m][first_kept], sum(sl)
        elif m == "pattern_open":
            k = pattern_seen.get(run.stage, 0)
            pattern_seen[run.stage] = k + 1
            cur = (run.stage, k)
        elif m == "load":
            mask = load_masks.get(cur) if cur is not None else None
            if cur is None or mask is None:
                raise NotImplementedError("submodel: a global load pattern cannot be cut yet")
            sl = mask[row:row + count]
            if not any(sl):
                continue
            first_kept = row + sl.index(True)
            row, count = lidx[cur][first_kept], sum(sl)
        out.append(dataclasses.replace(run, first=nxt, row=row, count=count))
        nxt += count
    return tuple(out)


_CHAIN_KINDS = ("constraints", "numberer", "system", "test", "algorithm",
                "integrator", "analysis")
_PATTERN_METHODS = ("pattern_open", "load", "pattern_close")


def _flatten_stage(program: "tuple[Any, ...]") -> "tuple[Any, ...]":
    """The call log with the one stage's pattern rows made model-level and
    every other row of the stage (open, domain change, chain, analyze,
    close) gone."""
    out = []
    for run in program:
        if run.stage < 0:
            out.append(run)
        elif run.method in _PATTERN_METHODS:
            out.append(dataclasses.replace(run, stage=-1))
    return tuple(out)


def _cut_declarations(
    table: Any, *, keep_fix: list[bool], kept_tags: set[int],
    drop_kinds: "tuple[str, ...]" = (),
) -> Any:
    """``/opensees/decls`` with the cut rows and tags gone.

    ``rows`` is one declaration per record of a tagless store: the fix rows
    follow the kept fixes, the recorder rows go with the recorders. A tag
    run of an element declaration keeps only its kept tags (split where a
    gap opens); a recorder's run goes.
    """
    if table is None:
        return None
    from types import MappingProxyType

    rows: dict[str, tuple[int, ...]] = {}
    for store, decl in table.rows.items():
        if store == "recorders" or store.endswith("/recorders"):
            continue
        if store == "bcs/fix":
            if len(decl) != len(keep_fix):
                raise RuntimeError("submodel: /opensees/decls bcs/fix rows do not match the fixes")
            rows[store] = tuple(d for d, k in zip(decl, keep_fix) if k)
            continue
        if "/bcs/" in store or "/patterns/" in store:
            # A stage's fixes or a pattern's rows: the cut refuses those
            # stores above, so a row here would outlive its record.
            raise NotImplementedError(f"submodel: declaration rows of {store!r} cannot be cut yet")
        rows[store] = tuple(decl)
    tags: list[tuple[str, int, int, int]] = []
    for kind, first, count, decl in table.tags:
        if kind == "recorder" or kind in drop_kinds:
            continue
        if kind != "element":
            tags.append((kind, first, count, decl))
            continue
        run: list[int] = []
        for t in range(first, first + count):
            if t in kept_tags:
                if run and t != run[-1] + 1:
                    tags.append((kind, run[0], len(run), decl))
                    run = []
                run.append(t)
            elif run:
                tags.append((kind, run[0], len(run), decl))
                run = []
        if run:
            tags.append((kind, run[0], len(run), decl))
    return dataclasses.replace(table, rows=MappingProxyType(rows), tags=tuple(tags))
