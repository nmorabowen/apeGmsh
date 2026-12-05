"""INV-2 of ADR 0136: the driver proves the declarations re-resolved.

After each iteration the driver takes a :class:`DeclarationCensus` of the
broker and compares it with the previous iteration's: the pair count of every
interface and tie, the summed force and moment of every nodal load group, and
the decoupled-node declarations. A change raises :class:`InvariantBroken`.
The census reads counts and sums, never coordinates, so it adds no
point-coincidence tolerance.

Two ``build`` habits are refused before the broker exists: a
``g.mesh_selection`` set (it names mesh tags, which no rebuild re-resolves),
and a ``g.decouple_node`` def carried in from an earlier session (its ``tag``
was minted against that session's mesh).

The package's error classes live here, the lowest module of the package, so
the estimator adapters and the driver share them without an import cycle.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

from apeGmsh._kernel.records._kinds import ConstraintKind, NodalLoadSource

__all__ = [
    "AdaptError",
    "AdaptRefused",
    "DeclarationCensus",
    "InvariantBroken",
    "census",
    "compare",
    "refuse_build_state",
]

#: Relative tolerance on a load group's summed vector. It absorbs the
#: round-off of summing the same total over a different number of nodes; it
#: is not a distance and compares no coordinates.
SUM_RTOL = 1e-9


class AdaptError(RuntimeError):
    """Base of the errors ``apeGmsh.adapt`` raises."""


class AdaptRefused(AdaptError):
    """The driver refused an argument, a ``build`` or an estimate.

    ``reason`` is one word a test or a caller can match; ``detail`` says what
    was refused and where.
    """

    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


class InvariantBroken(AdaptError):
    """INV-2: a declaration resolved differently from the previous iteration."""

    def __init__(self, k: int, changes: Sequence[str]) -> None:
        listed = "; ".join(changes)
        super().__init__(
            f"INV-2 broken at iteration {k}: the declarations did not "
            f"re-resolve as at iteration {k - 1}: {listed}")
        self.k = k
        self.changes = tuple(changes)


@dataclass(frozen=True)
class DeclarationCensus:
    """What INV-2 compares between two iterations.

    - ``pairs``: ``(kind, name) -> count`` for every interface pair
      (``fem.elements.interfaces``) and tie interpolation
      (``fem.elements.constraints``, kind ``"tie"``);
    - ``loads``: ``(pattern, name, source) -> (Fx, Fy, Fz, Mx, My, Mz)``,
      summed over the nodal load records of each group;
    - ``decoupled``: ``(source, label) -> count`` of the session's
      ``g.decouple_node`` (source ``""``) and ``g.decouple_node_set``
      declarations.
    """

    pairs: Mapping[tuple[str, Optional[str]], int]
    loads: Mapping[tuple[str, Optional[str], str], tuple[float, ...]]
    decoupled: Mapping[tuple[str, Optional[str]], int]


def refuse_build_state(g: Any, k: int, seen_decoupled: Sequence[Any]) -> None:
    """Refuse what ``build`` may not leave on session ``k`` (INV-2).

    ``seen_decoupled`` holds the decoupled-node defs of every earlier
    session; a def among them, or one whose ``tag`` is already set before
    this session's broker exists, was carried across iterations.
    """
    if len(g.mesh_selection):
        raise AdaptRefused(
            "mesh-selection",
            f"iteration {k}: build(g) created {len(g.mesh_selection)} "
            f"g.mesh_selection set(s). A mesh selection names mesh tags, "
            f"which a rebuild does not re-resolve; select by label or "
            f"physical group instead")
    for defn in g.decoupled_nodes.node_defs:
        carried = any(defn is old for old in seen_decoupled)
        if carried or defn.tag is not None:
            raise AdaptRefused(
                "carried-decoupled",
                f"iteration {k}: the g.decouple_node def labelled "
                f"{defn.label!r} already holds tag {defn.tag} from an earlier "
                f"session. Declare it again in build(g) on every iteration")


def census(g: Any, fem: Any) -> DeclarationCensus:
    """Take the INV-2 census of session ``g`` and its broker ``fem``."""
    pairs: Counter[tuple[str, Optional[str]]] = Counter()
    for rec in fem.elements.interfaces:
        pairs[(ConstraintKind.INTERFACE, rec.name)] += 1
    for rec in fem.elements.constraints.by_kind(ConstraintKind.TIE):
        pairs[(ConstraintKind.TIE, rec.name)] += 1

    if len(fem.elements.loads):
        kinds = sorted({str(r.load_type) for r in fem.elements.loads})
        raise AdaptRefused(
            "element-load",
            f"{len(fem.elements.loads)} element-form load record(s) "
            f"({', '.join(kinds)}): INV-2 sums nodal loads only and cannot "
            f"prove an element-form load re-resolved. Declare it with "
            f"target_form='nodal'")
    loads: dict[tuple[str, Optional[str], str], list[float]] = {}
    for rec in fem.nodes.loads:
        if rec.source not in NodalLoadSource.ALL:
            raise AdaptRefused(
                "load-source",
                f"nodal load {rec.name!r} on node {rec.node_id} has source "
                f"{rec.source!r}, not one of {sorted(NodalLoadSource.ALL)}")
        total = loads.setdefault((rec.pattern, rec.name, rec.source), [0.0] * 6)
        for i, v in enumerate(tuple(rec.force_xyz or (0.0, 0.0, 0.0))
                              + tuple(rec.moment_xyz or (0.0, 0.0, 0.0))):
            total[i] += float(v)

    decoupled: Counter[tuple[str, Optional[str]]] = Counter()
    for defn in g.decoupled_nodes.node_defs:
        decoupled[("", defn.label)] += 1
    for sdef in g.decoupled_nodes.node_set_defs:
        decoupled[(sdef.source, sdef.label)] += 1

    return DeclarationCensus(
        pairs=dict(pairs),
        loads={key: tuple(v) for key, v in loads.items()},
        decoupled=dict(decoupled))


def _same_sum(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
    scale = max(abs(x) for x in a + b)
    return all(math.isclose(x, y, rel_tol=SUM_RTOL, abs_tol=SUM_RTOL * scale)
               for x, y in zip(a, b))


def compare(prev: DeclarationCensus, cur: DeclarationCensus, k: int) -> None:
    """Raise :class:`InvariantBroken` when ``cur`` differs from ``prev``."""
    changes: list[str] = []
    for key in sorted(set(prev.pairs) | set(cur.pairs), key=repr):
        a, b = prev.pairs.get(key, 0), cur.pairs.get(key, 0)
        if a != b:
            changes.append(f"{key[0]} {key[1]!r}: {a} pairs, now {b}")
    zero = (0.0,) * 6
    for lkey in sorted(set(prev.loads) | set(cur.loads), key=repr):
        la, lb = prev.loads.get(lkey, zero), cur.loads.get(lkey, zero)
        if not _same_sum(la, lb):
            changes.append(
                f"load {lkey[1]!r} ({lkey[2]}, pattern {lkey[0]!r}): "
                f"sum {la}, now {lb}")
    for dkey in sorted(set(prev.decoupled) | set(cur.decoupled), key=repr):
        da, db = prev.decoupled.get(dkey, 0), cur.decoupled.get(dkey, 0)
        if da != db:
            what = "g.decouple_node" if not dkey[0] else f"g.decouple_node_set({dkey[0]!r})"
            changes.append(f"{what} labelled {dkey[1]!r}: {da} declared, now {db}")
    if changes:
        raise InvariantBroken(k, changes)
