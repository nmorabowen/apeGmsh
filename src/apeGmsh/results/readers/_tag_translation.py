"""Element ``fem_eid`` ↔ ops-tag relabel for MPCO/Ladruno reads (ADR 0043 slice 1.3).

MPCO (STKO) and ``.ladruno`` files key element results by the global
OpenSees ops tag — the bucket ``ID`` dataset. The apeGmsh results API
speaks ``fem_eid``. Only for a model whose fem element ids are dense and
1-based do the two coincide (ops tags are allocator-assigned 1-based in
element order — see
:class:`apeGmsh.opensees._internal.tag_allocator.TagAllocator`). They
diverge in two common cases:

* ``g.compose`` ([ADR 0038](../../../../architecture/decisions/0038-compose-model-composition.md))
  bakes per-module base-tag OFFSETS into element ``fem_eid``s;
* gmsh numbers lower-dimensional elements first, so **any** solid model
  whose surfaces are meshed (e.g. carries surface physical groups) has
  its 3-D ``fem_eid``s offset by the count of boundary elements — the
  ordinary, uncomposed case.

This translator bridges the two using the per-element pairing the bridge
persists at ``/opensees/element_meta/{type}/`` (``ids`` = ops tag,
``fem_eids`` = mesh id), surfaced on the bound :class:`OpenSeesModel`'s
:meth:`elements`. A per-part base-offset map cannot do this — ops tags are
allocator-assigned, not ``fem_eid + offset`` — so the per-element pairing
is the only correct inverse.

The archive describes all of the files, none of them, or part
-------------------------------------------------------------
Each reader the translator is attached to declares the ops tags its
file records (:meth:`ElementTagTranslator.declare_recorded`; a
multi-partition set declares every partition before any read). A
recorded ops tag is *known* to the archive when it is an element the
archive emitted: one it pairs with a ``fem_eid``, or one it emitted
without a mesh id (``fem_eid`` sentinel, e.g. interface ``zeroLength``
pairs, addressed by their ops tag). The archive *describes* the files
when it knows every recorded ops tag. The decision is per result set
(the union of every partition's tags, judged once), not per read or
per bucket.

* **Described** (a bridge-emitted ``model.h5`` beside its own run):
  every id translates on its own (#2066). A filter's paired ``fem_eid``
  reads its own ops tag whatever else the filter holds; a sentinel
  element is read by its ops tag; the returned index relabels id by id.
  A requested id that is no element of the archive, or an element the
  files did not record, is not read and
  :class:`WarnElementFilterUnread` names it. A filter id is never read
  as an ops tag in its place (that read another element's row).
* **Knows none** (an *unrelated* stub ``model.h5`` passed only to
  satisfy ``model_h5=``, the pattern tests use): the archive is not
  about these files, so both arrays of every read pass through
  untouched, as before the relabel landed. :class:`Results` already
  warns :class:`WarnElementTagPairingMissing` for that join when the
  bound ``FEMData`` speaks ``fem_eid``.
* **Knows some, not all** (a drifted ``model.h5``, from a slightly
  different run): every element read is refused with
  :class:`ElementArchivePartial`, which says the archive describes N of
  the M recorded elements and names the first ops tags it does not
  know (owner ruling, #2925). Passing the reads through read fem id 1
  as ops tag 1, another element's row; translating only the known ids
  would trust a pairing from another run. Pass the ``model.h5`` this
  run emitted.

No recorded element at all (an empty declared set) is described.

A sentinel ops tag equal to a paired fem id (#2076)
---------------------------------------------------
A sentinel element is addressed by its ops tag, a paired element by its
``fem_eid``, and nothing keeps the two id spaces apart. Under the bridge's
default ``element_tags="sequential"`` a natural model reaches the overlap:
a 4x4x4 ``stdBrick`` block with surface physical groups (the boundary
quads take fem ids 1..32, so the bricks are fem 33..96 at ops 7..70)
plus five node-pair ``ZeroLength`` springs at ops 71..75. Id 71 then names
both brick fem 71 and spring ops 71. The model is valid and reads, so the
translator is still built; for an archive that describes the files:

* the first read warns :class:`WarnElementIdCollision` once, naming the
  shared ids;
* a filter holding a shared id is refused with ``ValueError``, by id: it
  names two elements, and reading either one would be a guess;
* an unfiltered read whose index carries a shared id warns
  :class:`WarnElementIdCollision` on every such read, since that label
  names two elements across the result.

``element_tags="fem"`` gives the paired elements their fem ids as ops
tags, so the sentinel tags land above them and no id is shared.
"""
from __future__ import annotations

from typing import Any, Callable, Iterable, Optional

import numpy as np
from numpy import ndarray


class WarnElementTagPairingMissing(UserWarning):
    """An element-level read cannot be relabelled fem_eid ↔ ops-tag.

    Raised (as a warning) when an element-level read is attempted on a
    :class:`Results` whose bound ``FEMData`` was supplied externally
    (``fem=`` / ``.bind(fem)``) while the reader carries no fem_eid↔
    ops-tag pairing **that actually fires** — no pairing at all (e.g.
    ``Results.from_ladruno`` without ``model_h5=``, or a ``model_h5``
    that records no ``element_meta``), or an attached pairing that does
    not cover the file's recorded element ids. One that knows none of
    them (an unrelated stub ``model_h5=``) passes its reads through
    untranslated; one that knows some refuses them
    (:class:`ElementArchivePartial`).
    Element ids in filters (``pg=`` / ``ids=`` / …) and the returned
    ``element_index`` then cannot be translated between the file's ops
    tags and the snapshot's ``fem_eid``s; if the two id spaces differ
    (typical for gmsh solid models, whose 2-D boundary elements consume
    the low ids), element results are silently attributed to the wrong
    elements or dropped. Nodal reads are unaffected. Pass ``model_h5=``
    (the bridge-emitted model archive) to attach the exact pairing.
    """


class WarnElementFilterUnread(UserWarning):
    """An element id filter names ids the read cannot return (#2066).

    Raised (as a warning) by an MPCO or ``.ladruno`` element read whose
    bound ``model.h5`` describes the result files, when the filter holds
    an id that is no element of the archive, or an element of the
    archive whose ops tag the files never recorded (a recorder
    ``region`` that left it out). The read returns the other ids' rows;
    the named ids get none, and no id is read as an ops tag in their
    place.
    """


class WarnElementIdCollision(UserWarning):
    """A sentinel element's ops tag equals a paired element's fem id (#2076).

    Raised (as a warning) by an MPCO or ``.ladruno`` element read whose
    bound ``model.h5`` describes the result files and emitted an element
    without a mesh id (addressed by its ops tag) under a tag that is also
    a paired element's ``fem_eid``. That id names two elements. It warns
    once per result set, and again on each unfiltered read whose returned
    index carries such an id; a filter that holds one is refused. Emit
    with ``element_tags="fem"`` to keep the id spaces apart.
    """


class ElementArchivePartial(ValueError):
    """The model archive knows some, not all, recorded elements (#2925).

    Raised by every MPCO or ``.ladruno`` element read whose bound
    ``model.h5`` pairs with a ``fem_eid`` (or emitted without a mesh id)
    some of the ops tags the result files record, but not all of them:
    an archive from another run of a similar model. Its pairing cannot
    be trusted for any element, and passing the ids through untranslated
    reads one element's rows under another's id. Pass the ``model.h5``
    that the run which wrote these files emitted. An archive that
    ``ModelData`` wrote before #3230 stamped file-internal element ids,
    not the deck's ops tags, and refuses here: rebuild it with
    ``ModelData(fem)...write()``. An archive that knows none of the
    recorded tags (an unrelated stub) is not refused: its reads pass
    through, and :class:`WarnElementTagPairingMissing` says so.
    """


class ElementTagTranslator:
    """Bidirectional ``fem_eid`` <-> ops-tag map for one result set.

    ``to_ops`` / ``to_fem`` are all-or-nothing array maps. Reader reads
    go through :meth:`read_translation`, which
    needs the result files' recorded ops tags, declared with
    :meth:`declare_recorded` (see the module docstring).
    """

    __slots__ = (
        "_fem_to_ops", "_ops_to_fem", "_ops_only", "_recorded_parts",
        "_recorded", "_described", "_unknown", "_arrays", "_shared", "_shared_warned",
    )

    def __init__(
        self,
        fem_to_ops: "dict[int, int]",
        ops_to_fem: "dict[int, int]",
        ops_only: "Iterable[int]" = (),
    ) -> None:
        self._fem_to_ops = dict(fem_to_ops)
        self._ops_to_fem = dict(ops_to_fem)
        # Ops tags the archive emitted without a mesh id (fem_eid
        # sentinel): such an element is addressed by its ops tag.
        self._ops_only = frozenset(int(t) for t in ops_only)
        clash = self._ops_only & self._ops_to_fem.keys()
        if clash:
            raise ValueError(
                f"ElementTagTranslator: ops tags {sorted(clash)[:10]} are "
                "both paired with a fem_eid and listed without one."
            )
        # Sentinel ops tags that are also a paired fem id: each names two
        # elements (see the module docstring). Warned on the first read of
        # a describing archive, not here: a stub archive never reads
        # through its pairing, and Results builds a translator more than
        # once per open.
        self._shared = np.array(
            sorted(self._ops_only & self._fem_to_ops.keys()), dtype=np.int64,
        )
        self._shared_warned = False
        # Ops tags each attached result file records, one array per file
        # (``None`` until a reader declares one), and their sorted union,
        # built once on the first read: a union per declaration would
        # re-sort the whole set for every partition (quadratic).
        self._recorded_parts: "Optional[list[ndarray]]" = None
        self._recorded: "Optional[ndarray]" = None
        self._described: "Optional[bool]" = None  # cache of describes_files
        # The recorded ops tags the archive does not know, sorted; set
        # with ``_described``.
        self._unknown: "Optional[ndarray]" = None
        # Sorted key/value arrays for the vectorised per-id maps, built
        # on the first read.
        self._arrays: "Optional[tuple[ndarray, ...]]" = None

    @classmethod
    def from_model(cls, model: Any) -> "ElementTagTranslator":
        """Build from a bound :class:`OpenSeesModel`'s element records.

        Each :class:`ElementRecord` carries ``tag`` (ops) and ``fem_eid``
        (mesh). A sentinel ``fem_eid < 0`` (``MISSING_FEM_ELEMENT_ID``)
        row has no mesh id, so its ops tag joins ``ops_only``. A model
        with no element records yields an empty translator.
        """
        fem_to_ops: dict[int, int] = {}
        ops_to_fem: dict[int, int] = {}
        ops_only: set[int] = set()
        elements_attr = getattr(model, "elements", None)
        # ``OpenSeesModel.elements`` is a method returning the records;
        # tolerate either a callable or an already-materialised iterable.
        elements = elements_attr() if callable(elements_attr) else elements_attr
        if elements is not None:
            for rec in elements:
                fem = getattr(rec, "fem_eid", None)
                tag = getattr(rec, "tag", None)
                if tag is None:
                    continue
                if fem is None or int(fem) < 0:
                    ops_only.add(int(tag))
                    continue
                fem_to_ops[int(fem)] = int(tag)
                ops_to_fem[int(tag)] = int(fem)
        return cls(fem_to_ops, ops_to_fem, ops_only - ops_to_fem.keys())

    @property
    def is_empty(self) -> bool:
        """True when no pairing is known — every translation is a no-op."""
        return not self._fem_to_ops

    def covers_fem(self, fem_ids: "ndarray") -> bool:
        """True when the pairing describes **every** given ``fem_eid``, so
        :meth:`to_ops` translates them all. An empty id array or empty
        pairing is ``False``."""
        arr = np.asarray(fem_ids, dtype=np.int64)
        if arr.size == 0 or not self._fem_to_ops:
            return False
        return all(int(x) in self._fem_to_ops for x in arr)

    def to_ops(self, fem_ids: "Optional[ndarray]") -> "Optional[ndarray]":
        """Translate a ``fem_eid`` filter to ops tags (all-or-nothing)."""
        return self._relabel(fem_ids, self._fem_to_ops)

    def to_fem(self, ops_ids: "Optional[ndarray]") -> "Optional[ndarray]":
        """Relabel an ops-tag ``element_index`` to ``fem_eid``s (all-or-nothing)."""
        return self._relabel(ops_ids, self._ops_to_fem)

    def declare_recorded(self, ops_tags: "ndarray") -> None:
        """Declare the ops tags one attached result file records.

        Each reader calls this from ``attach_tag_map``. A
        multi-partition set attaches every partition before any read,
        so the union is the whole set's recorded elements. The union is
        taken once, on the first read.
        """
        if self._recorded_parts is None:
            self._recorded_parts = []
        self._recorded_parts.append(
            np.asarray(ops_tags, dtype=np.int64).ravel(),
        )
        self._recorded = None
        self._described = None
        self._unknown = None

    def describes_files(self) -> bool:
        """True when every recorded ops tag is an element of the archive
        (paired, or emitted without a mesh id): see the module docstring.
        """
        recorded = self._require_recorded()
        if self._described is None:
            _, _, ops_keys, _, ops_only = self._sorted_arrays()
            known = np.concatenate([ops_keys, ops_only])
            self._unknown = recorded[~np.isin(recorded, known)]
            self._described = not self._unknown.size
        return self._described

    def _refuse_partial(self) -> None:
        """Raise :class:`ElementArchivePartial` when the archive knows
        some recorded ops tags but not all; one that knows none (a stub)
        returns. Call only after :meth:`describes_files` said False."""
        recorded = self._require_recorded()
        unknown = self._unknown
        if unknown is None:
            raise RuntimeError(
                "ElementTagTranslator._refuse_partial before describes_files"
            )
        n_known = recorded.size - unknown.size
        if n_known == 0:
            return
        raise ElementArchivePartial(
            "Element read: the model archive (model_h5=) describes "
            f"{n_known} of the {recorded.size} elements the result files "
            f"record; ops tags {_head(unknown.tolist())} are no element of "
            "it. An archive from another run pairs fem ids with the wrong "
            "ops tags, and reading the ids untranslated returns other "
            "elements' rows, so the read is refused. Pass the model.h5 "
            "that the run which wrote these files emitted. An archive "
            "that ModelData wrote before #3230 stamped file-internal "
            "element ids, not the deck's ops tags: rebuild it with "
            "ModelData(fem)...write()."
        )

    def read_translation(
        self, fem_filter: "Optional[ndarray]",
    ) -> "tuple[Optional[ndarray], Callable[[ndarray], ndarray]]":
        """Per-read pair ``(bucket_filter, index_to_fem_fn)`` (#2066).

        When the archive knows none of the recorded ops tags (an
        unrelated stub ``model_h5=``), both arrays pass through
        untouched. When it knows some but not all, the read is refused
        with :class:`ElementArchivePartial` (#2925). When it describes
        the files, each id translates on its own:

        * a filter's paired ``fem_eid`` reads its own ops tag, whatever
          else the filter holds; a sentinel element's ops tag reads
          itself;
        * a filter id that is no element of the archive, or an element
          the files did not record, is left out of the bucket filter
          and :class:`WarnElementFilterUnread` names it. It is never
          read as an ops tag, which would return another element's row;
        * the returned index relabels ops tag by ops tag.
        """
        if not self.describes_files():
            self._refuse_partial()
            return fem_filter, _identity
        if fem_filter is None:
            if self._shared.size:
                return None, self._index_to_fem_checked
            return None, self._index_to_fem
        fem_keys, fem_vals, _, _, ops_only = self._sorted_arrays()
        ids = np.asarray(fem_filter, dtype=np.int64).ravel()
        if self._shared.size:
            ambiguous = np.unique(ids[np.isin(ids, self._shared)])
            if ambiguous.size:
                raise ValueError(
                    "Element read: filter ids "
                    f"{self._name_shared(ambiguous.tolist())} each name two "
                    "elements of the model archive (model_h5=): a paired "
                    "element's fem id and the OpenSees tag of an element "
                    "emitted without a mesh id. The read cannot tell which "
                    "is meant, so it is refused. " + _FEM_TAGS_HINT
                )
            self._warn_shared_once()
        paired, ops = _lookup(fem_keys, fem_vals, ids)
        known = paired | np.isin(ids, ops_only)
        recorded = np.isin(ops, self._require_recorded())
        unknown = ids[~known]
        unrecorded = ids[known & ~recorded]
        if unknown.size or unrecorded.size:
            _warn_unread(unknown.tolist(), unrecorded.tolist())
        return ops[known & recorded], self._index_to_fem

    def _index_to_fem(self, index: "ndarray") -> "ndarray":
        """Relabel a returned ops-tag index id by id; a sentinel element
        keeps its ops tag."""
        _, _, ops_keys, ops_vals, _ = self._sorted_arrays()
        arr = np.asarray(index, dtype=np.int64)
        return _lookup(ops_keys, ops_vals, arr.ravel())[1].reshape(arr.shape)

    def _index_to_fem_checked(self, index: "ndarray") -> "ndarray":
        """:meth:`_index_to_fem` for an unfiltered read of an archive with
        shared ids: warn when the relabelled index carries one, since
        that label names two elements; otherwise warn once."""
        labels = self._index_to_fem(index)
        shared = np.intersect1d(labels, self._shared)
        if not shared.size:
            self._warn_shared_once()
            return labels
        import warnings

        self._shared_warned = True
        warnings.warn(
            "Element read: the returned element index carries ids "
            f"{self._name_shared(shared.tolist())}, each of which names two "
            "elements of the model archive (model_h5=): a paired element "
            "relabelled to its fem id, and an element emitted without a "
            "mesh id, which keeps its OpenSees tag. Rows under one of these "
            "labels may belong to either. " + _FEM_TAGS_HINT,
            WarnElementIdCollision,
            stacklevel=2,
        )
        return labels

    def _warn_shared_once(self) -> None:
        if self._shared_warned:
            return
        import warnings

        self._shared_warned = True
        warnings.warn(
            "Element reads: the model archive (model_h5=) emitted elements "
            "without a mesh id under OpenSees tags "
            f"{self._name_shared(self._shared.tolist())}, which are also "
            "fem ids of paired elements, so each of these ids names two "
            "elements. A filter holding one is refused; an unfiltered "
            "read labels both elements with it. " + _FEM_TAGS_HINT,
            WarnElementIdCollision,
            stacklevel=4,
        )

    def _name_shared(self, ids: "list[int]") -> str:
        """``[71 (fem id of ops tag 45), ...]``: each shared id with the
        ops tag of the paired element it is also the fem id of."""
        return _head([f"{i} (fem id of ops tag {self._fem_to_ops[i]})" for i in ids])

    def _sorted_arrays(self) -> "tuple[ndarray, ...]":
        """``(fem keys, their ops, ops keys, their fem, ops_only)``, each
        key array sorted, for :func:`_lookup`."""
        if self._arrays is None:
            def _pairs(mapping: "dict[int, int]") -> "tuple[ndarray, ndarray]":
                keys = np.fromiter(mapping, dtype=np.int64, count=len(mapping))
                vals = np.fromiter(
                    mapping.values(), dtype=np.int64, count=len(mapping),
                )
                order = np.argsort(keys)
                return keys[order], vals[order]
            self._arrays = (
                *_pairs(self._fem_to_ops), *_pairs(self._ops_to_fem),
                np.array(sorted(self._ops_only), dtype=np.int64),
            )
        return self._arrays

    def _require_recorded(self) -> "ndarray":
        """The sorted union of every declared file's ops tags, built once
        (one ``np.unique`` over all parts) and cached."""
        if self._recorded_parts is None:
            raise RuntimeError(
                "ElementTagTranslator: no result file declared its "
                "recorded element tags (declare_recorded), so a read "
                "cannot tell whether the model archive describes the "
                "files. Attach the translator through the reader's "
                "attach_tag_map."
            )
        if self._recorded is None:
            self._recorded = np.unique(np.concatenate(self._recorded_parts))
        return self._recorded

    @staticmethod
    def _relabel(
        ids: "Optional[ndarray]", mapping: "dict[int, int]",
    ) -> "Optional[ndarray]":
        if ids is None:
            return None
        arr = np.asarray(ids, dtype=np.int64)
        if arr.size == 0 or not mapping:
            return arr
        # All-or-nothing: relabel only when the model describes every id;
        # a single unknown id means the bound model does not match this
        # result, so leave the array untouched (see module docstring).
        if not all(int(x) in mapping for x in arr):
            return arr
        return np.array([mapping[int(x)] for x in arr], dtype=np.int64)


_FEM_TAGS_HINT = (
    'Emit the model with apeSees(fem, element_tags="fem"), which keeps the '
    "two id spaces apart."
)


def _identity(index: "ndarray") -> "ndarray":
    return index


def _lookup(
    keys: "ndarray", vals: "ndarray", ids: "ndarray",
) -> "tuple[ndarray, ndarray]":
    """``(hit, mapped)``: ``hit[i]`` when ``ids[i]`` is in the sorted
    ``keys``; ``mapped[i]`` is its value there, else ``ids[i]`` itself."""
    if keys.size == 0:
        return np.zeros(ids.shape, dtype=bool), ids.copy()
    pos = np.minimum(np.searchsorted(keys, ids), keys.size - 1)
    hit = keys[pos] == ids
    return hit, np.where(hit, vals[pos], ids)


def _warn_unread(unknown: "list[int]", unrecorded: "list[int]") -> None:
    import warnings

    parts = []
    if unknown:
        parts.append(
            f"element ids {_head(unknown)} are no element of the model "
            "archive (model_h5=): no ops tag pairs with them"
        )
    if unrecorded:
        parts.append(
            f"element ids {_head(unrecorded)} are elements of the model "
            "archive that the result files did not record (a recorder "
            "region left them out)"
        )
    warnings.warn(
        "Element read: " + "; ".join(parts) + ". The result holds no "
        "rows for them.",
        WarnElementFilterUnread,
        stacklevel=4,
    )


def _head(ids: "list[Any]", n: int = 20) -> str:
    shown = ", ".join(str(i) for i in ids[:n])
    more = f", ... ({len(ids)} in all)" if len(ids) > n else ""
    return f"[{shown}{more}]"
