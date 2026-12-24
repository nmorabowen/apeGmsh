"""Module-level helpers of the MPCO reader (:mod:`._mpco`): its warnings
and refusals, and the stage and step-group helpers.

This module never imports :mod:`._mpco`.
"""
from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, Iterator, Optional, Sequence

import numpy as np
from numpy import ndarray

from . import _mpco_line_io as _mline
from . import _mpco_translation as _mtr
from ._buckets import MPCOBucketSkippedWarning, MPCOElementInTwoBuckets
from ._gauss_refusals import GaussDimensionMixed

if TYPE_CHECKING:
    import h5py


# Stage groups in MPCO are ``MODEL_STAGE[<stamp>]``
_STAGE_PREFIX = "MODEL_STAGE["


def _warn_skipped_buckets(
    skipped: "list[tuple[str, str]]", *, what: str, source: str,
) -> None:
    """One :class:`MPCOBucketSkippedWarning` naming every skipped bucket.

    ``skipped`` holds ``(bucket path, reason)`` pairs; an empty list
    warns nothing. ``source`` is the file name: a partition set repeats
    the same bucket path in every part. ``stacklevel`` points at the
    reader method's caller.
    """
    if not skipped:
        return
    listing = "; ".join(f"{path}: {reason}" for path, reason in skipped)
    warnings.warn(
        f"MPCO {what} in {source} left {len(skipped)} bucket(s) "
        f"unread, so their elements return no values: {listing}.",
        MPCOBucketSkippedWarning, stacklevel=3,
    )


class MPCOGaussDimensionMixed(GaussDimensionMixed):
    """One Gauss read joins classes whose natural coordinates differ in
    width (a 2-D ``FourNodeQuad`` beside a 3-D ``FourNodeTetrahedron``).

    The MPCO reader's :class:`GaussDimensionMixed` (a ``ValueError``), so
    one ``except GaussDimensionMixed`` catches the refusal from every
    reader.

    A :class:`~apeGmsh.results._slabs.GaussSlab` carries one
    ``natural_coords`` array, ``(sum_GP, dim)``, so the read has no
    faithful answer: padding the 2-D points with a zero ``zeta`` or
    dropping the 3-D one would place Gauss points wrongly. The read
    refuses, naming one bucket of each width; a read narrowed to one
    class's elements answers (#2165).
    """


class MPCOLineStationSourcesMixed(UserWarning):
    """One element reads different station sets for different components
    (#2070).

    A beam whose sections answer no shear (a ``forceBeamColumn`` over an
    ``Elastic`` section without ``-alpha``) writes a ``section.force``
    bucket of ``P, Mz, My, T`` only. Its ``shear_y`` then falls to the
    next-ranked source, the two ``localForce`` end stations, while its
    axial force and moments read at every section. Each value is right,
    so the read answers; the warning names, by element class, the
    component that changed source, its station count, and the components
    the ``section.force`` bucket does carry with theirs.
    """


def _section_force_without(
    bucket_grp: "h5py.Group",
    model_elements: "h5py.Group",
    bucket: "_mline._LineBucket",
    component: str,
    element_ids: "Optional[ndarray]",
) -> "dict[int, tuple[str, tuple[str, ...], int]]":
    """The requested elements of a ``section.force`` bucket that records
    other components but not ``component``.

    Maps each element id (the file's tag) to ``(class, components,
    station count)``. Empty when the bucket records ``component`` (its
    slab was empty for another reason: no requested element, no step).
    """
    layout, _gp_x = _mline.resolve_bucket_layout(
        model_elements, bucket_grp, bucket,
    )
    if component in layout.component_layout or "ID" not in bucket_grp:
        return {}
    ids = np.asarray(bucket_grp["ID"][...]).flatten().astype(np.int64)
    if element_ids is not None:
        ids = ids[np.isin(ids, np.asarray(element_ids, dtype=np.int64))]
    entry = (bucket.elem_key.class_name, tuple(layout.component_layout),
             int(layout.n_gauss_points))
    return {int(e): entry for e in ids}


def _warn_mixed_station_sources(
    mixed: "dict[tuple[str, tuple[str, ...], int], tuple[set[tuple[str, int]], set[int]]]",
    *, component: str, source: str, index_to_fem: Any, n_steps: int,
) -> None:
    """One :class:`MPCOLineStationSourcesMixed` for a line-stations read.

    ``mixed`` maps each ``section.force`` bucket's ``(class, components,
    station count)`` to the ``(source token, station count)`` pairs its
    elements read ``component`` from instead, and those elements' file
    tags (``index_to_fem`` names them as the read returns them). An
    empty map warns nothing. ``stacklevel`` points at the reader
    method's caller. A read of ``n_steps == 0`` (an empty time slice)
    returns no values, so it mixes nothing and warns nothing (#2932).
    """
    if not mixed or n_steps == 0:
        return
    parts = []
    for (cls, comps, n_sec), (sources, tags) in sorted(mixed.items()):
        eids = sorted(int(e) for e in index_to_fem(
            np.array(sorted(tags), dtype=np.int64)))
        fallback = " and ".join(
            f"{n} station(s) from {tok}" for tok, n in sorted(sources))
        parts.append(
            f"{cls} element(s) {eids[:10]}{' ...' if len(eids) > 10 else ''}"
            f" read {component!r} at {fallback}, but {list(comps)} at "
            f"{n_sec} section.force station(s), whose bucket records no "
            f"{component!r}")
    warnings.warn(
        f"MPCO line-stations read of {component!r} in {source} mixes "
        f"station sets: " + "; ".join(parts) + ". Each value is right, but "
        f"the element's components do not share stations. A section that "
        f"answers {component!r} reads every component at the sections.",
        MPCOLineStationSourcesMixed, stacklevel=3,
    )


class MPCOStrainNotRecorded(ValueError):
    """A gauss strain read covers elements of a class that answers no
    element-level strain, and the file holds no strain rows for them
    (#2893).

    The classes are :data:`~apeGmsh.opensees._response_catalog.PER_MATERIAL_STRAIN_CLASSES`
    (Tri31): ``ops.eleResponse(eid, "strains")`` is empty on them, so an
    MPCO ``-E strains`` record leaves their elements out of every strain
    bucket. Returning the other classes' rows would drop them in silence,
    so the read refuses, naming the elements and the way out: a recorder
    declared with ``element_class_name="Tri31"`` records strain per Gauss
    point (``material.strain``), and those rows read as usual. A read that
    leaves those elements out of scope answers.
    """


def _refuse_mixed_gauss_dims(
    parts: "Sequence[tuple[str, ndarray]]", *, component: str, source: str,
) -> None:
    """Raise :class:`MPCOGaussDimensionMixed` when ``parts`` — ``(bucket
    label, natural_coords)`` pairs — hold more than one coordinate width."""
    first_of_width: dict[int, str] = {}
    for label, natural_coords in parts:
        first_of_width.setdefault(int(np.shape(natural_coords)[1]), label)
    if len(first_of_width) < 2:
        return
    listing = "; ".join(
        f"{dim}-D natural coordinates in {label}"
        for dim, label in sorted(first_of_width.items())
    )
    raise MPCOGaussDimensionMixed(
        f"MPCO gauss read of {component!r} in {source} joins classes with "
        f"different natural-coordinate widths ({listing}). A GaussSlab "
        f"holds one (sum_GP, dim) natural_coords array, and padding or "
        f"truncating the coordinates would misplace Gauss points. Read "
        f"one class's elements at a time (element_ids, or a physical "
        f"group holding one class)."
    )


def _returned_rows(bucket_grp: "h5py.Group", returned: ndarray) -> ndarray:
    """The bucket's ``ID`` rows whose element the read returned, one entry
    per row (``returned`` repeats per Gauss point, station or fiber)."""
    rows = np.asarray(bucket_grp["ID"][...]).ravel().astype(np.int64)
    return rows[np.isin(rows, np.asarray(returned, dtype=np.int64))]


def _refuse_duplicate_element_ids(
    parts: "Sequence[tuple[str, ndarray]]",
    *,
    what: str,
    source: str,
    to_fem: "Optional[Any]" = None,
) -> None:
    """Raise :class:`MPCOElementInTwoBuckets` when an element id repeats
    in ``parts`` — ``(bucket path, returned ID rows)`` pairs, in read order
    (:func:`_returned_rows`) — within one bucket or across two.

    ``to_fem`` relabels an OpenSees tag to its fem id (the read's
    ``index_to_fem``); ``None`` when no tag map is attached. The policy
    is :func:`~._buckets.refuse_element_in_two_buckets`'s; this
    variant also names the read and, under a tag map, the fem id.
    """
    if not parts:
        return
    rows = [np.asarray(ids, dtype=np.int64).ravel() for _, ids in parts]
    ids = np.concatenate(rows)
    owner = np.repeat(np.arange(len(rows)), [r.size for r in rows])
    order = np.argsort(ids, kind="stable")
    ids_sorted = ids[order]
    repeat = np.flatnonzero(ids_sorted[1:] == ids_sorted[:-1])
    if repeat.size == 0:
        return
    k = int(repeat[0])
    eid = int(ids_sorted[k])
    name = f"element {eid}"
    if to_fem is not None:
        fem = int(np.asarray(to_fem(np.array([eid], dtype=np.int64)))[0])
        name = f"element {eid} (OpenSees tag; fem id {fem})"
    first = parts[int(owner[order[k]])][0]
    second = parts[int(owner[order[k + 1]])][0]
    where = (
        f"twice in one bucket, {first}" if first == second
        else f"in two buckets, {first} and {second}"
    )
    n_repeated = np.unique(ids_sorted[repeat]).size
    raise MPCOElementInTwoBuckets(
        f"MPCO {what} in {source}: {name} is recorded {where} "
        f"({n_repeated} element id(s) repeat). MPCO writes each element "
        f"once per result, so the file is corrupt or merged, and the read "
        f"would return the element twice."
    )


def _check_layer_indices(
    bucket_grp: "h5py.Group",
    layout: Any,
    component: str,
    *,
    element_ids: Optional[ndarray],
    gp_indices: Optional[ndarray],
    layer_indices: Optional[ndarray],
    where: str,
) -> None:
    """Raise ``ValueError`` on a ``gp_indices`` / ``layer_indices`` the
    bucket does not have.

    A bad caller argument is refused, not skipped. The check runs where
    :func:`_mpco_layer_io.read_layer_bucket_slab` would apply the filter:
    the bucket holds the component and a requested element.
    """
    if component not in layout.component_layout:
        return
    if element_ids is not None:
        ids = np.asarray(bucket_grp["ID"][...]).ravel().astype(np.int64)
        if not np.isin(ids, np.asarray(element_ids, dtype=np.int64)).any():
            return
    for name, sel, n in (
        ("gp_indices", gp_indices, layout.n_surface_gp),
        ("layer_indices", layer_indices, layout.n_layers),
    ):
        if sel is None:
            continue
        arr = np.asarray(sel, dtype=np.int64).ravel()
        if arr.size and (int(arr.max()) >= n or int(arr.min()) < 0):
            raise ValueError(
                f"{where}: {name} {arr.tolist()} out of range [0, {n})."
            )


def _stage_sort_key(name: str) -> "tuple[int, str]":
    """Numeric-stamp sort key for ``MODEL_STAGE[<k>]`` group names."""
    try:
        return (int(name[len(_STAGE_PREFIX):].rstrip("]")), name)
    except ValueError:
        return (2**31, name)


def _child(group: "h5py.Group", path: str):
    """Return the child at a ``/``-separated path, or ``None`` if any
    segment is absent.

    Uses membership (``H5Lexists``) at every level instead of
    ``Group.get(path)``. A multi-segment ``Group.get("A/B")`` returns
    ``None`` indistinguishably whether ``A`` or ``B`` is missing — and
    can mis-resolve a broken/soft link to ``None`` — masking a malformed
    file as "absent" (project ``h5py`` optional-child hazard rule).
    """
    node = group
    for segment in path.split("/"):
        if segment not in node:
            return None
        node = node[segment]
    return node


def _node_step_groups(stage_grp: "h5py.Group") -> "Iterator[tuple[str, h5py.Group]]":
    """``(name, DATA group)`` of each node result on the stage cadence."""
    on_nodes = _child(stage_grp, "RESULTS/ON_NODES")
    if on_nodes is None:
        return
    for result_name in on_nodes:
        if _mtr.is_modal_result_name(result_name):
            # Modal groups record one STEP per eigen solution, not on
            # the stage cadence; they are read as mode stages.
            continue
        data_grp = _child(on_nodes[result_name], "DATA")
        if data_grp is not None:
            yield result_name, data_grp


def _element_step_groups(stage_grp: "h5py.Group") -> "Iterator[tuple[str, h5py.Group]]":
    """``(token/bucket, DATA group)`` of each element bucket in the stage."""
    on_elements = _child(stage_grp, "RESULTS/ON_ELEMENTS")
    if on_elements is None:
        return
    for token in on_elements:
        for bucket_key in on_elements[token]:
            data_grp = _child(on_elements[token][bucket_key], "DATA")
            if data_grp is not None:
                yield f"{token}/{bucket_key}", data_grp
