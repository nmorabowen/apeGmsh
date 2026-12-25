"""Element results of the modes a ``.ladruno`` eigen stage holds.

The shapes of a modal set are ``RESULTS/ON_NODES/MODES_OF_VIBRATION(U|R)/DATA/
STEP_<k>/MODE_<i>``. Its element results, when the solver wrote them, are::

    RESULTS/ON_ELEMENTS/MODES_OF_VIBRATION/DATA/STEP_<k>/
        MODE     [M]  int      the <i> of the MODE_<i> each row belongs to
        LAMBDA   [M]  float64  its eigenvalue, the shape's LAMBDA
        <result>/<bucket>/     the ordinary element layout (schema section 7.2):
            ID, COLUMN_MAP, DATA [M x nElem x NUM_COLUMNS]

so a bucket holds one row per mode where a stage's own holds one per step, and
no ``STEP`` or ``TIME``. The numbers are the response to the shape as written: a
combination term's factor is the same for a displacement and a force.

``DATA`` is a group, as in a modes result on nodes, so the walks that look for
a stage's streaming results (schema section 7b.2) never take a mode for a step.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Iterator, Mapping, Optional, Sequence

import numpy as np

from ._ladruno_element_io import MissingElementResults

if TYPE_CHECKING:
    import h5py

#: The group under ``RESULTS/ON_ELEMENTS``. It is no result of the stage.
MODAL_ELEMENT_GROUP = "MODES_OF_VIBRATION"

#: How far ``LAMBDA`` may sit from the shape's, relative.
LAMBDA_RTOL = 1e-9


class ModeElementResultsMissing(MissingElementResults, ValueError):
    """An element read of a mode stage asks for what the file does not hold:
    the modal set has no element results, or none of them is the component.

    A :class:`ValueError`, as every refusal of a mode stage is, and a
    :class:`MissingElementResults`, so a part of a partitioned set that owns
    none of the elements drops out of the merge.
    """


class ElementResults:
    """``ON_ELEMENTS``, or one modal set of it, as the element reads walk it:
    the named result groups, and none of the children that are no result."""

    def __init__(self, group: "h5py.Group", names: Sequence[str]) -> None:
        self._group = group
        self._names = tuple(names)

    @property
    def file(self) -> Any:
        return self._group.file

    def __iter__(self) -> Iterator[str]:
        return iter(self._names)

    def __len__(self) -> int:
        return len(self._names)

    def __contains__(self, name: object) -> bool:
        return name in self._names

    def __getitem__(self, name: str) -> Any:
        if name not in self._names:
            raise KeyError(name)
        return self._group[name]


def stage_element_results(on_elements: Any) -> Any:
    """A stage's own ``ON_ELEMENTS``: without the modes' group, if it has one."""
    if on_elements is None or MODAL_ELEMENT_GROUP not in on_elements:
        return on_elements
    return ElementResults(
        on_elements, [n for n in on_elements if n != MODAL_ELEMENT_GROUP])


def _modal_sets(on_elements: "h5py.Group") -> "Optional[h5py.Group]":
    if MODAL_ELEMENT_GROUP not in on_elements:
        return None
    group = on_elements[MODAL_ELEMENT_GROUP]
    return group["DATA"] if "DATA" in group else None


def _results_of(modal_set: "h5py.Group") -> ElementResults:
    import h5py

    return ElementResults(
        modal_set, [n for n in modal_set if isinstance(modal_set[n], h5py.Group)])


def result_groups(on_elements: Any) -> "Iterator[Any]":
    """Every ``<result>`` under ``ON_ELEMENTS``, the stage's and the modes'."""
    if on_elements is None:
        return
    yield from (on_elements[n] for n in stage_element_results(on_elements))
    sets = _modal_sets(on_elements)
    for step_key in sets if sets is not None else ():
        modal = _results_of(sets[step_key])
        yield from (modal[n] for n in modal)


def mode_element_results(
    on_elements: "Optional[h5py.Group]", step_key: str,
    eigenvalues: "Mapping[int, float]", *, source: str,
) -> "Optional[tuple[ElementResults, dict[int, int]]]":
    """The element results of modal set ``step_key`` and each mode's row.

    ``eigenvalues`` are the set's shapes, ``{i of MODE_<i>: LAMBDA}``. ``None``
    when the file holds no element results for the set. A set that disagrees
    with its shapes, or with itself, raises ``ValueError`` naming ``source``
    and the group: a row could otherwise be read as another mode's.
    """
    sets = None if on_elements is None else _modal_sets(on_elements)
    if sets is None or step_key not in sets:
        return None
    group = sets[step_key]
    where = f"{source}: {group.name}"
    axes = {}
    for name in ("MODE", "LAMBDA"):
        if name not in group:
            raise ValueError(
                f"{where} has no {name}, so its rows name no mode; the modal "
                "record is incomplete.")
        axes[name] = np.asarray(group[name][...]).ravel()
    modes = [int(i) for i in axes["MODE"]]
    lam = [float(x) for x in axes["LAMBDA"]]
    if len(lam) != len(modes):
        raise ValueError(
            f"{where}: MODE has {len(modes)} entries and LAMBDA {len(lam)}; "
            "the modal record is inconsistent.")
    if len(set(modes)) != len(modes):
        raise ValueError(f"{where}: MODE lists a mode more than once ({modes}).")
    unknown = sorted(set(modes) - set(eigenvalues))
    if unknown:
        raise ValueError(
            f"{where}: MODE lists {modes}, and the set has no shape "
            f"{', '.join(f'MODE_{i}' for i in unknown)}; its shapes are "
            f"{', '.join(f'MODE_{i}' for i in sorted(eigenvalues))}. MODE holds "
            "the <i> of MODE_<i>.")
    for i, value in zip(modes, lam):
        shape = eigenvalues[i]
        # Written so that a NaN on either side refuses.
        if not abs(value - shape) <= LAMBDA_RTOL * abs(shape):
            raise ValueError(
                f"{where}: LAMBDA is {value!r} for MODE_{i}, whose shape has "
                f"{shape!r}; the element results are of another eigen solution.")
    results = _results_of(group)
    for name in results:
        for bucket in results[name].values():
            if "DATA" in bucket and bucket["DATA"].shape[0] != len(modes):
                raise ValueError(
                    f"{where}: {name}/{bucket.name.rsplit('/', 1)[-1]}/DATA has "
                    f"{bucket['DATA'].shape[0]} rows for {len(modes)} modes; the "
                    "modal record is incomplete.")
    return results, {i: row for row, i in enumerate(modes)}


__all__ = [
    "ElementResults",
    "LAMBDA_RTOL",
    "MODAL_ELEMENT_GROUP",
    "ModeElementResultsMissing",
    "mode_element_results",
    "result_groups",
    "stage_element_results",
]
