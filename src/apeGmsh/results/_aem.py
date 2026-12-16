"""``results.aem`` — the AEM block & dual-interface composite (ADR 0142 D4).

AEM rigid blocks and dual interfaces are neither FE nodes nor FE elements:
blocks carry 3-DOF (2D) or 6-DOF SE(3) (3D) rigid poses with arbitrary
local polygon/polyhedron vertices, and interfaces sit on dual block pairs
``(bi, bj)``. This composite mirrors :mod:`apeGmsh.results._particles` and
stands apart from ``_SelectionMixin``.

Only a single ``.ladruno`` file with AEM groups
(``INFO/FORMAT_MINOR_VERSION >= 3``) answers it (ADR 0142 D3); any other
results file, a partitioned set, or a unit-converted view refuses by name.
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy import ndarray

if TYPE_CHECKING:
    from ._slabs import (
        AemBlockSlab,
        AemContactSlab,
        AemConversionLog,
        AemInterfaceSlab,
        AemRebarSlab,
    )
    from .readers._ladruno_aem import (
        AemBlockRegistry,
        AemInterfaceRegistry,
        AemRebarRegistry,
        AemStage,
    )
    from .Results import Results


#: Output selector for AEM: output index, sequence of indices, or slice.
OutputSelect = int | slice | Iterable[int] | None


def _is_int(x: object) -> bool:
    return isinstance(x, (int, np.integer)) and not isinstance(x, bool)


def _select_ids(ids: Iterable[int] | ndarray | None) -> ndarray | None:
    if ids is None:
        return None
    raw = list(ids) if not isinstance(ids, np.ndarray) else ids
    return np.asarray(raw, dtype=np.int64).reshape(-1)


def _select_outputs(
    steps: ndarray,
    *,
    time: OutputSelect,
    step: int | Iterable[int] | None,
) -> ndarray | None:
    if time is not None and step is not None:
        raise ValueError("Pass time= (output index) or step=, not both.")
    n = int(steps.size)
    if step is not None:
        wanted = [step] if _is_int(step) else list(step)
        if not all(_is_int(s) for s in wanted):
            raise TypeError(f"step= takes integer STEP values, got {step!r}.")
        pos = np.searchsorted(steps, wanted)
        ok = (
            (pos < n) & (steps[np.minimum(pos, max(n - 1, 0))] == wanted)
            if n else np.zeros(len(wanted), dtype=bool)
        )
        if not bool(np.all(ok)):
            bad = [w for w, good in zip(wanted, ok) if not good]
            raise KeyError(
                f"No AEM output at STEP {bad}; available STEP values: "
                f"{steps.tolist()}."
            )
        return np.asarray(pos, dtype=np.int64)
    if time is None:
        return None
    if isinstance(time, slice):
        return np.arange(n, dtype=np.int64)[time]
    wanted_idx = [time] if not isinstance(time, Iterable) else list(time)
    if not all(_is_int(k) for k in wanted_idx):
        raise TypeError(
            f"time= takes integer output indices for AEM, got {time!r}. "
            "AEM outputs are keyed by output index or step=, never by float "
            "time (ADR 0142 D3)."
        )
    out = []
    for k in wanted_idx:
        if not -n <= int(k) < n:
            raise IndexError(
                f"Output index {k} is out of range; stage holds {n} output(s)."
            )
        out.append(int(k) % n)
    return np.asarray(out, dtype=np.int64)


class AemBlocksView:
    """``results.aem.blocks`` — rigid-block registry and field queries."""

    def __init__(self, parent: AemResultsComposite) -> None:
        self._p = parent

    def registry(self, *, stage: str | None = None) -> AemBlockRegistry:
        """Static rigid-block metadata (ids, centroids0, mass, inertia, vertices)."""
        return self._p._stage(stage).block_registry()

    def components(self, *, stage: str | None = None) -> list[str]:
        """Available stored and derived block component names."""
        return self._p._stage(stage).block_components()

    def get(
        self,
        *,
        component: str,
        ids: Iterable[int] | ndarray | None = None,
        time: OutputSelect = None,
        step: int | Iterable[int] | None = None,
        stage: str | None = None,
    ) -> AemBlockSlab:
        """Read one block field or derived scalar as a dense :class:`AemBlockSlab`."""
        st = self._p._stage(stage)
        steps, _ = st.committed_block_steps()
        outputs = _select_outputs(steps, time=time, step=step)
        return st.read_blocks(component, ids=_select_ids(ids), outputs=outputs)


class AemInterfacesView:
    """``results.aem.interfaces`` — dual-interface registry and field queries."""

    def __init__(self, parent: AemResultsComposite) -> None:
        self._p = parent

    def registry(self, *, stage: str | None = None) -> AemInterfaceRegistry:
        """Static dual-interface metadata (ids, block_pairs, geometry, num_springs)."""
        return self._p._stage(stage).interface_registry()

    def components(self, *, stage: str | None = None) -> list[str]:
        """Available interface component names."""
        return self._p._stage(stage).interface_components()

    def get(
        self,
        *,
        component: str,
        ids: Iterable[int] | ndarray | None = None,
        time: OutputSelect = None,
        step: int | Iterable[int] | None = None,
        stage: str | None = None,
    ) -> AemInterfaceSlab:
        """Read one interface field as a dense :class:`AemInterfaceSlab`."""
        st = self._p._stage(stage)
        steps, _ = st.committed_interface_steps()
        outputs = _select_outputs(steps, time=time, step=step)
        return st.read_interfaces(component, ids=_select_ids(ids), outputs=outputs)


class AemRebarsView:
    """``results.aem.rebars`` — minor-4 reinforcement-bar registry and field queries."""

    def __init__(self, parent: AemResultsComposite) -> None:
        self._p = parent

    def registry(self, *, stage: str | None = None) -> AemRebarRegistry:
        """Static rebar metadata (ids, iface_index, anchor0, axis0, area)."""
        return self._p._stage(stage).rebar_registry()

    def components(self, *, stage: str | None = None) -> list[str]:
        """Available rebar component names (``STRAIN``, ``STRESS``, ``STATE_CODE``)."""
        return self._p._stage(stage).rebar_components()

    def get(
        self,
        *,
        component: str,
        ids: Iterable[int] | ndarray | None = None,
        time: OutputSelect = None,
        step: int | Iterable[int] | None = None,
        stage: str | None = None,
    ) -> AemRebarSlab:
        """Read one rebar component as a dense :class:`AemRebarSlab`."""
        st = self._p._stage(stage)
        steps, _ = st.committed_rebar_steps()
        outputs = _select_outputs(steps, time=time, step=step)
        return st.read_rebars(component, ids=_select_ids(ids), outputs=outputs)


class AemContactsView:
    """``results.aem.contacts`` — minor-4 CSR active-contact force queries."""

    def __init__(self, parent: AemResultsComposite) -> None:
        self._p = parent

    def get(
        self,
        *,
        time: OutputSelect = None,
        step: int | Iterable[int] | None = None,
        stage: str | None = None,
    ) -> AemContactSlab:
        """Read active contacts as a CSR :class:`AemContactSlab`."""
        st = self._p._stage(stage)
        steps, _ = st.committed_contact_steps()
        outputs = _select_outputs(steps, time=time, step=step)
        return st.read_contacts(outputs=outputs)


class AemResultsComposite:
    """``results.aem``: AEM rigid-block and dual-interface outputs of a ``.ladruno``."""

    def __init__(self, results: Results) -> None:
        self._r = results
        self.blocks = AemBlocksView(self)
        self.interfaces = AemInterfacesView(self)
        self.rebars = AemRebarsView(self)
        self.contacts = AemContactsView(self)

    def __repr__(self) -> str:
        return f"<AemResultsComposite of {self._r._reader_path()}>"

    def _source(self):
        from .readers._ladruno_aem import require_aem_reader

        return require_aem_reader(self._r._reader, self._r._reader_path())

    def stages(self) -> list[str]:
        """Stage ids that hold AEM groups, in stage order."""
        return self._source().aem_stage_ids()

    def _stage(self, stage: str | None) -> AemStage:
        reader = self._source()
        if stage is not None:
            sid = self._r._resolve_stage(stage)
        elif self._r._stage_id is not None:
            sid = self._r._stage_id
        else:
            ids = reader.aem_stage_ids()
            if not ids:
                raise ValueError(
                    f"{self._r._reader_path()}: no stage holds AEM groups "
                    "(INFO/FORMAT_MINOR_VERSION >= 3 and MODEL/AEM_BLOCKS, "
                    "ADR 0142 D3)."
                )
            if len(ids) > 1:
                raise ValueError(
                    f"{self._r._reader_path()}: stages {ids} hold AEM groups. "
                    "Pick one with stage= or results.stage(...)."
                )
            sid = ids[0]
        return reader.aem_stage(sid)

    def spatial_dim(self, *, stage: str | None = None) -> int:
        """Spatial dimension (``2`` or ``3``) of the AEM stage."""
        return self._stage(stage).spatial_dim

    def format_minor_version(self, *, stage: str | None = None) -> int:
        """Contract 2 ``INFO/FORMAT_MINOR_VERSION`` (``3`` or ``>= 4``)."""
        return self._stage(stage).format_minor_version

    def conversions(self, *, stage: str | None = None) -> AemConversionLog:
        """Reserved Stage-2 CSR conversion log from ``RESULTS/ON_DOMAIN/CONVERSIONS``."""
        return self._stage(stage).read_conversions()

    def deformed_vertices(
        self, step: int, *, stage: str | None = None,
    ) -> list[ndarray]:
        """Exact deformed world vertices for every block at output index ``step``."""
        if not _is_int(step):
            raise TypeError(
                f"deformed_vertices(step) takes an integer output index, got {step!r}."
            )
        return self._stage(stage).deformed_vertices(int(step))

    def debris_counts(self, *, stage: str | None = None) -> ndarray:
        """Number of detached-debris blocks at each committed output ``(T,)``."""
        return self._stage(stage).debris_counts()

    def active_contacts(self, *, stage: str | None = None) -> ndarray:
        """Active contact count at each committed output ``(T,)``."""
        return self._stage(stage).active_contacts()

    def energy(self, *, stage: str | None = None) -> Any:
        """Raw AEM energy-history table as a :class:`pandas.DataFrame`.

        Reads ``ON_AEM_BLOCKS/ENERGY`` (and ``ENERGY_BALANCE`` when present).
        For the canonical ``KE / IE / DW / ULW / RES / ERR`` balance table,
        use :meth:`Results.energy` (ADR 0142 D4).
        """
        import pandas as pd

        cols, vals, times = self._stage(stage).read_raw_energy()
        return pd.DataFrame(vals, columns=cols, index=pd.Index(times, name="time"))
