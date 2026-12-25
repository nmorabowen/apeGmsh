"""
``EigenResult`` — the return type of :meth:`apeGmsh.opensees.apeSees.eigen`.

Eigen is the one OpenSees analysis call that is **not** an Analysis
primitive: it does not emit ``analysis <Type>``, has no analysis chain,
takes no stepping, and returns values directly. Modelled as a bridge
method (``apeSees.eigen``) that drives a :class:`LiveOpsEmitter` end-
to-end and wraps the returned eigenvalues in this dataclass.

The dataclass carries the eigenvalue array plus a back-reference to the
live emitter so :meth:`mode_shape` can query ``ops.nodeEigenvector``
without re-running the eigen solve. :meth:`to_native` persists the modes
as ``kind="mode"`` stages of a native results file (the
modes route on pip ``openseespy``), and :meth:`results` opens that file.
:meth:`to_ladruno` writes the same modes as a stamped ``.ladruno`` (ADR
0122), the format the native file retires into.
:meth:`EigenResult.modal_properties` hands the solve to ``modalProperties``;
no modal-mass / participation calculations live here.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from ..._atomic_io import replace_with_retry
from ...results.readers._ladruno_writer import check_target, write_modes
from .._internal.lineage import LineageError, read_stored_lineage

if TYPE_CHECKING:
    from ...results.Results import Results
    from .._readback import RotationRoles
    from .._recorder_translate import LiveDomainFacts
    from ..apesees import apeSees
    from ..emitter.live import LiveOpsEmitter
    from ..node import Node
    from .modal import ModalPropertiesResult


__all__ = [
    "EigenResult", "ModesArchiveMismatchError", "RotationSlotUnresolvedWarning",
]


class RotationSlotUnresolvedWarning(UserWarning):
    """A modes export (``.ladruno`` or native) wrote a node's rotation
    slots as 0.0 because the model's DOF roles cannot say whether they
    hold a rotation or a pore pressure (an element-less node beside a u-p
    element, a node no beam or shell touches). The message names the
    nodes and the reason."""


class ModesArchiveMismatchError(LineageError):
    """:meth:`EigenResult.results` was given a ``model_h5`` whose
    ``/meta/lineage@model_hash`` differs from the archive the modes were
    stamped against: another model's archive, so its nodes are not the
    ones the mode shapes were read from. The message names both hashes.
    Nothing is kept."""


def _deck_node_ids(bridge: "apeSees") -> np.ndarray:
    """The fem node ids the bridge's deck declares: every node except the
    interior of a ``LadrunoMembrane(pg=...)`` panel, which is not part of
    the OpenSees model (:func:`~apeGmsh.opensees._internal.build.ndf.membrane_interior_nodes`)."""
    from .._internal.build.ndf import membrane_interior_nodes
    from .._internal.types import Element

    ids = np.asarray(bridge.fem.nodes.ids, dtype=np.int64)
    skip = membrane_interior_nodes(
        bridge.fem, [p for p in bridge._primitives if isinstance(p, Element)])
    if not skip:
        return ids
    return ids[~np.isin(ids, np.fromiter(skip, dtype=np.int64))]


@dataclass(frozen=True, slots=True)
class EigenResult:
    """Eigenvalues + lazy mode-shape access from one ``eigen`` call.

    Attributes
    ----------
    eigenvalues
        1-D ``np.ndarray`` of ``λ_i = ω_i²`` in the order returned by
        OpenSees (ascending magnitude for the default solver).

    Notes
    -----
    The eigenvectors are NOT eagerly fetched — they live in openseespy's
    domain state until :meth:`mode_shape` queries them via
    ``ops.nodeEigenvector``. Calling :meth:`mode_shape` after another
    ``apeSees.eigen(...)`` or ``ops.wipe()`` will either return the new
    solve's vectors or raise from openseespy. The :class:`LiveOpsEmitter`
    back-reference is kept so the call can still be made; no attempt is
    made to detect staleness there. :meth:`to_native` does detect it
    (the domain epoch) and refuses a rebuilt domain.
    """

    eigenvalues: np.ndarray

    # Implementation handles for lazy mode-shape access. Underscore-
    # prefixed; not part of the user-facing surface.
    _live: "LiveOpsEmitter"

    # Filled by ``apeSees.eigen`` / ``apeSees.eigen_feast``
    # for :meth:`to_native`: the bridge that solved (its ``fem``
    # and ``h5`` describe the file), its ``ndm`` / envelope ``ndf``, and
    # ``live.domain_epoch()`` read right after the solve. ``None`` only
    # for a result built by hand, which ``to_native`` refuses.
    _bridge: "apeSees | None" = None
    _ndm: int | None = None
    _ndf: int | None = None
    _epoch: int | None = None
    # ``True`` when ``apeSees.eigen_feast`` solved: :meth:`modal_properties`
    # then needs a fork build that carries ``C83_FORK_COMMIT``.
    _feast: bool = False

    @property
    def omega(self) -> np.ndarray:
        """Natural circular frequencies ``ω_i = √λ_i`` (rad/s)."""
        return np.asarray(np.sqrt(self.eigenvalues))

    @property
    def freq(self) -> np.ndarray:
        """Natural frequencies ``f_i = ω_i / (2π)`` (Hz)."""
        return self.omega / (2.0 * np.pi)

    @property
    def periods(self) -> np.ndarray:
        """Natural periods ``T_i = 2π / ω_i = 1 / f_i``, one per mode.

        A 1-D ``np.ndarray`` in the order of :attr:`eigenvalues` (mode 1
        first, so the longest period first for the default solver), in
        seconds when the model's time unit is the second: ``λ_i`` comes
        from the model's own mass and stiffness, with no unit conversion.
        A zero eigenvalue (a mechanism, or a DOF with no mass) gives
        ``inf``; a negative one gives ``nan``.

        This is the eigen read-back ADR 0115 D1 documents: ``eigen``
        keeps returning :class:`EigenResult`, and the periods are read
        here rather than through ``Node.read`` (which reads the static
        or transient state an ``analyze`` left).
        """
        return 1.0 / self.freq

    def mode_shape(self, node: "int | Node", mode: int) -> np.ndarray:
        """Return the mode shape for ``node`` in ``mode`` (1-indexed).

        Parameters
        ----------
        node
            Either a plain integer node tag or a :class:`Node` instance
            from ``ops.nodes.get(...)``.
        mode
            1-indexed mode number, matching OpenSees' ``$modeNumber``
            convention.

        Returns
        -------
        np.ndarray
            Length-``ndf`` vector of the eigenvector's DOF entries at
            ``node``, fetched live via ``ops.nodeEigenvector``.
        """
        from ..node import Node as _Node  # local import — avoid cycle

        if isinstance(node, _Node):
            tag = int(node.tag)
        else:
            tag = int(node)
        values: Any = self._live.ops.nodeEigenvector(tag, int(mode))
        return np.asarray(values, dtype=np.float64)

    def to_native(
        self,
        path: "str | os.PathLike[str] | None" = None,
        *,
        model_h5: "str | os.PathLike[str] | None" = None,
    ) -> Path:
        """Write the modes as ``kind="mode"`` stages of a native results
        file and return its path.

        One stage per eigenvalue (``mode_<k>``, ``mode_index`` 1..n, at
        ``time = [0.0]``) with ``eigenvalue``, ``frequency_hz = ω/2π`` and
        ``period_s = 2π/ω`` (``ω = √λ``), the mode-stage layout every
        native modes writer shares. A non-positive eigenvalue
        writes 0 for both and raises one ``UserWarning`` naming the mode.

        Each fem node's vector is read once per mode with
        ``ops.nodeEigenvector`` and laid onto ``ux..rz`` by its own DOF
        layout (its vector's length is its ndf, the emit's
        ``_node_layout``): ``displacement_*`` holds the first ``min(3,
        ndm)`` slots. A rotation slot holds the rotation only where the
        model's DOF roles
        (:func:`~apeGmsh.opensees._recorder_translate.model_h5_rotation_roles`)
        say so: a 2-D frame writes its ``rotation_z``, a u-p node's pore
        pressure is never written as a rotation, and an element-less node
        in a model with a u-p element gets none. A node whose slot holds
        no rotation writes 0.0 there (a solid node in a solid-and-frame
        model); a slot the roles cannot settle also writes 0.0, with one
        :class:`RotationSlotUnresolvedWarning`. ``rotation_*`` is written
        (``rotation_z`` in 2-D) when at least one node holds a rotation.
        :meth:`to_ladruno` and :meth:`ParallelModalResult.to_native`
        follow the same rule.

        The file embeds ``/model`` (the bridge's ``fem``) and
        ``/opensees`` (``bridge.h5``), so it opens alone::

            p = ops.eigen(3).to_native()
            r = Results.from_native(p, model=OpenSeesModel.from_h5(p))

        ``source_type`` is ``"eigen"``. The root attrs name the module
        that solved: ``opensees_backend="stock"``, or ``"fork"`` plus its
        ``ladrunoBuild()`` sha. On the fork this stays an explicit export
        (it also covers :meth:`apeSees.eigen_feast`); the results-format
        resolver never offers it there.

        Parameters
        ----------
        path
            The file to write. ``None`` writes ``modes.h5`` in a fresh
            directory under ``tempfile.gettempdir()``.
        model_h5
            The model archive whose elements give the DOF roles. ``None``
            (the usual call) takes them from the bridge's own archive,
            the ``/opensees`` the file embeds, so the roles are always
            known here; a path must hold every fem node, with its ndf, at
            the solve's ``ndm``. The embedded ``/opensees`` stays the
            bridge's either way.

        Raises
        ------
        ValueError
            The solve returned no modes (an ``eigen_feast`` band with no
            eigenvalue in it), or ``model_h5`` has another ``ndm``, lacks
            a fem node or its ndf. Nothing is written.
        RuntimeError
            The result was not returned by ``apeSees.eigen`` /
            ``eigen_feast``, or the live domain was rebuilt since the
            solve: any later ``LiveOpsEmitter`` (``modal_properties``,
            another ``eigen``, ``analyze``, a second bridge's solve, ...)
            moves ``live.domain_epoch()``, and the vectors in the domain
            are no longer this solve's. A deck-only ``ops.tcl(path)`` /
            ``ops.py(path)`` does not rebuild it. One safe false positive:
            a moment-curvature call (``sections/_mc``, ``wipe=False``)
            also moves the epoch, so ``to_native`` raises after it even
            though the eigenvectors may survive. Re-run ``eigen`` then.
            Mutating the bridge between ``eigen`` and ``to_native``
            without a re-emit is unsupported.
        """
        return self._write_native(path, model_h5)

    def _checked_solve(self, method: str) -> "tuple[apeSees, int, int]":
        """``(bridge, ndm, ndf)`` of the solve, or raise what
        :meth:`to_native` documents; ``method`` names the caller."""
        from ..emitter.live import domain_epoch

        if len(self.eigenvalues) == 0:
            raise ValueError(
                f"EigenResult.{method}: the solve returned no modes (an "
                "eigen_feast band with no eigenvalue in it), so there is "
                "nothing to write; no file was created."
            )
        bridge = self._bridge
        if (
            bridge is None or self._ndm is None or self._ndf is None
            or self._epoch is None
        ):
            raise RuntimeError(
                f"EigenResult.{method}: this result was not returned by "
                "apeSees.eigen / apeSees.eigen_feast, so it names no "
                "bridge or solve to write."
            )
        now = domain_epoch()
        if now != self._epoch:
            raise RuntimeError(
                f"EigenResult.{method}: the live OpenSees domain was "
                f"rebuilt since this eigen solve (domain epoch {self._epoch} "
                f"-> {now}): a later LiveOpsEmitter (another eigen, "
                "modal_properties, analyze, a second bridge, ...) replaced "
                "the eigenvectors. Re-run ops.eigen(...) and export that "
                "result."
            )
        return bridge, self._ndm, self._ndf

    def to_ladruno(self, path: "str | os.PathLike[str] | None" = None) -> Path:
        """Write the modes as a stamped ``.ladruno`` and return its path.

        One ``KIND="eigen"`` ``MODEL_STAGE`` holds every mode, in the
        layout the fork recorder writes for ``modesOfVibration`` +
        ``modesOfVibrationRotational`` (the table is in
        :mod:`apeGmsh.results.readers._ladruno_writer`): each eigenvalue
        as ``LAMBDA``, and each fem node's ``ops.nodeEigenvector`` laid
        onto ``Ux..Rz`` by its own DOF layout (its vector's length is its
        ndf). A rotation slot holds the rotation only where the model's
        DOF roles say so: a beam or shell touches the node, or it is
        element-less in a model without a u-p element. A u-p node's pore
        pressure is never written as a rotation. A slot the roles cannot
        settle is written as 0.0, with one
        :class:`RotationSlotUnresolvedWarning` naming the nodes. A
        non-positive eigenvalue writes 0 Hz / 0 s and raises one
        ``UserWarning`` naming the mode, as :meth:`to_native` does.

        ``MODEL/NODES`` is the bridge's fem. ``MODEL/ELEMENTS`` is empty
        (apeGmsh holds no C++ class tag to name a bucket with), and
        ``INFO/PROVENANCE@unsupported`` says so. The bridge's model
        archive (``ops.h5``) is written beside the file as ``<stem>.h5``,
        the name schema §7b.1 pairs a ``.ladruno`` with, and the file is
        stamped against it::

            p = ops.eigen(3).to_ladruno()
            r = Results.from_ladruno(p, model_h5=p.with_suffix(".h5"))

        ``r.modes`` lists one ``mode`` stage per eigenvalue. The modes
        are written and stamped first and the archive follows, so a
        refusal or a failed write leaves no new file behind. A
        ``.ladruno`` already at ``path`` is replaced (the caller chose
        that path) and is not restored if a later step fails, e.g. the
        archive move. An existing ``<stem>.h5`` of this bridge (the same
        lineage) is kept as it is.

        Parameters
        ----------
        path
            The ``.ladruno`` to write (replaced when it exists). ``None``
            writes ``modes.ladruno`` in a fresh directory under
            ``tempfile.gettempdir()``.

        Raises
        ------
        FileExistsError
            ``<stem>.h5`` exists and is not this bridge's archive: its
            ``/meta/lineage`` hashes differ, or it has none. Nothing is
            written.
        ValueError
            ``path`` has an ``.h5`` suffix, so it would be its own
            archive (``to_ladruno("model.h5")`` would replace the
            archive); and as :meth:`to_native`. Nothing is written.
        RuntimeError
            As :meth:`to_native`.
        """
        return self._write_ladruno(path)

    def _write_ladruno(self, path: "str | os.PathLike[str] | None") -> Path:
        """:meth:`to_ladruno`'s body, called straight from each public
        method so a mode warning's stack level names their caller."""
        import tempfile

        bridge, ndm, _ = self._checked_solve("to_ladruno")
        if path is None:
            out_path = Path(
                tempfile.mkdtemp(prefix="apegmsh_modes_")
            ) / "modes.ladruno"
        else:
            out_path = Path(os.fspath(path))
        archive = out_path.with_suffix(".h5")
        check_target(out_path, archive)

        ops = self._live.ops
        all_ids = np.asarray(bridge.fem.nodes.ids, dtype=np.int64)
        coords = np.asarray(bridge.fem.nodes.coords, dtype=np.float64)
        # The deck's nodes: a LadrunoMembrane(pg=) interior is not one.
        node_ids = _deck_node_ids(bridge)
        n_modes = len(self.eigenvalues)
        # One nodeEigenvector call per node and mode; a node's vector is
        # as long as ITS ndf, so its length is the node's own DOF count.
        vectors = [
            [np.asarray(ops.nodeEigenvector(int(nid), k + 1),
                        dtype=np.float64).ravel() for nid in node_ids]
            for k in range(n_modes)
        ]
        ndf_of = {int(n): int(v.size) for n, v in zip(node_ids, vectors[0])}

        with tempfile.TemporaryDirectory(
            prefix="apegmsh_modes_", dir=out_path.parent,
        ) as tmp:
            staged = Path(tmp) / archive.name
            bridge.h5(str(staged))
            place = _archive_is_free(staged, archive)
            layouts, rotations, unresolved = _ladruno_slots(
                staged, node_ids, ndf_of, ndm, where="EigenResult.to_ladruno")
            shapes = np.stack([_spatial(rows, layouts) for rows in vectors])
            _warn_unresolved("EigenResult.to_ladruno", unresolved, 3)
            # The modes go first, stamped against the staged copy (the
            # same lineage), so a refused or failed write leaves no
            # archive behind; the archive follows them into place.
            out = write_modes(
                out_path, model_h5=staged, node_ids=all_ids,
                coords=coords, ndm=ndm,
                eigenvalues=self.eigenvalues,
                fields=lambda k: shapes[k - 1], rotations=rotations,
                record_ids=(None if len(node_ids) == len(all_ids)
                            else node_ids),
                source="eigen", stacklevel=4,
            )
            if place:
                try:
                    replace_with_retry(staged, archive)
                except BaseException:
                    out.unlink(missing_ok=True)
                    raise
        return out

    def _write_native(
        self,
        path: "str | os.PathLike[str] | None",
        model_h5: "str | os.PathLike[str] | None" = None,
    ) -> Path:
        """:meth:`to_native`'s body, called straight from each public
        method so a mode warning's ``stacklevel=4`` names their caller."""
        import tempfile

        from ...results.writers._native import NativeWriter
        from ..emitter.live import _backend_of
        from .modal import _deck_archive, _native_fields, _write_mode_stages

        where = "EigenResult.to_native"
        bridge, ndm, _ = self._checked_solve("to_native")
        ops = self._live.ops
        backend = _backend_of(ops)
        # The deck's nodes: a LadrunoMembrane(pg=) interior is not one.
        node_ids = _deck_node_ids(bridge)
        if model_h5 is not None:
            _deck_archive(model_h5, [int(n) for n in node_ids], ndm,
                          where=where)
        # One nodeEigenvector call per node and mode; a node's vector is
        # as long as ITS ndf, so its length is the node's own DOF count
        # (a solid node in a frame model has 3 < envelope 6).
        vectors = [
            [np.asarray(ops.nodeEigenvector(int(nid), k + 1),
                        dtype=np.float64).ravel() for nid in node_ids]
            for k in range(len(self.eigenvalues))
        ]
        ndf_of = {int(n): int(v.size) for n, v in zip(node_ids, vectors[0])}

        if path is None:
            out_path = Path(
                tempfile.mkdtemp(prefix="apegmsh_modes_")
            ) / "modes.h5"
        else:
            out_path = Path(os.fspath(path))

        with tempfile.TemporaryDirectory(prefix="apegmsh_modes_") as tmp:
            # Named "<stem>.model.h5", so /model/meta carries the
            # model_name "<stem>.model".
            sidecar = Path(tmp) / out_path.with_suffix(".model.h5").name
            bridge.h5(str(sidecar))
            roles_h5 = sidecar if model_h5 is None else Path(os.fspath(model_h5))
            layouts, rotations, unresolved = _ladruno_slots(
                roles_h5, node_ids, ndf_of, ndm, where=where)
            spatial, rotation_slots = _native_fields(
                vectors, layouts, rotations, ndm)
            _warn_unresolved(where, unresolved, 3)
            writer = NativeWriter(out_path)
            writer.open(
                fem=bridge.fem,
                source_type="eigen",
                source_path="<openseespy>",
                model_h5_src=sidecar,
                opensees_backend=backend.kind,
                opensees_build=backend.build,
            )
            try:
                _write_mode_stages(
                    writer, self.eigenvalues, node_ids,
                    lambda k: spatial[k - 1], n_trans=min(3, ndm),
                    rotation_slots=rotation_slots, stacklevel=4,
                )
            finally:
                writer.close()
        return out_path

    def modal_properties(self, *, unorm: bool = False) -> "ModalPropertiesResult":
        """Run ``modalProperties -return`` on this solve's modes.

        The participation factors and modal masses of the eigenpairs this
        result holds, on the domain that solved them, as a
        :class:`~apeGmsh.opensees.analysis.modal.ModalPropertiesResult`.
        After :meth:`apeSees.eigen_feast` this needs a fork build at or
        after ``c83ee812e`` (fork WP-203: ``modalProperties`` after
        ``eigen -feast``); an older build ends the process there, so any
        build whose ``ladrunoSchema`` does not list
        ``feastModalProperties`` and that is not measured to carry it
        (``stage_emit.FORK_BUILD_HAS_C83``) is refused before the call.
        :meth:`apeSees.modal_properties` remains the one-call route for an
        ARPACK / LAPACK solve.

        Raises what :meth:`to_native` raises for an empty band, a result
        built by hand, or a domain rebuilt since the solve, and
        ``RuntimeError`` for a FEAST solve on such a build.
        """
        from .._internal.build.stage_emit import (
            FEAST_MODAL_PROPERTIES_GUARD,
            fork_build_passes,
        )
        from ..emitter.live import get_backend_info
        from .modal import ModalPropertiesResult

        self._checked_solve("modal_properties")
        if self._feast and not fork_build_passes(
                FEAST_MODAL_PROPERTIES_GUARD, get_backend_info()):
            raise RuntimeError(FEAST_MODAL_PROPERTIES_GUARD.message)
        properties = self._live.modal_properties(unorm=unorm)
        return ModalPropertiesResult(
            eigenvalues=np.asarray(self.eigenvalues, dtype=np.float64),
            properties=properties,
            _live=self._live,
            unorm=bool(unorm),
        )

    def results(
        self, model_h5: "str | os.PathLike[str] | None" = None,
    ) -> "Results":
        """Write the modes with :meth:`to_ladruno` (to a temp file) and
        open them with :meth:`~apeGmsh.results.Results.from_ladruno`;
        ``.modes`` lists one mode-scoped ``Results`` per eigenvalue.

        The ``.ladruno`` is the default modes format (ADR 0131 D10);
        :meth:`to_native` stays the explicit export to a native file.
        ``model_h5`` names the ``model.h5`` archive to bind; ``None``
        binds the bridge archive :meth:`to_ladruno` writes beside the
        file (``<stem>.h5``). Raises what :meth:`to_ladruno` raises, and
        :class:`ModesArchiveMismatchError` when ``model_h5`` carries a
        ``model_hash`` other than the one the modes were stamped against
        (the temp files are removed).
        """
        import shutil

        from ...results.Results import Results as _Results

        p = self._write_ladruno(None)
        if model_h5 is None:
            return _Results.from_ladruno(p, model_h5=p.with_suffix(".h5"))
        src = Path(os.fspath(model_h5))
        try:
            _refuse_foreign_archive(src, p.with_suffix(".h5"))
        except BaseException:
            shutil.rmtree(p.parent, ignore_errors=True)
            raise
        return _Results.from_ladruno(p, model_h5=src)


def _ladruno_slots(
    model_h5: Path, node_ids: "Any", ndf_of: "Mapping[int, int]", ndm: int,
    *, where: str,
) -> "tuple[list[tuple[int, ...]], np.ndarray, list[tuple[int, str]]]":
    """How each node's DOFs land on ``ux..rz`` for a ``.ladruno`` export.

    Returns, per node of ``node_ids``: its DOF layout (DOF index -> spatial
    slot, the emit's ``_node_layout(ndf, ndm)``), whether its rotation
    slots hold rotations, and the ``(node, reason)`` of each node whose
    layout keeps a rotation slot that the model's DOF roles
    (:func:`~apeGmsh.opensees._recorder_translate.model_h5_rotation_roles`)
    refuse for any reason but a u-p element touching it. The layout alone
    cannot tell a 2-D frame node (ux, uy, rz) from a 2-D u-p node (ux, uy,
    p); the roles do, so a pore pressure is never written as a rotation.
    """
    from .._recorder_translate import model_h5_rotation_roles

    return _slots_from_roles(
        node_ids, ndf_of, ndm,
        lambda ids: model_h5_rotation_roles(model_h5, ids, where=where))


def _live_slots(
    facts: "LiveDomainFacts", node_ids: "Any", ndf_of: "Mapping[int, int]",
    ndm: int,
) -> "tuple[list[tuple[int, ...]], np.ndarray, list[tuple[int, str]]]":
    """:func:`_ladruno_slots` with the DOF roles read from the live domain
    (:meth:`~apeGmsh.opensees._recorder_translate.LiveDomainFacts.rotation_roles`:
    each live element's ``eleType`` through the same family tables) rather
    than from a model archive, for a deck the bridge did not build."""
    return _slots_from_roles(node_ids, ndf_of, ndm, facts.rotation_roles)


def _slots_from_roles(
    node_ids: "Any", ndf_of: "Mapping[int, int]", ndm: int,
    roles_of: "Callable[[list[int]], RotationRoles]",
) -> "tuple[list[tuple[int, ...]], np.ndarray, list[tuple[int, str]]]":
    """The body of :func:`_ladruno_slots` and :func:`_live_slots`:
    ``roles_of(ids)`` gives the DOF roles of the nodes once their layouts
    are known."""
    from .._internal.build.recorders import _node_layout
    from .._readback import _UP_FAMILIES

    ids = [int(n) for n in node_ids]
    layouts = [_node_layout(int(ndf_of[n]), ndm) for n in ids]
    roles = roles_of(ids)
    up = {cls.__name__ for cls in _UP_FAMILIES}
    rotations = np.zeros(len(ids), dtype=bool)
    unresolved: list[tuple[int, str]] = []
    for i, (n, lay) in enumerate(zip(ids, layouts)):
        if not any(slot >= 3 for slot in lay):
            continue                    # no rotation slot at all
        why = roles.refusal(n)
        if why is None:
            rotations[i] = True
        elif not (n in roles.blocked and roles.blocked[n] in up):
            unresolved.append((n, why))
    return layouts, rotations, unresolved


def _spatial(rows: "Any", layouts: "list[tuple[int, ...]]") -> np.ndarray:
    """``[n x 6]`` by spatial slot from per-node DOF rows (each row the
    node's own DOFs, padded or not); a DOF past a row's end reads 0.0."""
    out = np.zeros((len(layouts), 6), dtype=np.float64)
    for i, (row, lay) in enumerate(zip(rows, layouts)):
        vals = np.asarray(row, dtype=np.float64).ravel()
        for dof, slot in enumerate(lay):
            if dof < vals.size:
                out[i, slot] = vals[dof]
    return out


def _warn_unresolved(
    where: str, unresolved: "list[tuple[int, str]]", stacklevel: int,
) -> None:
    """One :class:`RotationSlotUnresolvedWarning` for every unsettled node."""
    import warnings

    if not unresolved:
        return
    node, why = unresolved[0]
    warnings.warn(
        f"{where}: the rotation slots of {len(unresolved)} node(s) "
        f"({[n for n, _ in unresolved[:10]]}) are written as 0.0, neither "
        f"a rotation nor a pore pressure: for node {node}, {why}.",
        RotationSlotUnresolvedWarning,
        stacklevel=stacklevel + 1,
    )


def _lineage(path: Path) -> "tuple[str, str] | None":
    """``(model_hash, fem_hash)`` of an archive's ``/meta/lineage``;
    ``None`` when the file has none or is not HDF5."""
    import h5py

    try:
        with h5py.File(path, "r") as f:
            if "meta" not in f or "lineage" not in f["meta"]:
                return None
            attrs = f["meta"]["lineage"].attrs
            if "model_hash" not in attrs or "fem_hash" not in attrs:
                return None
            return str(attrs["model_hash"]), str(attrs["fem_hash"])
    except OSError:
        return None


def _model_hash(path: Path) -> "str | None":
    """``/meta/lineage@model_hash`` of an HDF5 archive; ``None`` when it
    carries none. A missing or non-HDF5 file raises (``OSError``)."""
    import h5py

    with h5py.File(path, "r") as f:
        if "meta" not in f:
            return None
        return read_stored_lineage(f["meta"])[1]


def _refuse_foreign_archive(given: Path, stamped: Path) -> None:
    """Raise :class:`ModesArchiveMismatchError` when ``given`` (the
    caller's ``model_h5``) and ``stamped`` (the bridge archive the modes
    were stamped against) both carry a ``model_hash`` and they differ.

    An archive with no ``model_hash`` (a ``fem.to_h5`` file, which
    carries ``fem_hash`` only) passes unchecked and binds as it did
    before: whether a ``fem_hash``-only archive may pair with modes is
    the owner ruling W1b waits on (ADR 0122 D3), so this check does not
    decide it.
    """
    theirs = _model_hash(given)
    ours = _model_hash(stamped)
    if theirs is None or ours is None or theirs == ours:
        return
    raise ModesArchiveMismatchError(
        f"EigenResult.results: model_h5={str(given)!r} has model_hash "
        f"{theirs!r}, but the modes were read from this bridge and "
        f"stamped against its archive, model_hash {ours!r}. It is another "
        "model's archive, so its nodes are not the ones the mode shapes "
        "belong to. Pass the archive of the model that ran eigen "
        "(ops.h5(path) on this bridge), or model_h5=None to bind the "
        "archive written beside the modes. Nothing was kept."
    )


def _archive_is_free(staged: Path, archive: Path) -> bool:
    """``True`` when ``archive`` is absent and ``staged`` must move there.

    An existing ``archive`` with the lineage hashes of ``staged`` is
    this bridge's and stays as it is (``False``). Any other existing
    file refuses, so a session's own ``<model_name>.h5`` is never
    replaced.
    """
    if not archive.exists():
        return True
    have = _lineage(archive) if archive.is_file() else None
    if have is None or have != _lineage(staged):
        raise FileExistsError(
            f"EigenResult.to_ladruno: {archive} exists and is not this "
            "bridge's model archive (its /meta/lineage differs or is "
            "missing), so the .ladruno beside it cannot pair with it. "
            "Pass a path whose <stem>.h5 is free, or remove that file. "
            "Nothing was written."
        )
    return False
