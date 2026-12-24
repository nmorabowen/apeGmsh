"""
Emitter Protocol — the frozen interface every emit target satisfies.

The Protocol is **load-bearing for every primitive's _emit method**.
After Phase 0 it is read-only: adding or removing a method is an
architecture event that requires coordination across all primitives
and all concrete emitters (TclEmitter, PyEmitter, LiveOpsEmitter,
H5Emitter, RecordingEmitter).

Per P12, user-facing signatures forbid ``**kwargs`` and positional
``*args``. The Protocol is **internal** — it sits between primitives
and the OpenSees vocabulary, which inherently takes variadic tail
parameters. The carve-out is documented in ADR 0008.

Note on runtime checking: the Protocol is **not** marked
``@runtime_checkable``. ``isinstance()`` checks against Protocols
that contain ``*args`` / ``**kwargs`` are unreliable; type-only use
is sufficient (mypy / pyright check static conformance).

The deliberate ``*_open`` / ``*_close`` pairs (``section_open`` /
``section_close``, ``pattern_open`` / ``pattern_close``) bridge the
Tcl curly-brace block dialect against openseespy's stateful
"current section / pattern" dialect. Each concrete emitter handles
its own dialect.

**Architecture event — ADR 0022 (Phase 7b, May 2026).** The Protocol
was widened with five MP-constraint methods (``equalDOF``,
``rigidLink``, ``rigidDiaphragm``, ``embeddedNode``,
``mp_constraint_comment``) closing the §3.3 deferral so
``apeSees(fem).tcl(p)`` finally produces a runnable deck for models
declaring ``g.constraints.rigid_diaphragm(...)`` /
``g.constraints.tied_contact(...)`` etc. The H5 emitter additionally
gained an ``ndf=`` kwarg on :meth:`node` (additive, default ``None``)
to express the per-node DOF override used for the 6-DOF phantom nodes
in mixed-ndf models.

**Architecture event — ADR 0024 (late-May 2026).** The Protocol was
widened with one new method (:meth:`region`) so the MPCO recorder can
filter its output via OpenSees ``region $tag -node ... -ele ...`` +
``-R $tag``.  Auto-emitted by the build pipeline when
``ops.recorder.MPCO(nodes_pg=..., elements_pg=...)`` is declared.
Schema bumped 2.7.0 → 2.8.0 for the new ``/opensees/regions/`` zone.

**Architecture event — ADR 0025 (late-May 2026).** The Protocol was
widened with one new method (:meth:`eigen`) so the bridge can drive
one-shot modal extractions via OpenSees ``eigen [solver] $numModes``.
Unlike the stepped ``analyze`` driver, ``eigen`` requires no
preceding ``analysis <Type>`` chain and returns eigenvalues directly
to the caller — the live emitter returns ``list[float]`` while Tcl /
py emit the line and return an empty list; H5 / recording are no-op
/ record.  Driven by :meth:`apeGmsh.opensees.apeSees.eigen`, a bridge
driver method parallel to ``analyze``; wraps the eigenvalues in an
:class:`apeGmsh.opensees.analysis.eigen.EigenResult` carrying derived
``omega`` / ``freq`` / ``periods`` and a lazy ``mode_shape(node,
mode)`` accessor over ``ops.nodeEigenvector``.  No schema bump — the
H5 emitter no-ops on ``eigen`` because the call is a runtime
retrieval, not a model-definition declaration.

**Architecture event — ADR 0027 INV-5 amendment (May 2026).** The
Protocol was widened with two runtime-conditional fallback methods
(:meth:`parallel_runtime_fallback_numberer`,
:meth:`parallel_runtime_fallback_system`) that emit a
primary / fallback pair so the same partitioned deck runs under both
OpenSeesMP (``ParallelPlain`` + ``Mumps``) and single-process
OpenSees (``RCM`` + ``UmfPack``).  Tcl wraps the primary in
``catch``; Py wraps it in ``try / except``; LiveOps invokes the
primary and falls back on exception with a ``UserWarning``; H5
records the primary as canonical and stores a ``runtime_fallback``
attribute; Recording captures the pair.  Restores end-to-end
shim-consistency with the ``proc getPID`` partition-open shim.

**Architecture event — ADR 0027 (P4, May 2026).** The Protocol was
widened with two emission-scoping methods (:meth:`partition_open`,
:meth:`partition_close`) that bracket a per-rank emission block.
Tcl wraps the block in ``if {[getPID] == K} { ... }``; Py wraps it
in ``if getPID() == K: ...``; LiveOps treats itself as rank 0 and
suppresses emission on non-zero rank blocks; H5 collects per-rank
content into a per-partition sub-group under ``/opensees/partitions/``;
Recording captures both ``partition_open(rank)`` and
``partition_close()`` events for tests. The Tcl / Py emitters also
inject a one-shot runtime shim on the first ``partition_open`` call
so single-process OpenSees still runs the deck: Tcl declares
``proc getPID {} { return 0 }`` if not already present; Py wraps
``from openseespy.opensees import getPID`` in a ``try / except
ImportError`` with a fallback ``def getPID(): return 0``.  Schema
bump opensees ``2.9.0 → 2.10.0`` per ADR 0023 — additive minor.

**Architecture event — Phase SSI-1 (initial_stress, May 2026).** The
Protocol was widened with two stress-control methods,
:meth:`addToParameter` and :meth:`step_hook_ramp`, that materialize
the STKO-style initial-stress-injection-via-committed-stress-increment
pattern.  ``addToParameter`` is a single-line per-rank-scoped
directive; ``step_hook_ramp`` is a multi-line bundle (dispatcher
init + parameter declarations + per-step proc + lappend
registration) emitted globally.  Once any ``step_hook_ramp`` has
been emitted, the emitter's :meth:`analyze` MUST wrap the analyze
loop with hook-dispatcher calls so the ramp actually advances
between steps.  H5 archival is deferred (no schema bump in Phase
SSI-1); H5 / Recording / Live emitters implement the methods as
no-ops / capture-only / in-process closures respectively.

**Architecture event — Phase SSI-2.A (staged analysis, May 2026).**
The Protocol gained two stage-bracketing methods,
:meth:`stage_open` and :meth:`stage_close`, that frame a per-stage
analysis block in multi-stage decks.  ``stage_open`` emits a
human-readable comment delimiter (``# === Stage: <name> ===``);
``stage_close`` emits the canonical between-stages cleanup:
``loadConst -time 0.0`` + ``wipeAnalysis`` + (if step hooks are
registered) clears the ``_apesees_before_step_hooks`` /
``_apesees_after_step_hooks`` dispatcher lists so the next stage's
hooks fire on the right step counters.  The emitted ``proc``
definitions persist across ``stage_close`` — only the lappend
lists are reset, not the proc bodies themselves.  H5 / Recording
emitters no-op / capture for tests; Live raises
``NotImplementedError`` (staged live execution deferred — the
bridge's :meth:`apeSees.analyze` only supports non-staged models).

**Architecture event — ADR 0053 (damping, 2026-06-01).** The Protocol
was widened with one new method (:meth:`rayleigh`) so the bridge can
author global Rayleigh damping ``rayleigh $alphaM $betaK $betaK0
$betaKc`` from ``ops.damping.rayleigh(...)``. Tcl / py / live emit the
line; H5 no-ops (global-form archival deferred in D1, same rationale as
:meth:`eigen`); Recording captures the call. Region-scoped Rayleigh (D2)
reuses :meth:`region`'s ``-rayleigh`` tail and needs no Protocol change.
No schema bump.

**Architecture event — Phase SSI-2.B (per-stage topology activation,
May 2026).** The Protocol gained :meth:`domain_change`, which emits
the OpenSees ``domainChange`` command.  Staged decks need this
after activating new elements / nodes mid-analysis so OpenSees
rebuilds its renumbered DOF map.  Tcl emits ``domainChange``;
Py emits ``ops.domainChange()``; Live calls ``ops.domainChange()``
in-process; H5 no-ops (no model-state change to archive);
Recording captures for tests.

**Architecture event — ADR 0057 Phase A (solution-strategy ladder,
2026-06-10).** :meth:`analyze` was widened with one additive kwarg,
``strategy`` (default ``None`` — byte-identical emission when absent).
When a :class:`StrategySpec` is supplied, the deck emitters (py/tcl)
emit the fail-loud per-increment loop as a *rung-walking* loop: rung 0
(the declared chain algorithm) gets first shot at every increment; on
a non-zero ``analyze 1`` the loop re-issues the next rung's
``algorithm`` command and retries the same increment, printing a loud
provenance line per escalation; a rescued increment restores rung 0;
exhausting the ladder aborts with the #587 banner plus the ladder
name. LiveOps runs the same walk in-process (appending to its
``strategy_events`` log); H5 / Recording accept and ignore the kwarg
(declaration persistence is ADR 0057 Phase C).

**Architecture event — ADR 0069 (equalDOF_Mixed, 2026-06-24).** The
Protocol was widened with a **seventh** MP-constraint method
(:meth:`equalDOF_mixed`) so the bridge can emit OpenSees
``equalDOF_Mixed $R $C $numDOF $RDOF1 $CDOF1 …`` — a tie between
*differently-numbered* DOFs on co-located nodes, from
``g.constraints.equal_dof_mixed(dof_pairs=[(rdof, cdof), …])``. tcl / py /
live / recording emit the line; the H5 deck emitter **fails loud**
(deck-archival deferred — the canonical round-trip is the FEMData
snapshot, which persists the ``master_dofs`` column at neutral schema
2.17.0). Standard OpenSees command, runs on any build.

**Architecture event — modal-response family (2026-07-13).** The
Protocol was widened with :meth:`modal_properties` so the bridge can
issue OpenSees ``modalProperties`` (upstream ``DomainModalProperties``)
after an :meth:`eigen` solve — the prerequisite for the Ladruno fork's
modal-response commands (fork ADR 44). Same shape as :meth:`eigen`:
one-shot, returns values, no ``analysis <Type>`` chain. The live
emitter passes ``-return`` and hands back the properties dict; Tcl /
py emit the line (without ``-return`` — the dict form is an
interpreter-return concern) and return an empty dict; H5 refuses with
``H5RefusedVerb`` (a run-time result, not part of the model);
recording captures. Driven by ``apeSees.modal_properties``, which
wraps the dict in
:class:`apeGmsh.opensees.analysis.modal.ModalPropertiesResult`.

**Architecture event — ADR 0075 slice 2 (modal-response committing
commands, 2026-07-13).** The Protocol was widened with two fork ADR-44
commands that commit domain state and therefore belong in decks:
:meth:`modal_response_history` (``modalResponseHistory ...`` — exact
piecewise-linear modal-superposition transient; commits one domain
step per time station so ordinary recorders capture the history) and
:meth:`response_spectrum_analysis` (``responseSpectrumAnalysis $dir
-Tn ... -Sa ... -combine <RULE> ...`` — commits the combined design
displacement field). Both are variadic-tail methods — the bridge
drivers format and validate every flag; emitters stay dumb. Tcl / py
emit the single line; live calls the fork binding gated on the
``modalResponseHistory`` attribute (the ADR-44 build probe — the
upstream ``responseSpectrumAnalysis`` parser *silently ignores*
unknown flags, so an ungated ``-combine`` on a pre-ADR-44 build would
commit per-mode displacements with no combination); H5 refuses with
``H5RefusedVerb`` (a run-time result, not part of the model);
recording captures.

**Architecture event — ADR 0075 slice 4 (FEAST band eigen,
2026-07-13).** The Protocol was widened with :meth:`eigen_feast` —
the fork ADR-43 band-targeted eigensolve ``eigen -feast $fmin $fmax
[-certify]`` (frequencies in Hz; returns ALL modes in the band, so
the count is an output, not an input — which is why this is a
separate method and not an :meth:`eigen` overload). ``-certify`` adds
the Sturm/inertia completeness certificate (refuses on a count
mismatch). Live runs the solve and returns the eigenvalues; Tcl / py
emit the line (NOTE: the fork wires ``-feast`` into the
interpreter/openseespy parser only — classic ``OpenSees.exe`` decks
do not parse it yet, so the deck target is openseespy decks); H5
refuses with ``H5RefusedVerb``; recording captures.

**Architecture event — ADR 0114 D2/D3 (K1-2, 2026-10-04): the last
one.** The Protocol gains :meth:`command` as method 75, and the count
is frozen there (``verbs.EMITTER_METHOD_COUNT``; the lock in
``tests/opensees/contract/test_verbs_lock.py`` fails a 76th). A new
OpenSees verb is a ``command()`` token with a ``via="command"`` row in
``verbs.VERBS``, never a new method. The channel is fail-closed:
:func:`command_row` raises ``ValueError`` for any token without such a
row, on every emitter. The first rows are the fork's chain M
``residualModes`` / ``ritzVectors`` (A3a); K4 moves the typed fork verbs
onto it. Only a registered primitive's ``_emit`` with a literal
verb may call it (the lock scans the callers); there is no user-facing
``ops.command(...)``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Sequence
from typing import Literal, Protocol

import numpy as np

from .caps import TargetCaps
from .verbs import VERBS, Verb


#: The ``StrategySpec`` rung-tuple head of an ``ops.strategy.Subdivide(n)``
#: rung, ``(SUBDIVIDE_TOKEN, n)``. Not an algorithm name: an emitter that
#: does not know the rung passes it to ``algorithm``, which refuses it
#: loudly instead of running fixed-step (ADR 0057 Amendment 1).
SUBDIVIDE_TOKEN = "__apegmsh_subdivide__"


@dataclass(frozen=True, slots=True)
class StrategySpec:
    """Resolved, emitter-ready form of an ADR 0057 solution-strategy ladder.

    ``rungs`` holds the ``algorithm`` command argument tuples
    ``(a_type, *args)`` in escalation order — **rung 0 is the base
    algorithm** (the analysis chain's own), so the emitted loop can
    restore it after a rescued increment.  Built by
    :meth:`apeGmsh.opensees.analysis.strategy.Ladder.to_spec`; emitters
    never see the typed :class:`SolutionAlgorithm` primitives.
    """

    name: str
    rungs: tuple[tuple[int | float | str, ...], ...] = field(default=())

    def __post_init__(self) -> None:
        if len(self.rungs) < 2:
            raise ValueError(
                "StrategySpec needs at least 2 rungs (base + one "
                f"escalation), got {len(self.rungs)} — a 1-rung ladder "
                "is just the plain fail-loud loop."
            )


class Emitter(Protocol):
    """Frozen Protocol covering every OpenSees command the bridge emits.

    See ``architecture/emitter.md`` for the full rationale and the
    matrix of how each method maps to Tcl, openseespy, and live calls.
    """

    #: What this target can do (ADR 0114 D6). The one non-method name on
    #: the Protocol: the method freeze (``verbs.EMITTER_METHOD_COUNT``)
    #: counts methods only, and the bridge reads ``emitter.caps.<field>``
    #: instead of probing attributes or sniffing the emitter's class.
    caps: TargetCaps

    # -- Model -----------------------------------------------------------
    def model(self, *, ndm: int, ndf: int) -> None: ...
    def node(
        self, tag: int, *coords: float, ndf: int | None = None,
    ) -> None: ...
    def fix(self, tag: int, *dofs: int) -> None: ...
    def mass(self, tag: int, *values: float) -> None: ...

    # -- MP constraints (ADR 0022, Phase 7b) -----------------------------
    # Five methods closing the §3.3 deferral. Build-time fan-out in
    # ``opensees._internal.build.constraints.emit_mp_constraints`` calls these after
    # element emission and before pattern emission (INV-5). Phantom
    # nodes from ``NodeToSurfaceRecord`` are emitted via ``node(...,
    # ndf=6)`` before any constraint references them (INV-3).
    def equalDOF(self, master: int, slave: int, *dofs: int) -> None: ...
    # ADR 0069 — mixed-DOF tie. ``dof_pairs`` is an ordered list of
    # ``(retained_dof, constrained_dof)`` 1-based couples; emits
    # ``equalDOF_Mixed $R $C $numDOF $RDOF1 $CDOF1 ...`` (the master is
    # the retained node R, the slave is the constrained node C).
    def equalDOF_mixed(
        self, master: int, slave: int,
        dof_pairs: "Sequence[tuple[int, int]]",
    ) -> None: ...
    def rigidLink(
        self, kind: Literal["beam", "bar"], master: int, slave: int,
    ) -> None: ...
    def rigidDiaphragm(
        self, perp_dir: int, master: int, *slaves: int,
    ) -> None: ...
    def embeddedNode(
        self, ele_tag: int, cnode: int, *master_nodes: int,
        stiffness: float = 1.0e18,
        stiffness_p: float | None = None,
        rotational: bool = False,
        pressure: bool = False,
    ) -> None: ...
    def embedded_rebar(
        self, ele_tag: int, *args: int | float | str,
    ) -> None: ...
    # ADR 0068 — sixth constraint method: the exact / explicit-safe tie
    # route. ``retained`` is an ordered list of (rnode, rdof, rcoef)
    # triples. Emits one EQ_Constraint per tied DOF:
    #   ccoef·u[cdof](cnode) + Σ rcoef·u[rdof](rnode) = 0.
    def equationConstraint(
        self, cnode: int, cdof: int, ccoef: float,
        retained: "Sequence[tuple[int, int, float]]",
    ) -> None: ...
    # Contact engine (fork LadrunoContact, B1) — generic variadic-tail
    # methods; the build pass formats the full ``contactSurface`` /
    # ``contact`` argument lists. NB ``embedded_node`` (underscore, the
    # generic node-to-host embed pass) is distinct from ``embeddedNode``
    # (camelCase, the ASDEmbeddedNodeElement tie) above.
    def embedded_node(
        self, ele_tag: int, *args: int | float | str,
    ) -> None: ...
    def contact_surface(
        self, tag: int, *args: int | float | str,
    ) -> None: ...
    def contact(
        self, tag: int, *args: int | float | str,
    ) -> None: ...
    def contact_plane(
        self, tag: int, *args: int | float | str,
    ) -> None: ...
    def mp_constraint_comment(self, name: str) -> None: ...

    # -- Constitutive ----------------------------------------------------
    def uniaxialMaterial(
        self, mat_type: str, tag: int, *params: float | str
    ) -> None: ...
    def nDMaterial(
        self, mat_type: str, tag: int, *params: float | str
    ) -> None: ...
    def section(
        self, sec_type: str, tag: int, *params: float | str
    ) -> None: ...
    def geomTransf(
        self, t_type: str, tag: int, *vec: float,
        jnt_offset: tuple[float, ...] = (),
    ) -> None: ...
    # ``jnt_offset`` is the flat ``-jntOffset`` tail (dXi dYi [dZi] dXj
    # dYj [dZj], global); empty emits no flag.

    # -- Sections that take blocks (Fiber) -------------------------------
    def section_open(
        self, sec_type: str, tag: int, *params: float | str
    ) -> None: ...
    def section_close(self) -> None: ...
    def patch(self, kind: str, *args: int | float) -> None: ...
    def fiber(
        self, y: float, z: float, area: float, mat_tag: int
    ) -> None: ...
    def layer(self, kind: str, *args: int | float) -> None: ...

    # -- Beam integration rules ------------------------------------------
    # Single-line; no block. References its constituent sections by tag,
    # not by composition. Beam-column elements then reference this
    # integration rule's tag rather than carrying ``section`` + ``n_ip``
    # directly — this mirrors modern OpenSees and is what openseespy
    # requires for ``forceBeamColumn`` / ``dispBeamColumn`` to parse.
    def beamIntegration(
        self, rule_type: str, tag: int, *args: int | float | str
    ) -> None: ...

    # -- Topology --------------------------------------------------------
    def element(
        self, ele_type: str, tag: int, *args: int | float | str
    ) -> None: ...

    # -- Time series -----------------------------------------------------
    def timeSeries(
        self, ts_type: str, tag: int, *args: int | float | str
    ) -> None: ...

    # -- Patterns (Tcl wants a block; py wants a stateful current) ------
    def pattern_open(
        self, p_type: str, tag: int, *args: int | float | str
    ) -> None: ...
    def pattern_close(self) -> None: ...
    def load(self, tag: int, *forces: float) -> None: ...
    def eleLoad(self, *args: int | float | str) -> None: ...
    def sp(self, tag: int, dof: int, value: float) -> None: ...
    # ADR 0052: a stage-bound HOLD support — pin ``dof`` of ``node`` at
    # its CURRENT deformed displacement with zero initial force, by
    # emitting ``sp <node> <dof> [nodeDisp <node> <dof>] -const`` (the
    # value is captured at runtime in the deck, not at emit time).
    # Must be called inside an open ``pattern_open("Plain", ...)`` block,
    # exactly like ``sp``.
    def sp_hold(self, node: int, dof: int) -> None: ...

    # -- Regions ---------------------------------------------------------
    # ``region`` declares a named OpenSees region (a tagged collection of
    # nodes and/or elements) that other commands can reference. Today
    # the bridge emits it from the recorder fan-out to filter MPCO
    # output via ``-R $regTag`` (per the mpco-recorder skill: MPCO
    # records the whole model unless an explicit region filter is
    # supplied). The ``args`` tail carries the raw OpenSees flag
    # sequence (``-node n1 n2 ...``, ``-ele e1 e2 ...``, ``-eleOnly``,
    # ``-nodeOnly``, ``-eleRange``, etc.) — see the OpenSees manual.
    def region(self, tag: int, *args: int | float | str) -> None: ...

    # -- Damping (ADR 0053) ----------------------------------------------
    # Global Rayleigh damping ``rayleigh $alphaM $betaK $betaK0 $betaKc`` —
    # a domain-level command emitted driver-post (after the model is built),
    # like ``region``. D1 covers this global form; region-scoped Rayleigh
    # (D2) rides the existing ``region`` method's ``-rayleigh`` tail, so it
    # needs no new Protocol method. The ``damping`` object factory (D3) will
    # widen this section further. Tcl / py / live emit the line; the H5
    # emitter no-ops in D1 (archival of the global form deferred, same
    # rationale as ``eigen`` — see that method); recording captures it.
    def rayleigh(
        self,
        alpha_m: float,
        beta_k: float,
        beta_k_init: float,
        beta_k_comm: float,
    ) -> None: ...

    # Damping objects (ADR 0053 D3) — ``damping <Type> $tag ...`` — a tagged
    # frequency-band viscous dissipator (Uniform / SecStif / URD / URDbeta),
    # emitted in the pre-element definition group like a material. Inert until
    # a ``region $tag -damp $tag`` line attaches it (the bridge emits that
    # attach from ``ops.damping.<type>(on=...)``). Tcl / py / live emit the
    # line; the H5 emitter no-ops in D3a (object archival + schema bump
    # deferred to a follow-up); recording captures.
    def damping(
        self, damp_type: str, tag: int, *args: int | float | str,
    ) -> None: ...

    # Modal damping (ADR 0053 D4) — ``modalDamping $f1 [$f2 ...]`` — a
    # domain-level directive that assigns damping ratios to the modes from a
    # preceding ``eigen`` solve (one factor = uniform across all modes; N
    # factors = per-mode). The bridge emits it driver-post, right after the
    # ``eigen`` line (reusing :meth:`eigen`), so the live emitter has run the
    # solve before this sets the factors. There is intentionally NO
    # ``modalDampingQ`` — that command is a verified upstream anti-damping bug
    # (ADR 0053). Tcl / py / live emit; H5 no-ops (domain directive, archival
    # deferred — same as ``rayleigh`` / ``eigen``); recording captures.
    def modal_damping(self, *factors: float) -> None: ...

    # -- Recorders -------------------------------------------------------
    def recorder(self, kind: str, *args: int | float | str) -> None: ...

    # -- Recorder declaration archival (Phase 9 schema 2.3.0) ------------
    # These two methods bracket the file-emit fan-out of a single
    # :class:`apeGmsh.opensees.recorder.RecorderRecord`. Every
    # :meth:`recorder` call issued between ``recorder_declaration_begin``
    # and ``recorder_declaration_end`` is associated with the same
    # declaration metadata; emitters that archive model state (the H5
    # emitter, schema 2.3.0+) persist that metadata alongside each
    # fan-out call. Tcl / py / live / recording emitters implement
    # both methods as no-ops — they don't archive declaration intent,
    # only the OpenSees commands themselves.
    def recorder_declaration_begin(
        self,
        *,
        declaration_name: str,
        record_name: str | None,
        category: str,
        components: tuple[str, ...],
        raw: tuple[str, ...] = (),
        pg: tuple[str, ...] = (),
        label: tuple[str, ...] = (),
        selection: tuple[str, ...] = (),
        ids: tuple[int, ...] | None = None,
        dt: float | None = None,
        n_steps: int | None = None,
        file_root: str = ".",
    ) -> None: ...

    def recorder_declaration_end(self) -> None: ...

    # -- Analysis chain --------------------------------------------------
    def constraints(self, c_type: str, *args: int | float | str) -> None: ...
    def numberer(self, n_type: str) -> None: ...
    def system(self, s_type: str, *args: int | float | str) -> None: ...
    def test(self, t_type: str, *args: int | float | str) -> None: ...
    def algorithm(self, a_type: str, *args: int | float | str) -> None: ...
    def integrator(self, i_type: str, *args: int | float | str) -> None: ...
    def analysis(self, a_type: str) -> None: ...

    # Behavior change (Phase SSI-1): once :meth:`step_hook_ramp` has
    # been called on this emitter, ``analyze`` MUST wrap the analyze
    # loop with per-step hook-dispatcher calls so registered ramps
    # actually advance between steps.  Tcl emits ``for`` + dispatcher
    # invocations; Py emits ``for`` + dispatcher invocations; LiveOps
    # runs the loop in-process and invokes the captured closures.
    #
    # Fail-loud contract: the DECK emitters (py/tcl) must emit EVERY
    # analyze as a per-increment loop that checks the return code and
    # ABORTS the deck with a loud banner on the first failed increment
    # (``raise SystemExit`` / Tcl ``error``).  A batched ``analyze N``
    # short-circuits internally on the first failure and the deck would
    # otherwise run on, leaving the stage silently partial (or not
    # applied at all).  ``label`` names the analyze loop in the banner —
    # the stage emit paths pass the stage name.
    #
    # ADR 0057 Phase A: ``strategy`` (additive, default None) turns the
    # per-increment loop into a rung-walking loop — see the module
    # docstring's architecture-event note.  ``strategy=None`` emission
    # is byte-identical to the pre-0057 loop.
    def analyze(
        self, *, steps: int, dt: float | None = None,
        label: str | None = None,
        strategy: StrategySpec | None = None,
    ) -> int: ...

    # -- Stress control (Phase SSI-1: initial_stress + ramping hooks) ----
    # ``addToParameter`` attaches one element's response to a previously
    # declared parameter.  Emitted per-rank inside ``partition_open``
    # blocks for MP-partitioned models — each rank emits only the
    # addToParameter calls for elements it owns.  The parameter
    # declarations themselves come from :meth:`step_hook_ramp` (global).
    def addToParameter(
        self, tag: int, ele_tag: int, response: str,
    ) -> None: ...

    # ``flip_element_stage`` emits the one-shot ASDAbsorbingBoundary stage
    # flip (ADR 0054 AB-3): ``parameter $pid`` / one
    # ``addToParameter $pid element $eid stage`` per tag / ``updateParameter
    # $pid 1`` / ``remove parameter $pid``.  Called once per (record, rank).
    def flip_element_stage(
        self, pid: int, ele_tags: "tuple[int, ...]",
    ) -> None: ...

    # ``update_parameter`` emits the general one-shot form of the same
    # primitive (``s.update_parameter``): ``parameter $pid`` / one
    # ``addToParameter $pid element $eid <args...>`` per tag /
    # ``updateParameter $pid $value`` / ``remove parameter $pid``.
    # ``args`` is the argv tail the element's ``setParameter`` matches on
    # — ``("xPerm",)`` for an element parameter, ``("poissonRatio",
    # <mat_tag>)`` for a material one (the element forwards the tail to
    # its integration-point materials, which match on their own tag).
    # Called once per (record, rank).
    def update_parameter(
        self,
        pid: int,
        ele_tags: "tuple[int, ...]",
        args: "tuple[str | int, ...]",
        value: float,
    ) -> None: ...

    # ``step_hook_ramp`` emits the multi-line bundle that materializes
    # one ``InitialStress`` composite into the deck:
    #
    # 1. Dispatcher boilerplate (idempotent — emitted once across the
    #    emitter's lifetime).  Includes the
    #    ``_apesees_before_step_hooks`` / ``_apesees_after_step_hooks``
    #    list and the ``_apesees_call_before_step`` /
    #    ``_apesees_call_after_step`` dispatcher procs.
    # 2. ``parameter $tag`` declaration for each tag in ``targets``.
    # 3. The per-step procedure body.  Computes
    #    ``factor = min(count / n_steps_to_full, 1.0)`` then emits
    #    one ``updateParameter $param_tag $delta`` per target, where
    #    ``$delta = target_value * factor - previous_cumulative``.
    # 4. Registration via ``lappend`` to the dispatcher list selected
    #    by ``phase``.
    #
    # The ``lambda_install`` parameter of the user-facing
    # :func:`apeSees.initial_stress` is baked into ``target_value``
    # (target_value = sigma * lambda_install), so the proc body
    # always ramps factor 0 → 1.0.
    def step_hook_ramp(
        self,
        name: str,
        *,
        targets: tuple[tuple[int, float], ...],
        n_steps_to_full: float,
        phase: Literal["before", "after"] = "before",
    ) -> None: ...

    # -- Staged analysis (Phase SSI-2.A) -----------------------------------
    # ``stage_open(name)`` emits a human-readable comment delimiter
    # so the multi-stage deck stays grep-friendly.  ``stage_close()``
    # emits the canonical between-stages cleanup: ``loadConst -time
    # 0.0`` + ``wipeAnalysis`` + (if any step hook was registered)
    # clears the dispatcher lists so the next stage's hooks fire on
    # the right step counters.  Proc definitions persist across
    # ``stage_close`` — only the ``lappend`` lists are reset.
    def stage_open(self, name: str) -> None: ...

    def stage_close(self) -> None: ...

    # -- Topology activation (Phase SSI-2.B) -------------------------------
    # ``domain_change()`` emits the OpenSees ``domainChange`` command,
    # which tells OpenSees to rebuild its internal DOF map after the
    # set of active nodes / elements has changed.  Staged decks call
    # this after a stage's element activation block, before its
    # analysis chain emits.
    def domain_change(self) -> None: ...

    # -- Staged-analysis mutators (Phase SSI-2.E, May 2026) ---------------
    # Five between-stage Domain mutators closing the "remove sp / remove
    # element / mass-zero-out / time-state-management" deferred items
    # tracked in ``architecture/_DEFERRED.md`` §"Staged-analysis follow-
    # ups".  All five are reachable from ``_StageBuilder`` verbs
    # (``s.set_time``, ``s.set_creep``, ``s.reset``, ``s.remove_sp``,
    # ``s.remove_element``) and emit inside the owning stage's block.
    # H5 archival is deferred and fail-loud at ``apeSees.h5(path)`` — the
    # H5 emitter no-ops, mirroring the existing stage_open / stage_close
    # no-ops (see ADR 0029 INV-8).
    #
    # ``set_time(t)`` emits ``setTime $t`` (Tcl) / ``ops.setTime(t)`` (Py)
    # / ``self._ops.setTime(t)`` (Live).  Used at the start of a stage to
    # override the ``loadConst -time 0.0`` reset that the previous
    # stage's ``stage_close`` emitted — e.g. when the second stage's
    # dynamic clock should begin at a non-zero value.
    def set_time(self, t: float) -> None: ...

    # ``set_creep(on)`` emits ``setCreep 1|0`` (Tcl) / ``ops.setCreep(1|0)``.
    # Toggles creep for time-dependent concrete materials.  Sticky across
    # stages on the OpenSees side — apeSees does NOT auto-reset between
    # stages; the user re-asserts the desired state per stage.
    def set_creep(self, on: bool) -> None: ...

    # ``reset()`` emits the bare OpenSees ``reset`` command, which wipes
    # the Domain state back to the last ``setTime`` call.  Emitted right
    # before the stage's ``analyze`` when ``s.reset()`` was called on the
    # stage builder.  Rarely needed — kept for parity with the OpenSees
    # surface so unusual workflows don't have to drop to raw Tcl.
    def reset(self) -> None: ...

    # ``set_node_vel(node, dof, value)`` emits
    # ``setNodeVel $node $dof $value -commit`` (Tcl) /
    # ``ops.setNodeVel(node, dof, value, '-commit')`` (Py / Live).
    # ``set_node_accel`` is the same command for the acceleration vector.
    # ``-commit`` is NOT optional: the stock handler builds its new vector
    # from the node's COMMITTED state and only sets the TRIAL vector
    # (``OpenSeesMiscCommands.cpp`` ``OPS_setNodeVel``, and
    # ``Node::getVel`` returns ``commitVel``), so without committing each
    # call the previous DOF's zero is read back as the old value and only
    # the last DOF ends up zeroed.  Emitted per (node, DOF) by
    # ``s.zero_velocities`` immediately before the stage's ``analyze``.
    def set_node_vel(self, node: int, dof: int, value: float) -> None: ...

    def set_node_accel(self, node: int, dof: int, value: float) -> None: ...

    # ``remove_sp(node, dof)`` emits ``remove sp $node $dof`` (Tcl) /
    # ``ops.remove('sp', node, dof)`` (Py / Live).  Removes one homogeneous
    # SP constraint.  Stage builders call this once per ``(node, dof)``
    # pair in a stage's removal pool, emitted BEFORE the stage's new
    # ``fix`` / ``mass`` lines so a stage can release a prior-stage
    # support and then immediately re-fix the same DOF with a new value.
    def remove_sp(self, node: int, dof: int) -> None: ...

    # ``remove_element(tag)`` emits ``remove element $tag`` (Tcl) /
    # ``ops.remove('element', tag)`` (Py / Live).  Removes one element
    # from the Domain.  The element's nodes survive — they belong to the
    # Domain independently and may be referenced by surviving elements
    # or future stage activations.
    def remove_element(self, tag: int) -> None: ...

    # ``update_material_stage(mat_tag, stage)`` emits
    # ``updateMaterialStage -material $mat_tag -stage $stage`` (Tcl) /
    # ``ops.updateMaterialStage('-material', tag, '-stage', stage)``
    # (Py / Live).  Stage 0 = elastic, stage 1 = elastoplastic.  Stage
    # builders call this once per material in a stage's flip pool,
    # emitted AFTER the stage's element activation and removals — the
    # OpenSees command reaches a material through the Domain's live
    # elements, not through the material registry.
    def update_material_stage(self, mat_tag: int, stage: int) -> None: ...

    # -- Eigen (one-shot, returns values from live emitter) ---------------
    # Issues ``eigen [solver] $numModes`` — does not require an
    # ``analysis <Type>`` chain.  The live emitter returns the list of
    # eigenvalues ``λ_i = ω_i²`` from openseespy; Tcl / py emit the line
    # and return an empty list; h5 / recording archive / record the call.
    def eigen(
        self, num_modes: int, *, solver: str = "-genBandArpack",
    ) -> list[float]: ...

    # -- Modal properties (one-shot, follows an ``eigen`` solve) ----------
    # Issues ``modalProperties [-unorm] [-file $out]`` — computes
    # participation factors / modal masses / mass ratios from the last
    # ``eigen`` solve and stores them on the Domain (the fork's
    # modal-response commands read them there). The live emitter adds
    # ``-return`` and returns the properties dict; Tcl / py emit the
    # line and return an empty dict; h5 refuses (a run-time result, not
    # part of the model); recording captures the call.
    def modal_properties(
        self, *, unorm: bool = False, out: str | None = None,
    ) -> dict[str, list[float]]: ...

    # -- Modal-response committing commands (Ladruno fork, ADR 0075) ------
    # ``modalResponseHistory <flags...>`` — exact modal-superposition
    # transient; commits one domain step per station (recorders capture
    # the history). Requires prior ``eigen`` + ``modalProperties`` on
    # the same domain — the bridge driver issues all three in order.
    # Variadic tail: the bridge formats/validates every flag. h5 refuses
    # both commands.
    def modal_response_history(
        self, *args: int | float | str,
    ) -> None: ...

    # ``responseSpectrumAnalysis $dir <flags...>`` — the list form with
    # the fork's ``-combine`` stage; commits the combined nodal design
    # displacement field. ``direction`` is the positional first token.
    def response_spectrum_analysis(
        self, direction: int, *args: int | float | str,
    ) -> None: ...

    # -- FEAST band eigen (Ladruno fork, ADR 0075 slice 4) ----------------
    # ``eigen -feast $fmin $fmax [-certify]`` — band-targeted eigensolve
    # returning ALL modes with f in [fmin, fmax] Hz (count is an output).
    # Separate from :meth:`eigen` because the num_modes contract does not
    # apply. Live returns the found eigenvalues; Tcl / py emit the line
    # (openseespy-parser-only on the fork — classic exes lack -feast);
    # h5 refuses; recording captures.
    def eigen_feast(
        self, f_min: float, f_max: float, *, certify: bool = False,
        trace_stop: bool = False,
    ) -> list[float]: ...

    # -- Profiler (Ladruno fork) -----------------------------------------
    # Issues one ``profiler <subcommand> [args...]`` control line for the
    # fork's stack profiler (``start|stop|reset|report|memory``). Tcl / py
    # emit the line; the live emitter calls the openseespy binding and
    # re-raises a friendly "requires the Ladruno fork build" error if the
    # ``profiler`` command is absent; h5 no-ops (runtime telemetry, nothing
    # to archive — same rationale as ``eigen``); recording captures the
    # call. The bridge brackets the ``analyze`` line with these in the deck
    # emitters. Returns ``None`` in v1 (the fork's live peak-bytes return
    # for ``memory`` is deferred — see plan_profiler_integration.md).
    def profiler(self, *args: int | float | str) -> None: ...

    # -- Partition emission scoping (ADR 0027, P4) -----------------------
    # Bracket a per-rank emission block. Every emit call between
    # ``partition_open(K)`` and the matching ``partition_close()`` is
    # scoped to rank ``K``. Tcl wraps the block in
    # ``if {[getPID] == K} { ... }``; Py wraps it in
    # ``if getPID() == K: ...``; LiveOps treats itself as rank 0 and
    # suppresses emission on non-zero rank blocks; H5 collects per-rank
    # content into a per-partition sub-group; Recording captures both
    # events. The Tcl / Py emitters inject a one-shot runtime shim on
    # the first ``partition_open`` so single-process OpenSees still runs
    # the deck — Tcl defines ``proc getPID {} { return 0 }`` and Py
    # defines a ``getPID()`` fallback wrapped in a ``try / except
    # ImportError`` from ``openseespy.opensees``.
    def partition_open(self, rank: int) -> None:
        """Open a per-rank emission block.

        All subsequent emit calls until the matching
        :meth:`partition_close` belong to the specified ``rank``.
        Implementations MUST be idempotent w.r.t. preamble emission:
        the partition-runtime shim (defining ``getPID`` fallback) is
        emitted on the first ``partition_open`` call only.
        """
        ...

    def partition_close(self) -> None:
        """Close the current per-rank emission block."""
        ...

    # -- Partition runtime-conditional fallback (ADR 0027 INV-5, amended) --
    # Emit a runtime conditional so the same deck runs under both
    # OpenSeesMP (uses ``primary``, e.g. ``ParallelPlain`` / ``Mumps``)
    # and single-process OpenSees (falls back to ``fallback``, e.g.
    # ``RCM`` / ``UmfPack``).  Tcl wraps the primary call in a Tcl
    # ``catch`` block; Py wraps it in a Python ``try / except``;
    # LiveOps actually invokes openseespy and catches the exception in-
    # process (firing a ``UserWarning`` on fallback); H5 records the
    # primary choice as the canonical numberer / system and stores a
    # ``runtime_fallback`` attribute documenting the fallback;
    # Recording captures the pair as ``(primary, fallback)``.  This
    # restores end-to-end shim-consistency with the ``proc getPID``
    # single-process fallback in :meth:`partition_open` (ADR 0027 INV-5
    # amendment 2026-05-23).
    def parallel_runtime_fallback_numberer(
        self, primary: str, fallback: str,
    ) -> None:
        """Emit a runtime-conditional numberer (primary / fallback).

        The primary numberer is tried at runtime; on failure (e.g.
        ``ParallelPlain`` not registered under single-process OpenSees),
        the fallback numberer is used instead.
        """
        ...

    def parallel_runtime_fallback_system(
        self, primary: str, fallback: str,
    ) -> None:
        """Emit a runtime-conditional system of equations (primary / fallback).

        The primary system is tried at runtime; on failure (e.g.
        ``Mumps`` not compiled into a single-process OpenSees build),
        the fallback system is used instead.
        """
        ...

    # -- Command channel (ADR 0114 D2/D3) ---------------------------------
    # Method 75, the last. Every later verb is a token here, with a
    # ``via="command"`` row in ``verbs.VERBS``; the row is the allow-list
    # (:func:`command_row`), so an unknown token raises on every emitter.
    def command(self, verb: str, *args: int | float | str) -> None:
        """Emit the OpenSees command ``verb a1 a2 ...``.

        Tcl writes ``verb a1 a2``; py writes ``ops.verb(a1, a2)``; live
        calls ``ops.verb(*args)`` and raises when the binding lacks the
        attribute, naming the row's ``requires``; recording appends
        ``("command", (verb, *args), {})``; H5 refuses until K1-4 adds
        ``/opensees/commands``. Callers are a registered primitive's
        ``_emit`` with a literal verb (and K2's replay), nothing else.
        """
        ...


def command_row(verb: str) -> Verb:
    """Return the ``VERBS`` row that allows ``verb`` on the command channel.

    ADR 0114 D3: the channel is fail-closed. A token is allowed only when
    ``VERBS`` has a row for it **and** that row is ``via="command"``; a
    Protocol verb's name (``"fix"``) or a token with no row raises
    ``ValueError``. Every emitter's :meth:`Emitter.command` calls this
    first, so the five targets refuse the same tokens.
    """
    row = VERBS.get(verb)
    if row is None:
        raise ValueError(
            f"command({verb!r}): no VERBS row. A command() token needs a "
            "via='command' row in opensees/emitter/verbs.py (ADR 0114 D3); "
            "the channel is fail-closed."
        )
    if row.via != "command":
        raise ValueError(
            f"command({verb!r}): the VERBS row is via={row.via!r}, not "
            f"'command'. Call emitter.{verb}(...) directly (ADR 0114 D3)."
        )
    return row


def trim_coords_to_ndm(
    coords: "tuple[float, ...]", ndm: "int | None",
) -> "tuple[float, ...]":
    """Drop the padding coordinates beyond the model's ``ndm``.

    The broker carries every node as ``(x, y, z)``, but OpenSees reads
    exactly ``ndm`` coordinates off a ``node`` line and then scans what
    follows for optional flags.  A padded third coordinate in a 2-D model
    desynchronises that scan, so the flags are silently never consumed —
    measured on Ladruno ``25a0647f``::

        model BasicBuilder -ndm 2 -ndf 3
        node 1 0.0 0.0 0.0 -ndf 2   ;# -> ndf 3, override DROPPED, no warning
        node 2 1.0 0.0     -ndf 2   ;# -> ndf 2
        node 5 4.0 0.0 0.0 -mass 1.0 1.0
                                    ;# -> "incorrect number of nodal mass terms"

    A dropped ``-ndf`` is the worse half: the node keeps the envelope ndf,
    a gated continuum element still PARSES (the builder-ndf bracket
    satisfies the parser gate), but ``setDomain`` then bails on the wrong
    node ndf without setting the element's domain pointer and the deck
    dies at analysis with ``FE_Element::FE_Element() - element has no
    domain``.  Emitting ``ndm`` coordinates puts the flags where OpenSees
    expects them.

    3-D decks are unaffected (the slice is the identity on a 3-tuple).
    ``ndm`` is ``None`` until ``model()`` has been called — direct emitter
    use in tests — and then the coordinates pass through untouched.
    """
    if ndm is None or len(coords) <= ndm:
        return coords
    return coords[:ndm]


#: Relative tolerance on the spread of a dropped coordinate across nodes:
#: two nodes share the plane when ``|d - d_ref| <= _PLANE_RTOL * scale``,
#: with ``scale = max(1, every |coordinate| of both nodes)``.  Mesher
#: round-off on a planar model sits near 1e-15 relative; a real
#: out-of-plane offset, in any length unit, is orders above 1e-9.
_PLANE_RTOL = 1e-9


class DroppedAxisGuard:
    """Trim nodes to ``ndm`` and refuse a trim that loses geometry (#1337).

    The broker carries every node as ``(x, y, z)`` and the emitters trim
    it to ``ndm`` (:func:`trim_coords_to_ndm`).  The trim is lossless only
    when the dropped coordinates are the SAME on every node: a model in
    the plane ``z = z0`` emits a correct 2-D deck whatever ``z0`` is
    (``interop/strut_tie`` meshes at the STM's ``z`` and re-pads it on
    readback).  When they differ, distinct nodes can collapse onto each
    other: a portal frame drawn in x-z under ``ops.model(ndm=2)`` emitted
    coincident column ends and died inside OpenSees with a
    coordinate-transformation error.

    One guard per ``model()`` call.  The first trimmed node fixes the
    reference values of the dropped axes; every later node must match
    them within :data:`_PLANE_RTOL`, or :meth:`trim` raises
    :class:`~apeGmsh.opensees._internal.build.errors.BridgeError` naming both
    nodes, the axis and the two values.  The common case, an exact match
    (``(0.0,) == (0.0,)``), is one tuple comparison per node.

    ``ndm=None`` is the state before ``model()`` (direct emitter use in
    tests): coordinates pass through untouched and nothing is recorded,
    which is what makes the shared class-level :data:`BEFORE_MODEL`
    instance safe.
    """

    __slots__ = ("_ndm", "_ref", "_ref_tag", "_ref_coords")

    BEFORE_MODEL: "DroppedAxisGuard"

    def __init__(self, ndm: "int | None") -> None:
        self._ndm = ndm
        self._ref: "tuple[float, ...] | None" = None
        self._ref_tag = 0
        self._ref_coords: "tuple[float, ...]" = ()

    @property
    def ndm(self) -> "int | None":
        return self._ndm

    def trim(self, coords: "tuple[float, ...]", tag: int) -> "tuple[float, ...]":
        ndm = self._ndm
        if ndm is None or len(coords) <= ndm:
            return coords
        dropped = coords[ndm:]
        ref = self._ref
        if ref is None:
            self._ref = dropped
            self._ref_tag = tag
            self._ref_coords = coords
        elif dropped != ref:
            self._check(coords, tag, ndm)
        return coords[:ndm]

    def _check(
        self, coords: "tuple[float, ...]", tag: int, ndm: int,
    ) -> None:
        ref = self._ref_coords
        scale = max(1.0, *map(abs, coords), *map(abs, ref))
        tol = _PLANE_RTOL * scale
        for i in range(ndm, min(len(coords), len(ref))):
            if abs(coords[i] - ref[i]) > tol:
                _raise_off_plane(ndm, i, self._ref_tag, ref[i], tag, coords[i])


DroppedAxisGuard.BEFORE_MODEL = DroppedAxisGuard(None)


def _raise_off_plane(
    ndm: int, axis: int, ref_tag: int, ref_val: float, tag: int, val: float,
) -> None:
    from .._internal.build.errors import BridgeError

    axes = ("x", "y", "z")
    a = axes[axis]
    kept = ", ".join(axes[:ndm])
    where = (
        "one plane of constant z (normally z = 0): build it in x-y (an x-z "
        "frame rotated so its vertical axis is y)"
        if ndm == 2 else "one line parallel to x (constant y and z)"
    )
    raise BridgeError(
        f"ops.model(ndm={ndm}) keeps only {kept}, but the nodes do not share "
        f"one {a}: node {ref_tag} has {a} = {ref_val!r} and node {tag} has "
        f"{a} = {val!r}. Dropping {a} would silently move nodes, so distinct "
        f"nodes can coincide and elements collapse to zero length. A "
        f"{ndm}-D model must lie in {where}, or declare ops.model(ndm=3)."
    )


#: The numpy types :func:`plain_scalar` unwraps. The deck formatters
#: test against this tuple before their ``int`` / ``float`` branches.
NUMPY_VALUE_TYPES: tuple[type, ...] = (np.generic, np.ndarray)


def plain_scalar(v: object) -> object:
    """Return a numpy scalar or 0-d array as the plain Python scalar.

    The deck formatters render a token with ``repr``, and under numpy
    >= 2 ``repr(np.float64(1.5))`` is ``'np.float64(1.5)'``: the py deck
    dies with ``NameError: name 'np' is not defined`` and the Tcl deck
    carries a token OpenSees cannot parse (#1336). ``np.float64``
    subclasses ``float``, so an ``isinstance(v, float)`` branch takes it;
    ``np.int64`` and ``np.float32`` subclass neither ``int`` nor
    ``float``. ``.item()`` gives the Python ``float`` / ``int`` / ``bool``
    with the same value (``np.float32`` widens exactly to ``float``).

    An array with ``ndim > 0`` is not one deck token, so it raises
    ``TypeError`` rather than being written as ``array([...])``; so does
    a scalar with no plain Python equivalent (``.item()`` returns numpy
    again, e.g. an extended-precision ``np.longdouble``). Any non-numpy
    value passes through unchanged.
    """
    if isinstance(v, np.ndarray):
        if v.ndim != 0:
            raise TypeError(
                f"a numpy array of shape {v.shape} reached the deck "
                "formatter as one token; pass a scalar, or spread the "
                "array into separate arguments"
            )
    elif not isinstance(v, np.generic):
        return v
    item = v.item()
    if isinstance(item, (np.generic, np.ndarray)):
        raise TypeError(
            f"a numpy {v.dtype} value has no plain Python equivalent "
            "for a deck token; convert it with float() or int() first"
        )
    return item


def _build_embedded_flag_args(
    stiffness: float,
    stiffness_p: float | None,
    rotational: bool,
    pressure: bool,
) -> list[int | float | str]:
    """Materialize ASDEmbeddedNodeElement optional flags as positional
    tokens, in the parser order documented at
    ``ASDEmbeddedNodeElement.cpp:201``::

        <-rot> <-p> <-K $K> <-KP $KP>

    Shared by the tcl / py / live / recording emitters so the on-wire
    order is identical across backends; H5 stores the flags as typed
    columns and bypasses this helper.
    """
    out: list[int | float | str] = []
    if rotational:
        out.append("-rot")
    if pressure:
        out.append("-p")
    out.append("-K")
    out.append(float(stiffness))
    if stiffness_p is not None:
        out.append("-KP")
        out.append(float(stiffness_p))
    return out


def _embedded_retained_args(master_nodes: tuple[int, ...]) -> list[int | str]:
    """The ``$Rnode1..3 <$Rnode4>`` tokens of an ``ASDEmbeddedNodeElement``
    call made through **openseespy** (the ``.py`` deck and the live route).

    The parser (``ASDEmbeddedNodeElement.cpp:212``) reads tag, cnode and
    three retained nodes with ``OPS_GetInt``, then every further token
    with ``OPS_GetString``, and takes the optional 4th retained node
    (a tet4 host) as ``std::stoi`` of that string inside a ``catch(...)``.
    Under openseespy an ``int`` argument is not a string there, so a 4th
    node passed as ``int`` is silently dropped and the tet4 tie binds
    three corners (#1621; measured: the embedded node then follows the
    triangle, not the tet). Tcl text has no such distinction, so the Tcl
    emitter does not use this helper. Only the 4-node (tet4) call changes:
    its 4th node is the decimal string of its tag. Every other count is
    passed through as ints, exactly as before.
    """
    if len(master_nodes) != 4:
        return [int(m) for m in master_nodes]
    return [*(int(m) for m in master_nodes[:3]), str(int(master_nodes[3]))]
