# OpenSees bridge

apeGmsh's OpenSees deck is constructed via the explicit-constructor
pattern **after** the session closes:

```python
from apeGmsh.opensees import apeSees

fem = g.mesh.queries.get_fem_data(dim=3)
ops = apeSees(fem)
ops.model(ndm=3, ndf=6)
# … typed-primitive declarations, explicit fix / mass / patterns …
ops.tcl("model.tcl")     # or ops.py(...), ops.h5(...), ops.run()
```

The legacy ``g.opensees`` session composite and its sub-composites
(``materials`` / ``elements`` / ``ingest`` / ``inspect`` /
``export``) were removed in Phase 8 of the bridge teardown
([ADR 0009](https://github.com/nmorabowen/apeGmsh/blob/main/architecture/decisions/0009-no-backwards-compat-with-solvers.md)).
`apeSees` brings the session in three ways (ADR 0051): **MP
constraints** (``g.constraints.*``) **auto-emit**; **loads** (``g.loads.*``)
and **prescribed displacements** (``g.displacements.*``) are **opt-in** —
a resolved load **case** reaches the deck only when a bridge pattern
imports it with ``p.from_model(case)`` (or you author it with
``p.load(...)``); **masses** and **support fixities / SPs** are
re-declared explicitly on ``ops``
(``ops.fix(pg=, dofs=)``, ``ops.mass(pg=, values=)``).

> **Loads do not auto-emit.** A ``g.loads.*`` case reaches the solver
> only via ``p.from_model(case)`` inside a pattern (or an ad-hoc
> ``p.load``). Nothing auto-emits, so there is no double-count trap; the
> deck is authoritative — the bridge applies exactly the cases you import
> and does not audit the geometry's declared cases, so a case you don't
> import is simply not applied. A staged model must keep every pattern
> stage-scoped (``s.pattern(series=...)``) — a global pattern +
> ``ops.stage(...)`` raises ``BridgeError``.

Since the teardown, the bridge has been progressively widened:

- **Loads are opt-in** (ADR 0051). A ``g.loads.*`` case reaches the
  runnable Tcl/Py deck (and the live/run path) only when a bridge
  pattern imports it with ``p.from_model(case)`` — or you author the
  load directly with ``p.load(...)``. Nothing auto-emits; the deck is
  authoritative (see the note above).
- **MP constraints emit automatically** from ``fem.nodes.constraints``
  / ``fem.elements.constraints``
  ([ADR 0022](https://github.com/nmorabowen/apeGmsh/blob/main/architecture/decisions/0022-mp-constraint-emission-fanout.md),
  Phase 7b) — ``equalDOF`` / ``rigidLink`` / ``rigidDiaphragm`` /
  ``ASDEmbeddedNodeElement`` lines land in the runnable Tcl/Py
  deck without an ``ingest`` step. The ``apeSees.h5(path)`` write
  target persists per-record details under
  ``/opensees/constraints/`` (additive minor schema bump 2.6.0 →
  2.7.0). Auto-emits a ``Transformation`` constraint handler when
  MP constraints are present and the user has not declared one.
- **Staged analysis** ships via ``ops.stage(name)`` —
  see [Staged analysis](#staged-analysis) below for the user-
  surface walkthrough, and the in-repo internals doc at
  [staged-analysis.md](https://github.com/nmorabowen/apeGmsh/blob/main/architecture/staged-analysis.md)
  for the per-stage emit pipeline.
- **Read-side broker.**
  ``OpenSeesModel.from_h5(path, fem_root=)`` provides a frozen
  read-only view of the persisted ``/opensees/`` zone with the
  embedded ``FEMData`` lazily attached
  ([ADR 0019](https://github.com/nmorabowen/apeGmsh/blob/main/architecture/decisions/0019-opensees-model-read-side-broker.md)).
  Re-emit via ``om.build("tcl", path)`` / ``om.build("py", path)``
  / ``om.build("live")`` without rehydrating the apeSees
  primitives.
- **A region as its own model.** ``om.submodel(inside)`` keeps the
  elements with at least one node in ``inside`` (node tags, or a
  function of the ``(N, 3)`` coordinates such as
  ``lambda xyz: xyz[:, 2] < 914.5``) under the tags the full build
  gave them, minted bar segments and reinforce ties included. The kept
  nodes outside ``inside`` become the ``Cut`` node label with no SP,
  for a driver to prescribe from a history recorded on the full model.
  Fixes and stage loads keep only their kept nodes; recorders are
  dropped. ``stages="patterns"`` keeps the loads and drops the
  analysis, so a driver prescribes the boundary before the first
  ``analyze``. Write it with ``to_h5`` and ``build``.

For the full user-facing surface (typed materials, sections,
elements, recorders, patterns, analysis chain, staged analysis,
SSI helpers, cuts and sweeps), see the in-repo
[api-design.md](https://github.com/nmorabowen/apeGmsh/blob/main/architecture/api-design.md).

## Public surface

::: apeGmsh.opensees.apeSees
    options:
      inherited_members: true

## Staged analysis

Multi-stage workflows (in-situ stress install → excavate →
lining install → dynamic shake, or any other sequence of
``analyze`` blocks with Domain mutations between them) use
the ``ops.stage(name)`` context manager:

```python
with ops.stage(name="excavate") as s:
    s.activate(pgs=["Lining"])               # bring new elements online
    s.fix(pg="LiningAnchor", dofs=(1, 1, 1)) # stage-bound BC
    s.embedded(name="lining_embed")          # claim MP constraint by name
    s.analysis(test=…, algorithm=…, integrator=…,
               constraints=…, numberer=…, system=…, analysis=…)
    s.run(n_increments=20, dt=0.05)
```

Each stage emits its own analysis chain + analyze loop with an
explicit inter-stage cleanup (``loadConst -time 0.0`` +
``wipeAnalysis``). Between-stage Domain mutators (``s.remove_sp``
/ ``s.remove_element`` / ``s.set_time`` / ``s.set_creep`` /
``s.reset`` / ``s.mass(overwrite=True)``) lift the append-only
constraint from earlier phases and unlock the atomic-replace
pattern (release prior support + re-fix the same DOF in one
stage).

Five validators gate stage-bound BCs at build time (H1 / V1 / V2
/ V3 / V4) and two more cover the SSI-2.E removal verbs (V5 /
V6). Each raises ``BridgeError`` with a clear offender list when
a stage references topology that doesn't yet exist or has
already been removed.

Tcl + Py text emit are the supported execution paths for staged
decks today. Live execution (``ops.analyze`` / ``ops.eigen``)
refuses staged models with ``NotImplementedError`` — emit via
``ops.tcl(p, run=True)`` / ``ops.py(p, run=True)`` for the
OpenSees subprocess. H5 archival supports staged builds:
``apeSees.h5(path)`` archives flat and partitioned staged models into
``/opensees/stages`` (ADR 0055). The remaining staged refusals are a
stage-claimed interface (phantom nodes / ``node_to_surface``).

The full lifecycle table, builder verbs, validator surface, MP
partitioned + staged emit (Phase SSI-2.C), and the SSI-1
initial-stress ramp live in
[architecture/api-design.md](https://github.com/nmorabowen/apeGmsh/blob/main/architecture/api-design.md)
§"Staged analysis"; the internals (deck layout, ownership
computation, hook dispatcher, per-emitter dialect divergence,
cleanup contract) live in
[architecture/staged-analysis.md](https://github.com/nmorabowen/apeGmsh/blob/main/architecture/staged-analysis.md)
and
[architecture/emitter.md](https://github.com/nmorabowen/apeGmsh/blob/main/architecture/emitter.md).

## Orientation helpers

Used as the ``orientation=`` argument on the typed geom_transf
primitives (``Linear`` / ``PDelta`` / ``Corotational``).

::: apeGmsh.opensees.Cartesian

::: apeGmsh.opensees.Cylindrical

::: apeGmsh.opensees.Spherical

## Frame property modifiers

Passed as ``modifiers=`` on ``elasticBeamColumn``,
``ElasticTimoshenkoBeam``, ``forceBeamColumn`` and ``dispBeamColumn``. The
emitted section properties are the declared ones times the modifiers, in the
way ETABS frame property modifiers work.

::: apeGmsh.opensees.FrameModifiers

## Recorders

Standalone recorder declaration helper. Recorder declarations live on
`ops.recorder.*` in the `apeSees` bridge (typed primitives —
``Node`` / ``Element`` / ``MPCO`` / declarative fan-out via
``ops.recorder.declare(...)``).

::: apeGmsh.opensees.recorder

## Building tables

Story forces, story drifts, pier forces and story masses (the ETABS
*Story Forces*, *Story Drifts*, *Pier Forces* and *Mass Summary by
Story* tables), read in-process from the live domain. The extractor
classes are callables `extractor(ops) -> ndarray` with a `labels`
tuple, so a modal driver can evaluate them at each mode.

::: apeGmsh.opensees.building

## Numberer

::: apeGmsh.mesh._numberer.Numberer

::: apeGmsh.mesh._numberer.NumberedMesh
