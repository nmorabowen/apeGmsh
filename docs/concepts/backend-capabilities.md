# Backend capabilities

Most of apeGmsh needs nothing but `pip install apeGmsh`. Solving needs an
OpenSees backend, and a minority of the OpenSees surface needs one
*particular* backend — the Ladruno fork. This page is the map: what runs
where, how a missing capability announces itself, and how to check the
environment you are actually in.

The short version:

| Tier | Needs | What it covers |
|---|---|---|
| **0** | nothing beyond the install extras | Geometry, meshing, parts, the FEM broker, `model.h5`, loads / masses / constraints, **deck emission**, results, viewers, sections, Studio |
| **1** | stock `openseespy` | In-process solving: `ops.run()`, `ops.analyze()`, `ops.eigen()`, recording a run with `emit_default` |
| **2** | the **Ladruno fork** build | The primitives listed under [The fork-only surface](#the-fork-only-surface) |

!!! tip "You can write a deck without the backend it needs"

    `ops.tcl(...)` and `ops.py(...)` write the deck for every primitive,
    fork-only ones included, whatever build you have installed. You can
    model and emit on a laptop with stock openseespy — or with no OpenSees
    at all — and run the deck on a machine that has the fork. The one
    exception is a deck you pin to stock with
    `OpenSeesTarget(mode="stock")`: a type that stock accepts and gets
    wrong is refused before the file is written. See
    [Decks](#decks).

## Which build am I on?

```bash
python -m apeGmsh doctor
```

Finding `D5` names the resolved backend. A `warn D5` reading
*"Stock openseespy backend"* is normal and not an error — it means tier 2
is unavailable, nothing more.

In code:

```python
from apeGmsh.opensees import apeSees

ops = apeSees(fem)
ops.capabilities().has_fork      # True on a Ladruno build
```

Resolution order is `APEGMSH_OPENSEES_BIN` → a bare `import opensees` →
`import openseespy.opensees`. To use a fork build, point the environment
variable at the folder holding `opensees.pyd` **before** the first emit:

```bash
set APEGMSH_OPENSEES_BIN=C:\path\to\Ladruno\dist\bin
```

When your own code talks to the model the bridge built, such as a custom
analysis loop after `ops.run()` or a query after `ops.analyze()`, take the
module from the same resolver rather than importing one by name:

```python
from apeGmsh.opensees.emitter.live import get_ops

opspy = get_ops()     # the module, and so the domain, the bridge drives
```

Beside a fork build, `import openseespy.opensees` binds a second module
with its own, empty domain, and every query answers from that one.

A fork build recent enough to answer `ladrunoSchema()` (fork PR #972)
also says what it can do: the commands its engine registers and the option
tokens each fail-closed parser accepts. `get_backend_info()` reads it, so
`info.supports_option("LadrunoRCConcrete", "-implexControl")` answers
`True` or `False`. apeGmsh reads schema versions 0 and 1. Version 1 is
version 0 plus a `capabilities` list of the behaviours the build promises,
read on `info.schema.capabilities`; every other key keeps its version 0
meaning. A version 0 schema (older fork builds) reads with an empty
`capabilities` set. An older build with no `ladrunoSchema()`, a schema
version other than 0 or 1, a schema whose keys are not exactly that
version's, or a schema that disagrees with `ladrunoBuild()` reads as
*unknown capabilities*, and the same query answers `None`. An unknown
answer is never `False`, and it never changes whether the build counts as
the fork. Command answers speak only for the in-process engine, not for a
Tcl binary that a subprocess runs.

!!! warning "The fork is mostly a source build"

    The Ladruno fork lives at
    [nmorabowen/OpenSees](https://github.com/nmorabowen/OpenSees) and
    publishes no wheels. The build that apeGmsh's nightly `live-fork` lane
    tests, the one `FORK_PIN` names, is a Linux release tarball built for
    Python 3.11 and linked against MKL. For any other platform, such as
    Windows, tier 2 still means compiling OpenSees yourself. If you are
    evaluating apeGmsh, plan on tiers 0 and 1 and treat tier 2 as opt-in.

## How a missing capability fails

Nothing in tier 2 fails *silently* — but the two classes read differently,
so it is worth knowing which you are looking at.

| Class | What you see | Which primitives |
|---|---|---|
| **Gated by apeGmsh** | `RuntimeError` naming the fork, what still works, and the stock alternative | Elements, integrators, the `LadrunoProjection` handler, contact, FEAST, profiler, the modal family, the `mpm` family (live route, every build) |
| **Rejected by the engine** | `OpenSeesError: See stderr output`, with an `unknown …` warning on stderr | Materials, `system Pardiso`, the fork recorders |

The first class exists because those commands are the ones stock OpenSees
would otherwise *accept*. The fork integrators, for example, are unknown to
stock, yet `integrator ExplicitBathe` is accepted silently and the analysis
steps on with the previous integrator — a converged wrong answer instead of
an error. The gates convert that into a refusal.

A few stock behaviours are refused for the same reason even though nothing
in them is fork-only. See [Stock engine defects](#stock-engine-defects).

### Decks

A deck runs where apeGmsh cannot see it, so it carries its own check. When
the model has a type that stock accepts and gets wrong — a fork-only
integrator, or `TenNodeTetrahedron` — the deck starts by asking the running
binary for `ladrunoBuild`. On stock it stops there with the message the
in-process run raises, before it builds anything. A streamed Tcl deck
(`stream=True`) checks for a fork-only integrator just before its line; the
model is built by then, but nothing is solved with that integrator. A model
without such a type gets no check.

The two dialects do not end the same way. A stopped `ops.py` deck exits
with code 1. A stopped `ops.tcl` deck still exits with code **0**, because
`OpenSees.exe` returns 0 after any Tcl error. In a batch or cluster script,
look for the message in the log and do not trust the exit code.
`ops.tcl(..., run=True)` does this for you and raises.

Stock differs by dialect for the integrators too. `openseespy` accepts an
unknown integrator with only a warning and solves with another one.
`OpenSees.exe` stops at the line by itself, so there the check only gives
you the reason sooner.

If you know the deck is for stock, say so with
`apeSees(fem, opensees=OpenSeesTarget(mode="stock"))`. Then `ops.tcl(...)`
and `ops.py(...)` raise a `BridgeError` for those types and leave no file.
A deck rebuilt from `model.h5` with `OpenSeesModel.from_h5(...).build(...)`
follows the same rules, because the archive keeps the pinned mode.

Every other fork-only type is left to the engine: stock stops at its line
with an error of its own.

## The fork-only surface

### Elements

<!-- capability-map:elements -->
`BezierTet10`, `BezierTri6`, `LadrunoAEMInterface2D`, `LadrunoBrick`,
`LadrunoBrick20`, `LadrunoCST`, `LadrunoDispBeamColumn`, `LadrunoDistributingCoupling`,
`LadrunoEmbeddedNode`, `LadrunoEmbeddedRebar`, `LadrunoForceBeamColumn`,
`LadrunoIMKBeam`, `LadrunoKinematicCoupling`, `LadrunoLST`,
`LadrunoMembrane`, `LadrunoQuad`, `LadrunoRigidBody`, `LadrunoUP`
<!-- /capability-map:elements -->

Reached through `ops.element.*`, and also indirectly:
`g.reinforce` (embedded rebar), `g.embed` (embedded node), and
`g.constraints.kinematic_coupling` / `distributing_coupling` (RBE2 / RBE3)
all emit elements from this list.

`LadrunoMembrane`'s `diaphragm_nodes=` (`-diaphragmNodes`) and `f11=` /
`f22=` / `f12=` (`-f11` / `-f22` / `-f12`) need fork build `c83ee812e` or
later. From that build on, every node of the panel (outer loop, holes,
supports and diaphragm nodes) gets in-plane stiffness. An older build
condenses the diaphragm onto the outer loop only. The diaphragm passes the
constant-strain patch test from fork build `b6d3e3d2` on; on `c83ee812e` its
in-plane stiffness reads about a quarter low. So the live route and every
emitted deck refuse these options on a build that neither lists the
`membraneDiaphragmOptions` capability in its `ladrunoSchema()` nor is
measured to carry `b6d3e3d2`.

### Integrators

<!-- capability-map:integrators -->
`CentralDifferenceLadruno`, `CentralDifferenceSMS`, `ExplicitBathe`,
`ExplicitBatheLNVD`, `ExplicitBatheLNVDSMS`, `ExplicitBatheSMS`,
`LadrunoArcLength`, `LadrunoDynamicRelaxation`,
`LadrunoGeneralizedAlpha`, `LadrunoHHT`, `LadrunoIndirectControl`,
`LadrunoLoadControl`
<!-- /capability-map:integrators -->

`LadrunoLoadControl` also needs a *recent* fork build (2026-08-04; its
default `-tangentPredictor` 2026-09-04). An older fork build accepts the
unknown integrator and keeps the previous one, so the in-process run checks
for the fork's `ladrunoLoadControl` command and then confirms the predictor
was armed — an older build is refused, not run as stock `LoadControl`.

Stock schemes — `Newmark`, `HHT`, `CentralDifference`,
`ExplicitDifference`, `LoadControl`, `DisplacementControl`, `ArcLength` —
are unaffected and run on any build.

### Constraints and coupling

- **`enforce="equation"` ties are *not* fork-only.** `g.constraints.tie(...)`
  and `Assembly.couple(...)` with `enforce="equation"` emit
  `equationConstraint` (EQ_Constraint, ADR 0068), which stock has had since
  OpenSees 3.8.0 (openseespy ≥ 3.8.0; on Linux that needs Python ≥ 3.12). On
  stock the rows are enforced exactly, and the in-process run works for
  **one tied model per process** — see
  [Stock engine defects](#stock-engine-defects). The same holds for
  **`ops.equation_constraint(...)`**, a hand-written row
  (`constrained=(node, dof)`, `retained=[(node, dof, coef), ...]`): `Lagrange`
  / `LadrunoProjection` auto-emitted, `Transformation` refused, serial only.
  `ops.h5(...)` archives each row, and `OpenSeesModel.from_h5(...)` replays
  it. An `enforce="equation"` interface tie is different: deck replay does
  not re-emit it, and `ops.h5(...)` says so with an `H5LedgerWarning`. What
  *is* fork-only is the explicit path: under an explicit integrator the
  bridge picks `LadrunoProjection`.
- **Contact.** `g.constraints.contact(...)` → `contactSurface` / `contact`, and
  `g.constraints.contact_plane(...)` → `contactPlane` (rigid analytical plane).
  Both lanes work in 2D as well as 3D, and both are **serial only** — parallel
  2D contact is out of scope in the fork and refused by name once the model is
  partitioned.
- **`LadrunoProjection`** constraint handler, and the
  `ladrunoProjectionTieForce` query.

### Analysis and solvers

- **`ops.eigen_feast(...)`** — band-targeted FEAST eigensolver.
- **`ops.complex_eigen(...)`** — complex / state-space modal.
- **Modal family** — `ops.modal_response_history(...)`,
  `responseSpectrumAnalysis` with `-combine`,
  `ops.frequency_response(...)`, `ops.steady_state_dynamics(...)`,
  `ops.random_response(...)`.
- **`ops.profiler` / `analyze(profile=...)`**, and
  `ops.critical_time_step()` / `ops.analyze_explicit(...)`.
- **`system Pardiso`** — threaded MKL sparse-direct.

#### Fork build `c83ee812e` (2026-10-22)

These need fork build `c83ee812e` or later. `FORK_PIN`
(`ladruno-v20261023`) carries it. An older build does not refuse what it
cannot do: some features give a different answer, and one ends the
process. No command marks these features. For the two that apeGmsh refuses,
it asks the build whether its `ladrunoSchema()` lists the capability:
`asdShellPDelta` for `-pDelta`, and `feastModalProperties` for
`modalProperties` after `eigen -feast`. The second name does not promise that
FEAST is compiled in: a build without MKL lists it and refuses `eigen -feast`
itself. A build that carries the features but predates the names is accepted
by its `ladrunoBuild` sha, against the builds measured to carry `c83ee812e`.
Stock OpenSees and every other build are refused.

- **`ASDShellQ4` / `ASDShellT3` `p_delta=True`** (`-pDelta`) adds the
  initial-stress stiffness of the current membrane forces, for gravity, then
  `loadConst`, then `eigen`. It cannot be combined with `corotational=True`.
  Stock OpenSees and older fork builds accept the token and run without the
  stiffness. So the in-process run refuses `p_delta=True` on them, and a
  Tcl or Python deck that carries `-pDelta` stops at its start.
- **`ElasticTimoshenkoBeam` (3-D)** honours a `PDelta` or `Corotational`
  transformation and answers `basicForce` (`N, Mz1, Mz2, My1, My2, T`).
  Older builds ignore the transformation's geometric terms.
- **`response_spectrum_analysis(..., scale=s)`** multiplies `Sa` by `s`.
  apeGmsh scales the `-Sa` values itself and does not emit the fork's
  `-scale`, which older builds parse and ignore. The result is the same on
  every build.
- **`eigen_feast(..., trace_stop=True)`** (`-traceStop`) selects MKL's trace
  stopping criterion. The default stops on the relative residual and returns
  the same eigenpairs. An older build refuses `-traceStop` as an unknown
  option.
- **`EigenResult.modal_properties()`** runs `modalProperties` on the band
  that `eigen_feast` solved. On an older build, `modalProperties` after
  `eigen -feast` ends the process, so apeGmsh refuses the call before it
  reaches the build. `apeSees.modal_properties(num_modes)` runs its own
  ARPACK solve and works on any build.

### Materials

`LadrunoBondSlip`, `LadrunoCohesiveHinge`, `LadrunoCohesiveHingeBiaxial`,
`LadrunoConcrete3D`, `LadrunoJ2`, `LadrunoJ2Finite`, `LadrunoRCConcrete`,
`LadrunoRCFiniteStrain`, `LadrunoRebarBuckling`, `LadrunoUniaxialJ2`

`LadrunoConcrete3D`'s `tension_law=` / `eps_fc=` / `gc_legacy=` need fork
build `1334d1e24` or later, and `flow_potential=` needs `916576661`. An older
build refuses the material (`unknown option`) rather than ignoring them. The
same `1334d1e24` commit changed the defaults (bilinear tension law, `Gc` read
as a compressive fracture energy), so a deck that sets none of them means
different things on either side of it; pin `tension_law` when that matters.

`LadrunoRCConcrete` / `LadrunoRCFiniteStrain`'s `beta_c=` and `cracked_nu=`
(`-betaC` / `-crackedNu`) are **not on any build of the fork's `ladruno`
branch yet**. Fork PR #873 was closed unmerged, and fork PR #877 re-lands
them. Unlike `LadrunoConcrete3D`, this parser ignores an unknown option, so a
build without them runs the deck with the flags discarded. The in-process run
therefore refuses them. `ops.tcl(...)` / `ops.py(...)` emit them with a
`LadrunoRCBuildWarning`. The floor is `LADRUNO_RC_C2_MIN_BUILD`, which stays
`None` until #877 merges. The `vc` tension-stiffening coefficient that
`tens_stiff_c=None` leaves to the build is **500** on the `ladruno` branch.
#877 changes it to 200, so pass `tens_stiff_c` explicitly to pin the curve.

The vanilla `DruckerPrager` runs on any build, but its tension-cutoff
return map is only correct from fork build `61b3efa04` on (fork ADR-95).
An older engine parses the same deck and answers differently — quadratic
solid elements hit a false collapse floor. Its two read-only diagnostics,
`material.ladrunoBranch` and `material.ladrunoTangent`, need that build
too: an empty `ops.eleResponse(e, "material", gp, "ladrunoBranch")` is
the probe for an older one.

`ASDPlasticMaterial3D` with a `DruckerPrager_YF` yield function has a
*second*, later floor — `67474aeb7` — for its apex classification (fork
ADR-94 wp/94f). The two floors are independent: `61b3efa04` fixes the UW
material's cutoff, `67474aeb7` fixes the ASD one's region test, and a
build can have the first without the second. Unlike the UW material, the
ASD one exposes no response token, so there is nothing to probe — compare
the build stamp instead.

#### The minimum useful build, and how to check it

| Want | Minimum fork build |
|---|---|
| A believable UW `DruckerPrager` tension cutoff, and the `ladrunoBranch` diagnostic | `61b3efa04` |
| A believable `ASDPlasticMaterial3D` + `DruckerPrager_YF` apex | `67474aeb7` |

Neither is enforced — a bare hash cannot prove ancestry, and an older
engine parses the identical deck. What it gets wrong is the answer, so
there is nothing to refuse at construction. Two ways to find out where
you stand:

```python
from apeGmsh.opensees._element_capabilities import probe_ladruno_branch
from apeGmsh.opensees.emitter.live import get_backend_build

get_backend_build()                      # the exact commit, or None off-fork
probe_ladruno_branch(ops_module, e_tag)  # False on a pre-61b3efa04 engine
```

The probe must be aimed at an element of a class that forwards
`material <gp> <token>` to its NDMaterial — `LadrunoBrick`,
`LadrunoBrick20`, `BezierTet10`, `TenNodeTetrahedron` — using a UW
`DruckerPrager`. Anywhere else it answers `False` for reasons that have
nothing to do with the build.

Once the response is there, `results.elements.gauss` reads it back under
eight names (`dp_branch`, `dp_gamma_cone`, `dp_gamma_cutoff`,
`dp_f1_trial`, `dp_f2_trial`, `dp_forced_accept`, `dp_i1`,
`dp_det_a_min`) and offers two censuses over it — `corner_census()` for
`dp_branch == 3`, and the material-agnostic `tension_census()` for
`mean_stress >= 0`. See
[ADR 0108](https://github.com/nmorabowen/apeGmsh/blob/main/architecture/decisions/0108-ladruno-branch-read-back.md).

### Recorders

`recorder ladruno` (the HDF5 `.ladruno` recorder) and `recorder Monitor`
(live SWMR telemetry). Every other recorder — including the plain text
recorders that [`Results.from_recorders`](results.md) reads — works on any
build.

Material-level response tokens (`material.<token>`) are a fork-recorder
feature: the fork splits them into `material <k> <token>` per Gauss point.
The bare spelling records nothing, so `ops.recorder.Ladruno` / `MPCO`
refuse it and name the prefixed form.

### AEM (blocks joined by springs)

`ops.aem.blocks(regions, materials=, supports=, bars=)` turns 2D mesh regions
into rigid blocks for the Applied Element Method
([ADR 0146](https://github.com/nmorabowen/apeGmsh/blob/main/architecture/decisions/0146-aem-model-side.md)).
Each block is a node with its mass, and each face between two blocks is a
`LadrunoAEMInterface2D` element, so loads, recorders and the analysis are the
usual ones, in Tcl, Python and in process.

```python
from apeGmsh.mesh.aem import AEMRegion
from apeGmsh.opensees.aem import Concrete

ops = apeSees(fem, units="N_m_s")
ops.model(ndm=2, ndf=3)
wall = ops.aem.blocks(
    [AEMRegion("Wall", material="concrete", density=2400.0, thickness=0.2)],
    materials={"concrete": Concrete(E=30e9, G=12.5e9, ft=2.5e6, fc=30e6,
                                    Gf=100.0, w_sep=2e-3, tau0=3e6, mu=0.7)},
    supports={"Base": (1, 1, 1)})
with ops.pattern.Plain(series=ramp) as p:
    for tag, force in wall.face_loads("Top", (1.0e5, 0.0)):
        p.load(node=tag, forces=force)
```

- A deck comes with `<deck stem>.aem.h5`, the block shapes, and every
  `ladruno` recorder line names it. The bridge needs `units=` for that file.
- The corners of blocks are not nodes of the model, so a load or a fix on
  them is refused. Use `face_loads`, `weights`, `on` and `supports=`.
- Concrete needs a solver that stores the full matrix, such as `UmfPack`. An
  explicit integrator can use any.
- `wall.time_step()` is a safe explicit step for the undamped blocks.
- Finite elements beside blocks are not joined to them yet, and a model with
  blocks cannot be partitioned or replayed from `model.h5`.
- Give the material's `G`. The mesher doubles the shear springs wherever blocks
  form a grid, because blocks in a grid turn when it is sheared, and leaves them in a
  single row, such as a column one block wide. This needs a Ladruno build with
  `-gridShear` (nmorabowen/OpenSees#1430); an older one refuses it by name.
- Keep `tau0` near `ft`. In uniform shear, blocks aligned with the load crack at
  `tau0` and not at `ft`, and the bridge warns above 1.5 `ft`. Where a web in shear
  governs, `Concrete(principal=True)` cracks a face when the principal tension of
  the blocks beside it reaches `ft`. It is off by default: in shear panels with
  `tau0 = 1.2 ft` it changed the peak by -6 to +11 %, and no physical test has been
  compared yet. Apply the load in several steps, because the block stress is that
  of the last step. This needs a build with `-principal`
  (nmorabowen/OpenSees#1489), and the parallel builds refuse it.
- `Concrete(GfII=...)` is the fracture energy in shear, `Gf` when left out.
- Blocks so large that cracking would snap back are refused (`AEM.SNAP_BACK`). With
  the concrete above the limit is 0.67 m in a grid and 0.33 m in a single row.
  Refine the mesh, raise `GfII` or lower `tau0`.
- Use four or more blocks across a member where shear matters. In shear, four are
  3% too stiff, two are 12% and one is 20%. For one across, use quads, not
  triangles. Courses of blocks offset by half a block are too stiff along the
  course, by 25% for square blocks.

Read block and interface results with `results.aem`.

### MPM (the `mpm` engine)

The fork's Material Point Method engine is driven by `ops.mpm.*`, one
member per `mpm` sub-command
([ADR 0134](https://github.com/nmorabowen/apeGmsh/blob/main/architecture/decisions/0134-mpm-particles.md)).
It needs a fork release that carries `mpm` (`ladruno-v20261114`, build
`f0b9a1df6`, or later).

| Member | Fork line | Notes |
|---|---|---|
| `ops.mpm.grid(origin=, h=, cells=, basis=)` | `mpm grid <tag> -origin .. -h .. -cells .. [-basis ..]` | one per model; its tag is written above every `pattern` tag and every other member's tag, and `ops.tag_for(grid)` returns it |
| `ops.mpm.body(pg, material=, density=, ppc=, name=)` | none: the body is seeded into the particle set | lattice seeding of the physical group's `tri3` / `quad4` / `tet4` / `hex8` elements; every body shares one `ppc` |
| `ops.mpm.fix(face, components)` | `mpm fix <face> <components>` | |
| `ops.mpm.wall(face, mu)` | `mpm wall <face> <mu>` | explicit engine only: refused beside `mode` |
| `ops.mpm.gridvel(name, box, v, start=, translate=, profile=)` | `mpm gridvel <name> box <lo..> <hi..> v <v..> [start ..] [translate ..] [profile <t0> <Tr> <t1>]` | prescribes the grid velocity on the nodes inside `box = (lo, hi)`, a component of `v` may be `"free"`; needs `ladruno-v20261118b` or later, which applies it in the explicit engine too (earlier releases ignore it there); with `quasiStatic`, `v` is per unit of pseudo time; `translate` needs `start` or `profile`; no `track` |
| `ops.mpm.gridvelAffine(name, box, L, ref=)` | `mpm gridvel <name> box <lo..> <hi..> affine <L> [ref ..]` | prescribes `L (x - ref)`, `L` given by rows; same release; no `setAffine` |
| `ops.mpm.gravity(*g)` | `mpm gravity <g..>` | |
| `ops.mpm.timeSeries(series)` | `mpm timeSeries <tsTag>` | |
| `ops.mpm.damping(alpha)` | `mpm damping local <alpha>` | explicit engine only: refused beside `mode` |
| `ops.mpm.flip(alpha)` | `mpm flip <alpha>` | refused beside `mode("quasiStatic")`, which has no velocity |
| `ops.mpm.massCutoff(c)` | `mpm massCutoff <c>` | |
| `ops.mpm.safety(s)` | `mpm safety <s>` | explicit engine only: refused beside `mode` |
| `ops.mpm.units(L, F, T, system=)` | `mpm units <L> <F> <T> [-system ..]` | without it the particle set takes the bridge's `units=`; each symbol, and `system`, is one word |
| `ops.mpm.output(path, ...)` | `mpm output <path> ...` | the particle results, a `.ladruno` file |
| `ops.mpm.stage(material, stage)` | `mpm stage <matTag> <s>` | stages every particle of `material` for the analyses declared after it: `DruckerPrager` 0 / 1 / 2, `LadrunoSANISAND` 0 / 1 (class-wide: it stages every SANISAND particle); a stage needs an `analyze` of at least one step after it and a body that uses the material. A `LadrunoSANISAND` body is refused, because the fork's explicit engine runs SANISAND particles on a B-spline grid only and `grid` admits gimp and linear; beside `mode` it is not offered yet |
| `ops.mpm.mode(kind)` | `mpm mode quasiStatic\|implicit -matrixFree` | the implicit engine, for settlements and slopes (`"quasiStatic"`, no inertia) or shaking (`"implicit"`, Newmark); without it the run is explicit; needs `solver` |
| `ops.mpm.solver(tol=, max_iter=, krylov=, precond=, coarse_after=)` | `mpm solver matrixFree -tol .. -maxIter .. -krylov .. -precond twoLevel\|block [-coarseAfter ..]` | how a `mode` step is solved; the deck holds every value, except that `coarse_after` is written only when given; `precond="twoLevel"`, the default, needs a fork build with the coarse grid (fork #1484), and `"block"` runs on `ladruno-v20261216` |
| `ops.mpm.analyze(steps, dt)` | `mpm analyze <n> <dt>` | with `mode("quasiStatic")`, `dt` is pseudo time |

Declare `mode` and `solver` before the first `analyze`. The implicit engine
solves without assembling a matrix, so it reads no `constraints`, `numberer`,
`system`, `test`, `algorithm`, `integrator` or `analysis`, and the emit refuses
them beside `mode`, as it refuses `analyze_steps=`. It takes its thread count
from the environment variable `LADRUNO_THREADS` and uses one thread without it.
`ops.tcl(path, run=True)` and `ops.py(path, run=True)` then warn
(`MPMThreadsWarning`); `ops.run_remote()` does not, because the variable is set
on the cluster.

With `precond="twoLevel"`, `coarse_after` is the number of iterations a linear
solve spends before the coarse grid joins. It changes the time of a run, not its
answer, and no single value suits every model. Left out, the fork's default of
80 holds, which is right for small settlements: there `coarse_after=0`, the
coarse grid from the start, took up to 46 % more time. Give `coarse_after=0` for
static slopes and for static models of 65,000 particles and more, where it took
9 to 41 % less. For shaking, leave it out when the step is below about
`8 h / cp`, where `h` is the cell size and `cp = sqrt((K + 4G/3) / rho)` the
P-wave speed; in longer steps neither value is the better one throughout. A
model has one `solver`, so its weight stage and its record share the value. With
a `krylov` of 20 or less the default is never reached, and the call refuses it.

MPM is **deck-only**. `ops.tcl(path)` and `ops.py(path)` seed the bodies
and write `<deck stem>.particles.h5` beside the deck, and the deck reads it
from its own folder. The two are written together or not at all, and an
existing particle set is replaced only when an apeGmsh emit wrote it. A
deck with no `mpm` member written over an MPM deck removes the apeGmsh set
that deck read, once the new deck is written in its place, so a viewer never
pairs it with a stale set. Any other file of that stem (a set a sibling deck
such as `case.tcl` reads while `case.py` is written, or a file no apeGmsh
emit wrote) is kept, and the emit warns (`StaleParticleSetWarning`) naming
it. The live route (`ops.run()`, `ops.analyze()`, every in-process procedure)
refuses a model with an `mpm` member on every build, before the domain is
touched, and so do a partitioned or per-rank emit and a staged model
(staged MPM is not in this version). A fork v1 run also needs every FE node fixed: fix the seeding mesh's nodes
with `ops.fix`.

## Stock engine defects

Three stock OpenSees behaviours give a converged wrong answer with no
warning. The in-process run refuses the first two on a stock build; the bridge
writes around the third. All three are fixed on the fork.

**`TenNodeTetrahedron` is 6× too soft.** Upstream's element applies the
tetrahedral 1/6 volume factor twice, so its stiffness, mass, body force and
reactions are all exactly 6× too small. That holds for releases 3.7.0
through 3.8.0, openseespy 3.8.0 included. Upstream fixed it on its master
branch on 2026-10-01, and the fork in PR #520. apeGmsh does not tell stock
builds apart, so it refuses the element on all of them. On stock, `ops.element.TenNodeTetrahedron` raises
in the live run, and a deck with it stops on a stock binary (see
[Decks](#decks)); mesh tet4 (`FourNodeTetrahedron`) or hexahedra instead. A
fork build without the `ladrunoBuild` stamp (older than 2026-08-10) reads
as stock, so it is refused the same way; rebuild the fork.

**`wipe()` keeps equation-tie rows.** Upstream `Domain::clearAll()` clears
nodes, elements, SP/MP constraints and patterns, but not `equationConstraint`
rows, and no stock command removes one. So the rows of one model survive
`wipe()` into the next, and the next model enforces them. In one measured
case the second model converged to twice the right stiffness; a model that
lacks a stale row's node aborts the process. The first tied model in a
process is exact. After it, the live emitter refuses to start another model
in that process on a stock build. Restart the process (or the kernel), or
run tied decks with `ops.tcl(run=True)` / `ops.py(run=True)`, which start
a fresh one. The fork clears the rows (fork PR #312).

**`ASDEmbeddedNodeElement` with three retained nodes is wrong off the
horizontal.** The element computes the slave node's weights without its
height, so they are right on a horizontal triangle and wrong on every other
one. OpenSees 3.8.0 has this, and so do fork builds before commit `83e9ffd14`
(nmorabowen/OpenSees#1491, 2026-12-24). `tie`, `tied_contact` and `embedded`
give each such line a fourth retained node on every build (see
[Constraints](constraints.md)). A line that you write by hand is not repaired.

## Install extras

Everything above assumes the right extras are installed. `apeGmsh` itself
pulls only `gmsh`, `h5py`, `numpy` and `pandas`.

| Extra | Enables |
|---|---|
| `opensees` | Stock `openseespy` — tier 1 |
| `plot` | `matplotlib` / `scipy` plotting helpers |
| `dxf` | DXF import / export |
| `mcp` | The Studio MCP server (`python -m apeGmsh.studio.mcp`) |
| `partition-pymetis` | Weighted mesh partitioning (no Windows wheel) |
| `all` | `opensees` + `plot` + `dxf` + `mcp` |

No extra installs a viewer. The viewer is apeGmshViewer, a separate
desktop app (Windows-only for now) that reads the files a run writes; see
[Open a model or a run in apeGmshViewer](../how-to/view-in-apegmshviewer.md).

`all` covers everything that installs cleanly everywhere, Studio
included:

```bash
pip install "apeGmsh[all]"
```

`scripts/make-venv.bat` builds a venv this way under `C:\venv\<name>`.

!!! note "What `all` leaves out, and why"

    The two `partition-*` extras. `pymetis` has no PyPI Windows wheel — it comes
    from conda-forge — so folding it into `all` would break
    `pip install "apeGmsh[all]"` on Windows; `partition-networkx` is
    inert without `nxmetis`, which installs only from git. Ask for those
    by name when you need them.

    Going the other way, `all` pulls in, through `mcp`, a small server
    stack (`uvicorn`, `starlette`, `pydantic`, `opentelemetry-api`).
    Narrow it when you do not need Studio:

    ```bash
    pip install "apeGmsh[opensees,plot]"
    ```

    Before 2026-08 `all` also omitted `mcp`, installing the Studio package
    without the SDK to start it. On an older release, add `"mcp>=1.2"`
    by hand.

## Related

- [The OpenSees bridge](opensees-bridge.md) — how primitives reach a deck.
- [Tie non-matching meshes](../how-to/tie-meshes.md) — choosing an
  `enforce` mode.
- [Drive Studio / MCP habitat](../how-to/studio-habitat.md).
