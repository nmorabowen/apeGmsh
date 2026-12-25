# OpenSees bridge — `apeSees(fem)`
<!-- skill-freshness: verified against apeGmsh main@970331aa (2026-09-12) · signatures: python -m apeGmsh.studio.lookup SYMBOL (ADR 0096); src/ is not the authoring lookup -->

The OpenSees surface is a single class, constructed **after** the
session from a `FEMData` snapshot. The legacy in-session
`g.opensees.*` composite was **removed** — there is no back-compat
shim.

```python
from apeGmsh.opensees import apeSees   # verified: tests/opensees/unit/test_apesees_class.py::test_apesees_constructs_with_fem

fem = g.mesh.queries.get_fem_data(dim=3)
ops = apeSees(fem)                      # snapshot bound at construction
ops.model(ndm=3, ndf=3)                # must come first
```

Signatures read from `src/apeGmsh/opensees/apesees.py`,
`opensees/_internal/ns/*.py`, and `opensees/emitter/base.py`.

## What the bridge auto-emits vs what you import / re-declare

The bridge reads the `fem` snapshot to resolve `pg=` / `label=`
selectors and to get coords/connectivity. Three policies apply to what
ends up in the runnable deck (ADR 0051):

| Surface | How it reaches the deck |
|---|---|
| **MP constraints** (`fem.nodes.constraints` / `fem.elements.constraints`) | **AUTO-EMIT** (ADR 0022, shipped v2.0.0) |
| **Loads** (`fem.nodes.loads`, via `g.loads.case(...)`) + **prescribed displacements** (`fem.nodes.sp`, via `g.displacements.case(...)`) | **OPT-IN** — `p.from_model(case)` inside a bridge pattern (or author with `p.load` / `p.sp`). **No auto-emit.** |
| Masses, homogeneous SPs (fixities, incl. `g.constraints.bc`) | **RE-DECLARE explicitly** on `ops` (`ops.mass` / `ops.fix`; `ops.mass_from_model()` streams the snapshot's `fem.nodes.masses` at emit, ADR 0065 Tier 2; `ops.fix_from_model()` fixes every homogeneous SP on `fem.nodes.sp`). Emit warns `UnconsumedModelDefinitionWarning` for broker records no declaration restated |

So loads are **opt-in** (ADR 0051 reversed the old auto-emit): a
geometry **case** reaches the deck only when a bridge **pattern**
imports it. The geometry groups by `g.loads.case("dead")` (a label, no
temporal meaning); the OpenSees pattern + `timeSeries` is born on the
bridge; `p.from_model("dead")` is the seam that replays the resolved
nodal records as `load` / `sp` lines. MP constraints still auto-emit
(equalDOF, rigid link, rigid diaphragm, embedded). Lumped masses and
fixities are re-declared on `ops`.

> **No double-counting; the deck is authoritative.** Nothing
> loads-related auto-emits, so importing a case once with
> `p.from_model(case)` is the single channel — the old "session
> `g.loads` **and** bridge `p.load` → 2×" trap is gone. The bridge
> applies exactly the cases you import and does NOT audit the geometry's
> case-list against the deck (no `WarnUnconsumedModelLoads` / no
> `ops.ignore_model_loads` — both were removed). A case you don't import
> is simply not applied; an import of a non-existent case name is a
> no-op (check `fem.nodes.loads.patterns()`).

Session declarations all still flow into the **`model.h5` neutral
zone** (`ops.h5(path)`), so the **viewer / `Results`** see everything
regardless of whether a pattern imported it.

> **The bridge writes `<model_name>.h5` on its own (ADR 0112 D1).** Every
> live build / `ops.analyze` / `ops.run()` / `ops.tcl` / `ops.py` / `modal_deck` emit ends by writing the
> full archive (neutral + `/opensees` + `/provenance`) to
> `<dir>/<fem.model_name>.h5`, once per changed set of declarations (a
> loop of emits on one model writes once). `<dir>` is
> `$APEGMSH_ARTIFACT_DIR` when set, else the `__main__` script's folder,
> else the cwd. The session's `save_to=` does **not** move it, so a session
> saved to `out/m.h5` still leaves `<model_name>.h5` beside the script
> unless `APEGMSH_ARTIFACT_DIR` is set. Failures warn once
> (`BridgeArtifactWarning`) and never raise; `ops.h5(path)` is the explicit
> save and bypasses this. `# src/apeGmsh/opensees/_internal/artifact_write.py`

> **Two execution modes — no mixing (ADR 0051 §5).** Non-staged (a
> global `ops.pattern.*` + the chain + `ops.analyze`/`ops.eigen`) OR
> staged (every pattern stage-scoped via `s.pattern(series=...)`, run
> through `ops.tcl`/`ops.py`). A global pattern + a stage raises
> `BridgeError`. In a staged deck, open the pattern inside the stage:
> `with s.pattern(series=ts) as p: p.from_model("live")`.

## Lifecycle

```python
ops = apeSees(fem)
ops.model(ndm=3, ndf=3)            # must be called first
# ... typed-primitive declarations + explicit fix/mass/patterns ...
ops.tcl("out/model.tcl")           # build() is implicit in emit
```

`ndm` / `ndf` the emitter understands:

| ndm | ndf | typical use |
|-----|-----|-------------|
| 2   | 2   | 2-D solid (ux, uy) |
| 2   | 3   | 2-D frame (ux, uy, θz) |
| 3   | 3   | 3-D solid (ux, uy, uz) |
| 3   | 6   | 3-D frame / shell (ux, uy, uz, θx, θy, θz) |

`ops.build()` returns an **immutable `BuiltModel`** and **requires
`ops.model(...)` first** — it is usually implicit because
`ops.tcl/py/h5/run` build internally. It raises early
(`BridgeError`) on an inconsistent model (missing transf, ndm/ndf
mismatch, …).
<!-- verified: tests/opensees/unit/test_apesees_class.py::test_apesees_build_requires_model_first -->

## Materials / sections / transforms — typed primitives

Constructors **return handles**; pass the handle by reference (no
string names, no registry). They auto-register on the bridge.

```python
conc  = ops.nDMaterial.ElasticIsotropic(E=30e9, nu=0.2, rho=2400)   # verified: tests/opensees/unit/test_apesees_class.py::test_apesees_namespace_is_present
steel = ops.uniaxialMaterial.Steel02(fy=420e6, E=200e9, b=0.01)     # fy= not Fy=

from apeGmsh.opensees.section.fiber import FiberPoint
sec    = ops.section.Fiber(
    fibers=(FiberPoint(material=steel, y=0.0, z=0.0, area=0.01),),
)
slab   = ops.section.ElasticMembranePlateSection(E=30e9, nu=0.2, h=0.2, rho=2400)
transf = ops.geomTransf.Linear(vecxz=(1, 0, 0))    # or .PDelta / .Corotational
# 2-D model (ndm=2): ops.geomTransf.Linear() with NO vecxz — a vecxz along
# global Z is dropped at emit, any other vector raises BridgeError
integ  = ops.beamIntegration.Lobatto(section=sec, n_ip=5)
```

Which namespace:

- **`ops.nDMaterial`** → solid elements (`FourNodeTetrahedron`,
  `stdBrick`, `FourNodeQuad`, `Tri31`; fork: `LadrunoBrick`, `LadrunoQuad`).
  `SSPbrick` / `bbarBrick` / `SSPquad` are deferred (not on `ops.element`);
  the fork's `LadrunoBrick` / `LadrunoQuad` `formulation=` selectors cover them.
- **`ops.uniaxialMaterial`** → `truss`, `corotTruss`, `zeroLength` /
  `twoNodeLink` / `CoupledZeroLength` springs, and fiber-section beams.
- **`ops.section`** → shell elements (`ElasticMembranePlateSection`)
  and fiber sections for beams.

Every method has an explicit, fully-typed signature (no `**kwargs`).

### Joint offsets on `geomTransf` (`jnt_offset=`)

`ops.geomTransf.Linear/PDelta/Corotational(jnt_offset=((dXi,dYi,dZi),(dXj,dYj,dZj)))`
emits `-jntOffset` (2-D: 2-tuples). `jnt_offset=` also takes an
`apeGmsh.opensees.joint_offset.InsertionPoint` rule (ETABS cardinal point 1-11,
joint offsets, end-length rigid zones). A 3-D `Corotational` refuses offsets.
Schema opensees 2.37.0 stores them as `/opensees/transforms/*/jnt_offset`.

A frame member is the **gmsh curve**. `FEMData` records each element's source
entity (`fem.elements.entity`, `fem.elements.source_entity(eids, dim=1)` ->
`(module_label, entity)`, neutral schema 2.36). Offsets that are the same
transverse shift at both ends stay per element. End-sensitive offsets (end
lengths, an axial part, unequal ends) split over each curve: first element
takes the i-offset, last the j-offset, interior nodes the transverse part. A
curve of n elements acts as one element; to put a joint mid-span, split the
curve. It refuses, naming the curve, on: a curved curve; a transform covering
part of a curve that puts an end zone or axial part at an interior node; mixed
element orientation or a closed curve; end lengths with different transverse
offsets at the two ends; an end element no longer than its end offsets; and
elements of one curve with different `vecxz`. In 3-D, a split with neither
`vecxz=` nor `orientation=` refuses naming the transform only. With no source curves (pre-2.36
`model.h5`, FEM not from gmsh) it refuses instead, naming the elements and the
node, where two elements meet outside a 30-150 degree corner.

### Site-response soils (multi-yield, PM4)

`ops.nDMaterial.PressureIndependMultiYield` (total-stress clay),
`PressureDependMultiYield` / `PressureDependMultiYield02` (effective-stress
sand), `PM4Sand` / `PM4Silt` (plane strain only) mirror their OpenSees
parsers argument for argument and emit the full positional list. Pressures
default to OpenSees' kPa values (`ref_pressure=100`, `atm=101`,
`P_atm=101.3`): set them in other units. `backbone=((strain, G/Gmax), ...)`
replaces the automatic yield surfaces of the multi-yield classes.

```python
clay = ops.nDMaterial.PressureIndependMultiYield(
    nd=2, rho=1.8, ref_shear_modulus=6e4, ref_bulk_modulus=3e5, cohesion=40.0)
ops.element.FourNodeQuad(pg="L000", thickness=1.0, material=clay,
                         body_force=(0.0, -18.0))
with ops.stage(name="gravity") as s:          # elastic gravity, then plastic
    s.update_material_stage(materials=[clay], stage=0)
    ...
with ops.stage(name="plastic") as s:
    s.update_material_stage(materials=[clay], stage=1)
    ...
```

The multi-yield classes cache their stress in `getStress()`, so an
`algorithm Linear` step commits a stale stress (about 2 % of the right
answer); the build refuses that pairing. Use Newton, `ModifiedNewton` or
`KrylovNewton`. `PM4Sand` `FirstCall` / `PostShake` and the multi-yield
`bulkModulus` / `shearModulus` updates go through
`s.update_parameter(name, value, pg=..., material=mat)`.
<!-- verified: tests/opensees/unit/primitives/test_materials_nd_soil.py, tests/opensees/live/test_soil_materials_live.py -->

## Elements

`ops.element.<Type>(pg="PG", ...)` writes every mesh element in that
physical group as `<Type>`. PG resolution is FEM-direct against
`fem`. Returns a typed `ElementGroup`.

```python
# Solid — nd material; gravity/body force is an ELEMENT parameter
ops.element.FourNodeTetrahedron(
    pg="Body", material=conc, body_force=(0.0, 0.0, -9.81 * 2400),
)
# 2-D solids also take a `pressure=` arg.

# Beam — transf + beamIntegration handles
ops.element.forceBeamColumn(pg="Cols", transf=transf, integration=integ)

# Shell — section handle
ops.element.ShellMITC4(pg="Deck", section=slab)
```

Element-scoped distributed/surface/self-weight loads (`eleLoad`) are authored inside a `Plain` pattern via `p.from_model(case)` or `p.beam_uniform` / `p.surface_load` / `p.self_weight` (see below); solid elements also accept intrinsic `body_force=` / `pressure=` constructor args.

### Choosing an element (modeling judgment)

The bridge is agnostic; pick by mechanics. One-clause defaults (for the
*why*, see the `fem-mechanics-expert` skill — locking, B-bar, integration):

| Mesh | Default | Reach for instead |
|---|---|---|
| 3-D solid (hex/tet) | `stdBrick` / `FourNodeTetrahedron` | fork: `LadrunoBrick(formulation="ssp")` or `"bbar"` (stabilized hourglass / near-incompressible); stock: no anti-locking hex yet (`SSPbrick` / `bbarBrick` are deferred) |
| 2-D solid | `FourNodeQuad` (fork: `LadrunoQuad(formulation="ssp")` stabilized; `SSPquad` is deferred) | `Tri31` only where a quad mesh won't form |
| 2-D saturated soil (u-p) | stock `SSPquadUP` (quad4, every node ndf 3: ux, uy, p) | fork `LadrunoUP` (honest p in the disp slot, tri/quad/TH shapes; `ladruno.md`) |
| Shell | `ShellMITC4` (general 4-node) | `ASDShellQ4` (drilling DOF, large-disp), `ShellDKGQ` (thin, no shear) |
| Beam/column | `forceBeamColumn` (force-based, fewer elems for spread plasticity) | `dispBeamColumn` (displacement-based, stiff/short members or when force-based won't converge) |

Fiber sections (`ops.section.Fiber`) make beams/shells nonlinear; `elasticBeamColumn`
stays linear. Fork-only continuum (`LadrunoBrick` etc.) is in `ladruno.md`.

**Stock u-p: `SSPquadUP`.** `ops.element.SSPquadUP(pg="soil", material=dp,
thickness=1.0, fluid_bulk=Kf, fluid_density=rho_w, perm=(k1, k2),
void_ratio=e, alpha=0.25*h**2/(K + 4*G/3), body=(0.0, -9.81))` emits
`element SSPquadUP tag n1..n4 matTag t fBulk fDen k1 k2 e alpha b1 b2`.
`perm` is `k_hydraulic / gamma_w`; `body` is an acceleration (times the
material `rho` = saturated density); `alpha` is pressure stabilization, not
Biot's. ndf 3 is inferred per node. Its pore pressure is the **velocity**
of DOF 3 (`nodeVel(n, 3)`); `nodeDisp(n, 3)` is the time integral. Ask for
the canonical `pore_pressure`: `.read("pore_pressure")` and
`ops.recorder.declare(nodes=("pore_pressure",), ...)` +`ops.results` read
it from the right slot (SSPquadUP: vel DOF 3; LadrunoUP: disp DOF ndm+1).
Drain a face with `ops.fix(pg="Top", dofs=(0, 0, 1))`. The coupling Q·p
lives in the damping matrix, so in a model holding an SSPquadUP the bridge
forms `reactions -dynamic` for `.read("reaction_force_*")` and records
`reactionIncInertia` for declared reactions (both include M·a).
Run it transient (Newmark γ ≥ 0.5, the C0 rung used γ=0.6, β=0.3025, with
`UmfPack`), and change the permeability between stages with
`s.update_parameter("hPerm" | "vPerm", k, pg="soil")`.

On a graded mesh pass `alpha_per_area=0.25/(K + 4*G/3)` instead of `alpha=`:
each element gets `alpha_e = alpha_per_area * A_e` from its own area (the
namespace measures the areas from the FEM snapshot). alpha scales with h², so
one value per group is wrong for most cells of a graded block; a graded u-p
strip diverged in its geostatic stage with the group's mean, largest and
smallest cell alike, and converged only per element.

### Springs, hinges, dashpots (ZeroLength family)

`ops.uniaxialMaterial` springs ride 2-node (typically coincident) PGs.
Each `(material, dof)` pair is a 1-DOF spring (`dof` 1-based: 1=Ux…6=Rz);
reuse a material across DOFs, or stack two on the same DOF to add them.

```python
from apeGmsh.opensees.element.zero_length import ZeroLengthMatDir

# Rotational hinge — moment-rotation material on dir 6 (Mz)
k = ops.uniaxialMaterial.Steel02(fy=420e6, E=200e9, b=0.01)
ops.element.ZeroLength(pg="Hinges",
    mat_dirs=(ZeroLengthMatDir(material=k, dof=6),))

# Viscous dashpot / Lysmer absorbing boundary — Viscous ∥ stabilising elastic
c  = ops.uniaxialMaterial.Viscous(C=rho*cp*A, alpha=1.0)   # ZERO static stiffness
ks = ops.uniaxialMaterial.ElasticMaterial(E=k_stab)
ops.element.ZeroLength(pg="AbsBnd",
    mat_dirs=(ZeroLengthMatDir(material=c,  dof=1),
              ZeroLengthMatDir(material=ks, dof=1)))        # both dir 1 → stiffness adds

# Node-pair form (ADR 0049) — spring to a g.decouple_node ground, NO meshed line.
# Pass nodes=(node_i, node_j) instead of pg=; each endpoint is a decouple_node
# handle, a name selecting exactly one node (a node label — the decouple_node
# label= included — else a physical group), or an int tag. The dominant SSI
# case: a boundary mesh node ↔ a coincident decoupled ground.
gnd = g.decouple_node(coords=(x, y, z), label="pile_ground")   # session-side
ops.ndf("pile_ground", ndf=3)                                  # size the element-less ground
ops.element.ZeroLength(nodes=("boundary_node", "pile_ground"), # mesh-node label + ground label
    mat_dirs=(ZeroLengthMatDir(material=ks, dof=1),
              ZeroLengthMatDir(material=ks, dof=2),
              ZeroLengthMatDir(material=ks, dof=3)))
```

- **Node-pair `nodes=(i, j)`** works on `ZeroLength` / `CoupledZeroLength` /
  `TwoNodeLink` (mutually exclusive with `pg=`). Both ends must carry **equal
  `ndf`** (G1 fails loud otherwise) and resolve to **distinct** nodes. Not for
  `ZeroLengthSection` (non-adaptive — use `pg=` or a plain `ZeroLength`).
  Limits: global-only (no stage binding) and not drawn in the viewer (no mesh
  cell). Int endpoints are a non-compose-safe escape hatch — prefer a handle or
  label.
- **Partitioned / MPI emit (ADR 0120 D1).** A node-pair element is written on
  the lowest rank holding both endpoints. An element-less node (a decoupled
  ground or side node) is in no Gmsh partition, so `build()` routes it to the
  lowest rank of the mesh node it is tied to (through the spring or an MP
  record); its `node`, `ndf`, `fix`, `mass` and a side node's `equalDOF` go to
  that rank only. A spring between two mesh nodes held by no common rank raises
  `BridgeError` (reach the far node through a decoupled node + `equal_dof`), and
  so does a stage-claimed node-pair under MPI.
- **`Viscous` / `ViscousDamper` / `Maxwell`** are the rate-dependent (dashpot)
  uniaxials — they produce a velocity-proportional force with **no `-doRayleigh`**.
  A pure `Viscous` has zero static stiffness → parallel it with an elastic spring
  on the same DOF, or the static tangent is singular.
- **Soil–pile springs** `PySimple1(soil_type=, pult=, y50=, Cd=, c=0)`,
  `TzSimple1(tz_type=, tult=, z50=, c=0)`, `QzSimple1(qz_type=, qult=, z50=,
  suction=0, c=0)`: type `1` = clay, `2` = sand. `pult`/`tult`/`qult` are
  **forces** (per-length capacity × tributary length, or tip stress × area), in
  model units. `QzSimple1` is asymmetric: bearing is the **negative**
  direction, uplift is capped at `suction·qult` (`suction ≤ 0.1`).
- **`ZeroLengthSection`** (fiber / `section.Aggregator` hinge, real P–M coupling)
  requires `ndf` 3 (2D) or 6 (3D), and its `do_rayleigh` defaults **ON** — the
  inverse of plain `ZeroLength`. Pass `do_rayleigh=False` to disable.
- **`TwoNodeLink`** — finite-length link with `-mass` / `-pDelta` / `-shearDist`
  (the only spring that carries mass). **`CoupledZeroLength`** — one material on
  the resultant of two dirs (bidirectional / bearing spring).
- For frequency-band damping on a group of springs, attach a `ops.damping.*`
  object by PG (`on="MyPG"`) rather than a per-element flag.

### Compliant (Lysmer–Kuhlemeyer) base — `lysmer_base`

`from apeGmsh.opensees.site_response import lysmer_base` builds the viscous
base of a site-response model: one dashpot per node of the base curve (2-D) or
face (3-D), from a fixed ground node, `C = rho Vs A_i` on the horizontal DOFs
and `rho Vp A_i` on the vertical one (or, with no `vp`, a vertical fixity, which
it skips on a node a `periodic` / `equal_dof` tie already slaves). The ground
nodes are one decoupled node per base node:

```python
gnd = g.decouple_node_set("Base", label="base_ground")      # session, pre-mesh
...
base = lysmer_base(ops, "Base", gnd, rho=2.2, vs=760.0)      # bridge
vel = ops.timeSeries.Path(dt=dt, values=tuple(v_outcrop))    # input VELOCITY
with ops.pattern.Plain(series=vel) as p:                     # or s.pattern(...)
    base.add_input(p)               # force C_i v(t) = 2 rho Vs A_i v_inc(t)
```

`add_input(p, motion="incident")` doubles the force for an incident-wave
velocity. Declare the side ties (`g.constraints.periodic`, #2388, or
`ops.equation_constraint` rows) BEFORE `lysmer_base`: it leaves a tied
vertical DOF unfixed, and a tie added later meets a fixed DOF (a singular
solve). With tied sides the base pair's master
ends up fixed vertically while tied horizontally: OpenSees' `Transformation`
handler (the bridge default for `equalDOF`) silently drops that tie every step
(#2396, `PartlyFixedTieWarning`), so declare `ops.constraints.Lagrange()`. Put the input pattern in the shaking stage of a staged model, so the
gravity stages never see it.
<!-- verified: tests/opensees/unit/test_site_response_lysmer.py, tests/opensees/live/test_lysmer_base_live.py -->

## Boundary conditions, masses, loads — explicit / opt-in

The `Emitter` protocol exposes `node / fix / mass / element / sp`
for the model side. **Masses and homogeneous SPs (fixities)** are
**re-declared** on `ops` (`ops.mass` / `ops.fix`). **Loads** are
**opt-in** (ADR 0051): a `g.loads.case(...)` reaches the deck only when
a bridge pattern imports it with `p.from_model(case)`, or you author it
directly with `p.load(...)`:

```python
# Homogeneous SP (fixities). dofs length = ndf.
ops.fix(pg="Base", dofs=(1, 1, 1, 1, 1, 1))     # verified: tests/opensees/unit/test_emitter_protocol.py::test_fix_records_tag_and_dofs
# ops.fix(nodes=[...], dofs=(...))              # explicit-node form
# Or fix every homogeneous SP in fem.nodes.sp (g.constraints.bc), one fix
# per node; bc's SPATIAL mask (ux uy uz rx ry rz) is mapped to the node's
# DOFs by ndm (2-D frame: default [1,1,1] -> fix n 1 1 0, rz free) —
# combinable with explicit ops.fix / s.fix /
# s.support only on DISJOINT (node, DOF) pairs (overlap raises at build):
ops.fix_from_model()    # verified: tests/opensees/integration/test_unconsumed_model_definition_e2e.py::test_fix_from_model_matches_the_explicit_fix

# Lumped mass.
ops.mass(pg="Roof", values=(m, m, m, 0.0, 0.0, 0.0))
# Or stream every per-node mass in fem.nodes.masses (e.g. from
# g.masses.volume) without per-node bridge records — combinable with
# explicit ops.mass only on DISJOINT node sets (overlap raises at emit):
ops.mass_from_model()   # verified: tests/opensees/integration/test_mass_from_model.py::test_mass_from_model_byte_identical_to_explicit_loop
# In 2-D the broker (mx, my, mz, Ixx, Iyy, Izz) maps by (ndm, ndf): ndf=2 -> (mx, my),
# ndf=3 frame -> (mx, my, Izz); a default-filled mz is dropped, but a z-only
# mass (dofs=[3]) or a non-zero Ixx/Iyy (from rotational=) raises.
# verified: tests/opensees/integration/test_mass_from_model_2d.py::test_2d_frame_mass_lands_on_translations_not_rz

# Nodal + element loads + prescribed (non-zero) SP — pattern-scoped.
ts = ops.timeSeries.Linear()                    # also Constant/Path/Trig/Pulse
with ops.pattern.Plain(series=ts) as p:         # also UniformExcitation   # verified: tests/opensees/unit/test_emitter_protocol.py::test_pattern_open_close_pair
    p.from_model("dead")                         # import resolved g.loads case (nodal + element loads + non-zero sp)
    p.load(pg="Tip", forces=(0.0, 0.0, -5e4))   # + ad-hoc bridge-authored nodal load
    p.beam_uniform(pg="Beams", wy=-12e3)        # full-span uniform local-y beam load
    p.beam_uniform(pg="Girders", wy=(-8e3, -16e3), span=(0.2, 0.8))  # partial/trapezoidal (fork WP-098), on EACH element
    p.surface_load(pg="Slab")                   # trigger LadrunoMembrane tributary load distribution
    p.self_weight(pg="Cols", wz=-9.81)          # element self-weight multiplier
    p.sp(pg="LoadingPin", dof=3, value=0.01)    # prescribed displacement
```

`p.from_model(case)` replays the resolved nodal and element records tagged that
case (nodal loads → `load`, element loads from `g.loads.line(..., target_form="element")` /
`g.loads.surface.pressure(..., target_form="element")` / `g.loads.gravity(..., target_form="element")` →
`eleLoad` with automatic global-to-local beam triad projection via the beam's `geomTransf`,
and prescribed disp → `sp`; homogeneous fixes are
never imported — use `ops.fix`). `g.loads.line(..., target_form="element", span=(aL, bL), magnitude=(q_a, q_b))`
authors partial-span and linearly varying trapezoidal frame loads directly on the geometry, measured
along the **line** (one curve, first point to last), so the result does not depend on the mesh. Lines of
one target that touch raise until `along="each"` (every line on its own) or `along="chain"` (lines that
touch are one line, e.g. a girder cut by `fragment_all()`) says how to measure them.
**`p.beam_uniform(span=, wy=(a, b))` is per element**, as in OpenSees: on a girder with several elements
the span and the ramp start again in each one. Use `g.loads.line` for a load along such a girder.
A case matching **zero** importable
records anywhere in the broker raises `BridgeError` at emit (typo, a
hold-only case, or a pre-2.26.1 `model.h5` that flattened displacement
case names — the message says which); `from_model(case,
allow_empty=True)` permits a deliberately empty import. `p.load` / `p.sp` fan a `pg=` across
the group's nodes at build time; `node=` takes an explicit tag or a
`Node` from `ops.nodes.get(...)`. `p.beam_uniform` / `p.surface_load` / `p.self_weight`
accept `pg=`, `label=`, or `ele=` (element spec or tag). In a staged deck, open the pattern
inside the stage with `s.pattern(series=...)` — a global pattern + a
stage raises `BridgeError` (no-mixing, ADR 0051 §5). To release a
prior-tier BC inside a stage use `s.remove_bc(...)` (the
`g.constraints.bc`-reading alias of `s.remove_sp`; `dofs=` are 1-based
DOF indices, not the fix flag vector).

An `sp` **displacement protocol** (unit `p.sp(..., value=1.0)` under a
`Path` series, stepped by the load factor) runs under the fork's
`ops.integrator.LadrunoLoadControl(dlam=...)` — `-tangentPredictor` is on
by default and is the ADR-80 fix for the Transformation-handler `sp`
overstrain. See `ladruno.md` (Analysis cluster).

## Moment-tensor seismic source (ADR 0062)

Embed an earthquake **point source** inside the continuum; the bridge emits the
representation-theorem equivalent **nodal forces** `M0·m_ij·∂N_a/∂x_j` — a pure
right-hand-side load (no stiffness, no constraint, integrator-agnostic).
Declared inside a `Plain` pattern whose `timeSeries` carries the normalized
moment function `S(t)` (rising `0 → 1`; slip-rate is `S'(t)`).

```python
# S(t) helpers (ADR 0062). Both ride ops.timeSeries.* and emit as a Path.
ts = ops.timeSeries.MomentStep(half_duration=0.5, t_total=20.0, dt=0.005, t0=2.0)
#   erf ramp; slip-rate is a Gaussian of std=half_duration centred at t0.
# or the finite-fault kinematic source-time function:
ts = ops.timeSeries.Yoffe(rise_time=1.2, peak_time=0.3, t_total=20.0, dt=0.005)
#   regularized modified-Yoffe; peak_time MUST be < rise_time/2.
#   Both also take f_max= (band-limit warn) and factor= (Path -factor scale).

with ops.pattern.Plain(series=ts) as p:                  # verified: src/apeGmsh/opensees/pattern/pattern.py:338
    p.moment_tensor(
        position=(x, y, z),          # mesh coords (or (x, y) in 2D); host element found automatically
        frame="z-up",                # REQUIRED — "z-up" | "z-down"; wrong frame mirrors the radiation pattern
        M0=3.2e16,                   # scalar seismic moment M0=μ·A·D̄ in deck moment units (default 1.0)
        mech=dict(strike=30, dip=80, rake=-10),   # degrees; OR m_ij=<3×3 unit tensor, A&R z-down> — exactly one
        method="consistent",         # host ∂N/∂x (any solid mesh); or "dipole" (±neighbour couples, structured grid)
        region="soil",               # optional: restrict host search to a PG/label (else fails loud on a skin/outside point)
    )
ops.tcl("eq.tcl", run=True)          # resolution happens in the bridge BUILD (it owns the FEM snapshot)
```

- Supply **exactly one** of `mech=dict(strike, dip, rake)` (degrees) or `m_ij=`
  (a 3×3 unit moment tensor, Aki & Richards z-down). `t0` only supports `0.0`
  for a single source — per-source onset is the finite-fault path below.
- `frame=` has **no default**: `"z-up"` is typical apeGmsh (free surface on top,
  depth positive downward; flips the A&R z-down tensor).
- The pattern primitive only **records** — `p._emit` raises. Always emit via the
  bridge (`ops.tcl` / `ops.py` / `ops.build`), which owns the FEM snapshot
  needed to locate the host and evaluate `∂N/∂x`. `p.moment_tensors` is the
  recorded-source snapshot.

### Finite fault — `ops.fault.from_shakermaker(...)` (MT-4)

Turn a ShakerMaker `FaultSource` into **one `Plain` pattern per `PointSource`**
(each a moment-tensor source with its own onset, `Yoffe` STF, and position):

```python
patterns = ops.fault.from_shakermaker(          # verified: src/apeGmsh/opensees/_internal/ns/fault.py:110
    fault,                       # duck-typed: iterates PointSources (.x [km], .angles [RADIANS], .tt onset)
    frame="z-up",
    M0=3.2e16,                   # scalar (shared) OR a per-source sequence
    rise_time=1.2, peak_time=0.3,# scalar OR per-source sequence (Yoffe params)
    dt=0.005, t_total=40.0,
    length_scale=1000.0,         # deck-length per km — REQUIRED
    method="consistent",
    region="soil",               # optional host restriction (MT-5a)
)
# Returns a list[Plain] — still emit via the bridge. Warns (subclasses of
# UserWarning) on subfaults skipped (non-positive M0/rise/peak), clamped
# (peak_time > rise_time/2), truncated (rise spills past t_total), or never
# fired (onset ≥ t_total).
```

## Damping — `ops.damping` (ADR 0053)

Domain-level (sibling of `fix`/`mass`/`region`), **not** in the analysis
chain. Every member is a declaration resolved at emit — no `assign`, no
held tag. Owns 4 channels; material dashpots stay in
`ops.uniaxialMaterial.*` (`Viscous`/`ViscousDamper`/…), numerical damping
in `ops.integrator.*`.

```python
# Rayleigh — raw OR ratio; global (no on=) OR region-scoped (on=PG/list).
ops.damping.rayleigh(alpha_m=0.1, beta_k=0.01)                  # raw, global
ops.damping.rayleigh(ratio=0.05, f_i=1.0, f_j=10.0)             # ratio fit (α, β)
ops.damping.rayleigh(ratio=0.05, f_i=1.0, f_j=10.0, on="Soil")  # region (-ele)
# ratio β lands by stiffness= : default "initial"=βK0 (nonlinear-safe);
# "current"/"committed" explicit. This is what -doRayleigh opts INTO.
# Element Rayleigh OVERWRITES per element → global+on= overlap warns
# (RayleighOverwriteWarning); resolver emits global before region.

# Modal — bundles its own eigen; domain-wide (no on=). NO modal_q
# (modalDampingQ is an upstream anti-damping bug).
ops.damping.modal(0.05, modes=4)                 # uniform; or [..] len==modes

# Tagged objects → region -damp attach (on= required, OR element damp=).
ops.damping.uniform(ratio=0.03, freq_lower=0.5, freq_upper=10.0, on="Soil")
ops.damping.sec_stif(beta=0.002, on="Soil")
ops.damping.urd(points=[(0.5,0.02),(5,0.03),(20,0.05)], on="Soil")   # N>=2 asc
ops.damping.urd_beta(points=[(0.5,1e-3),(10,2e-3)], on="Soil")
# uniform ratio = PHYSICAL ζ (OpenSees ×2 internally — don't pre-divide).
# All four: activate_time/deactivate_time (off during gravity) + factor=
# (an ops.timeSeries.* → -factor). Element-flag attach instead of a region:
damp = ops.damping.uniform(ratio=0.03, freq_lower=0.5, freq_upper=10.0)
ops.element.elasticBeamColumn(pg="Cols", transf=t, A=.01, E=2e11, Iz=1e-4, damp=damp)
```

`damp=` only on `-damp`-capable elements (elasticBeamColumn /
forceBeamColumn / dispBeamColumn / stdBrick / FourNodeQuad / Shell family /
ZeroLength) — else `TypeError`. An object attached to nothing (no `on=`,
no element) raises at `build()` (no global `-damp`). Persists to
`/opensees/dampings` (schema 2.15.0, folds into `model_hash`); element-flag
attach round-trips, region `-damp`/`-rayleigh` attach does not (archival
`/opensees/regions`, like all region state). **Staged:** `s.damping.*`
(same verbs, resolve inside the stage after `domainChange`); `s.damping.modal`
raises (per-stage modal deferred). **Partitioned:** a global (non-staged)
`ops.damping.rayleigh(...)` is now emitted in the partitioned (OpenSeesMP)
deck too — before #752 it was silently dropped, so `np>1` runs came out
undamped; stage-bound `s.damping.*` was (and remains) the staged route.

## Footfall vibration — `ops.footfall_walking` (ADR 0109)

The AISC Design Guide 11 **2nd-edition** Chapter 7 walking check, on stock
openseespy (one `eigen` + `modalProperties`, then a numpy modal sum — the
fork is not required). NOT a copy of Robot's footfall case: Autodesk
documents Robot as built on the 1st edition, resonant-only under its AISC
option; this implements both regimes.

```python
res = ops.footfall_walking(
    num_modes=40, body_weight=747.0, g=9.81,      # both REQUIRED, model units (168 lb ≈ 747 N)
    response_nodes=[mid1, mid2], dof=3,           # occupant nodes; vertical DOF (2 in a 2-D frame)
    excitation="self",                            # or "full" + excitation_nodes=[...] (walker set)
    occupancy="office", limit="curve",            # Fig 2-1 curve (default) | "table" flat
    damp=0.03,                                    # or modal_damp=[...] / rayleigh=(a0, a1); NEVER 0
)
res.to_dataframe()            # per node: f_dom frf_max a_p_lf a_espa_hf a_p regime exc_node limit ratio
res.frf(j)                    # (freq, |A_ij|) acceleration per unit force, i defaults to exc_node[j]
res.mode_table(j)             # (f_n, phi_i, phi_j, a_p,m) — the Eq 7-4 rows of the impulse branch
res.modes.f_n, res.modes.beta # the basis and its per-mode damping
res.to_results(fem, "bay.user.h5", model_h5="model.h5")   # state-free "footfall" user result → UserFile(path).read_result("footfall")
```

What it computes, per response node: the FRF between walker and occupant
over 1 Hz below f₁ to 20 Hz (every mode + a ±5 % cluster + 30 linear
points); the **dominant frequency** = the FRF peak; below 9 Hz the
resonant peak `a_p = |A|max · α(f_dom) · Q · ρ(β)` (Eq 7-1, α = 0.09e^(−0.075f),
ρ from Table 7-3); in 9–20 Hz the **impulse branch** — effective impulse
per footstep (Eq 1-6), per-mode ring-down summed over one step (Eq 7-5),
ESPA = √2·RMS (Eq 7-6). `regime` = `"low"` / `"high"` / `"both"` (both
evaluated, larger governs). `a_p`, `limit` and `ratio = a_p/limit` are
**fractions of g** (0.005 = 0.5 %g).

Rules that bite:
- `num_modes` must carry the basis past 20 Hz (the driver warns, naming
  `eigen_feast`); on the two-bay slab example 40 modes reached 179 Hz, ~10
  would do.
- Damping must be > 0 on every mode — the sweep grid sits exactly on each
  modal frequency, so an undamped mode is a 0/0 and the driver refuses.
- The eigenvector scale is **asserted** (`partiMass/partiFactor² = 1`,
  since `modalProperties -return` does not export generalised masses) and
  refused, never rescaled. Measured on build `1652f945c`: `-fullGenLapack`
  is NOT M-orthonormal under **consistent** element mass (m̃ 1.009–1.045) —
  use the default `-genBandArpack`, which is exactly 1 under both mass types.
- The vertical FRF sees only modes with vertical shape at BOTH nodes: on a
  flat slab on columns the sway/torsion modes near 6–8 Hz are invisible at
  a bay centre and the 10 Hz bending pair governs through the impulse branch.
- `harmonic_for_dominant` raises outside 9–20 Hz and `dominant_frequency`
  returns NaN on an empty slice; the driver branches on NaN.

Worked floor: `examples/footfall_two_bay_shell.py` (two 6 m bays of
ShellMITC4 on beam columns, self/full/whole-slab runs, ratio map, FRF /
waveform / harmonic figures with the limit drawn); how-to
<https://nmorabowen.github.io/apeGmsh/how-to/footfall-vibration/>; the
kernel is `apeGmsh.opensees.analysis.footfall` (pure numpy, Example 7.1
from its Table 7-2 is the oracle). Robot 2026 validation
(`internal_docs/adr0109_s4_robot_validation.md`): frequencies agree to
4.6e-15; `a_p` differs by the force model only (1.13× on a 5.5 Hz floor);
Robot's AISC option is UI-only — raw `ExcitationForces` 3/4 are silently
ignored through COM. Deferred (S5): running / stairs / rhythmic, CCIP-016
and SCI P354 response factors — evaluators over the same FRF.

## ✅ Multi-point constraints ARE emitted (ADR 0022, shipped v2.0.0)

Declare MP constraints on the session as usual (`g.constraints.*`);
they resolve into `fem.nodes.constraints` / `fem.elements.constraints`,
and `apeSees(fem)` **auto-emits** them into the runnable Tcl/Py/Live
deck. The `Emitter` protocol now defines the verbs
(`opensees/emitter/base.py:153`):

| Session constraint | Emitter verb | OpenSees command |
|---|---|---|
| `g.constraints.equal_dof(...)` | `equalDOF(master, slave, *dofs)` | `equalDOF` |
| `g.constraints.rigid_link(...)` (`rigid_beam`/`rigid_rod`) | `rigidLink(kind, master, slave)` | `rigidLink` |
| `g.constraints.rigid_diaphragm(...)` | `rigidDiaphragm(perp_dir, master, *slaves)` | `rigidDiaphragm` |
| `g.constraints.embedded(...)` / `tied_contact(...)` | `embeddedNode(ele_tag, cnode, *masters, stiffness=, stiffness_p=, rotational=, pressure=)` | `ASDEmbeddedNodeElement` |

<!-- verified: tests/opensees/unit/test_emitter_protocol.py::test_equalDOF_records_master_slave_dofs, ::test_rigidLink_records_kind_master_slave, ::test_rigidDiaphragm_records_perp_master_slaves, ::test_embeddedNode_records_ele_tag_cnode_args -->

**A detached diaphragm master needs its out-of-plane DOFs fixed.**
`rigidDiaphragm` ties only `ux, uy, rz` (horizontal floor), so a master
that is a lone labelled point at the centre of mass has `uz, rx, ry`
stiffened by nothing: K is singular there, `analyze` can still return 0
with garbage displacements, and `eigen` gives periods of ~1e4 s. Restate
them — `ops.fix(pg="master", dofs=(0, 0, 1, 1, 1, 0))` — or attach the
master to an element. The build warns (`DetachedDiaphragmMasterWarning`,
from `apeGmsh.opensees`) on a detached master with free DOFs and names
the mask; a master held by a `fix` / `s.support` / `sp` / another
constraint stays silent (#1333).

Emission order (INV-3/INV-5, `build.emit_mp_constraints`): phantom
nodes (synthesized by `NodeToSurfaceRecord` ties, `node(..., ndf=6)`)
emit first, then MP constraints, **after** element emission and
**before** pattern emission, so every referenced node already exists.

**Auto-Transformation handler.** When MP constraints are present and
you did **not** declare a constraints handler, the bridge auto-emits
`constraints("Transformation")` (with a one-time warning;
`apesees.py:3434`). A user-declared `Plain` handler with MP present
warns ("did you mean Transformation/Lagrange/Penalty?"); `Penalty`
/ `Transformation` / `Lagrange` pass silently.

The `ASDEmbeddedNodeElement` options (`stiffness`, `stiffness_p`,
`rotational`, `pressure`) are exposed on
`g.constraints.embedded/tie/tied_contact(...)` (ADR 0035, opensees
schema 2.12.0).

**A penalty tie on a face that is not horizontal needs a solid behind the
face (#3547).** `ASDEmbeddedNodeElement` with 3 retained nodes uses wrong
weights on every non-horizontal triangle (stock and fork), so the bridge
adds a 4th one, a corner of the solid behind the master face; horizontal
faces keep their 3 nodes, and so does `rotational=True` on a 6-DOF slave,
which the element gets right. With no such solid (shell or membrane master,
a solid that a stage removes, or one activated after the tie) the build
raises `BridgeError` naming the tie. For a 6-DOF slave (shell to shell) set
`rotational=True` with a numeric `stiffness=`; `enforce="equation"` ties
translations only, so there it makes a hinge. For a 3-DOF slave use
`enforce="equation"`; for a node `embedded` in a shell, declare a
`tie(..., enforce="equation")` instead. With a gap the 4-node line follows the
solid's linear field at the slave's true position (a rigid motion is exact),
where `"equation"`, a horizontal penalty tie and `rotational=True` on a 6-DOF
slave project. The answers part in proportion to the gap, and the mesh and the
load set by how much: in two tied tet4 unit blocks, 0.3 to 2 % at a gap of 1 %
of the master element face size and 3 to 21 % at 10 %, more on a coarser master.
Those are examples, not a limit; close the gap if it matters. A `model.h5`
written before this fix replays its old lines and warns
`ArchivedTieWeightsWarning`; build the model again and rerun it.

<!-- verified: tests/opensees/integration/test_embedded_fourth_node.py, tests/opensees/live/test_tie_planes_live.py -->

**Tied-interface `enforce=` routes (ADR 0068) and fork contact/embed
(ADR 0073).** `g.constraints.tie` / `tied_contact` take `enforce=`:
`"penalty"` (default → `ASDEmbeddedNodeElement`), `"penalty_al"`
(→ fork `LadrunoEmbeddedNode`, knobs via `control=`), or `"equation"`
(→ exact `equationConstraint`; the bridge auto-picks the handler —
`Lagrange` under an implicit integrator, fork `LadrunoProjection` under an
explicit one — and fails loud under `Transformation`/`Auto`). An
`enforce="equation"` tie **round-trips `model.h5` cleanly** — the neutral zone
persists its enforce route + projection weights, and the H5 deck emitter no
longer raises `H5EquationConstraintDeviationWarning` (ADR 0068 item 4, #753).
A hand-written row is `ops.equation_constraint(constrained=(node, dof),
retained=[(node, dof, coef), ...], coef=1.0)` — OpenSees' sum-to-zero form
`coef·u_c + Σ rcoef·u_r = 0`, FEM node ids. It follows the same handler rules
(auto `Lagrange`/`LadrunoProjection`, `Transformation` refused), runs
in-process on openseespy >= 3.8.0 or the fork (on stock: one tied model per
process — stock `wipe()` keeps EQ rows, so the live emitter refuses the next
model), refuses a partitioned emit, and is **not** archived by
`ops.h5` (`H5FeatureDeferredWarning`).
The fork contact generator `g.constraints.contact(...)` (NTS/mortar,
plus `contact_plane(...)` rigid planes) **auto-emits**
`constraints LadrunoContact` whenever contacts are present — keep that
force; do **not** also call `ops.constraints.LadrunoContact()` on a flat
deck or you get a duplicate handler line. (Staged contact is different:
each stage must declare its own effective `LadrunoContact` — see ADR
0092.) `g.embed(host, nodes, ...)` emits a
`LadrunoEmbeddedNode` tie. All of these **emit on any build but run only on
the Ladruno fork**. Signatures + persistence schemas are in
`api-cheatsheet.md` (constraints) and `ladruno.md`.

**`ops.system.Pardiso` / `Mumps` always emit `-matrixType`.** Including
`0` for `matrix_type="unsymmetric"` (the default). A prior `if code:`
trap dropped that flag because Python treats `0` as false — decks looked
like bare `system Pardiso` even when you asked for unsymmetric. Contact /
friction / `-geomtan` / `LadrunoUP` need unsymmetric storage; prefer
`Pardiso(matrix_type="unsymmetric")` (now explicit in the Tcl) or
`UmfPack`. Do **not** use `"symmetric"` / `"spd"` on those tangents —
half-storage silently solves a different system.

**Interface springs are the third auto-emit lane (ADR 0093) — and stock
OpenSees.** `g.constraints.interface(...)` resolves onto the
`fem.elements.interfaces` side-list; the bridge's `emit_interfaces` pass
writes each pair's atomic unit in a fixed order: the mixed-ndf phantom
`node(..., ndf=<phantom_ndf>)` (NOT the shared phantom helper's hardcoded
6) → the nested `equalDOF(retained=beam, constrained=phantom, 1 2)` → the
two tributary-scaled uniaxials → `element zeroLength ... -mat mN mT -dir
1 2 -orient <6-tuple>`, with `iNode` always the real continuum master
(INV-1). Unlike contact it needs **no exclusive handler**, so interfaces
coexist with `enforce="equation"` ties and every MP constraint — though a
mixed-ndf model does add an ordinary identity `equalDOF`, so it wants a
real handler like any MP model. `infer_node_ndf` deliberately skips the
zeroLength family, so both real endpoints must get their ndf from the
structural elements they belong to; if the declared `slave_ndf=`
disagrees with the ndf the deck actually carries, emit refuses
(`BridgeError`) naming both — that gate is the reason a mixed-ndf
interface cannot silently emit a `zeroLength` the engine would reject.
Partitioned emit puts each pair's whole unit on the single rank owning
the master node's **backing continuum element** (co-located pairs make
node-tally ownership undecidable); a foreign slave ghosts as `node` +
replayed SP with its home ndf explicit, and a **pattern-borne `sp`** or an
ADR 0052 `s.support` HOLD on a node the plan would ghost is refused at
plan time (neither is mirrored onto a ghost — use `uncuttable_elements=`,
`ops.fix`/`s.fix`, or serial emit). Read back per pair through MPCO:
`results.elements.springs`, `spring_force_0`/`spring_deformation_0` =
normal, `_1` = tangential (the native `.out` springs path is a stub).

## Per-node ndf — inferred from elements + `ops.ndf` (ADR 0048/0049)

Per-node `ndf` is **inferred** from the declared element classes — you do
**not** set it on the session (the old `g.node_ndf` composite was removed). You
declare elements + `ndm`; the bridge resolves each node's `ndf` from the
incident element classes' DOF floor (e.g. a `ShellMITC4` node → 6, a
`stdBrick` node → 3, a 2D `elasticBeamColumn` node → 3), validates it against
every incident element's `ndf_ok` (the shell-on-solid `∩` gate), and emits a
per-node `-ndf K` token — **elided** when `K` equals the `ops.model(..., ndf=)`
envelope, so homogeneous decks stay token-free.

```python
ops.model(ndm=3, ndf=3)                 # envelope; solid nodes infer 3 → elided
ops.element.ShellMITC4(pg="Deck", ...)  # Deck nodes infer 6 → emit "-ndf 6"
```

A node shared by two elements with disjoint `ndf_ok` (shell `{6}` vs solid
`{3}`) fails loud — the fix is separate coincident nodes + `equal_dof` / `tie`,
never a shared node (see the shell-on-solid idiom / ADR 0046).

**`ops.ndf` — the one explicit channel (element-less decoupled nodes only).**
A node inference cannot reach — an SSI spring/dashpot **ground**, a control
node, a mass anchor created via `g.decouple_node(...)` that no element touches —
has its `ndf` stated on the bridge. The same labelled handle is a valid
`kinematic_coupling` / `distributing_coupling` `master_label` (ADR 0049 OQ2);
state `ndf=6` before essential/natural BCs on that work point:

```python
h = g.decouple_node(coords=(x, y, z), label="work_pt")  # session: identity
g.constraints.kinematic_coupling(h, "end_face", ...)    # or master_label="work_pt"
...
ops.ndf(h, ndf=6)          # bridge: DOF count (handle or int tag)
ops.fix(nodes=[h.tag], dofs=(1, 1, 1, 1, 1, 1))  # after get_fem_data
```
<!-- verified: tests/test_decoupled_constraint_master.py -->

`ops.ndf` targets a `g.decouple_node` handle, its int tag, or its label (a
`g.decouple_node_set` label sizes every node of the set). A decoupled node's
`label=` is a node label of the snapshot (#2389): `fem.nodes.select(label=)`,
`ops.fix(label=)`, `ops.nodes.one(label=)` and `model.h5` all carry it, and a
name that is already a geometry label raises at `get_fem_data`. It **fails loud** on a mesh node or any element-touched
node — inference owns those, and restating would create a two-headed model. The
stated value is checked by three gates (all `BridgeError` at build): **G1**
adaptive 2-node-link endpoints must agree, **G2** a `rigidDiaphragm`/`rigidLink`
master must carry the exact ndf (6 in 3D / 3 in 2D) and every constrained DOF
must fit the endpoint ndf, **G3** a `mass`/`load` vector must EQUAL the node ndf
and a `fix`/`sp` DOF must fit it — OpenSees silently drops each of these
otherwise. The resolved per-node `ndf` (inferred ∪ stated) persists to
`/opensees/nodes_ndf` and round-trips through `model.h5`. From opensees 2.41.0
it lists only the nodes the deck declares: the interior points of a
`LadrunoMembrane(pg=...)` slab are no OpenSees node (no recorder has a result
for them) and are listed in `/opensees/geometry_nodes` instead, with the
`rigid_diaphragm` whose plane holds each; apeGmshViewer moves them with that
diaphragm (else interpolates them) and never reports them missing
(`tests/opensees/h5/test_h5_geometry_nodes.py`).

## Staged analysis — `ops.stage(name)` (ADR 0028/0029/0030/0034)

Open a stage as a **context manager**. Stages accumulate by
registration order; they do **not** nest (a second open while one is
live raises `RuntimeError`). Every stage MUST call `s.analysis(...)`
(all 7 chain kwargs, or a shared chain plus `integrator=`) **and**
`s.run(...)` before the `with` exits, or `__exit__` raises `ValueError`.

```python
ops = apeSees(fem)
ops.model(ndm=2, ndf=2)
# ... materials / elements / transforms ...
ops.fix(pg="Base", dofs=(1, 1))        # global (pre-stage) BCs use the flat verbs

with ops.stage(name="insitu") as s:
    s.initial_stress(name="rock", pg="Rock",                 # PUSH
                     sigma_xx=-100.0, sigma_yy=-200.0, sigma_zz=-150.0,
                     ramp_steps=10)
    s.analysis(test=ops.test.NormDispIncr(tol=1e-4, max_iter=150),
               algorithm=ops.algorithm.Newton(),
               integrator=ops.integrator.LoadControl(dlam=0.1),
               constraints=ops.constraints.Plain(),
               numberer=ops.numberer.RCM(),
               system=ops.system.UmfPack(),
               analysis=ops.analysis.Static())
    s.run(n_increments=10, dt=0.1)

with ops.stage(name="install_lining") as s:
    s.activate(pgs=["Lining"])              # bring elements online
    s.fix(pg="LiningAnchor", dofs=(1, 1))   # stage-bound BC (PUSH)
    s.embedded(name="lining_embed")         # CLAIM MP constraint by name
    s.analysis(test=..., algorithm=..., integrator=...,
               constraints=..., numberer=..., system=..., analysis=...)
    s.run(n_increments=20, dt=0.05)

ops.tcl("model.tcl", run=True)   # staged decks emit via Tcl/Py text ONLY
```
<!-- verified: tests/opensees/unit/test_stages.py::test_stage_builder_records_complete_stage, tests/opensees/unit/test_stages.py::test_stage_builder_missing_analysis_raises -->

**One chain for several stages: `ops.analysis.chain`.** It bundles every
slot but the integrator into a frozen value (not a primitive: it registers
and emits nothing), and each stage passes it with its own integrator. The
deck is byte-identical to the keyword form:

```python
solver = ops.analysis.chain(
    test=ops.test.NormDispIncr(tol=1e-8, max_iter=50),
    algorithm=ops.algorithm.Newton(),
    constraints=ops.constraints.Plain(), numberer=ops.numberer.RCM(),
    system=ops.system.UmfPack(), analysis=ops.analysis.Static(),
)
with ops.stage(name="geostatic") as s:
    with s.pattern(series=ops.timeSeries.Linear()) as p:
        p.from_model("self_weight")
    s.analysis(solver, integrator=ops.integrator.LoadControl(dlam=0.1))
    s.run(n_increments=10)                  # Static: the step is dlam; no dt
```

- A chain plus a keyword for a slot it holds (`s.analysis(solver, test=...)`)
  raises `ValueError`; build a second chain instead.
- **`Linear` needs no test.** With `ops.algorithm.Linear()` the test may be
  omitted (in the chain or the keyword form) and the stage emits no `test`
  line; the H5 archive stores none and replays without one. Every other
  algorithm iterates (`needs_test` is True) and still requires it, and so
  does a stage with `s.run(strategy=)`.
<!-- verified: tests/opensees/unit/test_stage_chain.py, tests/opensees/live/test_stage_linear_without_test_live.py -->

**Cutting a failed transient step: `ops.strategy.Subdivide(n)`** (ADR 0057
Amendment 1). In a transient stage's ladder, a `Subdivide(n)` rung retries a
failed increment in `n` pieces of its remaining time, with rung 0's algorithm.
The increment always ends on the step grid, so a recorder at the stage's `dt`
stays aligned, and exhausting every rung still aborts the deck:

```python
lad = ops.strategy.Ladder(rungs=(ops.strategy.Subdivide(4), ops.strategy.Subdivide(16)))
s.run(n_increments=n, dt=dt, strategy=lad)      # transient only; static uses Substep
```

A stage that is not `Transient` with a `dt` refuses it at close. Do not use
it on a flat live `ops.analyze(strategy=)`: that path fails at the first rescue
(OpenSees rejects the rung's `__apegmsh_subdivide__` token). A recorder writes
a row at every committed piece, so read rows by time.
<!-- verified: tests/opensees/unit/test_strategy_subdivide.py -->

**The stage clock restarts at 0.** Every stage closes with
`loadConst -time 0.0`: its loads become the permanent baseline and the
pseudo-time goes back to 0. The next stage's increments therefore land at
`t0 + h, t0 + 2h, ..., t0 + n*h`. `t0` is 0 unless `s.set_time(t0)` sets it
(and `s.reset()` before the loop puts it back at 0). `h` is `dt` under
`Transient`, or the `LoadControl` `dlam` under `Static`. A series is read on
this stage clock, not on a global one, so a load history that continues
across stages needs `s.set_time`:

```python
with ops.stage(name="s2") as s:              # meant to run over t in [1, 2]
    s.set_time(1.0)                          # without it: t in [0, 1]
    with s.pattern(series=ops.timeSeries.Path(time=(1.0, 2.0),
                                              values=(0.0, 2.0))) as p:
        p.load(pg="Tip", forces=(1.0, 0.0))
    s.analysis(test=..., algorithm=..., constraints=..., numberer=...,
               system=..., analysis=ops.analysis.Static(),
               integrator=ops.integrator.LoadControl(dlam=0.25))
    s.run(n_increments=4, dt=0.25)          # increments at 1.25 .. 2.0
```

Without `s.set_time(1.0)` that `Path` reads 0 at all four increments, so the
deck would exit 0 having applied nothing. The stage now raises
`SeriesOutsideStageWindowWarning` (from `apeGmsh.opensees`) when it closes,
naming the series' support, the stage's window, and the `s.set_time` that
fixes it. It evaluates the series at every increment, as OpenSees does: a
`time=` Path is 0 outside `[time[0], time[-1]]` and ignores `start_time`. A
`dt=` Path is 0 before `start_time` and from its last sample on. A `file=`
Path is not checked, and neither is a stage whose analysis solves for its
advance (`DisplacementControl`, `ArcLength`, an adaptive `LoadControl` with
`min_lam`/`max_lam`, `VariableTransient`).
<!-- verified: tests/opensees/unit/test_stage_series_window.py -->

### What a stage boundary does

Stage close emits, in this order (`apesees.py::BuiltModel._emit_stages_flat`,
step 10, then the next stage's open):

```text
ops.loadConst('-time', 0.0)
ops.wipeAnalysis()
# === Stage: s2 ===
ops.setTime(1.0)               # only when s2 called s.set_time(1.0)
ops.domainChange()
ops.constraints('Plain') ... ops.analysis('Static')   # all 7 chain lines again
ops.pattern('Plain', 2, 2)
```

- **Loads held constant:** `loadConst` freezes every pattern so far.
- **Time reset to 0** by that `-time 0.0`, unless the next stage calls
  `s.set_time(t)` (emits `setTime` after the wipe). #1366 warns on a zero `Path`.
- **Analysis chain wiped** (`wipeAnalysis`) and **re-emitted** in full per stage
  from its own `s.analysis(...)` (a `Linear` stage without a test writes no
  `test` line); nothing carries over.
- **Domain state and recorders kept:** `wipeAnalysis` leaves the domain alone;
  recorders are emitted once, before the first stage, never again.
- **dt has no effect under Static; a given dt warns.** OpenSees ignores
  `analyze`'s `dt` under `Static`; the integrator alone sets the step
  (`LoadControl.dlam`: `_internal/stage_window.py::stage_increment_times`).
  A `Static` + `LoadControl` / `LadrunoLoadControl` stage whose `s.run(dt=)`
  differs from `dlam` raises `InertStaticDtWarning` (from `apeGmsh.opensees`)
  at stage close, naming the stage, `dt` and `dlam`; `dt == dlam` is silent.
  Every other static integrator (`DisplacementControl`, `ArcLength`,
  `LadrunoArcLength`, `LadrunoIndirectControl`, `LadrunoDynamicRelaxation`)
  has no `dlam`, so any `dt` warns. The rule reads each integrator's
  `static_step_field` ClassVar; an integrator that does not declare it warns
  on any `dt`. An omitted `dt` is silent, and `dt` is the step only under
  `Transient`.
<!-- verified: tests/opensees/test_stage_boundary_docs_claims.py, tests/opensees/unit/test_stage_chain.py, tests/opensees/unit/test_inert_static_dt_all_static.py -->

### Stage verbs — PUSH vs PULL vs CLAIM

The three semantics are distinct (don't confuse them):

- **PUSH** (creates an inert record on the stage):
  `s.fix(*, pg=|nodes=, dofs)`, `s.mass(*, pg=|nodes=, values, overwrite=False)`,
  `s.region(*, name, pg=|nodes=)`, `s.initial_stress(*, name, pg=|elements=, sigma_xx, sigma_yy, sigma_zz, ramp_steps, lambda_install=1.0)`.
- **PULL** (record/spec must already be globally registered):
  `s.recorder(spec)` (spec from `ops.recorder.X`),
  `s.add(record)` (`InitialStressRecord` only).
- **CLAIM** (constraint declared at apeGmsh time via
  `g.constraints.X(..., name=...)`, claimed by name from the broker):
  `s.embedded(name=)`, `s.tie(name=)`, `s.distributing(name=)`,
  `s.equal_dof(name=)`, `s.rigid_link(name=)`,
  `s.rigid_diaphragm(name=)`, `s.kinematic_coupling(name=)`,
  `s.node_to_surface(name=)`, `s.node_to_surface_spring(name=)`,
  `s.tied_contact(name=)`, and — the only side-list with a claim path —
  `s.interface(name=)` (ADR 0093, the liner-install pattern: the whole
  per-pair unit emits inside the stage block, so the springs are born
  strain-free on the ground the earlier stages equilibrated). A
  typo / missing `name=` → `ValueError`; double-claim across stages
  → `ValueError`.

<!-- verified: tests/opensees/unit/test_stage_bound_fix_mass.py::test_s_fix_populates_stage_record_fix_records, tests/opensees/unit/test_stage_embedded_claim.py::test_embedded_claim_populates_stage_pool, tests/opensees/unit/test_stage_initial_stress_push.py -->

`s.update_parameter(name, value, *, pg=|elements=, material=None)` is the
typed pass-through over the `parameter` / `addToParameter` /
`updateParameter` primitive `s.initial_stress` and `s.activate_absorbing`
drive internally. Emits `parameter $pid` / one
`addToParameter $pid element $eid <name> [<mat_tag>]` per element /
`updateParameter $pid <value>` / `remove parameter $pid`.
`s.update_parameter("xPerm", 1e-5, pg="soil")` changes an ELEMENT
parameter; `s.update_parameter("poissonRatio", 0.35, pg="soil",
material=sand)` changes a MATERIAL one — the tag rides as the trailing
argv because the element forwards it to its GP materials, which match on
their own tag.
<!-- verified: tests/opensees/unit/test_stage_update_parameter.py -->

`s.update_material_stage(materials=[...], stage=0|1)` flips SANISAND, the
multi-yield soils and PM4Sand / PM4Silt between their elastic and plastic
stage (`stage=2`, elastic with pressure-dependent moduli, for the two
`PressureDependMultiYield` classes only); any other class is refused, since
OpenSees would ignore the flip.

Between-stage Domain mutators (SSI-2.E): `s.remove_sp(*, pg=|nodes=, dofs)`,
`s.remove_element(*, pg=|elements=)`, `s.set_time(t)`,
`s.set_creep(on)`, `s.reset()`.

Transient → static handover: `s.zero_velocities(nodes=None)` zeroes the
inherited nodal velocity AND acceleration state (`nodes=None` = whole
domain). A static stage inherits the previous transient stage's committed
velocities — a static integrator writes neither — so `-dynamic` reactions
keep reporting the previous stage's inertia/damping. Emits, per node and
per DOF of the node's *effective* ndf (a u-p node gets 1..4),
`setNodeVel <n> <dof> 0.0 -commit` + `setNodeAccel <n> <dof> 0.0 -commit`,
LAST in the stage block (after `s.reset()`, immediately before `analyze`).
<!-- verified: tests/opensees/unit/test_stage_zero_velocities.py -->


### Stage gotchas

- **`s.zero_velocities()` writes `2 * sum(ndf)` deck lines** — there is no
  domain-wide zeroing command in stock OpenSees or the fork (the fork's
  `ladrunoSetNodeTrial` writes the TRIAL vectors only and never commits).
  Pass `nodes=` to scope it. The `-commit` flag is mandatory, not
  cosmetic: `OPS_setNodeVel` rebuilds from the COMMITTED vector and sets
  only TRIAL, so without it each DOF re-reads the old value and only the
  last DOF ends up zeroed. `ops.h5` archives the record (opensees 2.27.0,
  `stages/stage_NNN/zero_velocities`); the replayed deck zeroes the same
  nodes at their archived ndf.
- **`s.remove_sp` `dofs=` are 1-based DOF INDICES** (one `remove sp
  $node $dof` line each), **not** the 0/1 fixity-flag vector that
  `s.fix` / `s.mass` use. Same kwarg name, different meaning.
- `s.remove_element` `elements=` are **FEM eids** (recorder.Element
  convention), not OpenSees ops tags — the bridge translates at emit.
- **`s.tied_contact(name=)` IS a stage verb** (claim-by-name; the stage
  adapter expands the nested slaves on emit and the global pass skips
  them — no double emission). **A mortar contact-tie has none**:
  `contact(formulation="mortar", tie=True)` resolves to a `ContactRecord` on
  `fem.elements.contacts` (the serial-only `emit_contacts` subsystem),
  not a claimable MP record.
  <!-- verified: tests/opensees/unit/test_stage_tied_contact_claim.py::test_tied_contact_claim_populates_stage_pool -->
- **`s.update_parameter` has no `material=`-only form.** OpenSees
  `parameter` / `addToParameter` address `node` / `element` / `region` /
  `loadPattern` and nothing else, so a material is unreachable without an
  element hosting it — always pass `pg=` or `elements=`, and add
  `material=` only to append the tag the material matches on. `ops.h5`
  archives the record with its parameter tag (opensees 2.27.0); a record
  whose target holds no element refuses the archive (it has no tag).
- **Live execution refuses staged models.** `ops.analyze()` and
  `ops.eigen()` raise `NotImplementedError` when any stage is
  registered. Only `ops.tcl(path, run=)` / `ops.py(path, run=)` drive
  a staged deck.
- **H5 archival supports staged models**: `apeSees(fem).h5()` archives
  staged builds (flat and partitioned) into `/opensees/stages` (ADR 0055
  Phase 2 + Phase 5). The one remaining staged refusal is a stage-claimed
  interface (phantom nodes / `node_to_surface`). `split='parts'` still
  refuses staged models (`BridgeError`).
- `s.mass` re-applying mass to a node already massed in another tier
  raises (validator V2) unless you pass `overwrite=True` to ack it.
  Same region `name=` across scopes raises (V3).
- **`s.profile(deep=False, memory=False, per_step=False)` brackets ONE
  stage** (TIMs A8): `profiler start [-deep] [-memory] [-perStep]`
  right before that stage's `analyze` loop, `profiler stop` +
  `profiler report <stage name>.h5` right after — the same
  `Emitter.profiler(*args)` machinery as the bridge-level
  `ops.profiler.*`, reported under the stage's own name so each
  stage's cost is a distinct HDF5 run. Sibling stages stay
  unbracketed. H5 archival of `s.profile` refuses loudly; emit
  `ops.tcl(path)` / `ops.py(path)`.
  <!-- verified: tests/opensees/unit/test_stage_profiler.py -->

## Solution-algorithm & stock-integrator options (PR #786)

The typed `ops.algorithm.*` / `ops.integrator.*` primitives mirror the full
OpenSees option surface (each verified against the C++ parser). The
non-obvious knobs + gotchas:

```python
# --- Linear: tangent flavor + factor-once (parser LOOPS its options) ---
ops.algorithm.Linear(factor_once=True)                 # → Linear -FactorOnce
ops.algorithm.Linear(tangent="initial", factor_once=True)  # both combine freely

# --- ModifiedNewton: factor_once is MUTUALLY EXCLUSIVE with a tangent flag ---
ops.algorithm.ModifiedNewton(factor_once=True)         # → ModifiedNewton -FactorOnce
ops.algorithm.ModifiedNewton(tangent="hall", hall_i_factor=0.2, hall_c_factor=0.8)
# ModifiedNewton(tangent="initial", factor_once=True) → ValueError (parser reads
# a SINGLE option token, so one flag would be silently dropped).

# --- Newton: extra tangent modes (NO factor_once — parser has no such flag) ---
ops.algorithm.Newton(tangent="initialThenCurrent")     # → Newton -intialThenCurrent
ops.algorithm.Newton(tangent="hall", hall_i_factor=0.1, hall_c_factor=0.9)

# --- Newton(tangent="initial") is a WASTEFUL SPELLING — prefer ModifiedNewton ---
ops.algorithm.ModifiedNewton(tangent="initial")        # ✅ same iterates, 1 factorization/step
ops.algorithm.Newton(tangent="initial")                # ⚠️ N factorizations/step, same answer

# --- Newmark: -form primary-unknown selector ---
ops.integrator.Newmark(gamma=0.5, beta=0.25, form="A")  # D | V | A

# --- test on both norms: displacement increment AND residual ---
ops.test.NormDispAndUnbalance(tol_disp=1e-6, tol_unbalance=1e-3, max_iter=50)
```

Gotchas the emitters bake in (don't hand-roll these as `raw=` lines):

- **`-FactorOnce`** (capital F+O) is the ONE spelling accepted by both the
  `Linear` (`-factorOnce`/`-FactorOnce`) and `ModifiedNewton`
  (`-factoronce`/`-FactorOnce`) parsers — the primitive always emits that
  casing. `Newton` has no `factor_once` at all (`OPS_NewtonRaphsonAlgorithm`
  never parses it — it'd be a silent no-op); use `ModifiedNewton(factor_once=)`.
- **`NormDispIncr` can accept a step out of equilibrium**: it bounds the last
  correction, not the residual. `NormDispAndUnbalance` asks for both. Its
  `norm_type` must stay 2 (`ValueError` otherwise): OpenSeesPy ignores
  `normType` for this test, and only Tcl reads it.
- **`"initialThenCurrent"` emits `-intialThenCurrent`** — a real typo in the
  upstream OpenSees parser. The Python API uses the correct spelling; the
  emitter maps to the token the parser matches. Don't "fix" it.
- **Hall factors emit LAST** (`-hall iFactor cFactor`) — the `-hall` parser
  reads them only when they are the final two tokens; `hall_i_factor` /
  `hall_c_factor` are both-or-neither and require `tangent="hall"`.
- Three tangent literals exist so `Linear` can't type-accept `hall` /
  `initialThenCurrent`: `NewtonTangent` (Linear + core),
  `NewtonRaphsonTangent` (Newton), `ModifiedNewtonTangent` (no `initialThenCurrent`).
- **`Newton(tangent="initial")` is initial-stiffness Newton done the
  expensive way.** `NewtonRaphson::solveCurrentStep` calls `formTangent`
  *inside* the iteration loop for every tangent flavour
  (`NewtonRaphson.cpp:163-191`), and `formTangent` opens with `zeroA()` —
  which resets the SOE `factored` flag, so the fork's UMFPACK
  numeric-persist (fork ADR-40c) can never fire. Every iteration
  re-assembles and re-factorizes a matrix identical to the one it just
  factored. `ModifiedNewton(tangent="initial")` is the *same algorithm*
  (both solve `K₀·δu = −R` each iteration) with the tangent formed once
  per step, so the iterates coincide — only the algorithm-recorder
  iteration index shifts by one. Prefer it. Biggest effect on
  softening / arc-length runs, where initial-stiffness iteration counts
  per step are high. `strategy.py`'s built-in profiles already use the
  ModifiedNewton form. (ADR 0082 G2 — the bridge does not yet warn.)
<!-- verified: tests/opensees/unit/primitives/test_analysis.py::TestModifiedNewton, ::TestNewton, ::TestAlgorithmLinear, ::TestNewmark, ::TestNormDispAndUnbalance; tests/opensees/live/test_norm_disp_and_unbalance_live.py -->

### The integrator↔analysis pairing trap (no guard yet — ADR 0082 G1)

OpenSees keeps **two** integrator slots, `theStaticIntegrator` and
`theTransientIntegrator`, and `setIntegrator` picks the slot from the
integrator's C++ base class. `analysis Transient` reads the transient
slot; `analysis Static` reads the static one. **When the slot it reads
was never filled, OpenSees substitutes a default and carries on** —
`Newmark(0.5, 0.25)` for `Transient` (`OpenSeesCommands.cpp:908-914`),
`LoadControl(1,1,1,1)` for `Static` (`:657-663`), same on the Tcl path.
The diagnostic is a warning behind `if (!suppress)`, so on a suppressed
run it is **completely silent**.

```python
# ❌ SILENT WRONG ANSWER — arc-length is a StaticIntegrator, so the
#    transient slot is empty and OpenSees runs Newmark instead.
ops.integrator.LadrunoArcLength(s=..., alpha=...)
ops.analysis.Transient()          # → discards the arc-length, no error

# ✅ static integrator ⇒ Static analysis
ops.integrator.LadrunoArcLength(s=..., alpha=...)
ops.analysis.Static()
```

This does not crash. A discarded arc-length yields a plausible
load-displacement curve right up to the limit point it structurally
cannot pass — the failure mode looks like "my model won't push past
peak", not like a bug.

**Which slot each integrator fills** (by C++ base class, *not* by how
the method feels):

- **static** — `LoadControl`, `DisplacementControl`, `ArcLength`,
  `LadrunoArcLength`, `LadrunoIndirectControl`, `LadrunoLoadControl`
- **transient** — `Newmark`, `HHT`, `LadrunoHHT`,
  `LadrunoGeneralizedAlpha`, all explicit schemes
  (`CentralDifference`, `ExplicitDifference`, `ExplicitBathe*`,
  `CentralDifferenceLadruno`, the `*SMS` variants), **and
  `LadrunoDynamicRelaxation`**

`LadrunoDynamicRelaxation` is the one to remember: it is a *quasi-static*
solver but a `TransientIntegrator` by dispatch, so it correctly requires
`ops.analysis.Transient()` (fork ADR-21 prescribes exactly that and
refutes the static route).

Registering **both** a static and a transient chain on one bridge is
legitimate — gravity-then-dynamics emits
`integrator LoadControl; analysis Static; integrator Newmark; analysis
Transient`, and each `analysis` reads the slot filled just before it.
Registration order is preserved into the deck, so order is what matters,
not co-presence.

## Recorders — three declaration surfaces

1. **Typed primitives** — `ops.recorder.Node(...)` /
   `ops.recorder.Element(...)` / `ops.recorder.MPCO(...)`.
2. **`ops.recorder.declare(...)`** — canonical fan-out, per-category
   kwargs (`nodes=` / `elements=` / `line_stations=` / `gauss=`) plus
   a `raw=` escape hatch.
3. **`ResolvedRecorderSpec.emit_default(path, model_h5=)`**
   (`apeGmsh.results.spec`) for an in-process run: build a spec of
   `ResolvedRecorderRecord`s (node / element ids, e.g.
   `fem.nodes.select(pg="Tip").ids`; components spelled canonically,
   `displacement_x`, not the `displacement` shorthand), then
   `ops.h5("model.h5"); ops.run()` and step `get_ops().analyze(1)`
   (`apeGmsh.opensees.emitter.live`) inside the `with` block. The
   single read-back is `run.results()` after the block closes. The route
   follows the build (`run.route`): the fork records `.ladruno`
   (`Results.from_ladruno`); a stock build with MPCO records `.mpco`
   and `run.results()` converts it to `<stem>.ladruno` beside it, never
   reading it with `Results.from_mpco`; pip openseespy records classic
   `.out` files (`Results.from_recorders`) after one
   `DefaultRouteWarning`. The stock MPCO route converts only when the
   stage kinds are facts (ADR 0131 D5): `model_h5` declares
   `ops.stage(...)` blocks, each with an analysis of known kind.
   Otherwise it refuses by name at `__enter__` with `StageKindRefused`
   (an `MPCOConversionRefused`; the recorder is removed and nothing is
   recorded), naming the remedies:
   declare the stages with `ops.stage(...)`, or run the program as a
   deck emitted with `analyze_steps=`. No stage kind is defaulted, and
   `ops.run()` refuses a staged program until #2181, so in process this
   route refuses today. A deck's `.mpco` is read with `ops.results(path)`
   (below), or `read_deck_mpco(path, model_h5=)` from
   `apeGmsh.results.live`: it converts a staged deck, or an unstaged one
   emitted with `analyze_steps=` (its run record `<file>.run.json`), and
   otherwise refuses by name. Modal records refuse there: modes come
   from `ops.eigen(n)`, whose `EigenResult.results()` /
   `.to_ladruno(path)` write a stamped `.ladruno` (with the bridge
   archive beside it as `<stem>.h5`) and open it; a plain openseespy
   deck's modes come from
   `apeGmsh.results.live.capture_live_modes(model_h5_or_fem, n, path)`,
   which also writes a `.ladruno` (an `.h5` path refuses). Over a bare
   FEMData archive (`fem.to_h5`, no `model_hash`) the stamp carries
   `fem_hash` alone and the file pairs by the mesh: the viewer pairs it
   by `fem_hash`, and the fork route's `run.results()` reads it with no
   warning (ADR 0133). The old in-process
   capture route was deleted (#2191).

The canonical component vocabulary is the neutral top-level
`apeGmsh._vocabulary` (`expand_shorthand` / `expand_many`). The old
`Recorders` fluent helper was deleted (legacy paths raise
`ImportError`).

> **Ladruno fork recorder (`.ladruno`).** On the **Ladruno fork**
> (`nmorabowen/OpenSees@ladruno`) there is a fork-only recorder distinct from
> STKO's `.mpco`: command **`recorder ladruno …`**, writing **`.ladruno`** HDF5
> (`GENERATOR="Ladruno"`, `FORMAT_VERSION=1`). It is self-describing (elements
> declare basis/quadrature) and — unlike `.mpco` — **writes `MODEL/LOCAL_AXES`**
> (per-class quaternion `FRAME`) for beams, so beam `line_force`/section diagrams
> can be oriented straight from the file. apeGmsh declares it with the typed
> `ops.recorder.Ladruno(...)` (it emits `recorder ladruno` into `ops.run()` and
> every deck) and reads it with `Results.from_ladruno(path, model_h5=)`, which
> binds the archive's physical groups and labels; `spec.emit_default(...)`
> records it on the fork with no declaration at all. Full emit/read contract:
> `Ladruno_implementation/ladruno_apegmsh_contract.md` in the fork. The fork is
> opt-in; stock `openseespy` (no `.ladruno`) stays first-class.
>
> **Filtering nodes and elements together.** `Ladruno(nodes_pg=..., elements_pg=...)`
> (or `nodes=` / `elements=`) emits **two** regions, `region $t -ele ...` and
> `region $tn -node ...`, and passes `-R $t -RN $tn`: `-N` rows cover the `-R`
> element nodes plus the `-RN` nodes, `-E` rows the `-R` elements only. One
> OpenSees region cannot carry both lists (`MeshRegion::setNodes` /
> `setElements` each wipe both, and `-ele` rebuilds the nodes), so the old
> single `region -node ... -ele ...` line silently dropped `nodes_pg`. Use it to
> record nodes that have no recorded element, e.g. embedded rebar
> (`g.rebar.place(coupling="embedded", emit_elements=True)`): keep the minted
> truss elements out with `elements_pg="solids"` and put the bar nodes in
> `nodes_pg`. Needs a fork build whose `ladrunoSchema` lists
> `recorderLadrunoNodeRegion` (fork WP-234): the live route raises
> `BridgeError` naming it on an older build, and a deck checks the running
> build at its start. Only one selector side → one region, as before. MPCO
> (stock, no `-RN`) still writes the single combined region.

## Native model.h5 — two zones + schema constants

`ops.h5(path, *, model_name=None, cuts=(), sweeps=())` writes a
**two-zone** `model.h5`: the *neutral* zone (broker-written —
nodes/elements/PGs/labels/constraints/loads/masses, same as
`g.save()`) **and** the `/opensees/` zone (bridge-written —
transforms, recorders, dampings, cuts/sweeps). `g.save()` / `FEMData.to_h5`
write **only** the neutral zone; `apeSees(fem).h5(path)` writes both.

Two **independent** per-zone schema constants (ADR 0023):

- bridge `SCHEMA_VERSION` (`opensees/emitter/h5.py:414`) = **2.19.0**
  — stamps `/opensees/…` (2.15.0 added `/opensees/dampings`, ADR 0053 D3b;
  later bumps carry coupling-knob + staged-partition work).
- broker `NEUTRAL_SCHEMA_VERSION` (`mesh/_femdata_h5_io.py`) =
  **2.27.0** — stamps the root neutral zone (later bumps added the
  embedded-rebar ties `2.16.0`, fork contact records `2.21.0`,
  `g.embed` ties `2.22.0`, contact `cell` knob `2.23.0`,
  `/contact_planes` `2.24.0`, edge-edge fields `2.25.0`, reinforce
  `corot` `2.26.0`, per-case `/loads/sp/{case}` datasets `2.26.1`,
  tie `stiffness="auto"` sentinel columns `2.27.0`).

A reader at `X.Y` accepts only `X.Y.*` and `X.(Y-1).*`; anything
newer / older / different-major raises `SchemaVersionError`.

## Section cuts / sweeps — model.h5 persistence

`SectionCutDef` / `SectionSweepDef` persist under `/opensees/cuts/`
and `/opensees/sweeps/` (element_ids carry OpenSees tags, not FEM
eids — hence under `/opensees/`). They are stamped with the current bridge
`SCHEMA_VERSION` (see above). Three writer paths:

- in-shot — `apeSees.h5(path, cuts=[…], sweeps=[…])`;
- append — `cuts.persist_to_h5(path, …)` (deletes only supplied groups);
- primitive — `cuts._h5_io.write_cuts_into(f, …)` (raises if groups exist).

Persisted cuts are read back with `cuts.load_cuts_from_h5(path)`. The
`viewer(cuts=[…])` kwarg is **retired** (ADR 0098 §1) — a cut plane is
clip state on a view now (`results.session()` → `view.add_clip(normal,
offset=…)`, a Qt-era surface that is retiring; apeGmshViewer has its own clip planes, `viewer.md`). The h5 auto-load-as-view-clips contract is owed by ADR 0098
S6b, not wired yet.
<!-- verified: tests/opensees/h5/test_h5_apesees_cuts.py::test_apesees_h5_with_cuts_writes_groups, ::test_apesees_h5_bumps_schema_version_to_2_5_0 -->

## Emit / run / inspect

```python
ops.tcl("out/model.tcl", run=False)   # classic OpenSees deck (run=True subprocesses)
ops.py("out/model.py", run=False)     # openseespy script
ops.h5("out/model.h5")                # native: /opensees + neutral zone
ops.wipe()                            # close the live domain; flushes every recorder file
ops.run(wipe=True)                    # in-process openseespy (LiveOpsEmitter)
ops.analyze(steps=10, dt=0.01)        # drive the analysis chain (NON-staged only)
ops.eigen(...)                        # NON-staged only
```

`tcl` / `py` take `analyze_steps=` / `analyze_dt=` (append an
`analyze` line) and `split=` (ADR 0043 split emit); `tcl` also takes
`per_rank=` and `stream=` (below). These are
**separate statements** — not a fluent chain; each `tcl/py/h5/run`
calls `build()` internally. Post-emit inspection is broker-side
(`fem.inspect.summary()`, `fem.inspect.node_table()`) or via
`apeGmsh.opensees.emitter.h5_reader.open("model.h5")`.

**`run=True` returns a `RunReport`.** `ops.py(path, run=True)` and `ops.tcl(path, run=True)`
return a frozen `RunReport` (`returncode`, `log`, `elapsed_s`, `increments`, `solver_stats`);
`run=False` returns `None`. A failed run raises `RuntimeError`, and so does an aborted Tcl
deck: `OpenSees.exe` exits 0 after a Tcl `error`, so the deck's completion line is the proof.
`increments` is `None` when it cannot be established (`progress=False`, interleaved ranks).
`ops.wipe()` closes the live domain and flushes every recorder file, so a recorder file or an
`.mpco` is complete in the same script; it also closes the bridge's read session. Node and
Element recorders take `precision=<positive int>`, the significant digits written per value.

**`ops.results(path)` reads the deck run back (ADR 0115 D3, ADR 0131 D11).** Pass the path the
finished `py`/`tcl(run=True)` wrote; it returns a `Results`. One `recorder.Ladruno` is read with
`Results.from_ladruno`. One `recorder.MPCO` is converted to `<stem>.ladruno` beside the `.mpco`
and that file is read; it is never read with `Results.from_mpco`. The conversion needs the stage
kinds to be facts: declare `ops.stage(...)` blocks, or run the unstaged deck with
`analyze_steps=`, which writes `<file>.run.json` for the converter's checks. Otherwise the read
refuses by name, and it never replaces a `.ladruno` the converter did not write.
`recorder.declare(nodes=...)` and typed `recorder.Node` text records (`time_format="dt"`) are
read with `Results.from_recorders`. Every other record refuses the whole read, and so do a
staged or partitioned run with text records, two history recorders, and a history recorder
beside text ones.

**Per-rank Tcl decks — `ops.tcl(path, per_rank=True)` (ADR 0061).** For a
**partitioned** model, write the driver deck at `path` plus one guard-free
`ranks/rank<K>_<seq>.tcl` fragment per `if {[getPID]==K} {…}` block; the
driver `source`s each rank's fragment. Every MPI rank then parses only the
driver + its own fragments — `O(global + model/np)` instead of `O(model)` per
rank. Deck semantics are unchanged (layout-only). Requires `len(fem.partitions)
> 1`; otherwise it raises `ValueError`.

```python
ops.tcl("main.tcl", per_rank=True)   # → main.tcl + ranks/rank0_0.tcl, ranks/rank1_0.tcl, …
```

**Streaming emit — `ops.tcl(path, stream=True)` (ADR 0065 Tier 2, #777).**
Writes the deck through a live file sink instead of accumulating the full
line buffer, so **the deck text stops scaling with deck size** — the line
buffer becomes O(1). It does **not** make emit constant-memory overall: the
build-side Python object graph still scales with N. Measured on a 51 M-hex
partitioned model at ~1,200 B/hex of process RSS, which puts the ceiling near
50 M hexes on a 60 GB node; past it, that run was OOM-killed mid-emit. *Which*
structures own the growth is not settled — **ADR 0100** names the candidates
and gates the attribution on a measurement. Output is
**byte-identical** to the default mode, including under `per_rank=True`
(fragment files are live-routed as the emitter switches partitions, not
sliced post-hoc). Everything goes to `.tmp` siblings promoted atomically on
clean completion — a mid-emit exception never leaves a half-written deck
(the driver is promoted last, so no entry point exists until every sourced
fragment does).

```python
ops.tcl("main.tcl", stream=True, per_rank=True)   # constant deck-TEXT memory; build-side graph still scales with N (ADR 0100)
```

**Close the session before you emit a large model (ADR 0100).** The emit path
reads the `FEMData` snapshot and never calls Gmsh, so anything the kernel still
holds is pure overhead on the emit peak. Measured on a 51 M-hex partitioned
model: leaving the `with` block dropped RSS 31 → 18 GB *before* `build()`
started, because `gmsh.finalize()` returned ~13 GB. Take the snapshot inside
the block, emit outside it:

```python
with apeGmsh(model_name="big") as g:
    ...
    fem = g.mesh.queries.get_fem_data(dim=3)   # snapshot INSIDE the session

ops = apeSees(fem)                             # everything below runs with the
...                                            # Gmsh kernel already finalized
ops.tcl("model.tcl", per_rank=True, stream=True)
```

On a small model this is a style preference. Past a few million elements it is
the difference between fitting on the node and not.

## Which OpenSees runs — `OpenSeesTarget`

The bridge talks to **three** distinct runtimes — live in-process
openseespy (`run`/`analyze`/`eigen`), a Tcl binary (`tcl(run=True)`),
and an openseespy subprocess (`py(run=True)`). By default each resolves
from env vars + `PATH`, so you usually do nothing. To pin them
explicitly, pass one `OpenSeesTarget` on construction:

```python
from apeGmsh.opensees import apeSees, OpenSeesTarget   # verified: tests/opensees/unit/test_opensees_target.py

fork = OpenSeesTarget(
    binary="C:/Program Files/Ladruno/OpenSees/bin/OpenSees.exe",  # ops.tcl(run=True)
    python="C:/Users/nmora/venv/opensees_venv/Scripts/python.exe",# ops.py(run=True)
    require_fork=True,   # assert the LIVE build is the Ladruno fork
)
ops = apeSees(fem, opensees=fork)
ops.opensees                 # → the bound OpenSeesTarget, or None
```

All three fields are optional. Resolution precedence (consistent for
both subprocess paths):

| Path | precedence |
|---|---|
| `tcl(run=True)` | `bin=` arg → `target.binary` → `$OPENSEES_BIN` → `which("OpenSees")` |
| `py(run=True)` | `python=` arg → `target.python` → `$OPENSEES_VENV` → `which("python")` → `sys.executable` |

`ops.py(..., python=...)` mirrors the existing `ops.tcl(..., bin=...)`
per-call override.

**`binary` / `python` are inert for the LIVE path** — you cannot swap
`import openseespy` under a running interpreter, so for live fork
features you still launch your script *under the fork's venv*. The only
live-relevant field is `require_fork`: it turns "fork expected" into a
loud, early failure at `run()` / `analyze()` / `eigen()` instead of a
cryptic one three primitives deep.

```python
ops = apeSees(fem, opensees=OpenSeesTarget(require_fork=True))
ops.element.BezierTet10(pg="Body", material=m)
ops.run()
# RuntimeError: OpenSeesTarget(require_fork=True) but the in-process
# openseespy build does not look like the Ladruno fork ...
```

**`mode="stock"` refuses what stock gets wrong.** `OpenSeesTarget(mode="stock")`
says the decks are for stock OpenSees: `ops.tcl` / `ops.py` then raise
`BridgeError`, with no file written, for `TenNodeTetrahedron` (6x too soft on
stock 3.7.0 to 3.8.0, every stock build refused; mesh tet4 or hexahedra) and for every fork-only integrator (stock
openseespy warns and solves with another one; `OpenSees.exe` stops). With any other target the deck is written and
checks for the fork at its start (a streamed deck checks a fork-only integrator
just before its `integrator` line), so on a stock binary it stops with that same
message.

**A target is not a fork switch.** Pointing `binary=` at the fork build
does *not* tell apeGmsh the build has `BezierTet10` — fork-only features
stay gated by capability detection at the point of use. To branch on it
yourself, probe the **live** build:

```python
caps = ops.capabilities()
# OpenSeesCapabilities(source='live', has_fork=True, has_profiler=True, version='3.8.0')
if caps.has_fork:
    ops.element.BezierTet10(pg="Body", material=m)
else:
    ops.element.FourNodeTetrahedron(pg="Body", material=m)
```

`has_fork` is the backend resolver's verdict (`get_backend_name() ==
"ladruno-fork"`, the fork-only `criticalTimeStep` command), the same test
the live emitter gates fork-only verbs on; `has_profiler` reports the
`profiler` command itself. `capabilities()` introspects the **live** runtime
only — the subprocess paths bind their own interpreter / binary.

## Remote SLURM runs — `ops.run_remote` + `apeGmsh.hpc` (ADR 0060)

Emit the deck into a job dir, push it to a cluster over SSH, `sbatch` it, and
(optionally) block until it finishes — one call:

```python
job = ops.run_remote(                # verified: src/apeGmsh/opensees/apesees.py:6091
    "./run/tunnel-v3",              # job dir (created if missing; deck emitted here)
    cluster="esmeralda",           # name in ~/.apegmsh/clusters.toml, OR a Cluster object
    np=64, name="tunnel-v3",
    analyze_steps=6000, analyze_dt=0.002,
    wait=True, timeout=7200.0,     # block on the job; logs + results always fetched back
)                                  # raises HPCError (with stderr tail) if status != COMPLETED
```

Lower-level primitives (`from apeGmsh.hpc import Cluster, Job, JobStatus`):

```python
cluster = Cluster.load("esmeralda")           # reads ~/.apegmsh/clusters.toml [esmeralda]
ops.tcl("./run/main.tcl", analyze_steps=6000, analyze_dt=0.002)
job = cluster.submit("./run", np=64, name="tunnel-v3", deck="main.tcl")  # returns immediately
job.status()                                  # JobStatus.{PENDING,RUNNING,COMPLETED,FAILED,CANCELLED,UNKNOWN}
job.tail(30, stream="out")                    # last n lines of stdout ("out") / stderr ("err")
job.wait(poll=15.0, timeout=7200)             # block to terminal state (TimeoutError if exceeded)
job.fetch()                                   # pull the remote dir back to local_dir
job = Job.load("./run")                       # rehydrate from the .apegmsh_job.json sidecar later
```

Two-layer config (apeGmsh never touches credentials): `~/.ssh/config` owns the
SSH connection (host / user / key / `BatchMode`); `~/.apegmsh/clusters.toml`
owns cluster facts (`remote_root`, `slurm_bin`, `partition`, `opensees_bin`,
`launcher`, `env`). The sbatch script is rendered **locally** before push (LF +
UTF-8 — CRLF breaks the remote shebang) and sits next to the deck for
inspection / replay. Set `slurm_bin` when SLURM is only on the login-shell PATH
(a non-interactive `ssh host cmd` does not source `/etc/profile`); job
completion is read from an `.exit_code` sentinel when `sacct` is broken. The
default launcher is `srun --cpu-bind=cores --mpi=pmix_v3 {binary} {deck}`
(override per cluster). Run-verified end-to-end on the Esmeralda cluster.

## Canonical skeleton

```python
from apeGmsh import apeGmsh
from apeGmsh.opensees import apeSees

with apeGmsh(model_name="solid") as g:
    box = g.model.geometry.add_box(0, 0, 0, 10, 5, 2, label="body")
    g.physical.add_volume("body", name="Body")
    g.physical.add_surface([1], name="Base")
    g.mesh.sizing.set_global_size(0.5)
    g.mesh.generation.generate(dim=3)
    g.mesh.partitioning.renumber(dim=3, method="rcm", base=1)
    fem = g.mesh.queries.get_fem_data(dim=3)

ops = apeSees(fem)
ops.model(ndm=3, ndf=3)
conc = ops.nDMaterial.ElasticIsotropic(E=30e9, nu=0.2, rho=2400)
ops.element.FourNodeTetrahedron(
    pg="Body", material=conc, body_force=(0.0, 0.0, -9.81 * 2400),
)
ops.fix(pg="Base", dofs=(1, 1, 1))
with ops.pattern.Plain(series=ops.timeSeries.Linear()) as p:
    p.load(pg="Tip", forces=(0.0, 0.0, -5e4))
ops.tcl("out/model.tcl")
ops.py("out/model.py")
```

## When things go wrong

- **`apeSees.model(...) must be called before ...`** — call
  `ops.model(ndm=, ndf=)` first.
- **Masses / fixities missing from the deck** — these are NOT
  auto-emitted; re-declare them on `ops` (`ops.fix` / `ops.mass`).
- **Loads missing from the deck** — `g.loads.*` are **opt-in** (ADR
  0051): import the case with `p.from_model(case)` inside a pattern (or
  author `p.load`). The bridge applies only what a pattern imports and
  does NOT warn about un-imported geometry cases — if a load is missing,
  you didn't import its case. (A typo'd case name is loud since Aug
  2026: an import matching zero records raises `BridgeError` at emit.)
  MP constraints, by contrast, *do*
  auto-emit.
- **`BridgeError: cannot mix a global ops.pattern.* with stages`** —
  a staged model must keep every pattern stage-scoped
  (`s.pattern(series=...)`); don't register a global `ops.pattern.Plain`
  (or `ops.imposed_displacement`, which builds one) alongside
  `ops.stage(...)`. The staged prescribed-motion verb is
  `s.imposed_path(node=, ratios=(r1..r6), series=)` — one `sp` per
  NON-ZERO ratio (zeros are skipped, since a prescribed zero is a
  fixity), positional from DOF 1 so the rotations 4..6 are reachable,
  inside a stage-scoped `Plain` it returns for further `p.load` /
  `p.sp` rows. `ops.imposed_displacement` stays the non-staged,
  translations-only path.
  <!-- verified: tests/opensees/unit/test_stage_imposed_path.py -->

- **Ambiguous `pg=`** — same name at multiple dimensions. Keep PG
  names dimension-unique.
- **`len(dofs) != ndf`** — `ops.fix` needs a mask no longer than the node
  `ndf`; a `mass`/`load` vector must EQUAL it (ADR 0049 G3).
- **`BridgeError` about an element class "not in the capability registry"** —
  per-node `ndf` is inferred from element classes; an unregistered element
  can't be inferred. **`BridgeError: ops.ndf … not a decoupled node`** — `ops.ndf`
  only sizes element-less `g.decouple_node` nodes; mesh-node ndf is inferred.
- **`NotImplementedError` on `ops.analyze()`/`ops.eigen()`** — the
  model has stages; drive it via `ops.tcl(path, run=True)` instead.
