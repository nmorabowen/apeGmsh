# Loads & masses

This page explains how the loads, prescribed displacements, and masses you
declare against *names* become the per-node numbers a solver actually
consumes — the declare-then-resolve pipeline, why loads resolve by default to
nodal records, the split between geometry-side *cases* and bridge-side
*patterns*, and where mass differs from weight.

## Declare, then resolve

Loads follow the declare-then-resolve timing from
[the mental model](mental-model.md), and it is worth spelling out what the
two stages actually do. When you call a load verb, nothing is computed. The
call records a small definition object — *"apply −3 kN/m² to the surfaces
named `slabs`"* — holding the target name, the magnitudes, and the active
load case. It can't compute anything: the nodes it will eventually act on
don't exist yet, because the mesh doesn't. Resolution happens inside
`get_fem_data(...)`, where every definition is matched against the real
mesh and turned into per-node force records on the snapshot,
`fem.nodes.loads`.

This ordering is what makes a load script durable. You can refine the mesh,
swap a part, or rebuild the geometry, and the same declarations re-resolve
against whatever mesh exists now — which is also why load targets are
names (labels, physical groups, part labels, mesh selections), never raw
Gmsh tags. Point loads read a mesh selection; line, surface and body loads do
not, whether it is a node set or an element set, and refuse it by name. Give
those a physical group, a label or a part.

A target means the same after `g.mesh.partitioning.partition()` as before it:
the load goes to the nodes and elements of the target, and lines and points
embedded in a face belong to that face. Only the direction of a normal load can
change, in [two cases](../api/loads.md#target-identification). A target that
has no mesh to take the load raises an error; it does not give a zero load.

A typo in a target name doesn't wait until resolution to bite:
targets are validated when `g.mesh.generation.generate(...)` runs, before
any expensive mesh work.

The verbs are indexed by the dimension of what they act on, so the API
reads like the load itself:

```python
g.loads.point.force / .moment / .force_closest / .moment_closest
g.loads.line(...)          # distributed force per unit length
g.loads.surface.pressure / .traction / .shear / .force_resultant_center_mass
g.loads.volume(...)        # generic body force per unit volume
g.loads.gravity(...)       # self-weight: rho * g on a volume
```

A point load gives every node of its target the *same* force — so aim it
at a single-node target, or use `point.force_closest(xyz, ...)` to snap a
coordinate to the nearest mesh node
([how-to](../how-to/point-load.md)). A surface `pressure` is a scalar
acting perpendicular to each face, so it follows a sloped or curved
surface without you resolving components; `traction` is a vector applied
identically on every face regardless of orientation
([how-to](../how-to/face-pressure.md)). And when you need a resultant
force or moment on a solid face with no structural node to hang it on,
`surface.force_resultant_center_mass` splits the force equally across the
face nodes and converts the moment into a statically exact,
minimum-norm set of nodal forces about the face centroid.

## Everything becomes nodal

Resolution has one job: turn a distributed intent into equivalent nodal
forces. The default strategy is **tributary** — each node gets its
geometric share of the total. A uniform line load `q` on an edge of length
`L` puts `q·L/2` on each end node; a pressure `p` on a triangular face of
area `A` puts `p·A/3` on each corner. It is exact for uniform loads on
linear elements and, crucially, it is *checkable*: sum the resolved forces
and you should recover `p·A` or `ρ·g·V` by hand. The alternative,
`reduction="consistent"`, integrates the load against the element shape
functions instead. For undistorted linear elements the two coincide;
consistent earns its keep on quadratic elements, where mid-side nodes need
the correct weighting. Rule of thumb: tributary unless your elements are higher-order
and the answer depends on it.

Which shape functions, though? That question has two answers, and picking
the wrong one is silent. A consistent reduction integrates against the
**Lagrange** functions of the gmsh element by default — right when the
target element's DOFs are nodal values (`TenNodeTetrahedron`,
`SixNodeTri`). The Ladruno fork's Bézier elements (`BezierTet10`,
`BezierTri6`) read the same connectivity as Bernstein **control values**,
and the Lagrange vector applied to control values is a strongly
oscillatory traction: on straight-sided elements the resultant stays exact,
but locally it spikes
hard enough to drive near-surface Gauss points of a pressure-sensitive
material into apex or tension. Pass `basis="bernstein"` on the field-load
verbs when you are loading a Bézier region, and a uniform pressure lands
as equal `q·A/6` loads on all six face control points instead of
`0 / q·A/3`:

```python
g.loads.surface.pressure(
    "Footing", magnitude=q, reduction="consistent", basis="bernstein",
)
```

Gravity and `g.loads.volume` follow the same rule. The default tributary
split gives every node of an element the same share, mid-side nodes
included. `reduction="consistent"` integrates the body force against the
Lagrange functions on the element's own geometry: a straight `tet10` takes
−1/20 of its weight at each corner and +1/5 at each mid-edge node, and
`hex20` and `quad8` corners are negative too. A Bézier region either keeps
the tributary split, which already *is* its consistent vector on straight
elements, or passes `basis="bernstein"`, which gives the same numbers. If
you forget the basis, the bridge warns at `build()`
(`WarnLoadBasisMismatch`) when an imported case's loads land on an element
family whose basis disagrees. See ADR 0091.

Nodal records are the default: every solver understands "apply this force
to this node". The cost is that nodal lumping of a beam's span load drops
the fixed-end moments that OpenSees' own `beamUniform` carries. If that
moment distribution matters to your answer, refine the beam into more
elements, or pass `target_form="element"`, which gives each beam element a
`beamUniform` of its own.

In that form a line load can also cover part of the line
(`span=(0.25, 0.75)`) or vary along it (`magnitude=(q_start, q_end)`). Both
are measured along the line, from its first point to its last one, so the
load does not change with the mesh. When lines of the target touch, say what
the load is measured along: `along="each"` line, or the `"chain"` that they
form. See [the load API](../api/loads.md#part-of-a-line-and-ramps).

## Cases on the geometry, patterns on the bridge

Load declarations group into named **cases**:

```python
with g.loads.case("dead"):
    g.loads.gravity("concrete", g=(0, 0, -9.81), density=2400)
    g.loads.line("beams", magnitude=-2e3, direction="z")

with g.loads.case("live"):
    g.loads.surface.pressure("slabs", 3.0e3)
```

A positive pressure pushes into the face. On solid slabs that is downwards on
the top face. On shell slabs the sign follows the normal of the elements: with
normals up, a positive pressure acts downwards.

A case is a grouping label and nothing more. It has no time series, no
analysis stage, no temporal meaning — those are properties of an OpenSees
*pattern*, and a pattern is an analysis-time decision the geometry has no
business making. The same `"dead"` case can ramp linearly in one deck and
be held constant in another; the declaration doesn't change.

The consequence is that loads are **opt-in** at the bridge. Nothing you
declare on `g.loads` reaches the OpenSees deck by itself; a bridge pattern
must *import* the case:

```python
with ops.pattern.Plain(series=ops.timeSeries.Linear()) as p:
    p.from_model("dead")
    p.from_model("live")
```

`from_model(case)` replays every resolved record tagged with that case as
a `load` (or `sp`) line inside the pattern, scaled by the pattern's time
series, and mixes freely with ad-hoc `p.load(...)` calls. The deck is
authoritative: the bridge applies exactly the cases you import, no audit
of what the geometry declared. A case you don't import is simply not
applied — which also means there is no double-count trap, because nothing
is ever applied twice behind your back. The one thing the bridge *does*
check is the import itself: a `from_model(case)` that matches zero records
anywhere in the model raises at emit (a typo'd case name used to import
nothing, silently); pass `allow_empty=True` for a deliberately empty case. One geometry, many decks — a
gravity-only deck, a gravity-plus-lateral deck — is the intended workflow,
not an error.

## Gravity

Self-weight is common enough to get its own verb. Instead of computing
`ρ·g` into a body-force vector yourself, you write the physics:

```python
g.loads.gravity("concrete_columns", density=2400)   # g defaults to (0, 0, -9.81)
```

Two things about it are easy to trip on. First, gravity targets are
**volumes**, or the surfaces of a plane model, where the load is per unit
area. Aimed at a curve it raises an error. For a shell, include the thickness
in `density`. Second, both `g` and `density` are
unit-sensitive: a kg-mm-s model wants `g=(0, 0, -9810)`, and a density in
g/cm³ instead of kg/m³ is a silent factor-of-a-thousand error. The cheap
insurance against both is the same sanity check tributary reduction makes
possible — after `get_fem_data`, sum `force_xyz` over the case and compare
against `ρ·g·V` by hand. The full recipe, including the checks, is in
[Apply gravity](../how-to/gravity.md). Any body force that *isn't*
gravity — centrifugal, magnetic, a thermal driving force recast as a body
load — goes through `g.loads.volume(...)`, which takes the full
force-per-volume vector with no density term.

## Prescribed displacements

Prescribed motion is force-free loading, and it lives on its own
composite, `g.displacements` — deliberately separate from both `g.loads`
(which owns forces) and `g.constraints.bc` (which owns permanent
homogeneous fixes). The ownership rule: if a support is fixed at zero
forever, declare it through `g.constraints.bc`; if a value is imposed —
a settlement, a pushover displacement, anything nonzero or time-varying —
it belongs here. A zero authored through `g.displacements` is allowed,
but it is a pattern-bound *hold* you chose explicitly, not an alias for a
fix.

```python
# Prescribed translation at a face centroid, mapped rigidly to its nodes
g.displacements.surface(pg="base_face", dofs=[1, 1, 1], disp_xyz=(0.01, 0, 0))

# The same value applied verbatim at every node of the target
g.displacements.point("col_base", dofs=[0, 0, 1], values=[0, 0, -0.02])
```

The `surface` verb treats the face as rigid: each node receives
`u_i = disp_xyz + rot_xyz × r_i`, where `r_i` runs from the face centroid
to the node, so you can prescribe a rotation of a whole face in one call.
The `point` verb skips the mapping and writes the values directly.
Prescribed displacements group into cases exactly like loads and ride the
same opt-in import — `from_model(case)` emits them as `sp` lines inside
the pattern, scaled by its series. Homogeneous fixes are never imported
that way; they are model-level and emit through `ops.fix(...)`, or all at
once through `ops.fix_from_model()`.

## Masses

Masses are declared like loads — same dimension-indexed verbs, same
name-based targets, same resolve-at-`get_fem_data` timing — but they are
not loads, and the differences are the concept. There are no cases: mass
is intrinsic to the model, not something you switch between scenarios.
Definitions that overlap simply accumulate per node, so each part can
declare its own mass without double-counting at shared boundaries.

```python
g.masses.volume("Slab", density=2400)          # solid: rho per unit volume
g.masses.surface("Slab", areal_density=200)    # non-structural finishes, per m^2
g.masses.line("Cladding", linear_density=120.0)
g.masses.point("tip_node", mass=500.0, rotational=(10.0, 10.0, 50.0))
```

Mesh selections follow the same rule as for loads. `g.masses.point` reads one,
and puts its whole mass at every node. The line, surface and volume verbs do
not, whether it is a node set or an element set, and refuse it by name: give
those a physical group, a label or a part.

Resolution mirrors the loads pipeline with mass in place of force. The
default reduction is `"lumped"` — each element's mass splits equally
among its nodes, giving the diagonal mass matrix explicit dynamics
requires and a total you can verify by hand — with `"consistent"`
available for the same higher-order reasons as loads. Every resolved
record carries a full six-component vector `(mx, my, mz, Ixx, Iyy, Izz)`;
the bridge slices it to the model's DOF count at emit time, so the same
snapshot serves a 3-DOF solid and a 6-DOF frame. The one number to always
check is `fem.nodes.masses.total_mass()` against a hand calculation — a
density unit mistake shows up there instantly.

On the bridge, masses follow the model-definition side of the split, not
the load-case side: they emit through an explicit `ops.mass(...)`, or in
one stroke with `ops.mass_from_model()`, which streams every resolved
nodal mass from the snapshot into the deck. Unlike an unimported load
case, masses the deck never restates are flagged at emit, so a massless
eigen run cannot pass unnoticed. And keep mass and weight
distinct in your head, because the library does: `g.masses` populates the
mass matrix (dynamics, eigenvalues), `g.loads.gravity` applies a force
(statics). A dynamic model under gravity legitimately declares both from
the same density — that is the physics, not a double count.

---

*Next: [The FEM broker](fem-broker.md).*
