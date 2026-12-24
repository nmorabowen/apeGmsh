# Constraints — `g.constraints`

Solver-agnostic kinematic-constraint engine. Constraints are
**declared on geometry** (part labels, optional entity scopes) and
**resolved on the mesh** by [`g.mesh.queries.get_fem_data`][apeGmsh.mesh._mesh_queries._Queries.get_fem_data].

## Two-stage pipeline

Stage 1 — **declare** before meshing. The factory methods on
`g.constraints` (`equal_dof`, `rigid_link`, `tie`, …) store
[`ConstraintDef`][apeGmsh._kernel.defs.constraints.ConstraintDef]
dataclasses describing intent at the geometry level. These
definitions carry no node tags and survive remeshing.

Stage 2 — **resolve** after meshing.
[`ConstraintResolver`][apeGmsh._kernel.resolvers._constraint_resolver._resolver.ConstraintResolver]
walks the def list and produces concrete
[`ConstraintRecord`][apeGmsh._kernel.records._constraints.ConstraintRecord]
objects (actual node tags, weights, offset vectors). Records land on
the FEM broker:

| Record family             | Lives on                       |
| ------------------------- | ------------------------------ |
| `NodePairRecord`          | `fem.nodes.constraints`        |
| `NodeGroupRecord`         | `fem.nodes.constraints`        |
| `NodeToSurfaceRecord`     | `fem.nodes.constraints`        |
| `InterpolationRecord`     | `fem.elements.constraints`     |
| `SurfaceCouplingRecord`   | `fem.elements.constraints`     |

## Constraint taxonomy

Seven tiers, ordered by topology:

| Tier         | Methods                                                                                                   | Record family               |
| ------------ | --------------------------------------------------------------------------------------------------------- | --------------------------- |
| 1 — Pair     | [`equal_dof`](#tier-1-node-to-node), [`periodic`](#tier-1-node-to-node), [`rigid_link`](#tier-1-node-to-node), [`penalty`](#tier-1-node-to-node) | `NodePairRecord`            |
| 2 — Group    | [`rigid_diaphragm`](#tier-2-node-to-group), [`rigid_body`](#tier-2-node-to-group), [`kinematic_coupling`](#tier-2-node-to-group) | `NodeGroupRecord`           |
| 2b — Mixed   | [`node_to_surface`](#tier-2b-mixed-dof), [`node_to_surface_spring`](#tier-2b-mixed-dof)                   | `NodeToSurfaceRecord`       |
| 3 — Surface  | [`tie`](#tier-3-node-to-surface), [`distributing_coupling`](#tier-3-node-to-surface), [`embedded`](#tier-3-node-to-surface) | `InterpolationRecord`       |
| 4 — Contact  | [`tied_contact`](#tier-4-surface-to-surface)                                                              | `SurfaceCouplingRecord`     |
| 5 — Fork     | [`contact`](#tier-5-fork-contact), [`contact_plane`](#tier-5-fork-contact), `mortar` (deprecated alias for `contact(formulation="mortar", tie=True)`) | `ContactRecord`, `ContactPlaneRecord` |
| 6 — Interface | [`interface`](#tier-6-interface-springs)                                                                 | `InterfaceRecord`           |

Tiers 1 to 4 ultimately express the linear MPC equation
`u_slave = C · u_master`, and differ in **how** `C` is built:
node co-location (Tier 1), kinematic transformation around a master
point (Tier 2), shape-function interpolation (Tier 3), or numerical
integration on the interface (Tier 4). A labelled `g.decouple_node` (or
its handle) is a valid RBE2/RBE3 `master_label` so BCs land on an
`ndf=6` work point. Tiers 5 and 6 are not
equations at all — they resolve onto their own additive side-lists
(`fem.elements.contacts`, `fem.elements.interfaces`) and emit
*elements*, which is how they can carry a force that drops to zero.

## Target identification

Most methods identify their master and slave sides by **part label**
(a key of `g.parts._instances`). `_add_def` validates both labels
against the registry and raises `KeyError` on a typo.

Optional `master_entities` / `slave_entities` arguments (lists of
`(dim, tag)`) narrow the search to a subset of the part's entities —
useful when a part has many surfaces and only one is the interface.

**Exceptions** to the part-label scheme:

* [`node_to_surface`](#tier-2b-mixed-dof) and
  [`node_to_surface_spring`](#tier-2b-mixed-dof) take **bare tags**
  instead — the master is a Gmsh point entity (`dim=0`) and the slave
  is one or more surface entities (`dim=2`).
* [`embedded`](#tier-3-node-to-surface) uses `host_label` /
  `embedded_label` to mirror Abaqus's vocabulary; the lookup logic
  otherwise matches the part-label scheme.

## Worked example

```python
from apeGmsh import apeGmsh

with apeGmsh(model_name="frame") as g:
    # ... geometry + Parts already imported ...

    # Tier 1 — co-located nodes share x/y/z
    g.constraints.equal_dof("col", "beam", dofs=[1, 2, 3])

    # Tier 2 — slab nodes follow a centre-of-mass node (master first).
    # The master is in no element: fix its uz, rx, ry on the bridge,
    # ops.fix(pg="slab_master", dofs=(0, 0, 1, 1, 1, 0)), or the build
    # warns (DetachedDiaphragmMasterWarning, #1333).
    g.constraints.rigid_diaphragm(
        "slab_master", "slab",
        master_point=(2.5, 2.5, 3.0),
        plane_normal=(0, 0, 1),
    )

    # Tier 3 — non-matching shell-to-solid interface
    g.constraints.tie(
        "shell_floor", "solid_column",
        master_entities=[(2, 17)],
        slave_entities=[(2, 41)],
        tolerance=5.0,
    )

    g.mesh.generation.generate(dim=3)
    fem = g.mesh.queries.get_fem_data(dim=3)

    # Grouped emission — accumulates rigid_beam / rigid_diaphragm /
    # node_to_surface phantom links by master node.
    for master, slaves in fem.nodes.constraints.rigid_link_groups():
        for slave in slaves:
            ops.rigidLink("beam", master, slave)
```

## Composite

::: apeGmsh.core.ConstraintsComposite.ConstraintsComposite
    options:
      inherited_members: true
      members_order: source
      show_bases: false
      heading_level: 3

## Base class

All Stage-1 definitions inherit from
[`ConstraintDef`][apeGmsh._kernel.defs.constraints.ConstraintDef] —
a thin dataclass carrying `kind`, `master_label`, `slave_label`, and
an optional friendly `name`. Subclasses add their kind-specific
parameters.

::: apeGmsh._kernel.defs.constraints.ConstraintDef
    options:
      heading_level: 3

## Tier 1 — Node-to-Node

Pairwise constraints between **co-located** nodes. The resolver
matches master-side nodes against slave-side nodes within
`tolerance` and emits one `NodePairRecord` per match. `periodic`
builds the same `EqualDOFDef` with `axis` set: it pairs two opposite
sides by their coordinates off that axis, and every node must pair.

::: apeGmsh._kernel.defs.constraints.EqualDOFDef
    options:
      heading_level: 3

::: apeGmsh._kernel.defs.constraints.RigidLinkDef
    options:
      heading_level: 3

::: apeGmsh._kernel.defs.constraints.PenaltyDef
    options:
      heading_level: 3

## Tier 2 — Node-to-Group

One master node drives many slave nodes through a kinematic
transformation about a master point. Use these for floor diaphragms,
lumped rigid bodies, or any cluster sharing a chosen DOF subset.

::: apeGmsh._kernel.defs.constraints.RigidDiaphragmDef
    options:
      heading_level: 3

::: apeGmsh._kernel.defs.constraints.RigidBodyDef
    options:
      heading_level: 3

::: apeGmsh._kernel.defs.constraints.KinematicCouplingDef
    options:
      heading_level: 3

## Tier 2b — Mixed-DOF

A 6-DOF master node coupled to 3-DOF slave nodes (typically a beam
end framing into a solid face). The resolver duplicates each slave
to a 6-DOF phantom node so that rotational kinematics can propagate
through a rigid arm before being equal-DOF-coupled to the original
3-DOF slave.

Two variants:

* [`NodeToSurfaceDef`][apeGmsh._kernel.defs.constraints.NodeToSurfaceDef]
  emits the master → phantom link as a kinematic
  `rigidLink('beam', …)` constraint. Cheap and exact.
* [`NodeToSurfaceSpringDef`][apeGmsh._kernel.defs.constraints.NodeToSurfaceSpringDef]
  emits it as a stiff `elasticBeamColumn` element. Use this when the
  master has free rotational DOFs that receive direct moment loading
  — the constraint variant can produce an ill-conditioned reduced
  stiffness matrix in that case.

::: apeGmsh._kernel.defs.constraints.NodeToSurfaceDef
    options:
      heading_level: 3

::: apeGmsh._kernel.defs.constraints.NodeToSurfaceSpringDef
    options:
      heading_level: 3

## Tier 3 — Node-to-Surface

A slave node is constrained to the displacement field of a master
surface or volume through shape-function interpolation. Handles
non-matching meshes, distributed loads, and embedded reinforcement.

### Embedded — host mesh compatibility

`g.constraints.embedded(host_label, embedded_label, ...)` accepts any
standard structural mesh on the host side. The collector decomposes
non-simplex and higher-order hosts into linear sub-tris / sub-tets
using corner nodes only, then dispatches to the existing C++
`ASDEmbeddedNodeElement` (which accepts 3- or 4-node retained sets).

A node embedded in a face that is not horizontal gets a fourth retained
node, a corner of the solid behind the face, because the element's
three-node form uses wrong weights there. A shell host has no such
corner: the build stops and names the constraint. Set `rotational=True`
if the embedded nodes have 6 DOFs: that form is right without a solid.
Otherwise use `g.constraints.tie(..., enforce="equation")`, which ties
translations only. Between shells,
`rotational=True` softens once the host elements are smaller than the shell
thickness ([Constraints guide](../concepts/constraints.md)).

| Gmsh etype       | Code  | Host-side decomposition                                  |
| ---------------- | ----- | -------------------------------------------------------- |
| tri3 (CST)       | 2     | identity (1 tri per host)                                |
| tet4             | 4     | identity (1 tet per host)                                |
| quad4            | 3     | 2 tris via (0,2) diagonal split                          |
| hex8             | 5     | 6 right-handed Kuhn tets (shared main diagonal)          |
| prism6           | 6     | 3 tets                                                   |
| pyramid5         | 7     | 2 tets                                                   |
| tri6 (LST)       | 9     | corners only → 1 tri (midsides discarded)                |
| tet10            | 11    | corners only → 1 tet                                     |
| pyramid13        | 14    | corners only → 2 tets                                    |
| quad8 / quad9    | 16/10 | corners only → 2 tris                                    |
| hex20            | 17    | corners only → 6 Kuhn tets                               |
| prism15          | 18    | corners only → 3 tets                                    |

Sub-element rows are **virtual** — they do not correspond to elements
in the gmsh mesh. They exist purely as a coupling-layer fabrication
so the linear-shape-function coupling of `ASDEmbeddedNodeElement`
works against any supported host topology.

#### The linear-coupling contract (`host_coupling="linear"`)

The embedded coupling is always **linear** over 3 or 4 corner nodes,
regardless of the host's native interpolation order. An LST plate's
quadratic curvature, a hex8's bilinear twist mode, a quad9's
biquadratic field — none are seen by the embedded node. The embed
sees only the linear corner-to-corner stretch of whichever sub-tri /
sub-tet contains it.

`EmbeddedDef.host_coupling` is a reserved keyword that pins this
behaviour. Only `"linear"` is currently accepted. The keyword is
reserved (not just documented) so a future `"trilinear"` /
`"biquadratic"` option — which would require a new OpenSees element
class supporting N-node retained sets — can land without breaking
existing models.

#### Warning on midside-bearing hosts

The first time the collector decomposes a host that carries midside
nodes (tri6, tet10, quad8, quad9, hex20, prism15, pyramid13), one
`UserWarning` fires per `(etype, entity)` pointing at the
linear-coupling consequence. Acknowledge by setting
`host_coupling="linear"` explicitly on the `embedded(...)` call.

If you chose LST / quad8 / hex20 specifically for curvature fidelity,
the embed will not give it to you — either accept the linear coupling
or wait for the `HostProjector` work (deferred; see ADR 0036).

#### Per-hex coupling asymmetry

Two embedded nodes inside the same hex8 may couple to **different**
4-corner subsets depending on which of the 6 Kuhn sub-tets contains
each one. This is geometrically correct under linear coupling but
can surprise readers of the resolved records. The Kuhn decomposition
is symmetric (orientation-independent across adjacent hexes), so
there is no neighbour-hex-dependence in the choice.

#### Mixed-dim host fail-loud

A host part / physical group that combines 2D entities (shell, quad
plate) and 3D entities (brick, tet volume) raises at collection
time. The linear coupling cannot pick between sub-tris and sub-tets
deterministically (kNN centroid search would dispatch based on
opaque proximity, which is opaque physics). Split the host into two
separate `g.constraints.embedded(...)` calls — one for the 2D part,
one for the 3D part.

#### Off-host fail-loud

An embedded node that falls outside every host sub-element by more
than `tolerance` (default `0.0`, strictly inside, on the factory,
`EmbeddedDef` and `Assembly.embedded` alike) raises naming the
offending slave node and its barycentric excess. Either fix the
geometry / mesh so the embed lies inside the host, or widen
`tolerance=` explicitly if extrapolation is intentional.

See [ADR 0036](https://github.com/nmorabowen/apeGmsh/blob/main/architecture/decisions/0036-embedded-host-decomposition.md)
for the full decision record (Kuhn-table orientation invariants,
alternatives rejected, `HostProjector` RFC deferral).

#### Example — rebar in hex-meshed concrete

```python
from apeGmsh import apeGmsh

with apeGmsh(model_name="rc_block") as g:
    # ... CAD import, parts, etc. ...

    # Hex-meshed concrete host, line-meshed rebar curve
    g.constraints.embedded(
        host_label="concrete_block_hex",
        embedded_label="rebar_curve",
        stiffness=1.0e8,        # STKO-parity penalty (ADR 0035)
        # host_coupling="linear" is the default; setting it
        # explicitly acknowledges the linear-coupling contract
        # if your host carries midside nodes.
    )

    g.mesh.generation.generate(dim=3)
    fem = g.mesh.queries.get_fem_data(dim=3)
    # Embedded records land on fem.elements.constraints as
    # InterpolationRecord; each rebar node couples to 4 of the
    # 8 corners of the hex that contains it (one of 6 Kuhn
    # sub-tets — see the per-hex asymmetry note above).
```

::: apeGmsh._kernel.defs.constraints.TieDef
    options:
      heading_level: 3

::: apeGmsh._kernel.defs.constraints.DistributingCouplingDef
    options:
      heading_level: 3

::: apeGmsh._kernel.defs.constraints.EmbeddedDef
    options:
      heading_level: 3

## Tier 4 — Surface-to-Surface

Bidirectional surface couplings. Use these when neither side can be
clearly picked as finer than the other and you want a symmetric
treatment.

::: apeGmsh._kernel.defs.constraints.TiedContactDef
    options:
      heading_level: 3

## Tier 5 — Fork contact

Every tier above is a permanent bond, active from the first step.
`g.constraints.contact(master, slave, ...)` is the one that can open,
close, slide and carry friction — a real contact interaction rather
than a kinematic constraint, emitted through the Ladruno fork's
contact subsystem. `"nts"` is node-to-segment penalty; `"mortar"` is
segment-to-segment augmented Lagrange, the accuracy lane for
non-matching interfaces.

`g.constraints.contact_plane(slave, ...)` is the same idea with no
master mesh at all: the slave meets a fixed infinite rigid plane.

Both resolve **additively** onto `fem.elements.contacts` /
`fem.elements.contact_planes` rather than the MP-constraint channels,
both are serial-only, and both need a live gmsh session — declaring one
on a `from_h5` or composed session raises. The deck emits on any build
but runs only on the fork. Contact has no recorder channel, so results
come back through the live queries described in
[the constraints concept page](../concepts/constraints.md#contact).

::: apeGmsh._kernel.defs.constraints.ContactDef
    options:
      heading_level: 3

::: apeGmsh._kernel.defs.constraints.ContactPlaneDef
    options:
      heading_level: 3

## Tier 6 — Interface springs

Every tier above is a bond: the slave follows the master in tension
as in compression, for as long as the analysis runs.
`g.constraints.interface(master, slave, ...)` is the one that can let
go. It emits one `zeroLength` per coincident node pair between a 2D
continuum boundary and a node-for-node coincident wire, with a
**unilateral** normal law (compression only, separation free) and a
**strength-capped** tangential law (elastic until the bond shear
`tau_b` is reached, then slip). That is the soil- or rock-to-structure
bond. A tunnel liner in converging ground takes load until the bond
slips and no more; with a bilateral tie the ground keeps converging
and the liner's demand grows with it, without a ceiling.

The two laws are *declared*, not built. `NormalLaw` and
`TangentialLaw` are flat-scalar dataclasses carrying stiffness **per
unit area** — apeGmsh translates each into a typed uniaxial material
at emit, scaled by that pair's own tributary area. The Cerro Lindo
shape, a steel arch against a tunnel face, is an `ent` normal (no
tension whatsoever) with an `epp` tangential capped at the bond
strength:

```python
from apeGmsh import NormalLaw, TangentialLaw

g.constraints.interface(
    "face", "wire",                                    # rock rim, liner rim
    normal=NormalLaw(kind="ent", k_per_area=1.0e9),    # [F/L³]
    tangential=TangentialLaw(kind="epp", k_per_area=1.0e8, tau_b=2.5e5),
    thickness=0.5,                                     # out-of-plane, required
    name="RockLinerInterface",
)
```

You never compute the tributary areas that scaling needs. The
resolver accumulates `0.5 × edge_length` along the master polyline,
multiplies by `thickness`, and asserts the total closes on the master
face's length × thickness before a line is emitted; a pair with a zero
share is an error, not a quiet no-op. `thickness` itself is required
and has no default, because a guessed out-of-plane dimension would
scale every force in the interface and say nothing.

Local-x of each pair is the **outward normal of the master face**,
derived per pair from the master's own boundary edges, so a curved
master's frame swings with the arc instead of collapsing onto one
average direction. ZeroLength deformation is `x̂·(u_j − u_i)` with the
master always as `i`, so separation reads as positive elongation and
an `ent` normal carries exactly zero force there, while closure is
compression. That is observable and worth observing once on a new
model: pull the slave off the master and the pair's `spring_force_0`
must be zero. The mirror-image convention converges just as happily
into a tension-only interface that is wrong everywhere, which is why
the signs are applied by the emit-time translation and are never
yours to pass.

The slave's `ndf` is a declaration, not an inference. Left at `None`
(or `2`) the slave is taken to match the 2D continuum and the spring
joins the two real nodes. Pass `slave_ndf=3` when the wire will become
a beam: the engine refuses a `zeroLength` whose endpoints disagree on
`ndf`, so each pair instead gets a 2-DOF phantom at the slave's
coordinates, an `equalDOF(retained=beam node, constrained=phantom,
dofs=[1, 2])`, and a spring running master → phantom — leaving the
beam's rotation free, which is the hinge behaviour you want at a
liner-to-ground contact. It has to be explicit because element classes
are assigned at `ops.element` time, *after* resolution: when the
resolver runs there is genuinely nothing in the model that says
whether your wire becomes a truss or a beam. Declare it wrong and the
bridge refuses at emit, naming the ndf it actually found.

The master's dimension follows the model's: a boundary curve in 2D, a
boundary surface in 3D. The 3D lane emits. Per-pair frames come from the
adjacent facets, `A_trib` is a real area — so `thickness` is refused
there by name — and each pair becomes one `zeroLength` acting on all
three translations: the normal law on local 1, the tangential law on
local 2 **and** local 3. In 3D there is no phantom bridge and none is
wanted: the engine joins a mixed pair directly, so an `ndf`-3 footing
skin sits on `ndf`-4 u–p soil with the pore pressure left alone. What to
know before trusting a 3D answer: the two tangential directions are
**independent** sliders, each capped at the full `tau_b`. Sliding along
one behaves exactly as in 2D; sliding on the diagonal between them can
carry up to √2 the intended shear, because the yield locus in the
tangent plane is a square rather than the circle a true Coulomb cone
would draw; sliding on the diagonal was measured at 1.40 against the
√2 that bound predicts. Everything else in the 3D lane is verified
against the 2D one: the same footing meshed one element deep reproduces
the plane-strain settlement and the interface's normal-force sum to
1.6e-16 relative, the three springs read back per pair as
`spring_force_0..2`, and a u–p soil's pore pressure comes out identical
to the same model tied with `equalDOF 1 2 3` instead. Give the verb the wrong
dimension for the model and it raises at resolve, naming the label. So does an
interior face — material on both sides, so no outward direction
exists. All of it is loud; none of it degrades into a guess.
Partitioned (MPI) emit is
supported: each pair's whole unit lands on the one rank owning the
master node's backing continuum element, because the pair's nodes are
co-located and node-tally ownership cannot decide between the ranks.
And an interface given a `name=` can be claimed into a stage with
`s.interface(name="RockLinerInterface")`, which installs it on ground
the earlier stages already equilibrated — the liner-install pattern,
and the reason the springs are born strain-free instead of
pre-loaded by the convergence that happened before they existed.

::: apeGmsh._kernel.defs.constraints.InterfaceDef
    options:
      heading_level: 3

## Records

Resolved records — what the FEM broker exposes after meshing.

::: apeGmsh._kernel.records._constraints
    options:
      heading_level: 3

## Resolver

::: apeGmsh._kernel.resolvers._constraint_resolver._resolver.ConstraintResolver
    options:
      heading_level: 3

## Module shim

The top-level [`apeGmsh.core.ConstraintsComposite`][] module re-exports all
public names from the `_constraint_*` modules for backwards
compatibility. Module-level docstring contains the canonical
taxonomy.

::: apeGmsh.core.ConstraintsComposite
    options:
      members: false
      heading_level: 3
