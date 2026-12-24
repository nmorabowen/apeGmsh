# Masses — `g.masses`

Solver-agnostic nodal-mass definitions, records, and resolver.
Masses are **declared on geometry** as concentrated values or
densities (linear, areal, volumetric) and **accumulated to nodes**
after meshing by [`g.mesh.queries.get_fem_data`][apeGmsh.mesh._mesh_queries._Queries.get_fem_data].

## Two-stage pipeline

Stage 1 — **declare** before meshing. The four factories on
`g.masses` ([`point`][apeGmsh.core.MassesComposite.MassesComposite.point],
[`line`][apeGmsh.core.MassesComposite.MassesComposite.line],
[`surface`][apeGmsh.core.MassesComposite.MassesComposite.surface],
[`volume`][apeGmsh.core.MassesComposite.MassesComposite.volume])
store [`MassDef`][apeGmsh._kernel.defs.masses.MassDef] dataclasses on
geometric targets.

Stage 2 — **resolve** after meshing.
[`MassResolver`][apeGmsh._kernel.resolvers._mass_resolver.MassResolver] converts each
def to per-node contributions, then the composite **accumulates**
contributions across overlapping defs so each node ends up with at
most one [`MassRecord`][apeGmsh._kernel.records._masses.MassRecord]. Records
land on `fem.nodes.masses` as a `MassSet` (an iterable of
`MassRecord` with `total_mass()` / `by_node()` helpers — see
[FEM Broker](fem.md)).

Each record carries a length-6 vector
`(mx, my, mz, Ixx, Iyy, Izz)`; the OpenSees bridge maps it onto each
node's DOFs by `(ndm, ndf)` when emitting `mass` commands: positionally
in 3-D, and as `(mx, my)` or `(mx, my, Izz)` on a 2-D node.

## No patterns

Unlike [loads](loads.md), masses are **not** grouped under named
patterns. Mass is intrinsic to the model — there is one nodal mass
per node regardless of which load pattern is active. Multiple mass
definitions targeting overlapping nodes simply accumulate.

## Lumped vs. consistent reduction

Each factory accepts `reduction="lumped"` (default) or
`reduction="consistent"`:

* **lumped** — element total mass split equally among the corner
  nodes. Diagonal mass matrix; cheap and stable for explicit
  dynamics.
* **consistent** — proper consistent mass matrix integration.
  Today this is only meaningful for line elements (returns the
  `ρ_l L / 6 · [[2, 1], [1, 2]]` consistent matrix). Surface and
  volume paths fall through to lumped because tri3 / quad4 / tet4
  / hex8 with constant density have the same diagonal-summed
  per-node share. The separate paths exist so higher-order
  elements (tri6, quad8, tet10, hex20) can be wired in without
  changing the public API.

## Avoiding double-counting

These records reach an `apeSees` deck only when the bridge restates
them: `ops.mass_from_model()` streams each one as an explicit `mass`
line (or write `ops.mass(...)` yourself), and a deck that does neither
warns at emit (`UnconsumedModelDefinitionWarning`). Once emitted, a
non-zero `rho` on your OpenSees material or section adds to them.
Either:

* keep `rho=0` on the material and let `g.masses` carry all
  inertia, **or**
* skip the matching [`volume`][apeGmsh.core.MassesComposite.MassesComposite.volume]
  / [`surface`][apeGmsh.core.MassesComposite.MassesComposite.surface]
  call and let the material handle it.

Pair `g.masses.volume(..., density=ρ)` with
`g.loads.gravity(..., density=ρ)` for matching gravity body weight.

## Target identification

Targets follow the same flexible scheme as
[`LoadsComposite`](loads.md). Pass `pg=` / `label=` / `tag=` to
bypass auto-resolution.

`line`, `surface` and `volume` do not read mesh selections (node sets or
element sets) and raise a `ValueError` on one. `point` accepts one, and
puts its whole `mass` at every node. On a physical group, a label or a raw
tag, `point` takes every node of the target's elements, those of lines and
points embedded in it too, and the same ones after
`g.mesh.partitioning.partition()`. A target with no mesh nodes or elements to
take the mass raises a `ValueError` too: in `get_fem_data`, or at the call for
a `point` mass in a session loaded with `apeGmsh.from_h5`.

An entity of the target may have no elements, although the mesh has its
dimension: it was never meshed, or it was read from a `.msh` file that does not
have them. If the model has physical groups, Gmsh writes only their elements,
unless `Mesh.SaveAll` is set. Then:

- `line`, `surface` and `volume` raise a `ValueError` that names the entity,
  because its share of the mass would be lost.
- `point` takes the nodes that Gmsh gives and warns
  (`TargetWithoutElementsWarning`) that nodes may be missing. A point that has
  its node is complete, and gives no warning. On a partitioned mesh `point`
  raises instead, also for such a point, because Gmsh no longer knows those
  nodes. It also raises, on any mesh, for a point that has no node. A part given
  by its name is not checked: `point` takes all mesh nodes in the part's bounding
  box.
- The curve at the pole of a sphere or the tip of a cone never has elements. It
  is accepted without a warning in a model that has its geometry. In a mesh read
  from a `.msh` file it is treated like any other curve without elements: leave
  it out of the target.

## Worked example

```python
from apeGmsh import apeGmsh

with apeGmsh(model_name="frame") as g:
    # ... geometry + Parts ...

    # Lumped mass at the top of a tower
    g.masses.point("Antenna", mass=350.0)

    # Cladding mass spread along an exterior edge (kg/m)
    g.masses.line("PerimeterEdge", linear_density=85.0)

    # Slab self-mass via shell areal density (ρ·t = kg/m²)
    g.masses.surface("Slab", areal_density=2400.0 * 0.20)

    # Steel column self-mass via material density (kg/m³)
    g.masses.volume("Columns", density=7850.0)

    g.mesh.generation.generate(dim=3)
    fem = g.mesh.queries.get_fem_data(dim=3)

    for m in fem.nodes.masses:
        ops.mass(m.node_id, *m.mass[:3])    # ndm=3 only

    print("Total mass:", fem.nodes.masses.total_mass())
```

## Composite

::: apeGmsh.core.MassesComposite.MassesComposite
    options:
      members_order: source
      show_bases: false
      heading_level: 3

## Definitions

::: apeGmsh._kernel.defs.masses.MassDef
    options:
      heading_level: 3

::: apeGmsh._kernel.defs.masses.PointMassDef
    options:
      heading_level: 3

::: apeGmsh._kernel.defs.masses.LineMassDef
    options:
      heading_level: 3

::: apeGmsh._kernel.defs.masses.SurfaceMassDef
    options:
      heading_level: 3

::: apeGmsh._kernel.defs.masses.VolumeMassDef
    options:
      heading_level: 3

## Resolved record

::: apeGmsh._kernel.records._masses.MassRecord
    options:
      heading_level: 3

## Resolver

::: apeGmsh._kernel.resolvers._mass_resolver.MassResolver
    options:
      heading_level: 3
