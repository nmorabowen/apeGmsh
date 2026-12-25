# Loads — `g.loads`

Solver-agnostic load definitions, records, and resolver. Loads are
**declared on geometry** (with optional case grouping) and
**resolved on the mesh** by [`g.mesh.queries.get_fem_data`][apeGmsh.mesh._mesh_queries._Queries.get_fem_data].

## Two-stage pipeline

Stage 1 — **declare** before meshing. The factory methods on
`g.loads` (`point.force`, `point.moment`, `point.force_closest`,
`point.moment_closest`, `line`, `surface.pressure`,
`surface.traction`, `surface.force_resultant_center_mass`, `gravity`,
`volume`) store
[`LoadDef`][apeGmsh._kernel.defs.loads.LoadDef] dataclasses describing
intent at the geometry level. The active
[`case`][apeGmsh.core.LoadsComposite.LoadsComposite.case]
context tags every def created inside it.

Stage 2 — **resolve** after meshing.
[`LoadResolver`][apeGmsh._kernel.resolvers._load_resolver.LoadResolver] converts each
def to a list of resolved records. Records land on the FEM broker
according to type:

| Record family             | Lives on                       | Emitted by                              |
| ------------------------- | ------------------------------ | --------------------------------------- |
| `NodalLoadRecord`         | `fem.nodes.loads`              | tributary / consistent reductions       |
| `ElementLoadRecord`       | `fem.elements.loads`           | `target_form="element"` (eleLoad style) |
| `SPRecord`                | `fem.nodes.sp`                 | prescribed displacements via `g.displacements` (no longer a `g.loads` method) |

## Cases

Loads (and only loads — not constraints, not masses) are grouped
under named cases via the
[`case`][apeGmsh.core.LoadsComposite.LoadsComposite.case]
context manager (geometry-side **case** vs bridge-side OpenSees
**pattern**, per ADR 0051):

```python
with g.loads.case("Dead"):
    g.loads.gravity("Slab", density=2400)
    g.loads.line("BeamEdge", magnitude=15e3)    # default direction is -z

with g.loads.case("Live"):
    g.loads.surface.pressure("Slab", 2.5e3)     # into the face; on a shell
                                                # the sign follows its normals
```

Defs declared outside any `case` block belong to the implicit
`"default"` case. Downstream solvers emit one
`timeSeries`/`pattern` block per case.

## Reduction & emission form

Three of the distributed-load factories (`line`, `surface`,
`gravity`, `volume`) accept two orthogonal flags that change how the
load is converted to records:

| `reduction`     | `target_form` | Effect                                                                              |
| --------------- | ------------- | ----------------------------------------------------------------------------------- |
| `"tributary"`   | `"nodal"`     | Default. Length/area/volume-weighted nodal lumping — one `NodalLoadRecord` per node |
| `"consistent"`  | `"nodal"`     | Shape-function (Gauss-quadrature) integration — required for higher-order elements  |
| `"tributary"`   | `"element"`   | Skip nodal lumping entirely; emit one `ElementLoadRecord` per element               |
| `"consistent"`  | `"element"`   | Same as above; the solver's element handles the integration                         |

Use **element form** for beam-element line loads
(`eleLoad -beamUniform`), shell pressures handled inside the
element, or any solver-side load that you don't want decomposed at
the apeGmsh layer.

### Part of a line, and ramps

`g.loads.line(..., target_form="element")` takes `span=(aL, bL)` for a load
on part of the line, and two magnitudes (or two `q_xyz` vectors) for one that
varies linearly over the span. Both are measured along the line, from its
first point to its last one, and not along each mesh element, so the result
does not depend on the mesh.

A line is one curve. When curves of the target touch, a partial span or a
ramp raises a `ValueError` until you say how to measure it:

| `along`   | Measured along                                                                   |
| --------- | -------------------------------------------------------------------------------- |
| `None`    | Each curve, if none of them touch. Otherwise it raises.                          |
| `"each"`  | Each curve on its own.                                                           |
| `"chain"` | The curves that touch, as one line. One open path, all in the same direction.    |

A single closed curve, such as a circle, that touches no other curve is
measured from its own point, whatever `along` is.

```python
# A girder that fragment_all() cut at its columns:
g.loads.line("Girder", magnitude=(10e3, 20e3), span=(0.25, 0.75),
             along="chain", target_form="element")
```

`p.beam_uniform(span=...)` on the bridge is OpenSees' own load: its span and
its ramp are those of each element.

## Target identification

All factory methods accept a flexible positional `target` argument
plus three explicit keyword overrides (`pg=`, `label=`, `tag=`) that
pin the lookup source. The auto path tries, in order: raw
`(dim, tag)` list → mesh selection → label → physical group → part
label. The first match wins. Line, surface and body loads, and any
normal magnitude, do not read mesh selections (node sets or element
sets) and raise a `ValueError` on one. See the
[`LoadsComposite`][apeGmsh.core.LoadsComposite.LoadsComposite]
class docstring for the full disambiguation rules.

A load takes the nodes and elements that belong to its target, and the same
ones after `g.mesh.partitioning.partition()`. The nodes include all those of
the target's own elements, so lines and points embedded in it count too. This
holds for `g.displacements` and for `fem.nodes.select` and
`fem.elements.select` as well. A part given by its name is different for the
verbs that need only nodes: they take all mesh nodes in the part's bounding
box.

The **direction** of a normal load can still change after `partition()`, in two
cases:

- **A face with a solid on both sides**, such as a surface embedded in a solid
  or the joint between two. The direction comes from the first solid that is
  found, and that can be another one after `partition()`.
- **A curved face whose mean normal is close to zero**, such as a whole sphere
  or the whole wall of a cylinder.
  `g.loads.surface.force_resultant_center_mass(normal=True)` and
  `g.displacements.surface(normal=True)` use one mean direction for the
  target, and there it is only rounding and mesh noise.

Those two verbs then turn **without a warning**. Give them the vector
(`force=`, `disp_xyz=`) in place of `normal=True`.
`g.loads.surface.pressure` acts on each element and has no mean direction, so
only the first case applies to it. It gives a `PressureDirectionWarning` when it
finds one.

A target with no mesh nodes or elements to take the load raises a
`ValueError` in `get_fem_data`: a volume when only the 2-D mesh was generated,
for example, or a line load on a surface tag.

A boolean can replace the curves and faces of a part, for example
`g.parts.fragment_all(dim=3)`, or `fragment_all(dim=2)` in a plane model. If the
part then names one that is no longer in the model, a line or surface load on it
raises a `ValueError`, also if the part is a face or a curve itself. Name the
curves or faces with a physical group or a label **made after the boolean**, for
example from the boundary of the part's volumes. One made before the boolean can
be wrong in the same way as the part, sometimes without a warning. Gravity and
volume loads need only the volumes, which the part keeps.

Four known loads on a part can be wrong **without a message**. For the first
three, use a physical group or a label made after the boolean, as above:

- `g.parts.fragment_all()` and the other booleans can leave a part of touching
  solids or surfaces with the wrong faces or curves. **It can lack outer ones
  that no other part shares**, such as the base or the sides of a slab under a
  smaller block, and it can hold one of another part. A line or surface load on
  the part is then much too small, or acts partly on the other part, even if its
  total is right. After the default `fragment_all()` there is no error. With
  `dim=` or another boolean, the load raises only if the part names an entity
  that is no longer in the model.
- On a partitioned mesh, a lost face can lie inside the bounding box of the
  faces that the part still has. An example is a part of the wall and an end
  face of a cylinder, when another cylinder replaced that end face. The load
  can then act on the wall only.
- A part can be registered from partition entities, and the model partitioned
  again. Its tags can then be those of other pieces. A part registered from a
  physical group on a partitioned mesh raises if its tags no longer fit.
- A part of solids that overlap holds the volume they share twice after
  `g.parts.fragment_all()`, so a gravity or volume load counts it twice. Use a
  physical group that names each volume once.

A load on a part that holds partition entities, such as one registered from a
physical group on a partitioned mesh, also raises after
`g.mesh.partitioning.unpartition()`, or if the mesh is moved, for example with
`g.mesh.editing.affine_transform`. Other changes of the mesh can do the same.
Delete the part and register it again, or give the load the group.

An entity of the target may have no elements, although the mesh has its
dimension: it was never meshed, or it was read from a `.msh` file that does not
have them. If the model has physical groups, Gmsh writes only their elements,
unless `Mesh.SaveAll` is set. Then:

- Line, surface and body loads, and any normal magnitude, raise a `ValueError`
  that names the entity, because its share of the load would be lost.
- Point loads, face resultants and prescribed displacements take the nodes that
  Gmsh gives and warn (`TargetWithoutElementsWarning`) that nodes may be
  missing. On a partitioned mesh they raise instead.

[Masses](masses.md#target-identification) follow the same rule, and that page
has the details for points and for the poles of a sphere.

## Worked example

```python
from apeGmsh import apeGmsh

with apeGmsh(model_name="frame") as g:
    # ... geometry + Parts already imported ...

    with g.loads.case("Dead"):
        g.loads.gravity("Slab", density=2400)            # body load
        g.loads.line("BeamEdge", magnitude=15e3,         # distributed
                     direction=(0, 0, -1),               # line load
                     reduction="tributary")

    with g.loads.case("Push"):
        g.loads.point.force_closest(                     # snaps to
            xyz=(5.0, 2.5, 3.0), within="Slab",          # nearest
            force=(120e3, 0.0, 0.0),                     # mesh node
        )

    g.mesh.generation.generate(dim=3)
    fem = g.mesh.queries.get_fem_data(dim=3)

    # Pattern-by-pattern emission into OpenSees
    for pat in g.loads.cases():
        ops.timeSeries("Linear", pat_tag(pat))
        ops.pattern("Plain", pat_tag(pat), pat_tag(pat))
        for r in fem.nodes.loads.by_pattern(pat):
            ops.load(r.node_id, *(r.force_xyz or (0,)*3))
```

## Composite

::: apeGmsh.core.LoadsComposite.LoadsComposite
    options:
      members_order: source
      show_bases: false
      heading_level: 3

## Base classes

::: apeGmsh._kernel.defs.loads.LoadDef
    options:
      heading_level: 3

::: apeGmsh._kernel.records._loads.LoadRecord
    options:
      heading_level: 3

## Concentrated loads

Concentrated forces and moments — applied either to nodes that
already exist on a named target, or to the mesh node nearest a
world coordinate.

::: apeGmsh._kernel.defs.loads.PointLoadDef
    options:
      heading_level: 3

::: apeGmsh._kernel.defs.loads.PointClosestLoadDef
    options:
      heading_level: 3

## Distributed loads

Length-, area-, or volume-distributed loads. All four accept the
`reduction` × `target_form` flags described above.

::: apeGmsh._kernel.defs.loads.LineLoadDef
    options:
      heading_level: 3

::: apeGmsh._kernel.defs.loads.SurfaceLoadDef
    options:
      heading_level: 3

::: apeGmsh._kernel.defs.loads.GravityLoadDef
    options:
      heading_level: 3

::: apeGmsh._kernel.defs.loads.BodyLoadDef
    options:
      heading_level: 3

## Face load and face SP

Face-centroid versions used when you want to apply a centroidal
force/moment or prescribed motion to a whole face without
introducing a reference node and a coupling constraint.

::: apeGmsh._kernel.defs.loads.FaceLoadDef
    options:
      heading_level: 3

::: apeGmsh._kernel.defs.loads.FaceSPDef
    options:
      heading_level: 3

## Resolved records

What ends up on the FEM broker after meshing.

::: apeGmsh._kernel.records._loads.NodalLoadRecord
    options:
      heading_level: 3

::: apeGmsh._kernel.records._loads.ElementLoadRecord
    options:
      heading_level: 3

::: apeGmsh._kernel.records._loads.SPRecord
    options:
      heading_level: 3

## Resolver

::: apeGmsh._kernel.resolvers._load_resolver.LoadResolver
    options:
      heading_level: 3
