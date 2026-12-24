### FIXED — consistent pressure pushes into the body whatever the face connectivity

`g.loads.surface.pressure(..., reduction="consistent")` took its direction
from the face connectivity, which can point into the body: positive pressure
pulled there, while the tributary reduction pushed. Both now use the same
outward normal, away from the volume the face bounds.

**Behaviour change, consistent reduction:** the sign reverses on every outer
face whose connectivity normal points into the solid. That is a cavity wall,
a hole and one side of a crack, but also ordinary convex bodies, for example
the source face of an extrusion (the base of a slab extruded upwards). Drop
the minus sign from a deck that worked around it. The faces of `add_box` and
models without volumes resolve as before.

**Behaviour change, both reductions, `surface.force_resultant_center_mass(normal=True)`
and `g.displacements.surface(normal=True)`:** a face with volume on both sides
(a plate inside a solid, an interface between two volumes) or on none (the free
part of a plate) has no outward of its own. It now follows the faces of the same
target that do bound a volume: the ones it is connected to, or else the ones of
one of its two volumes. If there are none, connected faces and the parts of one
interface are oriented together:

- A surface that wraps around something points away from what it encloses. `+P`
  on the interface of a buried block, on its base and sides, or on its base and
  top pushes into the block, however the CAD faces are oriented.
- A plate or a layer interface that does not fold back on itself keeps its
  connectivity normal.

The tributary pressure used to take the side of the adjacent volume, or of the
adjacent element inside one volume, that gmsh lists first. Three results change:

- A uniform pressure on a plate inside a solid could largely cancel. It no
  longer does.
- On the interface of an inclusion that gmsh numbers after the soil (a pit cut
  from the soil and then filled), the sign reverses: it pushed into the soil. An
  inclusion numbered first resolves as before.
- On an interface that is a single plane, the sign can reverse. The base alone
  of an extruded block is an example: its connectivity normal points into the
  block, so `+P` now pushes away from it. Load it together with the sides, or
  use a traction with an explicit direction.

A target whose connected faces bound solids on opposite sides of it warns.
Solids meshed with 18-node prisms are now oriented too.
