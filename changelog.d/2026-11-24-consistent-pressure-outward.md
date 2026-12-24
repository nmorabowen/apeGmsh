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
part of a plate) now follows the connected faces of the same target that do
bound a volume, and keeps its connectivity normal if there are none. The
tributary pressure used to take the side of whichever adjacent element came
first, so a uniform pressure on a plate inside a solid could largely cancel.
A target whose connected faces bound solids on opposite sides of it warns.
Solids meshed with 18-node prisms are now oriented too.
