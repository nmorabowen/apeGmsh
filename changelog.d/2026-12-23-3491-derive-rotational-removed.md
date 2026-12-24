### REMOVED — BREAKING: `derive_rotational` on `g.masses.surface` and `g.masses.volume` (#3491)

The option gave negative rotary inertias at the nodes, and with them wrong modes, with no warning: false modes with
a negative eigenvalue on a plate that bends and on slabs under a rigid diaphragm, and on some fully rigid parts too.
Any value other than `False` now raises `ValueError`. `False`, the default, gives the same masses as before.

```python
# before
g.masses.surface("Slab", areal_density=480.0, reduction="consistent", derive_rotational=True)

# after: leave it off. The error of plain lumping falls as the mesh is refined.
g.masses.surface("Slab", areal_density=480.0, reduction="consistent")

# after, for a rigid part whose nodes have six DOFs (shells, not solids): no distributed mass
# on the part. One node at its centre of mass carries its mass and inertia, and all its nodes
# are tied to that node.
g.model.geometry.add_point(xc, yc, zc, label="Hub")
g.constraints.rigid_body("Hub", "Slab")
g.masses.point("Hub", mass=M, rotational=(Ixx, Iyy, Izz))
```

- The docstring of `g.masses.point` has the rest of the recipe: `ops.model`, and the limit on a part turned away from the
  global axes. A part of solid elements keeps `g.masses.volume`, without the option.
- **Run again any result made with the option.** In 2.0.0 the nodal values also depended on the distance from the
  model to the global origin, so far from it even the total inertia of a part could be wrong (#3245).
- A `model.h5` written with the option keeps the masses it holds. Build the model again.
- `SurfaceMassDef` and `VolumeMassDef` no longer have the field, so building one with it raises `TypeError`.
