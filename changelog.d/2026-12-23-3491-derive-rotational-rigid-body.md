### CHANGED — BREAKING: `derive_rotational=True` is refused; a rigid part opts in with `"rigid_body"` (#3491)

`derive_rotational=True` on `g.masses.surface` and `g.masses.volume` gives negative rotary inertias at the
nodes. Only their sum over a rigid body is meaningful. On a part that deforms they made the frequencies wrong
with no warning: a simply supported plate with a first mode at 257 rad/s gave false modes, some with a
negative eigenvalue. A rigid diaphragm does not prevent this, because it ties the in-plane motion only.
`True` now raises `ValueError`, in both verbs, in `SurfaceMassDef` and `VolumeMassDef`, and when the mass is resolved.

```python
# before
g.masses.surface("Slab", areal_density=480.0, reduction="consistent", derive_rotational=True)

# after, for a part that deforms (and for any slab on a rigid diaphragm): leave the option off.
# The error of plain lumping falls as the mesh is refined.
g.masses.surface("Slab", areal_density=480.0, reduction="consistent")

# after, when every node that carries the mass is tied to one rigid body in all six DOFs,
# the mass acts in all three directions (no `dofs=` mask that drops one), and the elements are
# rectangles or boxes with edges along the global axes: the same values as before.
g.masses.surface("Slab", areal_density=480.0, reduction="consistent", derive_rotational="rigid_body")
```

- The option takes `False` (the default, unchanged) or `"rigid_body"`. Any other value raises, `None` and `1` included.
- Nothing checks that the part is tied, that it is aligned, or that its mass acts in all three directions.
  `"rigid_body"` is your statement that all three hold.
- Do not combine the option with a `dofs=` mask that drops a direction. The mask removes nodal mass but not the
  correction. On a horizontal slab the total `Ixx` and `Iyy` are then negative with `dofs=[1, 2]`, and the total
  `Izz` with `dofs=[3]`: false modes with a negative eigenvalue on a fully tied part. Leave the option off there.
  This was already so with `True`.
- The option corrects `Ixx`, `Iyy` and `Izz` about the global axes, not the products of inertia. On a part
  inclined in the global axes, or on triangles and tets, the rocking and torsion frequencies can be off, and a
  coarse mesh can still give a false mode with a negative eigenvalue on a fully tied part. For such a part, leave
  the option off and refine the mesh. This was already so with `True`.
- `SurfaceMassDef` and `VolumeMassDef` built directly now also refuse `"rigid_body"` together with `rotational=`
  or without `reduction="consistent"`, as the verbs do. Before, they dropped one of the two without a warning.
- A `model.h5` written before this change keeps the masses it holds, because the record does not say where they
  came from. If the model used `derive_rotational=True` on a part that deforms, build it again.
