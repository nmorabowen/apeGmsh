### CHANGED — BREAKING: `derive_rotational=True` is refused; a rigid part opts in with `"rigid_body"` (#3491)

`derive_rotational=True` on `g.masses.surface` and `g.masses.volume` gives negative rotary inertias at the
nodes. Their sum over a rigid body is right, but on a part that deforms they made the frequencies wrong with no
warning: a simply supported plate with a first mode at 257 rad/s gave false modes, among them two with a
negative eigenvalue. A rigid diaphragm does not prevent this, because it ties the in-plane motion only.
`True` now raises `ValueError`, in both verbs, in `SurfaceMassDef` and `VolumeMassDef`, and when the mass is resolved.

```python
# before
g.masses.surface("Slab", areal_density=480.0, reduction="consistent", derive_rotational=True)

# after, for a part that deforms (and for any slab on a rigid diaphragm): leave the option off.
# The error of plain lumping falls as the mesh is refined.
g.masses.surface("Slab", areal_density=480.0, reduction="consistent")

# after, when every node that carries the mass is tied to one rigid body in all six DOFs:
# the same values as before.
g.masses.surface("Slab", areal_density=480.0, reduction="consistent", derive_rotational="rigid_body")
```

- The option takes `False` (the default, unchanged) or `"rigid_body"`. Any other value raises, `None` and `1` included.
- The bridge does not check that the part is tied. `"rigid_body"` is your statement that it is.
- A `model.h5` written before this change keeps the masses it holds, because the record does not say where they
  came from. If the model used `derive_rotational=True` on a part that deforms, build it again.
