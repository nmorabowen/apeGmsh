### FIXED — derived nodal rotary inertia no longer depends on the global origin (#3245)

`g.masses.surface` and `g.masses.volume` with `derive_rotational` (now spelled
`derive_rotational="rigid_body"`, #3491) measured second moments from the global origin. They now measure them
from each element's own reference point, so shifting a model does not change its nodal rotary inertia. The
translational masses are unchanged, and so is every model that leaves `derive_rotational` off.

What changes in a model that uses the option:

- **Every element type:** the nodal `Ixx, Iyy, Izz` change, near the origin too, because the old values
  depended on it. On the first-order meshes tested they are now all negative (before, about half were). They are corrections to `M r²`, not standalone inertias.
- **Non-affine quads and hexes, and curved order-2 elements:** the assembled inertia about the model's
  centre was wrong in proportion to the distance from the origin. For a 2 x 1 holed plate of 189 quads the
  error in `Izz` was 0.32 % at a shift of 100 and 342 % at 1e5. It is now 0.02 % at every shift. That
  remainder comes from the nodal masses, is larger on coarse or strongly tapered meshes, and also applies
  to a model centred on the origin, which was exact before.
- **Triangles, tets, rectangles and boxes:** the assembled inertia is unchanged near the origin. Far from
  it the lost precision is back: the `Izz` of a 4 x 4 mesh of rectangles was off by 1.4 % at 1e5.
