### CHANGED — AEM blocks have the right shear stiffness in walls and in one-block columns (ADR 0146, P5)

A wall of blocks was about twice too flexible in shear, and on triangles
up to 26% too soft in plain tension. The mesher now decides, face by face,
whether the shear springs need twice the shear modulus: they do wherever blocks
form a grid, and not in a single row such as a column one block wide. There is
nothing to set, and `G` stays the material's.

- Patches of squares, distorted quads and triangles have the material's `E`
  within 3% at `nu = 0` and 6% at `nu = 0.2`, so the `AEM.IRREGULAR_CELLS`
  warning is gone.
- **Models of walls get stiffer in shear, and `wall.time_step()` shorter.**
- **Needs a Ladruno build with `-gridShear`** (nmorabowen/OpenSees#1430). An older
  build refuses the option by name; it never runs with half the stiffness.
- FIXED: a long free edge that met a very short bonded seam at a sharp corner
  lost a piece of its length, and with it part of a load on that edge.
