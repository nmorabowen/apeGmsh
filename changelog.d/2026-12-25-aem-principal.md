### ADDED — AEM concrete: `principal` and `GfII`, and the fork's limit on block size (ADR 0146, P4)

`Concrete(principal=True)` cracks a face when the principal tension of the blocks
beside it reaches `ft` (`-principal`, nmorabowen/OpenSees#1489). `GfII` is the
fracture energy in shear, `Gf` when left out. **Both are off by default, and a
model without them writes the same deck as before.**

- In uniform shear, blocks aligned with the load crack at `tau0` without the
  option and at `ft` with it. In shear panels with `tau0 = 1.2 ft` it changed the
  peak by -6 to +11 %, and no physical test has been compared yet, so it stays
  off.
- `AEMShearStrengthWarning` says so when the option is off and `tau0` is above
  1.5 `ft`.
- CHANGED: `AEM.SNAP_BACK` counts shear, as the fork does. **Some models with
  large blocks are now refused by the bridge and not only by the fork**: with the
  concrete of the docs, blocks longer than 0.33 m in a single row and 0.67 m in a
  grid. `Concrete.longest_spring` is now a method that takes `grid=`.
