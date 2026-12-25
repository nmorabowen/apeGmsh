### ADDED — `LadrunoBondSlip` takes the fork's cyclic and IMPL-EX options

`LadrunoBondSlip` and `ops.uniaxialMaterial.LadrunoBondSlip` take five new
optional arguments. Each one emits nothing when it is left out:

- `cyclic` → `-cyclic`, an Eligehausen-Popov-Bertero style cyclic rule (default `None`, off);
- `cyc_fric` → `-cycFric r`, the factor on the frictional stress;
- `cyc_E0` → `-cycE0 E0`, the reference energy of the damage law;
- `implex` → `-implex`, IMPL-EX on the softening branch (default `None`, off);
- `cap_tangent` → `-capTangent r`, the tangent reported on a flat cap.

`cyc_fric` and `cyc_E0` require `cyclic=True`, and `cap_tangent` requires
`cyclic=True` or `implex=True`. Without them the fork only warns and ignores
the flag, so apeGmsh raises `ValueError` instead.

The options need a jaabell/OpenSees `ladruño` build at or after `74657f85e`.
An older build refuses the material with `unknown option`, so it fails
loudly instead of running the old law.
