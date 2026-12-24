### ADDED — `LadrunoRCConcrete`: `crack_gate`, `crack_shear_law`, the dual tangent, and `beta_c` / `cracked_nu` on the live route

`LadrunoRCConcrete` and `LadrunoRCFiniteStrain` take `crack_gate="strain"` or `"damage"`
(`-crackGate`, what counts as cracked for `cracked_nu` and for the tension stiffening) and
`tangent="dual"` (`-dualTangent`, the exact tangent of the return map; same stresses, usually fewer
iterations, needs an unsymmetric solver). Both work on the class, on `from_fc` and on `ops.nDMaterial`.
`crack_gate=None` emits nothing, and the fork's own default depends on the build, so pass it
explicitly to pin the material.

`LadrunoRCConcrete` takes `crack_shear_law="vc"` (`-crackShearLaw vc`), a cap on the shear across
the cracks from Vecchio & Collins (1986) Eq. 28. It holds only in MPa and mm. It needs
`crack_spacing` in mm, and `-agg` is always emitted with it, because the fork refuses the law
without it. A missing or out-of-range spacing, `implex`, `crack_gate="strain"`, the older interlock
options and values that look like another unit system raise `ValueError` at construction. It needs
fork build `0f7a8b58a` (`LADRUNO_RC_CRACK_SHEAR_MIN_BUILD`), which is newer than `FORK_PIN`.

`beta_c` and `cracked_nu` now run in process. The live route refused them on every build while
fork PR #877 was open; it merged as `0175755f9`, and `LADRUNO_RC_C2_MIN_BUILD` names it. The
live route now reads the engine's own option list and refuses only an engine that lacks an option
the model asks for, naming the build that has it. Tcl and openseespy decks still emit the options
with a `LadrunoRCBuildWarning`, whose text names the minimum builds.

With `tens_stiff="vc"` and `tens_stiff_c=None` the build's default is 200 from `0175755f9` on. It
was 500 before; the docs still said 500.
