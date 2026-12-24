### CHANGED — `LadrunoConcrete3D` defaults follow the fork; interlock needs a crack spacing

`ops.nDMaterial.LadrunoConcrete3D` and the class now default to `Df = 0.85` and
`hardening = (0.3, 0.01)`, the CDPM2 values that the fork's parser and `from_fc` already use.
They were `1.0` and `(0.3, 0.5)`. A model that relied on the old defaults changes: the
strengths are the same, but the strain at peak is larger (unconfined 1.68e-3 to 2.16e-3,
confined 11.0e-3 to 13.3e-3 in one measured case). This includes the `"ladruno"` material of
the strut-and-tie pushover. Pass `Df=1.0, hardening=(0.3, 0.5)` to reproduce an older run.
`l_max()` reports a compressive ceiling about 1.49 times higher. With the smaller `Hp` a coarse
load ramp can stop converging just past the peak: a one-brick tension test failed at 30 steps
and converged at 120.

`LadrunoRCConcrete` and `LadrunoRCFiniteStrain` now raise `ValueError` when aggregate
interlock is on (`interlock`, `cyclic`, `xcrack`, or `shear_retention` `"const"`/`"dsfm"`)
and neither `crack_spacing` nor `lch` is given. The fork takes 1.0 length unit in that case,
not the element size. Pass the spacing in the model's length unit; `crack_spacing=1.0` keeps
the old behaviour.
