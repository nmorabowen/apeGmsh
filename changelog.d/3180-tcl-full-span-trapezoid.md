### FIXED — a Tcl deck applies a full-span 3-D trapezoidal beam load as a trapezoid (#3180)

`p.beam_uniform(wy=(w_a, w_b))` over the full span of a 3-D beam wrote one
`eleLoad ... -beamUniform wy wz wx 0.0 1.0 wyb wzb wxb` line. The classic
`OpenSees.exe` reads the end values only when the load starts after the
first node or stops before the second, so it applied the start value as a
uniform load, with no warning. A cantilever with `wy=(-10, -20)` over 10 m
gave a base shear of 100 instead of 150. The resultant was wrong by the
factor `2 w_a / (w_a + w_b)`: a triangle that starts at zero was dropped
completely, and one that ends at zero counted double.

The Tcl deck now writes the load as two lines, `[0, 0.5]` and `[0.5, 1]`,
that meet at the midspan value. That is the same load, and it needs no
newer executable.

**Which results to rerun:** those of a 3-D model run from an `ops.tcl(...)`
deck, or from a Tcl deck built from an archive, with a full-span beam load
whose start and end values differ in `wy`, `wz` or `wx`. Loads over part
of the span, uniform loads, 2-D models, openseespy decks, live runs and
archives were right and are unchanged.
