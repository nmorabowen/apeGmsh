### FIXED — apeGmshViewer: load arrows and span diagrams share one λ(t) evaluator (#3160)

The viewer evaluated a load pattern's time series twice, once for load
arrows and once for span diagrams, and the two copies disagreed. Both now
call `apeGmshViewer/src/state/timeSeries.ts`, which evaluates the command
OpenSees ran (the series group's `params`) the way OpenSees and the Python
`path_factor` do:

- A `Path` with `dt=` reads 0 from its last sample's time on, unless
  `-useLast` holds the last value. Load arrows used to drop `-useLast`.
- A `Trig` / `Sine` window is closed, and a step time a rounding outside
  it reads the end value.
- The pattern's `-fact` / `-factor` scales the series once, in both
  callers. The bridge never emits it, so bridge archives are unchanged.
- A series the viewer cannot evaluate is refused by name: a pattern with
  no series or an unknown one, a `Linear` with a start time (OpenSees has
  none), `time` and `values` of different lengths, `time` / `values`
  datasets the writer never stores, an external file, `Pulse`, or a
  non-finite step time. Load arrows used to draw such a pattern at 1×.
  Now they draw nothing for it, and the loads notice gives the cause.
  `evaluatePatternSeriesFactor` keeps its signature and throws the cause.

No committed fixture changes: every fixture series is `Linear` or
`Constant`.
