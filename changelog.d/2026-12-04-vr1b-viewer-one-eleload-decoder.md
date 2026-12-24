### FIXED — apeGmshViewer: load arrows and span diagrams share one eleLoad decoder (#3161)

The viewer decoded OpenSees `eleLoad` rows twice, once for load arrows and
once for span diagrams, and the two copies disagreed. Both now project from
`apeGmshViewer/src/state/eleLoad.ts`, which reads a row as OpenSees does
(checked against the fork's openseespy):

- `-beamUniform` takes 1, 2, 3, 4 or 6 values in 2-D and 2, 3, 4, 5 or 8
  in 3-D. A missing `bL` is 1, and a missing end value is the start value.
  The span diagrams used to refuse the 3- and 4-value forms.
- A 3-D row has one 8-value order, `wya wza wxa aL bL wyb wzb wxb`. The span
  diagrams used to read a second "Tcl/C++" order that OpenSees has no notion
  of, and so drew a load OpenSees never applied. That row is now refused.
- These rows are refused by name in both views: a 3-D row with only `wy`
  (OpenSees refuses it too, but the arrows drew it), a non-numeric value
  (the arrows dropped it and drew the rest), a 2-D row with 5 values or a
  3-D row with 6 or 7 (`OpenSees.exe` and openseespy read the missing end
  values differently), more values than OpenSees reads, a span outside
  `0 <= aL < bL <= 1`, a `-beamPoint` outside the span (the arrows clamped
  it), and `-range a b` with `a > b`.
- A `-range` over 100000 tags is refused in both views. The span diagrams
  used to expand it, tag by tag.
- A `-beamUniform` or `-beamPoint` on an element that names no geomTransf,
  such as a truss, is skipped with a notice in both views. The arrows used
  to draw it along the element.

No committed fixture's arrows or span diagrams change.
