### FIXED — `load_dxf` imports arcs, splines and ellipses where CAD draws them, and names what it skips (#3487)

`g.model.io.load_dxf` imported wrong or missing geometry with no warning.
These entities import differently now; re-import a drawing that has them:

- `LWPOLYLINE` and 2-D `POLYLINE` with bulges: the arc segments are arcs.
  They were straight lines. An arc too flat for an OCC circle (radius over
  1e8 drawing units), or one OCC refuses at coordinates of about 1e9 and
  more, is the same arc as a rational B-spline.
- `ARC`, `CIRCLE`, `LWPOLYLINE` and 2-D `POLYLINE` with an extrusion other
  than (0, 0, 1), as mirroring leaves behind: placed by their object
  coordinate system. An `ARC` centred at x = 5 with extrusion (0, 0, -1)
  was drawn at x = 5; it belongs at x = -5.
- `SPLINE`: takes the degree, knots and weights of the file. It was always
  a cubic with uniform knots and no weights. A closed spline closes on
  itself, a spline given by fit points only is interpolated as ezdxf
  reproduces CAD's, and the control points no longer stay in the model,
  where each one became a mesh node.
- `ELLIPSE`, full or arc: imported. It was ignored.
- `POLYLINE` that is a polygon or polyface mesh: skipped with a warning. It
  was one line through all its vertices.

What is not imported raises the new `WarnDxfEntitySkipped`: one warning per
entity type with its count and layers (`3DFACE`, `SOLID`, `MLINE`, ..., and
a spline or ellipse that is malformed or has no exact conversion), and a
single one for text, dimensions, hatches and block references. Blocks are
not expanded.

Layers follow the curves through the merge that splits them. A line split at
a T-junction or a crossing keeps its layer on every piece; it went to
`_unmatched`. Curves that were in the model before the import are no longer
listed in `_unmatched`, and a second drawing that crosses the first no longer
empties the first one's layer groups. A drawing of lines, arcs and circles
in plain orientation gives the same curves, layers and tags as before.

Coordinates past about 1.07e9 drawing units, as in a plan in UTM millimetres,
raise the new `WarnDxfFarFromOrigin`, for a drawing of lines only too. A double
no longer holds OCC's tolerance there, and curves that cross can stay unjoined
with no shared node, arcs more often than lines. Move such a drawing near the
origin, or draw it in metres, before importing it.
