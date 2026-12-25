### CHANGED: a partial or ramped line load is measured along the line, not along each mesh element (#2420, #3559)

`g.loads.line(..., target_form="element")` applied `span=` and the two ends of a ramp to every mesh element, so the result depended on the mesh. A load of 10 kN/m on the middle half of a simple beam of 4 m gave a midspan moment of 10 kN·m with two elements, where 15 is right. Both are now measured along the line, from its first point to its last one, and each element gets its own part of the load.

**Results change** for element-form line loads:

- given as numbers or vectors, with `span=`, or with two magnitudes or two `q_xyz` vectors, on lines with more than one element. On a line with one element these do not change, unless the element runs against its line;
- with a function as `magnitude` and `span=`, on any line, also with one element. The function was read at the middle of the whole element, and is now read at the middle of its loaded part. The total load could be wrong too: `10 x` on the second half of a 4 m line gave 40 kN, where 60 is right. With one element and a span centred on it nothing changes;
- with `normal=True`, on any line. The normal was ignored without a message and the load went along `direction` (by default -z). Now each element gets the load along its own normal, as in nodal form. A curve that needs `away_from=` to have a side raises without it, as it does there.

Uniform loads over the full length do not change, and neither do nodal-form loads.

**To check an old model**, search it for `g.loads.line(` with `target_form="element"` and any of `span=`, `magnitude=(a, b)`, `q_xyz=((...), (...))` or `normal=True`. Run it again and compare the moment diagram over the whole beam. One value is not enough. With a constant load on the middle half of a beam the two reactions are the same as before, and with a ramp over the full length the midspan moment can be. The sum of the reactions was right before too for loads given as numbers or vectors, so it shows a difference only for a function with `span=`, and not always, or with `normal=True`.

**New: `along=`.** When lines of one target touch, a partial span or a ramp now stops with an error that names the point, also in a model that ran before. Say what to measure along: `along="each"` for every line on its own, or `along="chain"` for lines that touch as one line, such as a girder that `fragment_all()` cut. A chain has to be one open path with all its lines in the same direction. A single closed curve, such as a circle, is measured from its own point.

`p.beam_uniform(span=...)` is OpenSees' own load and stays per element; the skill now says so. The loads guide and the gravity how-to said that gravity on a surface does nothing. It is a load per unit area (#3541).
