### FIXED — apeGmshViewer: an element contour whose join to the mesh throws is refused with the error, and the view keeps redrawing (#3329)

When joining an element field's rows to the mesh threw (an element-id
array that is not f64, or an error while the ids were read or the
extrapolation checked), the error left the store from inside the effects.
The listeners after them, the viewport among them, did not run, and with
nothing recorded the next change tried again and threw again. The view sat
on "the element rows are being joined to the mesh" and stopped redrawing
until another field was picked. Before #3326 it threw once and then stayed
stuck without saying anything. The effects now catch the error and record
a refusal for that field, read and mesh: the view reads "Element contour
refused" with the error's name and message, and the other listeners run.
While the refusal is shown the join is not tried again; picking the field
again, a re-read, another file, stage or mesh tries it again.
