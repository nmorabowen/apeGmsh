### FIXED — apeGmshViewer: an element contour whose join to the mesh, or whose history scan, keeps throwing is refused with the error, and the view keeps redrawing (#3329)

When joining an element field's rows to the mesh threw (an element-id
array that is not f64, or an error while the ids were read or the
extrapolation checked), the error left the store from inside the effects.
The listeners after them, the viewport among them, did not run, and with
nothing recorded the next change tried again and threw again. The view sat
on "the element rows are being joined to the mesh" and stopped redrawing
until another field was picked. Before #3326 it threw once and then stayed
stuck without saying anything. The effects now catch the error, log it
with its stack, and let the other listeners run. A first failure records
nothing and the next change tries again, so a passing fault recovers. A
second failure in a row for the same field, read and mesh records a
refusal: the view reads "Element contour refused" with the error's name and
message, or "unknown error" for a thrown value that cannot be printed. That
join is not tried again, even when the field is picked again after a nodal
one, until a re-read, another file, stage or mesh, or another element
field's join comes first. A join that succeeds starts the count again.

The history scan had the same flaw: when building its extrapolation plan
threw (range "history" with a node-located topology), every change threw
again and the viewport never redrew. A scan that cannot start now fails
once for its key, with the error in the scan's failure, and is logged; a
step range that throws is logged and not measured again for that step.
