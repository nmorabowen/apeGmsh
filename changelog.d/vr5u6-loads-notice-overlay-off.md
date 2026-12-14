### FIXED — apeGmshViewer: the loads panel names a skipped load with the 3D overlay off, and a surfacePressure on a line element is skipped (#3352)

Since #3269 the loads panel counts an element load only where the 3D arrows
draw it, and names a skipped row in a notice instead: a `beamUniform` on a
truss or a membrane, say. That notice showed only while the "3D loads"
overlay was on. With the overlay off, the default, such a row had no kind
row and no notice, so the panel no longer said the load existed. The notice
now shows whether the overlay is on or off. An OpenSees `-surfacePressure`
(or `-surfaceLoad` with a value) on a line element was counted with its peak,
although the arrows place a pressure only on a face and drew nothing. It is
now skipped and named, "1 surfacePressure on a line element in Plain_1",
as a `bodyForce` on a line element already was. A row that also names a
shell is still counted once, for the shell.
