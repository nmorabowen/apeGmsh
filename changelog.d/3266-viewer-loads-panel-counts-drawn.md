### FIXED — apeGmshViewer: the loads panel counts only the element loads it draws (#3181, #3256)

The loads panel counted a beam load, and took it into the kind's peak,
before it looked for the element the load sits on. A row the arrows
then skip still counted, though nothing was drawn: a `-beamUniform` or
`-beamPoint` on an element that is not a beam-column (a truss, or a
`LadrunoMembrane`, whose `pressure=` the bridge emits as `-beamUniform`),
and an element load on no element in the mesh. Such a row is now left
out of the kind's count and peak and named in the panel's notice only;
the pattern still lists it among its element loads. A row on several
elements counts once when the arrows draw it on at least one. A test now
also holds the arrow shader's `worldPerPixel` to the world height of one
pixel under a perspective and an orthographic camera.
