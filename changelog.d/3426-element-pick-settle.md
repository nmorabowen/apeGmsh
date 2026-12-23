### FIXED — apeGmshViewer: the render contract judges a move settled only once the effects have answered it (#3426)

After an element contour pick on `ladruno_quad2d`, C3 compared the live layers
with fresh ones while the step was still being read again: the live vectors and
principal arrows held the last step's drawing, a fresh layer had none, and the
Gauss points sat on the held deformed shape instead of the base. The viewer
itself was right: an element pick is answered in two turns (the join of its rows
to the mesh, then the step read again with the component), and each job reports
its request past the store listener that asked for it, so the state right after
the pick showed no read in flight. `settled` passed on that first look.

The contract's waits (`settle` in `layers.test.ts`, `layerReads.test.ts` and
`headless.ts`, which O1-O3 use) now yield a macrotask before judging, so every
report a dispatch started has landed. A regression test replays the smallest
walk that diverged (the vectors, or the Gauss points on the deformed shape; step
0; colour by contour; the element pick) and asks that the settled step carry the
picked component. The contour move picks element components again (S6 had kept
it to nodal ones until this was fixed).
