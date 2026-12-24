### FIXED — apeGmshViewer: particles beside a model always draw over it

Particles and the mesh drew over each other by which had been made last, so
opening the particles after the model, or a theme switch, could swap them. The
particles now draw after the faces, the lines and the frames, and the grid's box
after the particles, as when the set is opened.
