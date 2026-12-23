### FIXED — apeGmshViewer: the faces follow the deformed shape after a click or a hover

After the pointer had moved over the model, or clicked it, between two changes
of shape, the mesh faces could stay at the old deformation scale or step while
the lines, the outline edges and the section caps moved to the new one. The
line cells then seemed to float off the model, and the faces showed the wrong
shape. A click or a hover makes a pick image, which draws from the faces' own
position buffer, and dropping that image deleted the buffer on the GPU.
