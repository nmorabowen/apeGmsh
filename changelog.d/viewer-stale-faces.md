### FIXED — apeGmshViewer: the faces follow the deformed shape after a selection or a hover

After an element had been selected and cleared, or the pointer had moved over
the model between two changes of shape, the mesh faces could stay at the old
deformation scale or step while the lines, the outline edges and the section
caps moved to the new one. The line cells then seemed to float off the model,
and the faces showed the wrong shape. The selection fill and the pick image
draw from the faces' own position buffer, and disposing them deleted it on the
GPU.
