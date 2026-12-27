### ADDED — apeGmshViewer: show results relative to a pinned step

The time scrubber has a **pin ref** button. It pins the results step shown as
the reference, and the deformed shape and every contour then show the change
from it: displacement, strain, stress and derived scalars such as von Mises,
which are computed from the change in the tensor. Values are matched by node
and element id across stages, so a stage of a staged construction can be
measured from the end of an earlier one, or an earthquake from the end of
construction. A node or element added after the reference counts from zero.
The legend and the button name the reference, the colour range spans the step
shown (the history is not scanned relative to it), and a click on the button
unpins it. The command palette offers the same pin. A still written as
`apegmsh-view/1` draws the values as stored and says so.
