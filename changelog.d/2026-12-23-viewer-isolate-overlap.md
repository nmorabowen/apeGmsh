### FIXED — isolating a group that shares elements with another (#3421)

In apeGmshViewer, isolating a group hid those of its elements that a smaller
group also held: isolating "Frames" lost the beams that "Beams" coloured. It
now draws exactly the isolated groups' elements, the legend says of each row
whether the elements it colours are drawn, and a saved view keeps the isolate.
