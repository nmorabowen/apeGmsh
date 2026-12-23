### CHANGED — isolating a group hides the elements in no group (#3421)

In apeGmshViewer, isolating one or more physical groups drew the elements that
belong to no group as well, because only the other groups were hidden. It now
draws the isolated groups alone (ADR 0145 D7). "show all" brings the rest back,
a saved view keeps the isolate, and the legend's "(no physical group)" and
"(OpenSees-only, no cell)" rows now hide and show their elements like any group.
