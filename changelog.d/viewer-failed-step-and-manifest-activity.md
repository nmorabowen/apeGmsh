### FIXED — apeGmshViewer: a failed step read says why, and the agent manifest reads drawn elements only (#3412, #3408)

- When the read of the results step shown fails, the deformed shape is now refused with the read's
  reason and the banner says why. It used to say `loading` for good, with no notice (#3412).
- On a step that deactivates elements, the agent manifest no longer takes drawn extrema, no-data counts
  or visible nodes from the elements the screen does not draw (#3408).
