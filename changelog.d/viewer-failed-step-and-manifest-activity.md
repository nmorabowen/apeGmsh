### FIXED — apeGmshViewer: a failed step read says why, and the agent manifest reads drawn elements only (#3412, #3408)

- When the read of the results step shown fails, the deformed shape is now refused with the read's
  reason and the banner says why. It used to say `loading` for good, with no notice (#3412).
- On a step that deactivates elements, the agent manifest no longer takes drawn extrema, no-data counts
  or visible nodes from the elements the screen does not draw (#3408).
- A contoured section cap no longer keeps the last step's shape over the undeformed mesh after a failed
  read: there is no cap, and the planes panel says why.
- A step refused because the results file changed on disk is not a failure: the shape on screen is held
  while the file and the step are read again.
