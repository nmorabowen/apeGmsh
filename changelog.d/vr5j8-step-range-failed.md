### FIXED — apeGmshViewer: a contour step range that cannot be measured says so, instead of "step N loading" forever (#3338)

Measuring the range of the step shown can throw: an element field's node
topology builds its extrapolation plan from the element-id blobs, and a
read of them can fail. Since #3336 the effects caught and logged that
throw but landed nothing, so the legend kept saying "step 1 loading", the
section caps waited for a range, and an agent render waited until its
30-second timeout with no reason. The failure now lands on the existing
`contourStepRange` event (an `error` field) for its step key. The Contour
card's heading reads "step 1: range failed", which stays visible when the
card is collapsed, and its note gives the reason: "step 1: its range could
not be measured (RangeError: ...)". The planes panel's note under "Contour
on cut face" says the section caps are not drawn, and why. The render
verdict refuses the shot with that reason at once. Another step, another
field or component, or a re-read of the results measures again and clears
the failure, and the section caps are cut again even when the same step
is measured later. The 3D view can still show the previous step's colours
under a failed step; that is a separate fix.
