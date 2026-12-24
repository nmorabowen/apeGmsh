### FIXED — apeGmshViewer: a layer that fails to draw no longer freezes the others (#3471)

When drawing one layer failed on a step, its last picture stayed on screen
and the layers after it did not follow the step, with no message.

- The layer that failed is now hidden, and every other layer draws the step.
- The banner names it and gives the error. A saved bug holds both.
- It is drawn again as soon as something it shows changes (another step,
  its switch) and it can be drawn.
- A still for an agent is refused while a layer is not drawn, and a measure
  or capture run ends with the error.
