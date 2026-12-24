### FIXED — apeGmshViewer: a crack line that closes on itself is drawn once, and a step whose cracks fail to draw says so (#3467)

On layered shells, a step whose crack lines closed into a ring (around a
column in a slab, for example) could not be drawn: the tracer went round
the ring 80,000 steps each way and then overflowed the stack. The crack
lines of the step shown before stayed on screen, with no message.

- A crack line that has gone a whole turn round and comes back beside
  itself, closer than two separate lines may be, now ends there. A ring is
  drawn once and joined at its start, also when the crack directions
  scatter and the line misses its start by a little. A spiral whose turns
  are that close is cut, and the rest of it is drawn at the normal spacing.
  Hairpins, S-shapes, wide spirals and lines that cross themselves are
  traced to their ends, as before.
- When a step's crack lines or ticks fail to draw for any reason, the
  Cracks card says "not drawn" with the reason, and no other step's cracks
  stay on screen.
