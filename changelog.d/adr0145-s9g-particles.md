### CHANGED — apeGmshViewer: the particle frame, picks and history are `Job`s (ADR 0145 S9g)

The three reads of the particles card moved onto the `Job` primitive (`effects/particles.ts`),
replacing `fetchParticleFrame`, `particleSeq`, `particleKey`, `particleRead`, `ParticlePickFeed`
(`pickKey`, `historyKey`, `historySeq`) and three `queueMicrotask`s. Each job's status is the
state's own slot, which now carries the request's `key`: `particles.frame`, `particles.pickInfo`
and `particles.historyData`. The particle index read (`syncParticles`) is not moved yet.
Rules that changed:

- The points turned off, or a stage with no output, take `particles.frame` with them: no
  frame is left "loading" for a request no one wants, and the banner and scale no longer
  report a count of particles drawn for a layer that draws none.
- The pick list emptied takes `particles.pickInfo` and `particles.historyData` with it; they
  used to stand until a later pick replaced them.
- A read replaced before it started (a burst in one tick) never asks main; a read stopped
  because another key is wanted never lands, and the key asked again reads afresh.
- A frame target that cannot draw particles fails the frame's key with that reason, before
  any read, instead of failing after the output was read.
