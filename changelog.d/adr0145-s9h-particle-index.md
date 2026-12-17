### CHANGED — apeGmshViewer: the particle index read is a `Job` (ADR 0145 S9h)

The read of the particle index the open set calls for (the results' `ON_PARTICLES` stages, else the
seeded `<stem>.particles.h5`) moved onto the `Job` primitive (`effects/particles.ts`), replacing
`syncParticles`, `readParticleIndex`, `particleToken`, `particleFor` and two `queueMicrotask`s. Its
status is the particles' own slot (loading, ready, failed), as before. The two fields the index owned,
`particleGen` and `particleSetData`, are gone: what the index landed (its generation, and the seeded
set read whole) is looked up from the state's own `stages`, so the frame, picks and history jobs read
a value of the state, not a field of the effects. The set's particle file is now in the state
(`particleSet`, named by `particleSetNamed` when a set is opened), so the key is a function of the store.
`Job` gained `identity` (an object a key's request was made over, for the keys it matters to).
Rules that changed:

- A seeded set is not read again when the results are read again (the old rule held), and now says so
  in its key; the results' own particles are indexed again with the results, once.
- A read replaced in the tick it was asked never asks main (a burst of sets asks for the last only).
- Closing the particles (or reading another file) leaves no running record and keeps none of the
  arrays read: the last output read, and the seeded set, go with the index they were read from. They
  used to stay until the next read.
- A failed index read says its reason for its key and stands while its file holds, is forgotten with
  the key, and `changed` (a file that changed under the read) is told to the state after the failure.
- A seeded set closed and opened again, or left for the results' particles and back, is read again (its arrays
  are not kept).
- The AEM feed's three reads are not moved yet.
