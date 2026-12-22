### ADDED — apeGmshViewer: a saved bug replays without a window, and the replay says what goes wrong

`node scripts/replayBug.ts <file.apebug.json>` does what a file from **Save bug**
holds again, one gesture at a time and at the recorded pace. It reports a throw, a
run that never settles, a missed frame, two runs that end differently, a scene that
a new viewport over the same state does not draw, a layer that stays while its
nodes move, and a state that is not the session's: a sentence per layer, then
where. A layer that looks wrong and is not proven to be is a lead, with an exit
code of its own (ADR 0145, Amendment 1).
