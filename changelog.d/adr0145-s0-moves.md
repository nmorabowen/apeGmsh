### FIXED — apeGmshViewer: the hinge markers follow the hidden list, not its length; one throwing store listener no longer silences the rest (ADR 0145 S0)

The hinge layer keyed its rebuild on `visibility.hidden.length`, while the builder filters by membership, so swapping
one hidden set for another of the same size (an `isolate` of one element after an `isolate` of another) left the old
markers on screen. It now keys on the hidden list itself. `Store.dispatch` ran its listeners in a bare loop, so one that
threw stopped every listener after it and left the effects, the layers and the panels out of step with the state; it now
runs them all and then rethrows (an `AggregateError` when several threw), so the failure stays loud.

The contract test (`test/contract/layers.test.ts`, C3) no longer replays a hand-written list: `test/contract/moves.ts`
holds one entry per store event, checked for exhaustiveness by `tsc`, with atomic moves (an isolate or a same-size
swap rewrites the whole hidden list in one dispatch) and seeded random walks. Each event that draws nothing a layer
reads is skipped with a reason. The CapLayer exemption now says what is true: caps deform on a path of their own and join
`SceneInputs` in slice S5.
