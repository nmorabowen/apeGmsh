### CHANGED — apeGmshViewer: no module-level memo in the renderer or the state; the render contract's ratchets in one file (ADR 0145 S2b)

The renderer's module-level memos are gone. The contour's node columns, element join, FEM ids and vertex corners, the
caps' solid table and drawn subset, and the line diagram's last build are each a `WeakMap` keyed by the object they
are computed from (the node-id column, the declarations, the mesh, the join, the table), so two viewports or two runs
in one process never share a slot. The user-result and difference columns are no longer module holders: each feed
keeps its own, and the viewport holds all three column contours in `SceneInputs.held`, where the surfaces and the
caps read them. A `--snapshot` of a window showing a user result states it from the column on screen: the
snapshot's manifest input now carries it. The arrow-sizing test hook compiles its expressions per call, and the line diagram's object digest
uses random tokens in place of a module counter. The plan of a node-located element field was keyed by strings alone,
so one run could be handed another's plan; its key now names the declarations, blocks and blobs it reads. Nothing
drawn changes.

`test/contract/moduleState.test.ts` now also lists module-level `const` containers that something mutates (in their
file or from any importer, through a barrel too; a call's result such as `Object.create(null)`, each name of a
destructuring, and a top-level class's static fields included), a closure counter in a top-level IIFE, any other
module-level instance, and `memoSelector` slots. `WeakMap` and `WeakSet` memos are listed apart (`weak`): growth there
is a diff review checks for its key, where the other lists are a maintainer gate. The
module-level `let` count goes from 11 to 1 (the renderer entry's mounted combination panel). That list, the kernel
and positions importer pins, the `KNOWN` ledger's length and the idle-frame pins now live in
`apeGmshViewer/scripts/adr0145-baseline.json`, read fail-closed by every test that holds one, so raising any of them
is one visible diff; an idle-frame key that names no walked fixture fails. The scene oracle's per-move fresh run is now fresh: it shares no memo value with the live run.
