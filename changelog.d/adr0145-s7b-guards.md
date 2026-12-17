### CHANGED — apeGmshViewer: the layer syncs return nothing, and three more frame guards are gone (ADR 0145 S7b)

The digest scheduler (S7a) decides whether a pass needs a frame, so the answers
the layers gave it are dead weight. Every layer sync (`LayerSpec.sync`,
`LayerSet.sync`, the loads, reactions, vectors, supports, principal, springs,
cracks, gauss, hinges, line-diagram, entities, caps and clip syncs, and the plane
gizmos' and building marks' own) now returns nothing, and the viewport no longer
combines them. The `requestRender` calls the gizmo sync, the building marks' sync
and the panel slider's release made after a state-driven write are deleted (14
call sites to 11: the ratchet in `scripts/adr0145-baseline.json` is lowered).

What those guards covered is recorded in the digest instead: the plane gizmos
count what changes their handles (`version`), and the building marks count what
they redraw (`version`), and the viewport mixes both, with the handles' visibility,
into the digest as extras beside the theme and the section planes. A changed
section plane, a handle switched on or off, the traces shown or hidden, and a
panel slider held and released each draw a frame with no guard
(test/contract/missedFrame.test.ts, with a mesh open). The handles' visibility and
the marks' version are defensive extras: nothing at the Viewport level isolates them
(the marks' is unit-tested in test/building/camera.test.ts). The tests that read a sync's answer now read the scene digest of
the layer's root (`drew` in test/sceneFeed.ts), or what the layer held of its build.
