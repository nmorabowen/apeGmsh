### TESTS — viewer: a real viewport runs in Node; scene oracles O1–O3 (ADR 0145 S1)

`Viewport` now takes what it needs from the page through a `ViewportHost`
(`apeGmshViewer/src/renderer/viewportHost.ts`): the WebGL renderer, the
selection halo, the key target, animation frames and resize observation. The
app passes nothing and gets `pageHost()`, which does what the constructor did
before. A test passes its own host (`test/contract/headless.ts`: a renderer
that records renders, a frame queue it flushes, no DOM), so the whole viewport
runs through `onState` over the harness store.

`apeGmshViewer/test/contract/scene.test.ts` checks three rules on every
contract fixture, over a scripted walk and seeded random walks
(`APEGMSH_SCENE_SEEDS`, 4 per PR):

- **O1 path independence:** after each settled move, the live scene equals a
  fresh viewport's that replays only the final state; at each walk's end the
  fresh run is in a worker thread, with its own module-level memos.
- **O2 no silent change:** after every dispatch, a scene that differs from the
  last frame drawn has a frame pending. It fails on the reference-ghost bug of
  #3400 when that bug is put back.
- **O3 one writer:** within one sync pass, each object's `visible` and each
  buffer's `needsUpdate` has one writer.

Divergences found and not fixed here are in a `KNOWN` ledger that may only
shrink: today, three properties with two writers in one pass (the mesh edges'
and the reference ghost's children's visibility, written by both
`applyVisibility` and `redeform`).
