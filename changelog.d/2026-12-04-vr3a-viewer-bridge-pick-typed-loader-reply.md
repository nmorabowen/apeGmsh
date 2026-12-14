### CHANGED — apeGmshViewer: the page bridge is the preload's type, and loader replies are typed per op (#3185)

The renderer's side-effect module typed `window.viewer` with its own copy of
the page API. That copy is gone: `Bridge` in `apeGmshViewer/src/effects.ts` is
now picked from `PreloadApi` in `apeGmshViewer/src/main/ipc.ts`, so a door
renamed or retyped there fails the typecheck in one place. `openModel` is the
one door typed apart, from main's `model:open` answer, because the preload
answers it with the id of a bulk answer that the page takes.

In the loader process, a reply now carries the value of the op it answers
(`LoaderReply<V>`), so the loader client no longer casts a reply's value or
its requests. Nothing changes at run time: the messages on the wire, the
replay of open results files after a restart, and every `ok: false` answer of
a stopped loader are as before.
