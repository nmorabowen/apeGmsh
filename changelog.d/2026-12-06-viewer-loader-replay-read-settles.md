### FIXED — apeGmshViewer: a results read queued behind a dying replay settles (VR5-j, #3202)

When the loader process stopped, the next results read started a new one,
which opens the old results files again before any other read of them. If
that new process stopped too while the read waited for those re-opens, the
read was posted to the stopped process and never answered: `waiting()` stayed
at 1 and the page waited forever. The read now waits from the moment it is
asked, so a process that stops first fails it with its exit code
(`ok: false` with why, as any read of a stopped loader answers), and it is
never posted. Types only besides: the client's private `send` types each
read's answer from the op or call it posts, so a read typed as another op's
answer no longer typechecks. Nothing changes on the wire.
