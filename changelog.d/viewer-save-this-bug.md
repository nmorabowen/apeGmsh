### ADDED — apeGmshViewer: "Save bug" writes what is open and what you did to a file that replays

When something looks wrong, press **Save bug** in the header, Ctrl+Shift+B, or run
Save Bug from Spotlight. A save dialog asks where the `.apebug.json` goes. It
holds the open files' paths, size and date, the gestures since the model was
opened, the errors the window caught, and a picture of the window. It names your
files and groups, and the app sends it nowhere.

`node scripts/replayBug.ts <file.apebug.json>` replays it without a window, one
gesture at a time and at the recorded pace, and reports a throw, a run that never
settles, a missed frame, two runs that end differently, a scene that a new
viewport over the same state does not draw, a layer that stays while its nodes
move, or a state that is not the session's (ADR 0145, Amendment 1).
