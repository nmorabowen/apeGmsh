To add a bug as a regression, once it is fixed: save it again on a committed fixture (never on a client's model), copy the `.apebug.json` here, make its `files` paths relative to this folder (`../../../fixtures/<name>`) with `mtimeMs` null, and set `picture` to null.
`replay.test.ts` replays every file here and expects no finding, lead or warning; check that it fails with the fix taken out.
