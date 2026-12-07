### CHANGED — apeGmshViewer: the two writers share one main/partialWrite.ts (VR5-b, #3276)

The combination save (`src/main/combinations.ts`) and the workspace save
(`src/main/workspace.ts`) each carried their own copy of the
replace-through-a-partial machinery. It now lives once in
`src/main/partialWrite.ts`: the `<file>.<host>-<pid>-<token>.partial` name,
the held errno codes (EPERM, EACCES, EBUSY), the rename over the target with
the unlink of a failed save's partial (`PartialWrite`), the dead-partial sweep
and its name pattern, and the refusal detail's `inspect`. Messages, refusal
kinds and on-disk names are unchanged; `test/main/partialWrite.test.ts` pins
each shared piece.
