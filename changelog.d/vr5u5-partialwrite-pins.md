### CHANGED — apeGmshViewer: partialWrite's inspectAt, held codes and partial pattern are pinned; ipc and source show requests through inspectAt (#3351)

`test/main/partialWrite.test.ts` now pins `inspectAt`'s depth and its
fallback when `inspect` throws, holds the held codes to exactly EPERM, EACCES
and EBUSY over every `os.constants.errno` code, and checks that the sweep
leaves an empty-token partial and a name with another character in place of a
literal `.`. The `shown` of `main/ipc.ts` and `main/source.ts` each carried a
copy of the same `inspect` call; both now call `inspectAt(3)`, which has the
same options, so every refusal reads as before.
