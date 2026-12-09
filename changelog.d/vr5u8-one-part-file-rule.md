### CHANGED — apeGmshViewer: one part-file rule in src/schema/partFile.ts (VR5-u8, #3273)

The viewer had two copies of the rule that recognises a partitioned run's
part file, `<stem>.part-<N>.ladruno`. One was in the reader, and the state
kept its own copy because it may not import from the reader. The rule now
lives in `src/schema/partFile.ts`, which both sides may import, with the
function that writes a part file's name. The reader, the file pairing in the
main process and the `.user.h5` path all read it from there. Behaviour does
not change: the two copies were the same case-sensitive regex, and a new test
pins it against the #3170 names.
