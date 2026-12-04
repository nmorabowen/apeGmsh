### CHANGED — apeGmshViewer: one case-sensitive `.part-N.ladruno` name rule (#3163)

The viewer named a partitioned run's part file with three copies of one rule,
and they disagreed on case: the reader's one-file guard was case-sensitive, while
part discovery and file pairing accepted any case. Now `reader/ladruno.ts`
`partFileOf` holds the fork schema's "File identity" regex exactly, case-sensitive
(owner ruling 2026-12-03, as Python's `_ladruno_multi` reads it), and part
discovery and pairing read it. `X.PART-0.LADRUNO` is no longer opened as a part
set: it is a `.ladruno` of the stem `X.PART-0`, and the reader refuses it by its
INFO manifest when it is one part of a partitioned run. Lower-case part names
pair and open as before.
