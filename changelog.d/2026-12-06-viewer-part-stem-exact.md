### FIXED — apeGmshViewer: a part file's name and stem are matched case-sensitively everywhere (VR5-g, #3264; #3170, #3171)

Pairing (`main/pairing.ts` `partSlot`) and the set reader
(`reader/ladrunoParts.ts` `partSiblings`) now find a set's parts through one
function, `partsOfStem`, which compares the stem exactly on every platform
(owner ruling on #3171). Before, pairing folded the stem's case on Windows and
macOS, so `Model.part-1.ladruno` could fill the results slot of `model.h5` while
the reader read the parts of `Model`, a different set. A path whose case
differs from the files on disk is now refused, and the message names the
spelling on disk. Before, on a case-folding disk, opening `RUN.h5` beside
`run.part-1.ladruno` silently dropped the results, and opening it beside
`run.part-0.ladruno` failed with a TypeError. The user file's path
(`state/reduce/user.ts` `userPathOf`) no longer treats `RUN.PART-0.LADRUNO` as
a part of `RUN`: its part rule is the fork schema's case-sensitive rule, as
pairing's is.
