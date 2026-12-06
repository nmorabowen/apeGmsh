### FIXED — apeGmshViewer: a part file's name and stem are matched case-sensitively everywhere (VR5-g, #3264; #3170, #3171)

A model whose folder held `Model.part-1.ladruno` beside `model.part-2.ladruno`
opened on Windows or macOS with `Model.part-1.ladruno` in its results slot,
because pairing folded the stem's case, and the set reader then read the
parts of the stem `Model`, another set. Pairing (`main/pairing.ts`
`partSlot`) and the set reader (`reader/ladrunoParts.ts` `partSiblings`) now
find a set's parts through one function, `partsOfStem`, which compares the
stem exactly on every platform (owner ruling on #3171), so the slot is
always a part of the set that is read. The user file's path
(`state/reduce/user.ts` `userPathOf`) no longer takes `RUN.PART-0.LADRUNO`
as a part of `RUN`: its part rule is the fork schema's, case-sensitive, as
pairing's is.
