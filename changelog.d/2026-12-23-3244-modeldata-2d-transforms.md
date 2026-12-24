### FIXED — `ModelData` keeps a 2-D archive's `geomTransf` records (#3244)

`ModelData.from_h5(p).write(q)` dropped every transform of a 2-D bridge
archive with no warning: a 2-D line stores an empty `per_element_vecxz`,
`(1, 0)`, and `from_h5` skipped any vector shorter than three components.
The rewritten file had element rows naming a transform it did not hold, and
a deck replayed from it had no `geomTransf` line. The transform is now
carried with its type, tag and `-jntOffset`, so the rewrite puts back the
same group. A rewrite that an earlier version already made is not repaired:
rewrite again from the original archive.

`from_h5` now refuses by group name (`MalformedH5Error`) what it used to
skip: a vector of any other length below three, and a transform group with no
`per_element_vecxz` or no `per_element_emitted_tag`. No archive the library
writes has either.
