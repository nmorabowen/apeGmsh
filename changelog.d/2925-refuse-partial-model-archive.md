### CHANGED — an MPCO or `.ladruno` element read refuses a `model_h5=` that describes only part of the recorded elements (#2925)

The fem id ↔ ops tag translator decided all or nothing. When the bound
`model.h5` paired some of the ops tags the result files record but not
all of them (an archive from a slightly different run), every element
read passed through untranslated, so fem id 1 read ops tag 1, another
element's row, under only a `WarnElementTagPairingMissing`.

Every element read through such an archive, filtered or not, now raises
`ElementArchivePartial` (a `ValueError`). The message says it describes
N of the M recorded elements and names the first ops tags it does not
know. A multi-partition set is judged once, on the union of every
partition's tags. An archive that knows none of the recorded tags (an
unrelated stub `model_h5=`) still passes reads through with the warning,
and one that knows all of them translates as before (#2066). Pass the
`model.h5` that the run which wrote the files emitted. A `model.h5` that
`ModelData` wrote before #3230 stamped file-internal element ids, so it
refuses; the message says to rebuild it with `ModelData(fem)...write()`.
