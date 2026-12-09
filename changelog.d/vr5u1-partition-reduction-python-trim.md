### FIXED — apeGmshViewer: a part set reads PARTITION_REDUCTION as Python does (#3262)

The viewer trimmed a nodal result's `PARTITION_REDUCTION` only at the end and
kept its case, so it refused `"sum"` and `" SUM"` and read `"SUM\t"` as SUM, where
Python's `node_partition_reduction` reads the first two as SUM and refuses the
third. It now trims NULs and spaces from both ends and upper-cases the text, as
Python's `strip("\x00 ").upper()` does, so a part set gets the same NONE, SUM or
UNSUPPORTED verdict, or the same refusal. One difference remains: h5wasm cuts a
string at its first NUL, so a value that starts with a NUL reads as `""` and is
refused, where Python reads past the NUL.
