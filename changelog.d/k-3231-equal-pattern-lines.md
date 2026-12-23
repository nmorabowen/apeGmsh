### FIXED — A partitioned `ops.h5()` keeps both of two equal `load`, `sp`, `eleLoad` or `mass` lines (#3231)

Two equal loads in one pattern write two lines in the bridge deck, and they
add up. A partitioned `ops.h5()` stored only one row: the capture drops a
line another rank already wrote (ADR 0027 INV-1), and it took the second
load for such a copy. The archive, and any deck or run replayed from it,
then carried half the load, with no warning. The same held for two equal
surface tractions, two equal `sp` lines, two equal `beam_uniform` loads,
and, inside a stage, for all of these. A node whose `mass` was set to A,
then B, then A again with `overwrite=True` replayed with B.

The capture now tells a copy on another rank from a second equal line on
the same rank, as it already did for the constraint verbs (#2531, #2970),
so the archive stores one row per line. The bridge's own decks were always
right.

**Write these archives again:** any `model.h5` written by `ops.h5()` from a
model with two or more partitions that repeats an equal load, prescribed
displacement or element load inside one pattern, or sets a node's mass back
to an earlier value. An old file opens and replays without a warning, with
the repeated lines missing. Rewriting changes its `model_hash`. Archives of
unpartitioned models, and of partitioned models with no repeated line, are
unchanged, hash included.
