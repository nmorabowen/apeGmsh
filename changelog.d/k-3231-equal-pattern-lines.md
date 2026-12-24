### FIXED — A partitioned `ops.h5()` keeps both of two equal `load`, `sp`, `eleLoad` or `mass` lines (#3231)

Two equal loads in one pattern write two lines in the bridge deck, and they
add up. A partitioned `ops.h5()` stored only one row: the capture drops a
line another rank already wrote (ADR 0027 INV-1), and it took the second
load for such a copy. The archive, and any deck or run replayed from it,
then carried half the load, with no warning. The same held for two equal
surface tractions, two equal `sp` lines, two equal `beam_uniform` loads,
and, inside a stage, for all of these. A node whose `mass` was set to A,
then B, then A again with `overwrite=True` replayed with B.

A `load` was also lost when the two equal lines came from two ranks: line
loads on members with rigid end zones (`jnt_offset`) that meet at a joint
on a partition boundary, such as the self-weight of two equal columns, one
above the other. The replay carried one column's share on that joint.

The capture now tells a copy on another rank from a second equal line on
the same rank, as it already did for the constraint verbs (#2531, #2970),
and it stores every `load`, because the bridge never writes a copy of one.
The bridge's own decks were always right.

**Write these archives again:** any `model.h5` written by `ops.h5()` from a
model with two or more partitions that repeats an equal load, prescribed
displacement or element load inside one pattern, sets a node's mass back
to an earlier value, or has equal line loads on members with rigid end
zones that meet at a partition boundary. An old file opens and replays without a warning, with
the repeated lines missing. Rewriting changes its `model_hash`. Archives of
unpartitioned models, and of partitioned models whose deck has no repeated
line, are unchanged, hash included.
