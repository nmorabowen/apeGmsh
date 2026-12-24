### FIXED — A partitioned `ops.h5()` keeps both of two equal `equalDOF`, `rigidLink` or `rigidDiaphragm` records (#2970)

Two equal records of one of these kinds write two lines in the bridge deck,
flat or inside a stage. A partitioned `ops.h5()` stored only one row: the
capture drops a line another rank already wrote (ADR 0027 INV-1), and it
took the second record's line for such a copy. The replay then wrote one
line fewer than the bridge deck and warned that it left a record out.

The capture now tells a copy on another rank from a second equal line on
the same rank, as it already did for equation ties (#2531), so the archive
stores one row per line and replays to the bridge deck. An archive written
before this fix still replays one line short, with the same warning; write
it again to replay both. `equalDOF_Mixed` is unchanged: the H5 deck still
refuses it (ADR 0069).
