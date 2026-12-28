### FIXED — an MPM model refuses a ground-motion pattern, which its particles never felt

`ops.pattern.UniformExcitation` or `ops.pattern.H5DRM` beside `ops.mpm` members was written into the deck, and the
pinned fork release ran it without a word: the particles end exactly where they end without the pattern. Such a model
now refuses in every emit (`ops.tcl`, `ops.py`, `ops.h5`), before a file is written, and the message names what does
move the base of an MPM model: `ops.mpm.gridvel`, a prescribed grid velocity.

A model without `mpm` members is unchanged. An existing MPM deck script that declares one of these patterns stops
until the pattern is removed; removing it does not change the results.
