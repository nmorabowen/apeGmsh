### FIXED — `tail_monitor` sees the frames a writer in another process appends after it opens the sink

`tail_monitor` refreshed each dataset through its low-level id
(`ds.id.refresh()`) and then read `ds.shape`. For a file opened read-only,
h5py caches the shape, and the dataspace its slice reader selects against,
on the high-level `Dataset`, and only `Dataset.refresh()` clears that
cache. The loop therefore kept the extent it saw at open: a reader tailing
a solver that was still writing yielded the frames already on disk and
then nothing more, until its timeout. It now calls `Dataset.refresh()`,
and still yields up to the shortest of `STEP`, `TIME` and `FRAMES`.

The writer-thread tests never caught it, because a reader that opens a
file its own process is writing shares the writer's read-write handle, so
h5py caches nothing. The new test runs the writer in a separate process,
appending `FRAMES`, then `TIME`, then `STEP` as the fork does, and checks
that the reader receives every frame appended after it opened.
