### FIXED — `tail_monitor` no longer kills the process writing the sink on Windows

`tail_monitor` opened the monitor sink SWMR-read with HDF5 file locking
on, and HDF5 holds a SWMR reader's lock for as long as the file is open.
On Windows that lock is mandatory, so the writer's next flush failed with
`file write failed ... errno = 13, 'Permission denied'` and the writing
process died: a viewer or notebook tailing a live run killed the run's
monitor output. The module docstring called this a quirk of networked
filesystems and told the caller to set `HDF5_USE_FILE_LOCKING=FALSE`
before importing `h5py`, which a process that has already imported it
cannot do, because HDF5 reads the variable when it initialises.

`tail_monitor` now opens the sink with `locking=False`, the same tail read
the `.ladruno` reader prescribes (`SWMR_TAIL_READ`), so no environment
setup is needed. On a stack too old to take the flag (h5py before 3.5,
HDF5 before 1.10.7, or 1.12.0) it opens as before. When this process
already has the file open, HDF5 refuses a second handle with a different
locking flag, so `tail_monitor` then opens with the default; HDF5 reuses
the open file there and takes no new lock. An explicit
`HDF5_USE_FILE_LOCKING=TRUE` still wins over the per-file flag.

A new cross-process test runs the writer and the reader with the variable
unset. It fails on Windows without the fix; on Linux `flock()` is advisory,
so it passes there either way.
