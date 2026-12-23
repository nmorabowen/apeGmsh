### Changed: stepping with the Vectors card on costs about a third of what it did

On a synthetic building of 62k cells and 52k nodes, a step with the Vectors card on went from about 215 ms to 64 ms in
the viewport (25 ms of it is the deformed shape alone); nothing drawn changes. The thinning levels, decided at every step,
took most of it: a level that keeps every arrow is now found once instead of one pass at a time, and the records are
written straight into one array. `scripts/make_viewer_large_model.py` writes the building, to measure on. (#3459)
