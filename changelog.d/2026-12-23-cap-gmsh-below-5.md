### FIXED — apeGmsh installs gmsh 4.x, and a hung dependency canary reports (#3449)

`pyproject.toml` now asks for `gmsh<5`: a new install no longer picks up gmsh 5.0,
which apeGmsh does not support yet (#3483). The nightly canary fails a test that
hangs, with its Python stacks, and opens its issue also when the job is cancelled.
