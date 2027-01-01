### ADDED — `ops.mpm.mode` and `ops.mpm.solver`: implicit MPM runs, for settlements, slopes and shaking

An MPM deck can now run the fork's implicit engine, solved without assembling a matrix (ADR 0134
Amendment 7). `ops.mpm.mode("quasiStatic")` finds an equilibrium per step, and
`ops.mpm.mode("implicit")` takes Newmark steps with inertia. `ops.mpm.solver()` writes the solver
settings into the deck: `tol=1e-5`, `max_iter=60`, `krylov=200` and `precond="twoLevel"`. It writes
`coarse_after=` only when given, and the fork's default of 80 holds otherwise; `coarse_after=0` saves
time on static slopes and on static models of 65,000 particles and more. Without `mode` the run is
explicit and the deck is the one it was. The default `precond="twoLevel"` needs a fork build with the
coarse grid (fork #1484); `precond="block"` runs on `ladruno-v20261216`.

The emit refuses what the implicit engine does not read: `wall`, `damping`, `safety`, `flip` with
`"quasiStatic"`, analysis commands such as `ops.system.UmfPack()`, and `analyze_steps=`. A
`LadrunoSANISAND` body beside `mode` is not offered yet. `ops.tcl(run=True)` and `ops.py(run=True)`
warn (`MPMThreadsWarning`) when `LADRUNO_THREADS` is not set, because the run then uses one thread.
