### CHANGED — `FORK_PIN` moves to `ladruno-v20270102` (`9589ac474`)

The fork release apeGmsh tests against moves from `ladruno-v20261216` to `ladruno-v20270102`,
1327 fork commits later. **The new release corrects results that were wrong without a message**, so a
model can answer differently on it: its [release notes](https://github.com/nmorabowen/OpenSees/releases/tag/ladruno-v20270102)
list what to run again. Two changes show up in apeGmsh without a wrong result: the fork now refuses
`eleLoad -selfWeight` on elements that used to drop it silently, among them beam-columns, trusses and
`ASDShellQ4`, so `p.self_weight(...)` on such a group stops the run; and a profile holds no CPU time per
scope any more, because the fork measures it only with `profiler start -cpu`, which apeGmsh does not
write yet. The fork-build capability tables gain the new sha, each on a GitHub compare
that shows its floor commit as an ancestor. The fork's `mpm` parser now offers 53 subcommands, five
more than before: `tie`, `baseAcceleration`, `seam`, `opening` and `tangent`. apeGmsh offers none of
them yet, so all five are recorded as not offered. The fork's usage line names `solver` now, so
`USAGE_LINE_OMITS` in `scripts/refresh_mpm_fork_surface.py` is empty.
