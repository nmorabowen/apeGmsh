### CHANGED — `FORK_PIN` moves to `ladruno-v20261216` (`3775e2685`, the WP-306 MPM hardening merge)

The fork release apeGmsh tests against moves from `ladruno-v20261123b` to `ladruno-v20261216`,
571 fork commits later. The fork-build capability tables gain the new sha, each on a GitHub
compare that shows its floor commit as an ancestor. The fork's `mpm` parser now offers 48
subcommands, two more than before: `contact` (WP-232m, contact between particle bodies) and
`solver` (WP-306, the mode-A direct or matrix-free solve). apeGmsh offers neither yet, so both are
recorded as not offered. The fork's usage line leaves out `solver`, so
`scripts/refresh_mpm_fork_surface.py` names that gap in `USAGE_LINE_OMITS`. The script refuses the
entry once the usage line names `solver`.
