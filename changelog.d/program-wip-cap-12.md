### CHANGED — the program WIP cap is 12 (was 8)

- `scripts/program_probe.py::WIP_CAP` is now 12, so `open_program_pr.py`
  refuses at 12 counted program PRs and the probe flags `wip-over-cap`
  above 12. Maintainer ruling of 2026-12-05.
- The tests now derive their counts from `WIP_CAP` instead of hard-coding 8.
