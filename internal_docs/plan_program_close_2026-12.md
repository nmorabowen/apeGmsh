# Plan: close the remediation program

**Status:** Live. Approved by the maintainer on 2026-12-23; wave 1 is done, wave 2 has one fix left in
three PRs, wave 3 waits for the maintainer's word. Updated 2026-12-25 at `main` f282c7235.
**Charter:** `internal_docs/program/PROGRAM.md` §8 (KPIs) and §11 (program end).
**Live state:** the last T handoff on [#1202](https://github.com/nmorabowen/apeGmsh/issues/1202). Where this
file and GitHub disagree, GitHub is right.

## 1. Where the program stands

The table below is the start, 2026-12-23. **On 2026-12-25:** 18 files over 2,000 lines (target 15);
`apesees.py` 11,575 lines (target met); the retirement ledger is empty, so the date of 2027-01-10
is no longer a risk; `nd.py` is split, `mesh/_compose.py` and `_femdata_h5_io.py` are not; all nine silent
wrong results of §4 are fixed. The other rows were not measured again.

The charter closes the program when chains A, B, C, N, X, S1–S3 and K0–K2 are done, the §8
KPIs are on target, and the structural targets are met.

| Close criterion | State | Value |
|---|---|---|
| Chains A, C, S1, S2, K0, K2 | Done | By their own done-when |
| Chains B, X, K1 | Done as written, needs one ruling | §2, rulings 1 and 6 |
| Chain N | Done | N2's box is unticked, but the issue it waits on (#1247) is closed |
| **Chain S3** | **Not started** | `nd.py`, `mesh/_compose.py`, `_femdata_h5_io.py` are unsplit |
| **Files over 2,000 lines** | **Not met** | 21, target 15 or fewer (16 in October) |
| **`apesees.py`** | **Not met** | 12,025 lines, target 11,787 or fewer |
| Fix share, last 4 weeks | Met, will not hold | 18 of 176 = 10.2%, target 15% or less |
| Red `main` | Met | 1 episode this week, 0 the week before; target 1 or fewer a week |
| `live-fork` streak | Met | 39 scheduled nights, target 14 |
| Lost work | Met | 0 in 4 weeks |
| Lazy cross-package imports | Met | 68.3%, target 73.14% or less |
| Index-touch share | Met | 3.4%, target below 20% (one measurement, not re-derived) |
| Legacy viewer code | Met | Qt viewers deleted; 397 lines of app launcher remain |

So the charter still requires S3, four more pure moves, and the ledger work in §3.

### Two dates

- **2027-01-10, 19:00 Ecuador.** All nine rows of `retirement_ledger.toml` expire. The ledger
  test, run with future dates, reports 0 problems on 01-10, 5 on 01-11, 8 on 01-12 and 9 on
  01-13. It runs in `lock-tests`, so `main` and every PR go red and nothing can land.
- **Already here: gmsh 5.0.0**, on PyPI since 2026-12-18. Both `pyproject.toml` and the
  published apeGmsh 2.0.0 ask for `gmsh` with no upper limit, so a new install gets it.
  - Conformal wall cages crash the process.
  - `recombine()` after `generate(3)` deletes the volume mesh.
  - Weighted partitioning raises, or cuts badly without a message.
  - CI is pinned to 4.15.2, which is why `main` stays green while the canary hangs.

## 2. Rulings

The maintainer approved all nine as recommended on 2026-12-23 ("Start wave 1"). They are recorded on
[#1202](https://github.com/nmorabowen/apeGmsh/issues/1202#issuecomment-8008823814).

| # | Question | Recommendation | Consequence |
|---|---|---|---|
| 1 | What counts as closed? | Read chains B and X by their written done-when. State in §11 that M, AS, A136, R and P0 are outside the close, as V already is. Drop #2007 (replaced by #3378). | Without it the end is undefined |
| 2 | Do the silent wrong results go in the final batch? | Yes: the ten in §4. The charter does not require them. | Adds about ten small PRs |
| 3 | How is the fix share measured at close? | Leave out fixes of defects that predate the program. Record both numbers. | With this plan's fixes the raw share is about 25% by 01-10. Holding 15% would mean postponing bug fixes to protect a number |
| 4 | "No new file crossing 2,000 lines": eight files crossed since October. | Accept 15 or fewer at close as meeting the target. | Otherwise all eight must come back under the line |
| 5 | Ledger rows (§3) | Remove six, keep three as permanent and delete their rows. | Removes public deprecated names: `g.constraints.mortar`, four `set_*_by_physical` |
| 6 | K1: four modal verbs are neither archived nor refused. | Make them refuse; give the other four rows a reason and a review date (#1841). | Closes K1 without an exception |
| 7 | gmsh | Cap `gmsh<5` on `main`, and publish 2.0.1 from tag `v2.0.0` plus the cap only. gmsh 5 support is normal work after the close. | `main` has changed far too much since 2.0.0 for a patch release |
| 8 | jaabell's branches | Agents push merges and fixes through maintainer edit (all 13 PRs allow it). Park #3242, #3248 and #3175. | The parked three emit flags the pinned fork does not have |
| 9 | A136 | Land #3223 now, and #3222 after its rebase and a new review. | The 2026-12-13 approval is only on record second-hand, and #3222 fails on today's `main` |

**Only the maintainer can do these:** publish 2.0.1; web-merge the PRs that carry an accepted
ADR (#3388, #3377) or amend one (#3152); approve each `human-gate` PR, which means the ledger PRs
and the charter close record.

## 3. Ledger rows

| Row | Action | Size |
|---|---|---|
| `xfail-tag-plan-oracle` | Remove: the xfails cannot fire any more (745 passed, 0 xfailed) | XS |
| `xfail-partitioned-parallel-plain` | Replace the xfail with an assertion of today's behaviour | XS |
| `facade-core-rebar-composite` | Remove the file; only two tests use it | XS |
| `facade-core-defs-shims` | Remove; repoint 6 source files and 13 tests | S |
| `deprecated-constraints-mortar` | Remove; update docs, skill and index | S |
| `deprecated-by-physical-aliases` | Remove; the published docs still teach them | S |
| `modeldata-gaps-g1-g5` | Delete the row: the 2026-10-06 ruling already kept `ModelData` | XS |
| `grandfathered-fork-members` | Delete the row: a shrink-only test already holds the 42 names | XS |
| `studio-spin-out` (#3205) | Cancel the spin-out and keep Studio in the tree, held by its line ratchet | XS |

**Fallback:** if L2 below has not landed by 2027-01-08, re-date its rows that day.

## 4. Silent wrong results

All were reproduced on `0dec11407`, except #3180's current-pin build and the beam-diagram
item, which were read in source.

| Slice | Defect | Fix | Files |
|---|---|---|---|
| B1 #3231 | A partitioned archive drops a repeated load, element load, `sp` or mass. Two equal tractions replay at half the load. | Add the rank occurrence to four keys, as #3229 did | `emitter/_h5_verbs_model.py` |
| B2 #3244 | `ModelData.from_h5` then `write()` loses a 2-D model's transforms | Accept the empty 2-D vector | `model_data.py` |
| B3 #3245 | Derived rotational mass depends on the distance to the origin (1.92 becomes 55.25 at a shift of 1000) | Centre on the element | `resolvers/_mass_resolver.py` |
| B4 #3180 | The Tcl deck applies a full-span 3-D trapezoid as uniform: 10 instead of 15 | Write it as two halves | `emitter/tcl.py` |
| B5 #3487 | DXF import straightens polyline arcs, misplaces mirrored arcs, and drops ellipses and fit-point splines | Convert, or refuse by name | `core/_model_io.py` |
| B6 #2700 and a new issue | A bracketed file name reads one part of two; the beam-diagram reader hides refusals | Escape the name; let the refusal through | `results/readers/*_multi.py`, `results/_beam_diagrams.py` |
| B7 #2420 | A varying line load repeats its full ramp on every element | Map each element onto the line | `resolvers/_load_resolver.py`, `core/LoadsComposite.py` |
| B8 new issue | `g.masses.*` on a mesh selection gives zero mass | Refuse by name, as #3154 does for loads | `core/MassesComposite.py` |
| B9 #2434 | A tet10 deck on stock OpenSees runs six times too soft | Refuse fork-only classes on a stock target | `emitter/caps.py`, `emitter/h5.py`, `emitter/live.py`, `apesees.py` |

`emitter/h5.py` is at 1,949 lines, so B9 must put new code in a mixin module or it adds a file
over the line.

## 5. Waves

Slices in one wave own different files unless an order is given.

### Wave 1: deadlines and independent fixes

**Done 2026-12-23.** Every item below is on `main`, which is green at bac3dde881ad: U1 #3486,
B1 #3490, B2 #3492, B3 #3489, B4 #3495, B5 #3494, B6 #3493, P1 #3445, P2 #3223, S0 #3498,
L1 #3488 and L2 #3507. #3505 was added to give the lazy-import ratchet room for L1. The
ledger is empty, so the fallback of 2027-01-08 is not needed. One follow-up is open: #3508,
which refuses `derive_rotational=True` (#3491), waits for an owner choice.

| Slice | Content | Class |
|---|---|---|
| L1 #3485 | Ledger: both xfails, the rebar facade, and the three rows to delete | mechanical, `human-gate` |
| L2 | Ledger: `defs` shims, `mortar`, `by_physical`. After L1 | mechanical, `human-gate` |
| U1 #3484 | `gmsh<5`; the canary reports a timeout and prints a stack when a test hangs | mechanical |
| B1–B6 | §4. Cards #3231, #3244, #3245, #3180, #3487, #2700 | semantic |
| P1 | Land #3445: it fixes a bug that is in office build 0.1.0 | review, land |
| P2 | Refresh #3223, review, land | review, land |
| S0 | Move the modal-deck block (about 420 lines) out of `apesees.py`, to about 11,600 | mechanical |

### Wave 2: load PRs, remaining fixes, first splits

**On `main` by 2026-12-25:** every row of the table below. P3 #3247, #3291; P4 #3204, #3154, #3153, #3152;
B7 #3561; B8 #3520; B9 #3517; P5 #3222; K1 #3515; S3-a #3522; M1 to M3 #3527, #3532, #3534.

**Found on the way and also on `main`:** B10 #3508 (`derive_rotational` removed), B11 #3539 and #3538 (targets take
their own nodes and elements), #3536 (warning for old pressures), D2 #3541, B15 #3548 (ties on faces that are not
horizontal; fork PR 1491), B16 #3550, B13 #3546 (parts give their own nodes), #3556, B17 #3553 (sections), B18 #3554
(cuts), B21 #3561 (line loads), B20 #3560 (`dim=`), B19 #3558 (nested sessions).

**Left:** parts, groups and labels lose faces and edges. One plan in three PRs, in this order: #3544 (fragments,
slices, duplicates; PR #3569 in review), #3564 (moves), #3565 (cut, intersect, fuse; the old search in `Labels.py`
goes). The plan, its oracle and the prototypes are on branch `design/3544-names-follow`, folder
`internal_docs/design_3544/`.

| Slice | Content | Order |
|---|---|---|
| P3 | #3247 and #3291 | Any time |
| P4 | #3204, #3154, #3153 (fix two failing tests first), #3152 | In that order, after L2 |
| B7, B8 | §4 | B7 after #3152, B8 after L2 |
| B9 | §4 | After S0 and B4 |
| P5 | #3222: rebase, add the two new declaration stores, clear its handoff debts, new review | After #3223 and B3 |
| K1 | Four modal verbs refuse; dated reasons on the rest (#1841) | Any time |
| S3-a | Split `material/nd.py` by physics family | After #3479 lands or is parked |
| M1–M3 | Get `_mpco.py` (92 over), `beam_column.py` (142 over) and `stage_emit.py` (204 over) under the line | One at a time |

### Wave 3: last splits and the close

**Not started: needs the maintainer's word.** Counted on 2026-12-25: the two splits take 18 files to 16, so
`tcl.py` (2,291) is needed too, and nothing else may cross the line. `LoadsComposite.py` (2,669) is the margin.
Two ADR PRs of row D1 (#3388, #3377) conflict with `main` and need a merge before the maintainer can land
them; #3519 is ready for the maintainer. Follow-ups without a card are listed in #3571.

| Slice | Content | Order |
|---|---|---|
| S3-b | `mesh/_compose.py` into a package | After S3-a |
| S3-c | Split `_femdata_h5_io.py` per record kind | After S3-b and #3152 |
| S3-t | The three comment-trim PRs that S3 asks for | After each split |
| D1 | #3388 and #3377 (web merges), then the user skill: it still describes the Qt viewers and teaches mass keywords that do not exist (#1933) | Any time |
| Close | Measure every KPI on one day, post the table on #1202, land the charter close record, close the chain issues | Last |

S3 plus M1–M3 gives exactly 15 files, with no slack. If another file crosses the line, `tcl.py`
(258 over) is the reserve.

## 6. How it runs

- **One coordinator, this session, as T.** It posts "New T is live" on #1202, holds the landing
  token, files the cards and lands the PRs. It writes no slice itself.
- **Slices run as workflows, up to four slices in each:** build in a worktree, review, fix,
  re-review, at most three rounds. Each slice opens one PR and stops at "approved at this SHA";
  only the coordinator lands or closes anything. PROGRAM.md §4 allows this once the maintainer opts in.
- **Models and effort** are the charter's pins (`.claude/agents/prog-*.md`), not chosen per call:

| Work | Agent | Model and effort |
|---|---|---|
| Coordinator (this session) | T | Opus, high |
| B1-B9, K1, P5, the fix in #3153 | `prog-builder-opus` | Opus, high |
| S3-a, S3-b, S3-c | `prog-builder-opus` | Opus, high: import cycles and locks that read source |
| U1, L1, L2, S0, M1-M3, S3-t, merging `main` into PR branches | `prog-mechanic` | Sonnet, medium |
| Every review, always in a fresh context | `prog-reviewer-opus` | Opus, high |
| KPI table at the close | `prog-auditor` | Haiku, low; the coordinator re-checks each number |

- **Reviews go beyond the charter's minimum:** the ledger removals and the S3 splits get an Opus
  review although they are mechanical, because S5-b weakened a lock without any test noticing.
- **No Fable and no max effort.** Nothing here is an irreversible design decision, and Fable
  needs a reason and the maintainer's yes (ruling of 2026-10-30).
- **Landing is serial.** Up to three PRs with separate files can land on one green `main` run, and
  a run takes 25 to 35 minutes. About 35 PRs is at least 6 hours of CI, before reviews and rework.
- **At most four builders at once, and none below 5 GB free.** Drive C: had 10 GB free on
  2026-12-23, down from 47 GB the day before. The largest new block is `%TEMP%` (at least 12.5 GB in
  40 hours), which includes another session's large matrix files. Four Python worktrees fit; free space before the viewer and split work.
- **Precedent:** S4, S5-a and S5-b, three splits of this kind, landed in one session on 2026-10-18.

**Stop and ask** when a `human-gate` PR is ready, a fix changes results beyond its card, `main`
goes red twice in a week, or a split needs more than two fixes.

## 7. Issues to close

Each needs a closing comment that names the proof.

- **Proof checked twice:** #1767, #2637, #2451, #1585, #2506, #2443, #2345, #2024, #1421, #3299,
  #1541, #2845, #2126, #2348.
- **Run the issue's own reproducer first:** #1635, #2381, #1580, #1637.
- **After the rulings:** #3205, #2007, #1692 (needs `human-gate`), and the chain issues.

## 8. Continues after the close

- **Viewer (chain V):** #3446, #3447, #3395, #3396, #3374, #3151. #3374 should be split, and its
  "relative to a step" field overlaps #3447.
- **Fork (chain F):** #2680, #2480 and #2922 are silent wrong answers in the fork. They need an
  owner even though the charter does not count them.
- **Features:** A136-S1 (#3367), MPM two-phase (#3122), `OpenSeesModel.submodel` (#3312),
  ADR 0131 (#2079, #2454, #2787), K3 and K4.
- **Not traced:** #2390 reports a near-zero dynamic response with Lagrange and Linear. It has no
  chain; read it before the close.
- **gmsh 5 support:** 24 known test failures, about half of them test-only.

## 9. What was not checked

- The canary's hang was found on Windows, where the same test crashes. The Linux hang itself was
  not reproduced.
- No split was tried. Import cycles or tests that read source files may add work.
- The weekly kill criteria (product share, ready-to-merge time) were not measured. There has been
  no weekly triage since 2026-11-10.
- About 25 open issues outside the chains were not read, among them #1277, #1261, #1280 and #2668.
