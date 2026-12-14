# apeGmsh remediation program: charter

**Status:** Active since 2026-09-28.

**Board:** #1203 (pinned). **Panel papers:** #1192.

**Sources:**
- `internal_docs/plan_architectural_strains_2026-09.md`, the assessment, with errata E1–E7.
- `internal_docs/plan_expert_panel_2026-09.md`, the panel's decisions.

This file is the **static** charter: roles, rules, the chain map and the templates. It changes only at weekly triage (#1202). **Live state is on GitHub**:
- the chain issues;
- the slice issues;
- handoff comments;
- the board.

Never keep program state in private memory.

## 1. How the program runs

One session is one **link** of a **chain**. A session is started from a task chip (or by hand) with `/apegmsh-program <link>`.

The orchestrator:
1. boots from the chain issue and its last handoff;
2. checks the link's gates;
3. splits the link into slices (GitHub issues, with slice cards as their bodies);
4. dispatches pinned-model workers;
5. verifies and lands what its merge rights allow;
6. posts a handoff;
7. queues the next link as a chip.

The orchestrator **never implements**, and its context stays small. It reads issue text and worker reports of at most 300 words.

**Quality first, then token-efficient.** Run one worker per slice and continue it with SendMessage rather than starting fresh. Use the cheap pinned roles for measurement and mechanical work. Navigate with `nav.py` and ranged reads, never whole large files. Batch `gh --json` queries, or use `git log --first-parent`, instead of many single calls. Keep reports to 300 words or fewer, file side-quests as issues, and run at most 3–4 sessions at once.

## 2. Roster

Model and effort are pinned in `.claude/agents/prog-*.md`, so routing depends on the slice type, not on per-call judgment.

| Agent | Model | Effort | Tools | Use for |
|---|---|---|---|---|
| `prog-mechanic` | Sonnet | medium | edit, own worktree | Pure moves (codemods), deletions with proofs, lint rules, CI plumbing, fragments, table derivations |
| `prog-builder-opus` | Opus | high | edit, own worktree | Semantic slices with oracles |
| `prog-builder-fable` | Fable | high | edit, own worktree | Semantic slices with oracles (alternate family) |
| `prog-architect-opus` | Opus | max | read + write brief | Independent design for irreversible decisions |
| `prog-architect-fable` | Fable | xhigh | read + write brief | The second, independent design |
| `prog-reviewer-opus` | Opus | high | read-only | Pre-merge review of Fable- or Sonnet-authored `semantic` PRs |
| `prog-reviewer-fable` | Fable | high | read-only | Pre-merge review of Opus-authored `semantic` PRs |
| `prog-auditor` | Haiku | low | read-only + Bash | KPIs, kill criteria, claim probes |

**Rules:**
- **Opus reviews semantic PRs** (maintainer ruling, recorded in the #1202 handoffs, 2026-10-07 to 10). The cross-family rule (reviewer family differs from the author's) is retired in practice; this records what is done. Every PR body still carries an `Author-model:` line.
- Mechanical PRs proven by `verify_move` need no reviewer.
- Designs for irreversible decisions come from both architects, working independently. The orchestrator reconciles them, and the maintainer ratifies.

**The orchestrator session's own model** is set in the model picker. Workers are pinned regardless, so it only affects dispatch.

**The T coordinator.** One live coordinator session runs alongside the link orchestrators. It holds no slice, arbitrates locks, relays the maintainer one question at a time, and runs the weekly triage. The detail lives in the `apegmsh-program` skill, "Coordinator mode".

| Chains | Orchestrator |
|---|---|
| P0, K, T | Opus @ high |
| C, F, S | Opus @ medium |
| A, B, N, X | Fable @ medium |
| V | Opus @ high for V0–V1, Opus @ medium from V2 |

## 3. The ledger

**Issues**

| Issue | Chain |
|---|---|
| #1203 | Board (pinned) |
| #1193 | P0 Bootstrap |
| #1194 | A Landing infra |
| #1195 | B Silent defects |
| #1196 | C Safety nets (W0) |
| #1197 | N Navigation & context |
| #1198 | F Fork lane |
| #1199 | X Cuts |
| #1200 | S Hub splits |
| #1201 | K Archive is the program |
| #1202 | T Weekly triage |
| #1372 | R Script English (readable model scripts) |

**Slice issues** carry the labels `program`, `slice` and `chain:<X>`, plus either `mechanical` or `semantic`. The body is `internal_docs/program/slice_card.md`, filled in. Close the slice when its PR lands.

**Labels**

| Label | Meaning |
|---|---|
| `in-flight` | A worker is on it now. |
| `blocked` | The slice is waiting. |
| `human-gate` | Needs the maintainer. |
| `lesson` | A failure class has occurred twice. It must become a rule within 7 days. |
| `lock:<file>` | One in-flight semantic PR per hub file. Create on demand with `gh label create --force`. Only a slice that a live session is working may hold a lock, and only the holder carries the label. The queue for a hub lives in board text, not in labels. A chain does not hold a hub across slices. |
| `freeze:<file>` | A split window is open, announced on the board with an expiry date. Create on demand. |

**WIP:** at most 12 open program PRs at any time (raised from 8 by the maintainer on 2026-12-05, "Raise the PR cap to 12", while five orchestrators ran in parallel). Maintainer ruling (2026-10-19, #2200): an open program PR labelled `human-gate` that is approved and green waits only on the maintainer's click and does not count; every other open program PR counts, drafts included. `python scripts/open_program_pr.py --count` prints the count with the reason for each PR, and `scripts/program_probe.py` flags `wip-over-cap` above 12.

## 4. Merge rights and human gates

**The orchestrator may squash-merge** (`gh pr merge --squash`, never `--auto`) only a PR that meets all of these:
- it is labelled `mechanical`;
- the required checks are green on the head SHA;
- the card's done-when holds;
- it passes `python <tmp>/land_pr.py <n> --dry-run`, and the merge itself is (after `git fetch origin main`) `git show origin/main:scripts/land_pr.py > <tmp>/land_pr.py && python <tmp>/land_pr.py <n>`, which runs the "How work lands" checks in AGENTS.md, squash-merges, and proves the merge reached `main`;
- it carries no `human-gate` label.

After merging, confirm the PR reached `main`:

```
gh api repos/{owner}/{repo}/compare/main...<sha> --jq .status
```

The result must be `behind` or `identical`.

**The maintainer's decision or click is always needed for:**
- ADR acceptance;
- charter changes;
- deletions of user-facing features (the legacy viewer, trame, `ModelData`);
- GitHub settings;
- anything in the fork repository;
- raising any ratchet baseline;
- releases;
- MEMORY or global-config changes;
- anything labelled `human-gate`.

**Self-landing of semantic PRs.** A session lands its own semantic PR, with `git show origin/main:scripts/land_pr.py > <tmp>/land_pr.py && python <tmp>/land_pr.py <n>` (after `git fetch origin main`), once the PR is Opus-approved at the head SHA and every required check is green. The maintainer click for semantic PRs therefore narrows to the list above: ADR acceptance, charter changes, deletions of user-facing features, GitHub settings, and anything labelled `human-gate`.

**Workflow mode.** When the maintainer opts in, a coordinator may run a slice as a background workflow (build, Opus review, land). The workflow's lander obeys the same rules as above. It may not close an issue whose PR says `Refs` rather than `Closes` (observed in #1511, 2026-10-10).

## 5. Chain map

The full link specs are in the chain issues.

| Link | Title | Gate |
|---|---|---|
| P0.1 | Program scaffolding (this PR) | the maintainer merges |
| P0.2 | Charter v2 ADR ("B with amendments") and the ADR 0102 amendment | ratification |
| P0.3 | Maintainer decisions: K24, K19, E1/E2, `strict`, housekeeping | none |
| A1 | CI no-cancel on main; deterministic API index; generated ADR index | none |
| A2 | Changelog fragments; `land_pr.py`; orphan detector | A1 |
| B1 / B2 | Shepherd the queued D-fixes / D8–D10 | none |
| C1 | Family-completeness gate + `getattr` lint + Unknown-fails | none |
| C2 | Golden corpus + canonical H5 dump + `verify_move.py` | none |
| C3 | Re-key the guards, `inherited_members`, F821, the K2 ratchet, the provenance lint | C1's quirk rule first |
| N1 | `nav.py`, the navigation paragraph, the doc-path rule; delete the atlas and `layout.md` | none |
| N2 / N3 | AGENTS.md ≤150 lines + ADR summaries / move `architecture/` out of `src/` | N1 |
| F0 → F3 | Clean fork workspace → artifact, fail-closed parsers, hook → `FORK_PIN` + `live-fork` + `BackendInfo` → two-sided roster | the maintainer (fork) |
| X1 → X4 | Dead code and dead ends → port to the session → delete the legacy viewer → retirement ledger. On viewers, ADR 0112 overrides (X2 moves features only; X4 freezes `viewers/`) | B1; C2 for X3 |
| V0 → V5 | apeGmshViewer (ADR 0112): zone + state-store design → P0 spike → unconditional write, `/geometry`, provenance → readable stages → results → delete the Qt viewers | V0 ratified; K1 for V3; human gate at V5 |
| S1 → S3 | `_StageBuilder` + procedures → `build/` layers → `nd`/compose/h5io | C2 + C3; S1 must need ≤1 fix in 7 days |
| K0 → K4 | `VERBS` design → archive completeness → round-trip oracle → fork loader (KC1–6) → dated flip | C1 + C2; F2 for K3 |
| R0 → R6 | Silent-defect follow-ups → read-back-by-label ADR (architect pair) → implement it → stage/solver ergonomics · advisory model-script lint → re-cut the rule card → validation loop | R1 ratified and the `apesees.py` lock free for R2; R2 + R3 for R5; human gate at R6 |
| M1 → M3 | MPM particle sets and particle results, the apeGmsh half of the fork's MPM driver program (chain issue #2972): the ADR → lattice seeding, `.ladruno` particle readers and the viewer points layer → the `FORK_PIN` bump and the bridge primitives | the fork hands T the ADR draft for M1; M1 ratified and accepted for M2; the fork slice released for M3; `live-fork` green and owner D7 on the stills |

**Waves:**

| Week | Links |
|---|---|
| 1 | P0 → A1 · B1 · C1 · N1 |
| 2 | A2 · C2 · C3 · F0/F1 · X1 |
| 3 | F2 · N2 · K0/K1 · S1 · X2 |
| 4 and later | K2 · S2 · X3 · F3 · X4 · N3 · S3 |
| any time | V1 (no `src/` change); V0 beside K0 |
| after ratification | R0 · R1 · R4 in parallel; R2/R3 after R1; R5 → R6 |

Run at most 2–3 orchestrator sessions at once. Put the parallelism inside each session.

## 6. Handoff template

Post this as a comment on the chain issue at the end of every session:

```markdown
### Handoff — <link> — <YYYY-MM-DD> — orchestrator <model> @ <effort>
- **Landed:** #<pr> (<sha>) — <one line> …
- **In flight:** #<pr> — <state> — <agent> …
- **Blocked / human gates:** …
- **Decisions needed from the maintainer:** …
- **Lessons** (second occurrence → open a `lesson` issue): …
- **KPI deltas** (if measured): …
- **Next:** <link> — gates <green|red: which> — chip queued: <yes|no>
```

Then refresh that chain's row on the board (#1203).

## 7. Worker protocol

All `prog-*` agents follow this protocol.

1. **Read first.** Read `AGENTS.md`, then your slice issue (`gh issue view <n>`), then the task guide AGENTS.md routes your change to. Read the reports only where the card cites a section.
2. **Stay in scope.** Edit only the files the card says you own. Never read a file over 2,000 lines whole: use `python scripts/nav.py map|at|where|refs|family` once it exists, otherwise grep an outline and read ranges.
3. **Python.** Use `C:\Users\nmora\venv\opensees_venv\Scripts\python.exe`. Probes need `PYTHONPATH=<your worktree>/src`, because the editable install points at another checkout. Running `pytest` from the worktree root is fine. Never import openseespy or opensees inside the shared pytest process unless the card calls for a live test.
4. **Verify.** Run the card's commands exactly. A fix must prove its regression test fails with the fix reverted, and the PR body must say so. Warn-as-contract changes are verified with `pytest -W error::<Category>`.
5. **Survive the watchdog.** Tool calls die at 600 s and sessions at the account or rate limit; work has survived only when it was pushed. Push the branch before any long step (an empty skeleton commit is fine), commit WIP after each verified step, and `git push` before every long run (suite, build, review wait). Open the PR when verification is done. Keep scratch files (PR body, probe scripts, logs, pid files) in a per-slice directory outside the worktree, `<system temp>/prog-<slice>/`, unique to the slice; never in a shared scratchpad and never under the worktree. `git status --porcelain` in the worktree must be empty before you report, or `land_pr.py` check 4 refuses. Run verification in the foreground with an explicit timeout below the 600 s tool limit, split by file or marker when it would not fit; never pipe the primary command. Only a command that cannot be split may run in the background, with a pid file, and you poll it within the same turn: never end a turn waiting on your own background job (#3005's first builder sat idle 2.5 h that way; owner ruling 2026-11-17). Never create a junction or symlink into any worktree; install dependencies locally (lesson #2900).
6. **Land-ready PR.**
   - Commit with the attribution trailer your harness specifies.
   - Open the PR with `python scripts/open_program_pr.py --title <t> --body-file <f> [--label <x>]`. It refuses a body with no `Slice: #<n>` line and refuses at 12 or more counted program PRs (§3 WIP); it adds `program` and `--base main`. Write the body to a file in that same per-slice directory.
   - The body lists `Slice: #<n>`, `Author-model: <model>`, `Class: mechanical|semantic`, and a verification summary.
   - Add the CHANGELOG entry as `internal_docs/changelog_workflow.md` currently specifies.
7. **Never:**
   - merge;
   - push to `main`;
   - use `--auto`;
   - touch `C:\Users\nmora\Github\OpenSees_Compile\OpenSees`;
   - edit outside your owned files;
   - raise a ratchet baseline.
8. **Report.** Send the orchestrator at most 300 words: the PR URL, what changed, the verification result, risks and follow-ups. Long material goes in the PR body.
9. **If blocked,** stop and report rather than improvise. That covers a red gate, an ambiguous card, or scope that must grow.
10. **A suggested fix needs its own probe** (#2591; #2578, #2587). A fix from a review finding or a coordinator note is probed against the card's oracle before the builder pushes it (the PR body names the probe) and again by the delta reviewer; for an engine-dependent change, on every engine version the deck can run on, stock and fork. A suggestion states its scope limits.
11. **Never end a turn to wait for a go-ahead** (#2767). Finish, or commit and push a WIP branch before any stop (blocked, question, scope growth) and name the branch and head SHA in the report. A harness removes the worktree of a worker that ends its turn with an unchanged tree, and a resume lands in the orchestrator's worktree. Re-dispatch a stopped worker fresh on its branch; never resume it. The orchestrator derives Owned lists itself, or through a read-only auditor or Explore agent, before dispatch, so a brief never says "report, then wait for my go".

## 8. Kill criteria and KPIs

The kill criteria are measured weekly by the triage (#1202). The fallback in every case is to keep the gates and fixes and stop the structural work.

| Criterion | Action |
|---|---|
| Strict fix-prefixed PR share above 25% for 4 weeks (baseline 22%) | Stop splits, keep the gates. |
| A split PR needs more than 2 fixes within 7 days | Revert the split. |
| Non-program PRs below 50% of the trailing monthly mean for 2 months | The program is starving the product. Chain V PRs count as product (non-program) for this measure, and the weekly triage reports V separately (maintainer, 2026-11-10). |
| A phase runs past 2× its estimate | Cancel the next phase. |
| A shadow registry or path reaches 30 days without a flip | Delete it. S3's families list is exempt: it is gate configuration. |
| The fork lane is not green within 30 days of the pin | Make an explicit C-or-D decision. |
| The index-touch share is not below 20% 30 days after fragments ship. It counts hand-edited index files only: the generated skill mirror and generated indexes are excluded (maintainer, 2026-10-14) | Fragments have failed. |
| The median ready-to-merge time, or the wait in the hub-lock queue, doubles against its first measurement for 2 consecutive weeks | T reviews the gates that cost the time (`gates.md`) and narrows or retires them. |

**K3-only criteria (KC1–KC6):**
- KC1: 14 consecutive green `live-fork` nights before any loader PR.
- KC2: the digest must be sensitive to every archived parameter.
- KC3: the tag law is settled first.
- KC4: the xfail ledger may only shrink, and must reach zero within 60 days.
- KC5: the command-registration hook (R10) lands first.
- KC6: a cluster consumer exists within 60 days, or the loader is deleted.

**KPI baselines (2026-09-28):**

| KPI | Baseline | Close target |
|---|---|---|
| Strict fix-prefixed share | 22% | ≤ 15% over the last 4 weeks before close |
| Index-touch share | 80–85% (all index files). From 2026-10-14 the KPI counts hand-edited index files only, with the generated skill mirror and indexes excluded: 13% on 2026-10-14 | < 20% |
| Lost-work cases | 12 | 0 in the last 4 weeks |
| Red `main` | 2 in 3 weeks | ≤ 1 episode in each of the last 2 weeks before close |
| Files over 2,000 lines | 15 | ≤ 15, no new file crossing the line, and `emitter/h5.py` and `element/solid.py` below 2,000 (met) |
| Lazy cross-package imports | 71% | ≤ 73.14% (held by the C4 ratchet) |
| Private cross-package imports | 48% | Dropped as a KPI: the baseline method cannot be recovered |
| `live-fork` green streak | 0 | 14 consecutive green scheduled nights |
| Legacy viewer LOC | 23.9k | 0 |
| `src/` Python lines | 301.7k | none set |
| Line count of each hub file | `apesees.py` 14,181 | `apesees.py` ≤ 11,787 (no net growth by close) |

The structure KPIs are a KPI, never a hard gate, except the lazy-import ratchet below; contracts are constrained, internals stay fluid.

**Structural targets (maintainer, 2026-10-14).** The 2026-10-14 measurement (#1202) found files over 2,000 lines at 16, lazy cross-package imports at 72.2% and rising, and red `main` at 4 episodes in 16 days. The program therefore adds a short structural phase with these targets:
- `emitter/h5.py` and `element/solid.py` are split below 2,000 lines, as pure moves, one hub at a time, under `verify_move`;
- a shrink-only ratchet holds the lazy cross-package import share;
- red `main` gets its own review at the 10-18 triage.

## 9. Next-link chip prompt

At the end of a session, queue the next link with a task chip whose prompt follows this template:

```text
apeGmsh program link <ID> — <title>. You are the orchestrator.
Recommended session model/effort: <M> @ <E> (switch in the model picker if needed; workers are pinned regardless).
1. Confirm internal_docs/program/PROGRAM.md exists on origin/main; if not, stop and tell the user.
2. Invoke the `apegmsh-program` skill with argument `<ID>` and follow it exactly.
Ledger: chain issue #<n>; board #1203; charter internal_docs/program/PROGRAM.md.
```

## 10. Baseline decisions and open decisions

**Adopted from the panel** (see `plan_expert_panel_2026-09.md` §0):
- **Fork strategy: "B with amendments."** Auto default target, a neutral-layer ratchet, fork-only as a review trigger, and a generated `ladrunoSchema`.
- **The archive is the program**, test-first.
- **Structure.** No DeckProgram, ColumnSpec or picture IR. The `BuiltModel` split is dropped. Pure-move splits happen one hub at a time.
- **Scope.** Cuts of about 37k LOC. Studio is frozen, interop kept.
- **Viewers: ADR 0112 is canonical** (2026-10-03, maintainer). It supersedes the panel's K21 two-render-technology rule (VTK + matplotlib) with three.js + matplotlib, VTK in sunset, and its chain V replaces the Qt viewers.
- **Qt viewers are in sunset.** They take only changes that unblock CI or stop a user-facing crash.
- **Tooling.** `land_pr.py` of about 80 lines; `preflight` is cut; `nav.py` plus the completeness gate.

**Open decisions** (P0.3 in #1193):
- K24 (staged live);
- K19 (`ModelData`);
- E1/E2 timing;
- `strict: true`;
- the fork-repo asks;
- housekeeping.

## 11. Program end and expiries

The program closes when chains A, B, C, N, X, S1–S3 and K0–K2 are done, the KPIs are on target (the close-target column of §8; maintainer, 2026-10-19), and the structural targets in §8 are met. F3 and later, K3 and K4 then continue as normal gated work. Chain V (apeGmshViewer: V0–V5 and its VA, VU and VH links) is product work, not a close criterion; it uses T's landing machinery (hub locks, review, the landing token) and continues as normal gated work (maintainer, 2026-11-10).

`internal_docs/program/prototypes/` expired on 2026-11-30 and was deleted with its retirement-ledger row (maintainer, 2026-12-04).
