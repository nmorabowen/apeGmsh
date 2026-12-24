<!-- Slice card template. To use it, paste this as the body of a GitHub issue.
     Labels: program, slice, chain:<X>, and mechanical or semantic.
     Keep the filled card at 1.2k tokens or fewer.
     Cite code as path::symbol, never as line numbers (lines drift). -->

**Link:** <X#>
**Chain issue:** #<n>
**Class:** mechanical | semantic
**Backend:** stock | fork | both | n/a
**Agent:** prog-<type>, with model and effort pinned by its definition
**Review:** none | prog-reviewer-<other family>
**Hub lock:** none | lock:<file> | freeze:<file> (until <date>)

### Goal
<!-- One paragraph: what changes and why. Link the report section that motivates it. -->

### Seams
<!-- Semantic cards that touch a hub or write files only; delete otherwise. List each seam the change crosses: reload, shared namespace, a raise after registration, empty or degenerate names, partial writes. -->
- reload:
- shared namespace:
- a raise after registration:
- empty or degenerate names:
- partial writes:

### Damage cases
<!-- Required on semantic cards; delete on mechanical ones. Before dispatch, list every input or state the change must handle: each way the data can be damaged, torn, empty, repeated, out of order or from an older format, and each wrong result it must refuse rather than return. Give each case one line with the expected behaviour (read, refuse by name, or warn). The builder adds a test per case, and the reviewer checks against this list instead of discovering cases one round at a time (#3008 took four review rounds, each finding a case the card had not named). A case found in review is added here by card amendment. -->
- <case>: <expected behaviour>

### Owned files
<!-- The only files the worker may edit. Derive this list, never write it: paste the output of the verification grep run on origin/main untruncated, and check each cited path with `git ls-tree origin/main <path>` or `nav.py where <symbol>`.
     `land_pr.py` check 9 enforces it (lesson #1788): a PR labelled `program` must say `Slice: #<n>`, and every file it changes, both names of a rename included, must be named in backticks here (a PR whose body says `Slice: #<n>` without the `program` label is refused, #2012), under Append-only or under Allowed. The rules:
     - `path::symbol` counts as `path`.
     - A trailing `/` means a directory. A `*` or `**` glob needs a literal top directory (`tests/x/**`, not `**/*.py`).
     - A bare name listed right after a path is its sibling: "`a/b/x.py`, `y.py`" owns `a/b/y.py`.
     - Placeholders such as `<slug>` and non-paths such as `lock-tests` are ignored.
     - A name with neither `/` nor `.` (`FORK_PIN`, `LICENSE`) counts only when it opens its list item ("- `FORK_PIN`", trailing prose is fine) and is already a file on `origin/main` (`git ls-tree -r`, case-sensitive). The same name in parenthetical prose, mid-line ("- new `FORK_PIN`") or after a label is dropped. A card that creates an extensionless file needs `scope-ok`. A failed read of `origin/main` refuses (`land_pr.py::_real_files`).
     - Only `changelog.d/*.md` is implicit. Goldens, snapshots, `_api_index.json` and the skill mirror must be listed.
     - A section ends at the next `#` heading or bold-label line (`**Hub lock:**`). An `Owned:` label counts only where it opens a line or a sentence; "not owned:" is never a label.
     - An Owned line with a path and a negation is refused as ambiguous: list only what the PR may change, and put exclusions under another heading. A negation is `never`, `not` (also `do _not_`), `cannot`, any n't contraction (`don't`, `won't`, straight or curly apostrophe), `neither`, `except`, `exclude`/`excluding`, `avoid`, `untouched`, `forbidden`, `out of scope`, `removed from`, `leave … alone`, `no changes to`/`no edits to`, or `No` right before a backticked span (`land_pr.py::_NEGATION`). Words inside backticks do not count, unless the span is only a negation phrase (`` `never` ``, `` `do not` ``, `` `never, ever` ``, `` `absolutely not` ``, `` `can not` ``), or the line has a ``double`` run or an odd number of backticks; then they do. In a span of several words, a path is not a word, and anything after an editing verb (touch, edit, change, modify, add, use) is its object, so `` `do not edit b.py` `` and `` `do not touch b` `` are negation phrases. A span that is one path (`` `src/x.py::test_not_assembly` ``, `` `src/b.py::never` ``) is never one (`land_pr.py::_quoted_negation`).
     - A card with no Owned section, or one that names no path, is refused. -->
- `path::symbol`

### Append-only
<!-- For example, the CHANGELOG section or fragment. -->

### Allowed
<!-- Optional: files the PR may change but does not own, such as regenerated goldens or the skill mirror. -->

<!-- Amendments: to add files after the card is filed, post an issue comment whose first words are `**Card amendment` and give each added path its own list item that opens with the path in backticks (`- `, `* ` or `1. `, then `` `path` ``; `path::symbol` counts as `path`). Only a path whose backtick span opens a list item is added; the bullet's trailing prose, negation words included ("- `x.py` (not a hub)"), does not affect it. A backticked path anywhere else (a reason sentence, mid-bullet, after a lead-in word such as "add") adds nothing. A negation still drops the list it governs, as above: a negated line ending in `:`, or a negated bullet that does not open with a path ("- Do not touch `c.py`"), drops the bullets after it (across blank lines, until a non-list line that follows a blank line), and a negated non-bullet line drops its paragraph. Any other comment, a maintainer ruling included, adds nothing. Run `python scripts/land_pr.py --check-card <issue>` right after you post an amendment: it prints, per amendment, the paths added and each backticked path it ignored (`prose path`, or `dropped by negated lead-in "<word>"`). Limitation: the amendment's author is not checked, because every account here is the same user today.
     Override: the maintainer or coordinator applies the `scope-ok` label to the PR, and check 9 passes with an OVERRIDDEN notice, the way `human-gate` admits a baseline edit at check 8. -->


### Read-only context
<!-- Name each item by path::symbol. -->
- `path::symbol`

### Do not read
Never read files over 2,000 lines whole. Use `python scripts/nav.py` once it exists; until then, grep an outline and read ranges.

### Verification
Run exactly these commands, and paste a summary of the results in the PR body:
- `<command>`

If this is a fix, the regression test must fail with the fix reverted. Say so in the PR body.

A ratchet or exception list pins a baseline (a count or a frozen set) and asserts current <= baseline; rejecting stale entries alone is not a ratchet. Raising the baseline is a maintainer gate (PROGRAM.md §4).

### Stop condition
<!-- When to stop and report instead of widening scope. -->

### Done when
<!-- Conditions someone can observe on main. -->

### Opening the PR
Open it with `python scripts/open_program_pr.py --title <t> --body-file <f>`, not bare `gh pr create`. It checks `Slice: #<n>` and the program WIP cap (12, PROGRAM.md §3); a refusal means the work stays pushed on its branch.

### Report
Send the orchestrator 300 words or fewer covering:
- the PR URL;
- what changed;
- the verification result;
- risks;
- follow-ups.
