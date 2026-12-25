# Tools of the program close

`build_review_workflow.js` is the script for the Workflow tool that coordinator T used in waves 1 and 2: one
worker per slice builds in its own worktree, a fresh reviewer tries to refute the PR, a fresh worker fixes, at most
three rounds. It stops at an approved head. It never posts a verdict and never lands: T does both.

Arguments: `{maxRounds: 3, slices: [{...}]}`, each slice with `issue`, `id`, `branch`, `agent` (`prog-builder-opus`
or `prog-mechanic`), `model`, `effort`, `author` (`claude-opus-5-6`), `cls` (`semantic` or `mechanical`), `extra`
(notes for the worker) and `reviewFocus`. Also:

| Field | Meaning |
|---|---|
| `exists: true` | The branch is on origin with earlier work and no PR: the worker continues on it |
| `pr` | There is a PR: the worker merges `main` into it and does what `extra` says |
| `pr`, `head`, `reviewOnly: true` | Review only, at that head; a fix round follows if the review asks for changes |

Update the free-space figure in `HOUSE` before a run. Before starting a worker on an existing branch, remove the old
`wf_*` worktree and the local branch that hold it.
