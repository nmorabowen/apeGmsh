### apeGmshViewer: the render contract has a change guide and a landing check (ADR 0145 S12)

The viewer change guide (`.claude/skills/apegmsh-viewers-change/SKILL.md`) gains a checklist for the
renderer and effects: how to add a layer, an async read, the proof each needs, the gesture cost gate
and the ratchets. `scripts/land_pr.py` check 13 refuses a PR that raises a ratchet in
`apeGmshViewer/scripts/adr0145-baseline.json`, or leaves it unreadable, without the `ratchet-ok` label.
