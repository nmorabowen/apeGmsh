### FIXED — `Assembly` keeps the host's building registration; the content hash refuses damaged links (ADR 0143 S2d)

The compose engine rebuilt the merged snapshot from scratch, so a hosted
`Assembly` lost the host's `fem.building` (the `g.building` levels and grid
lines). It now carries the host's registration, as ADR 0143 Amendment 1
specifies, and says so when an instance's is dropped.

- **Host carry.** `asm.fem()` on `Assembly(host=fem)` keeps
  `fem.building`, and it survives `to_h5`, `apeSees(...).h5` and
  `FEMData.from_h5`. An assembly without a host carries none.
- **One warning per instance.** An instance whose file carries its own
  registration drops it, with one `ComposeDroppedStreamWarning` naming the
  instance, its level count and its grid line count. Two level ladders, a
  rotation and a translation have no safe merge. An instance without a
  registration stays silent, and the extra compose that
  `instance(anchor=)` runs adds no warning.
- **A damaged artifact is a named refusal.** `artifact_content_hash` (through
  `neutral_content_hash`) and `artifact_identity` raised a bare `KeyError`
  on a link that resolves to no object, and an `AttributeError` or
  `TypeError` on a named datatype, at any root name or below one. The
  verdict's `is_apegmsh_artifact` call raised `KeyError` on a dangling
  `/meta`. The session's autosave caught these and warned
  `autosave ... failed: KeyError(...)`, then went on to write the
  `<stem>.geometry.h5` sibling. Now the policy raises `MalformedH5Error`
  naming the file and the path, as the readers refuse a dangling
  `/building`. `artifact_verdict` turns that into its `"refuse"` verdict
  with one warning that points at the user's line, and it names the geometry
  sibling, which is now skipped so the pair stays consistent.
- **The skill** documents `g.building` in `references/fem-broker.md`: the
  verbs, a skewed `grid_lines` family, the resolved `tol`, which hashes the
  registration moves, the viewer's read, and the host-only Assembly rule.
