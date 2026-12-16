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
- **The content hash no longer crashes.** `artifact_content_hash` (through
  `neutral_content_hash`) and `artifact_identity` raised a bare `KeyError`
  on a link that resolves to no object and an `AttributeError` or
  `TypeError` on a named datatype, at any root name or below one. They now raise
  `MalformedH5Error` naming the path, as the readers refuse a dangling
  `/building`. `artifact_verdict` turns that into its `"refuse"` verdict
  with one warning, so a session's `end()` leaves a damaged file alone
  instead of crashing.
- **The skill** documents `g.building` in `references/fem-broker.md`: the
  verbs, a skewed `grid_lines` family, the resolved `tol`, which hashes the
  registration moves, the viewer's read, and the host-only Assembly rule.
