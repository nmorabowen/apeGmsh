---
name: apegmsh-viewer-results
description: >
  Read before changing apeGmsh's results stack or what crosses into the
  viewer: `src/apeGmsh/results/` (readers, capture, derived quantities, the
  `.ladruno` provenance stamp), code that reads or writes model.h5 /
  .ladruno / .user.h5 with h5py, the FEMData ↔ Results binding, a schema
  zone apeGmshViewer reads, or `apeGmsh.agent_view`. The entry point for
  the viewer too: it routes changes inside `apeGmshViewer/` (TypeScript,
  three.js, Electron doors, the app-tests and app-capture lanes) to
  `apegmsh-viewers-change` and visual proof to
  `apegmsh-viewers-visual-check`. For changing apeGmsh only; *using* the
  results or the viewer is the `apegmsh` skill, out of scope here.
---

# Read this before changing the results stack or the viewer

Each item points at where its lesson lives. Open that file and grep for
the quoted heading. `decisions/` is `architecture/decisions/`.

The viewer is **apeGmshViewer** (`apeGmshViewer/`), a read-only TypeScript
app (ADR 0112). The Qt and PyVista viewers, `ResultsSession`, trame and the
VTK stills were deleted at V5 (ADR 0144). apeGmsh draws no picture of a
model itself: Python writes files, and the app reads them.

## Changing code under `apeGmshViewer/`

- [ ] Read `.claude/skills/apegmsh-viewers-change/SKILL.md` first: the wall,
      the one store, the IPC doors, the ratchets and the two CI lanes.
- [ ] Read `.claude/skills/apegmsh-viewers-visual-check/SKILL.md` before
      claiming a viewer change works: a still of the change, inspected,
      because a green suite is not a picture.

## The boundary between Python and the app

- [ ] The app reads the artifacts and the schema documents only. It never
      imports apeGmsh, runs Python or spawns a process but its own (ADR 0112
      D4, which carries ADR 0014's pure-consumer rule over to the app).
      `scripts/check_app_wall.py` in `static-gates` fails on any crossing, and
      it has no waivers.
- [ ] The only change that crosses the wall is a **schema change**, and it
      bumps the zone version the app checks (ADR 0112 D4; zone floors, ADR
      0113). Update `architecture/h5-schema.md` and the reader on both sides
      in one PR. A Python-only zone change the app does not read still needs
      the version bump, or the app reads the new file as the old one.
- [ ] Results pair with their model by the provenance stamp, never by name
      or path (ADR 0122 D3, ADR 0133). A writer that changes what
      `stamp_provenance` writes changes the app's pairing: the pairing oracle
      `tests/test_app_ladruno_pairing_oracle.py` runs the app's
      `pairResults` on Python-stamped files, in the `app-tests` lane (it
      skips in `suite`).
- [ ] Some Python files are read by the app's own tests (the oracle above,
      `src/apeGmsh/results/_gauss_extrapolation.py`, the fixtures under
      `tests/fixtures/ladruno/`, `tests/fixtures/mpm/`,
      `tests/fixtures/user_results/` and others). `.github/workflows/tests.yml`
      `app-tests` lists them in its path filter, and `land_pr.py` check 6
      then requires `app-tests` on your PR. A new file the app's tests read
      joins that list and `APP_PATHS` in the same PR (#2995).
- [ ] What a script must declare for each app feature to show (physical
      groups, `role`, `apeSees(fem).h5(...)`, recorders, the stamp) is the
      table in `internal_docs/program/v5_parity_table.md`, "What a model must
      declare". A new feature that needs a new declaration adds its row.
- [ ] FEMData ↔ Results binding is a lineage chain that warns and does
      not raise (ADR 0021). Do not add `snapshot_id`-equality guards.
- [ ] In-process capture and live recorders query the module the bridge
      drives (`ops=`, else `get_ops()`), never `openseespy.opensees` by
      name: the `openseespy-import` quirk rule, and the bridge guide's
      fork-vs-stock item, say why.

## `apeGmsh.agent_view`: the Python side of the stills

- [ ] `src/apeGmsh/agent_view.py` is a shim over the app's command line
      (ADR 0128 D4, D7; Amendment 3 for its path). It finds the executable
      (`$APEGMSH_VIEWER`, else the per-user install), writes the spec, runs
      `--render` and returns the manifest. It imports nothing from
      `apeGmshViewer/` and does not validate the spec: the app's validator is
      the only one (INV-2), and its refusals come back as `AgentViewError`.
- [ ] The still verbs that survive V5 build their specs with the helpers at
      the end of that module (`ladruno_files`, `shoot`, `mesh_spec`). A new
      verb uses them; it never draws a picture in Python (ADR 0144 D2).
- [ ] The app is Windows-only for now. On Linux and macOS a still verb or a
      launcher refuses with an error that names the install (ADR 0144 D2). It
      never returns an empty result that reads as success (ADR 0094 INV-3,
      skip is not pass).
- [ ] A change on the path from a still verb to the app's command line
      (`agent_view.py`, the still verbs, the `.ladruno` writer) is in the
      `app-capture` lane's path filter, and `land_pr.py` check 6 requires the
      lane on your PR. It runs only on `windows-latest`.

## Reading HDF5

- [ ] Probe an optional child with `name in group` (the readers' `_child`
      helper), never `group.get(...)`, which returns `None` both for a
      missing child and for a broken link. The MPCO reader needed a
      33-probe sweep (414ca711, #424). Its AST guard,
      `tests/test_results_mpco_get_hazard.py`, scans only `_mpco*.py`, so
      a new reader is unguarded.
- [ ] Versions are per zone with a floor (ADR 0113; it retired ADR 0023's
      two-version window). Tests take versions from `tests/fixtures/schema.py`;
      the `schema-literal` quirk rule holds this.
- [ ] A new result type is also a response-catalog row. The catalog and its
      tests' `expected` sets are shared literals (AGENTS.md "How work lands").
- [ ] A value that must match across processes or languages (a tag, a colour
      index, a cache key, a digest the app recomputes) never comes from the
      builtin `hash()` of a string, which is salted per process. Use
      `zlib.crc32` or a real digest, and say which one in the schema doc.

## Gates before the PR

- [ ] Run the touched results tests, then the curated `suite` lane for the
      boundary tests (AGENTS.md, "Build and test").
- [ ] If the change reaches a file the app reads, run `npm ci`, `npm test`
      and `npm run typecheck` in `apeGmshViewer/` too, and the pairing oracle
      with node on the path.
- [ ] `python scripts/check_quirks.py`, plus one `changelog.d/` fragment per
      `internal_docs/changelog_workflow.md`.
- [ ] A fix that turns an existing test red: classify that test as pinning
      wrong behaviour or as a real contract before you edit it, and own the
      file in the slice card first (#2217: two fixes had to amend their
      cards).
