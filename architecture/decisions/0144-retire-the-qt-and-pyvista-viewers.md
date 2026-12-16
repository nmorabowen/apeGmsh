# ADR 0144 — Retire the Qt and PyVista viewers (V5)

**Status:** Accepted (2026-12-16; the maintainer's rulings of that day, recorded in
[`v5_parity_table.md`](../../internal_docs/program/v5_parity_table.md)). Merging the PR
that carries this Status is the acceptance. It lands after the V5 deletion PR, so
the code it describes is already gone when it merges.

**Owner:** nmora

**Program link:** chain V, link V5 (board #1283). This is the "ADR amending 0095"
that [ADR 0112](0112-files-are-the-model-and-a-read-only-app.md) D8 and the V5 card
call for.

**Evidence:** the V5 parity table
([`internal_docs/program/v5_parity_table.md`](../../internal_docs/program/v5_parity_table.md),
#3376), built on 2026-12-16 from three read-only inventories of `origin/main` at
`5cbe40237`. Every row cites the Qt site and the apeGmshViewer site.

**Amends** [ADR 0095](0095-apegmsh-studio.md) (the studio loses its viewer host and
its pick verbs), [0094](0094-agent-assess-and-viewer-render.md) Part 2,
[0112](0112-files-are-the-model-and-a-read-only-app.md) D8 and its open questions,
[0116](0116-render-technologies.md) D3 and Amendment 1,
[0128](0128-agent-views-in-apegmshviewer.md) slice 6 and its Linux question,
[0076](0076-user-defined-scalar-expressions.md), [0078](0078-section-properties-analyzer.md)
and [0080](0080-section-builder.md). **Supersedes** the Python viewer ADRs 0042, 0045,
0047, 0056, 0058, 0081, 0083, 0084, 0087, 0088, 0089, 0090 and 0098. The table under
"Relation to earlier decisions" gives each disposition.

## Context

ADR 0112 (2026-10-03) made apeGmshViewer, a read-only TypeScript app, the one
application that shows a model to a person, froze the Qt viewers to bug fixes (D8),
and set their deletion at phase P4, link V5, behind the owner's parity sign-off.
Two earlier rulings then kept pieces of the Python side alive past P4:

- **2026-10-11/12, the X3 KEEP ruling** (#1199; ADR 0098 Amendment 7, ADR 0116
  Amendment 1). The `ResultsDirector` chain, `viewers/diagrams/`, `show_web` and
  `serve_web` and the trame dependencies stay until V4 covers interactive results.
- **2026-11-02, the stills parity rulings** (VA6,
  `internal_docs/plan_viewer_agent_stills_parity.md`). R32 and R33 keep
  `ResultsSession.render` and the snapshot render command line; G2 keeps the VTK
  stills on Linux, because the app cannot draw WebGL2 under xvfb (#2649, #2656).

By December the app covered most of what the Qt viewers did, and the parity table
counted what was left. Of 134 rows across the three Qt surfaces, the model
viewer's ten real gaps were moot by the ruling below, and the mesh and results
viewers' 22 were either small app slices or features nobody used. A Python path kept
beside the app meant two scene pipelines, two looks, a second test stack of about 200
files, and PySide6 and VTK pins (#1571) that hold the whole package back.

## Decision

### D1 — All Qt and PyVista leave apeGmsh

"Todo lo que era Qt PyVista desaparece" (maintainer, 2026-12-16). These go:

- the model, mesh and results Qt viewers (`g.model.viewer()`, `g.mesh.viewer()`,
  `Results.viewer()` as Qt windows, `python -m apeGmsh.viewers` as a Qt app);
- `ResultsSession` (`apeGmsh.results.session`), its snapshots and its `render`;
- trame: `show_web`, `serve_web`, the notebook viewer;
- the director, the diagram registry, `Results.export_animation` and the animation
  path;
- the VTK stills renderer of ADR 0094 Part 2, and its Linux goldens;
- PySide6, pyvista, pyvistaqt, vtk, qtpy and trame from the dependencies.

This overrides G2, R32 and R33, ADR 0098 Amendment 7, ADR 0116 Amendment 1 and the
KEEP rows of `internal_docs/program/retirement_ledger.toml`.

Matplotlib stays (`g.plot`, `results.plot`, the section figures), and so does writing
VTK *files* for ParaView, which ADR 0116 D3 already calls a file format, not a render
technology.

### D2 — apeGmshViewer is the only viewer and the only still renderer

Every picture of a model, mesh or result that apeGmsh draws comes from apeGmshViewer:
a person opens the files in the app, and an agent's stills come from the app's
`--render` mode through `apeGmsh.agent_view.render_stills` (ADR 0128 D4, D7). The
Python doors that survive (the launchers and the still verbs the deletion PR keeps)
write the files and hand them to the app; they draw nothing themselves.

**The app is Windows-only for now.** On Linux and macOS the launchers and the still
verbs refuse with an error that names the install. They do not fall back to another
renderer, and they do not return an empty result that reads as success (ADR 0094
INV-3, skip is not pass).

### D3 — The modelling viewer goes, code first

`g.model.viewer()` and its edit panels (physical-group and label authoring, booleans,
transforms, parts, STEP import, loads and masses declaration) are deleted with no
replacement. apeGmsh is code first: the model is the script, and the app reads what
the script wrote (ADR 0112 D1–D3). "They were never used and never worked well."
`g.model.render` is removed with it; a geometry-only app shot can come back as a later
slice.

### D4 — The section GUIs go; the section computations stay

`sections.launch_builder` (ADR 0080's builder window) and `SectionProperties.viewer`
(ADR 0078's S6 inspector) are deleted. `SectionDocument`, the `SectionProperties`
analyzer, the script export and the matplotlib section figures stay. With them gone,
nothing in apeGmsh needs PySide6.

### D5 — Removed methods refuse by name for one release

For one release, each removed public method raises an error that names its
replacement (the app, `agent_view`, or `results.plot`) instead of an
`AttributeError`. The release after that drops the stubs. The custom-scalar Python
API of ADR 0076 stays; only its viewer transport (the `.defs.json` sidecar handed to
the Qt process) goes.

### D6 — The studio keeps its agent tools and loses its viewer host (amends ADR 0095)

The studio stays a sidecar (0095 Part 1, INV-1) and keeps what an agent uses without a
window: the MCP server, `lookup`, `profile`, `assess`, replay and refresh, the
ledger, the report bundle, the habitat template and the case runner.

It loses the viewer hosting, which was 0095 Part 2's third process:

- the host window (`studio/_host.py`, the promoted Qt `ViewerWindow` with its
  model, mesh and results phase modes) and its `.apegmsh/host.json` claim;
- the pick-sharing verbs `highlight`, `get_selection` and `promote_selection`, the
  `SelectionEnvelope` file they shared, and the host's watch loop;
- `animate` (no video export, D1);
- the `render` verb's `session=` door and `results_pin(session_snapshot=)`, which
  read ADR 0098 snapshots.

Where an agent still needs a still, it asks apeGmshViewer through `agent_view`, and
where it needs to show a human something, it uses the app's offers (ADR 0128 D5);
go-to-source (ADR 0112 D3) is the human-to-agent handle. 0095 Part 5 ("v1 host is
Qt; Electron is only a later skin") is superseded: the studio has no host. 0095's
INV-10 growth law stands, with "show" and "point" now meaning the app's offers and
go-to-source. Whatever subset of verbs the deletion PR leaves is what the studio
contract says; the code wins over this list.

### D7 — The app-capture lane replaces the VTK stills tests

The `app-capture` job in `.github/workflows/tests.yml` (#3379) builds the app from
source on `windows-latest` and runs `pytest -m app_capture tests/app_capture` against
it with `APEGMSH_APP_CAPTURE_REQUIRED=1`, so a skip fails. It checks each still's
pixels against goldens lifted from the job's own uploaded frames (block-averaged,
the X2 tolerance) and each manifest against the fixture's arrays. It has been
required since 2026-12-16 ("Yes, require it"): `scripts/land_pr.py` check 6 requires
it on every PR that touches its paths, as it requires `app-tests`.

The `app-tests` job (ubuntu: typecheck, `npm test`, dependency-cruiser, the pairing
oracle) keeps covering the app's TypeScript. The `qt-window-tests` lane, the VTK
golden stills and the Qt viewer tests go with the code they test.

### D8 — The sequence

V5 lands as five steps, each its own PR against `main`:

1. **Replacement coverage first** (#3379): the `app-capture` lane and its goldens.
   It deletes nothing.
2. **Repoint** (#3385): the doors that survive (the launchers named in the parity
   table's row L1, and the still verbs) go through apeGmshViewer, with D2's refusal
   on Linux and macOS.
3. **Delete** (#3392): D1, D3 and D4, the D5 stubs, D6 in the studio, and the tests
   of the deleted code.
4. **Dependencies and gates**: pyvista, vtk, trame, PySide6 and qtpy leave the
   extras and the CI constraints, `doctor` probes for the app, and the quirk lint
   refuses a Qt or VTK import under `src/`.
5. **Rewrite**: the docs, the user skill, the contributor task guides and these
   records, so that every page people navigate by matches the code. This ADR is part
   of step 5 and lands after step 4.

## The rulings

| Date | Ruling | Source |
|---|---|---|
| 2026-10-03 | The app replaces the Qt viewers; Qt takes bug fixes only, deletion at P4 | ADR 0112 D8 |
| 2026-10-11 | X3 KEEP: director, diagrams, `show_web`/`serve_web`, trame stay until V4 | #1199; ADR 0098 A7, ADR 0116 A1 |
| 2026-11-02 | R32/R33 keep `ResultsSession.render` and the snapshot CLI; G2 keeps VTK stills on Linux | `plan_viewer_agent_stills_parity.md` |
| 2026-11-02 | "Our viewer is ladruno only": `.mpco` and native `results.h5` are not viewer inputs | #2655 |
| 2026-12-16 | **All Qt and PyVista leave apeGmsh**; overrides G2, R32, R33 and the ledger's KEEP rows | maintainer; parity table |
| 2026-12-16 | **The modelling viewer goes**, code first, no replacement | maintainer; parity table |
| 2026-12-16 | **Five follow-ups:** section GUIs deleted (PySide6 leaves); the app Windows-only, Linux and macOS refuse naming the install; `g.model.render` removed; the studio's pick verbs go with the host; removed methods raise naming the replacement for one release, and the custom-scalar API stays | maintainer; parity table |
| 2026-12-16 | `app-capture` is a required check | maintainer, V5 orchestration session |

## Consequences

- **No viewer and no stills on Linux or macOS** until the app ships there. CI draws
  stills only on `windows-latest`. An agent on Linux gets `assess` text, never its
  figures, and the report says the figures were not drawn.
- **No notebook viewer.** A notebook shows matplotlib figures (`g.plot`,
  `results.plot`) or a PNG the app wrote.
- **No video or GIF export.** `export_animation`, studio `animate` and the showcase
  animation scripts go. An app frame-sequence capture is a later slice, only if asked
  for (parity row R1).
- **No several tiled mesh panes** (row R2); the app has one viewport and
  `variants:compare`.
- **The build rows become app slices after the deletion:** masses (M1), MP
  constraints (M2), node and element labels (M3), Gauss-point and group history plots
  (R3) and a screenshot button (R6). The drop rows (M4, M5, R4, R5) are gone.
- The docs, the examples, the user skill and the contributor guides lose every Qt
  call, about 69 pages by the parity table's count.
- `scripts/make_viewer_results_fixtures.py`, which generated the app's parity fixtures
  from the Qt side, goes with it; the committed fixtures stay.
- The `vtk-import` and `render-tech-import` quirk rules stay. With the viewers gone,
  a VTK, pyvista or trame import anywhere in `src/` needs a superseding ADR.

## Relation to earlier decisions

Each ADR below carries a dated note pointing here. Its decision text is unchanged.

| ADR | Disposition |
|---|---|
| 0014 viewers are pure `model.h5` consumers | Pointer. The package it governed is gone; the file-only rule lives on as ADR 0112 D4, the app's wall (`scripts/check_app_wall.py`) |
| 0020 `Results` carries `OpenSeesModel`; viewer file-mediated | Pointer. The decision stands; `Results.viewer()`'s consumer side is the app |
| 0026 `H5ModelReader` Protocol | Pointer. Its viewer-side consumer is gone; the Protocol stands for Python readers |
| 0042 render seam (`SceneLayer` IR, `RenderBackend`, trame) | **Superseded** |
| 0045 selection and pick contract | **Superseded**; the app's selection is ADR 0138 |
| 0047 `PickBackend`, web picking, ParaView export backend | **Superseded** |
| 0056 viewer state and event contract | **Superseded**; the app's one store is ADR 0112 D6 |
| 0058 concurrent geometries | **Superseded** |
| 0076 user-defined scalar expressions | Amended: the Python API stays, its viewer transport goes (D5) |
| 0078 `SectionProperties` analyzer | Amended: the S6 Qt inspector goes (D4), the analyzer stays |
| 0080 section builder | Amended: the Qt builder GUI goes (D4), `SectionDocument` stays |
| 0081 legend controller | **Superseded** |
| 0083 section planes in the Qt viewer | **Superseded**; the app's planes are its clip state |
| 0084 cascade freeze | **Superseded** |
| 0087 Qt visual design system | **Superseded**; the app's tokens are `apeGmshViewer/src/theme/tokens.ts` |
| 0088 Qt window architecture | **Superseded**; the app's window is ADR 0112 D7 and ADR 0137 |
| 0089 viewport model presentation | **Superseded** |
| 0090 scalar bar design | **Superseded** |
| 0094 assess and viewer render | Amended: Part 1 (assess) stands; Part 2's VTK renderer is deleted, and stills come from the app (D2) |
| 0095 `apeGmsh.studio` | **Amended** by D6 |
| 0098 `ResultsSession` | **Superseded** |
| 0112 the files are the model | Amended: D8's deletion is done; the open question "agent stills after P4" is answered by D2 |
| 0116 render technologies | Amended: D3's sunset is complete, and Amendment 1's V4 trigger is overridden |
| 0128 agent views in apeGmshViewer | Amended: slice 6 is done under the 2026-12-16 ruling; the Linux open question is answered "no stills" |

## Rejected alternatives

| Alternative | Why rejected |
|---|---|
| Keep the VTK stills for Linux agents (G2) | a second scene pipeline with its own look, and VTK pins for every user, to serve CI; the maintainer overrode it |
| Keep `ResultsSession` as a Python presentation API (R32/R33) | it imports the Qt selection and scene IR and renders through VTK; with no Python renderer it has nothing to drive |
| Keep trame for notebooks | the same VTK stack, for a use nobody named in the parity review (row R4) |
| Port the modelling viewer's edit panels to the app | the app is read-only (ADR 0112 D4), and the panels were not used |
| Delete first, add the app's stills tests after | the stills would go untested between the two PRs; #3379 lands the replacement before anything is deleted |
