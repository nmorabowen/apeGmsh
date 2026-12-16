# V5 parity table: the Qt viewers against apeGmshViewer

Chain V, link V5 (board #1283). Asked for by the maintainer on 2026-10-14
("start V5, parity table first"); built 2026-12-16 from three read-only
inventories of `origin/main` at `5cbe40237`. Every row cites the Qt site and the
apeGmshViewer site; the full per-row inventories are in the PR that adds this
file.

## Rulings so far

| Date | Ruling | Source |
|---|---|---|
| 2026-12-16 | **Five follow-up rulings, all as recommended.** (1) The section GUIs (`sections.launch_builder`, `SectionProperties.viewer`, Qt + matplotlib) are deleted; section computations and matplotlib figures stay, and PySide6 leaves the dependencies. (2) apeGmshViewer is Windows-only for now; on Linux and macOS the launchers and stills refuse with an error naming the install. (3) `g.model.render` is removed; a geometry-only app shot can return as a later slice. (4) Studio's pick-sharing verbs (`highlight`, `get_selection`, `promote_selection`, `host.json`, watch) go with the host. (5) For one release, removed methods raise a message naming the replacement; the custom-scalar Python API stays, only its viewer transport goes. | maintainer, this session |
| 2026-12-16 | **All Qt and PyVista leave apeGmsh.** "Todo lo que era Qt PyVista desaparece", and the docs, skills and every page people navigate by are rewritten to match. The model, mesh and results Qt viewers, trame (`show_web`/`serve_web`), the director and animation path, and the VTK stills go. This **overrides** the earlier keep-rulings G2 (Linux VTK stills), R32/R33 (`ResultsSession.render`, the snapshot render CLI) and the KEEP rows of the retirement ledger. The studio keeps its MCP, `lookup`, `profile`, `assess` and replay, and loses only the viewer hosting (`studio/_host.py`). | maintainer, this session |
| 2026-12-16 | **The modelling viewer goes.** apeGmsh is code first: `g.model.viewer()` and its edit panels (physical-group and label authoring, booleans, transforms, parts, STEP import, loads/masses declaration) are deleted with no replacement. "They were never used and never worked well." | maintainer, this session |
| 2026-11-02 | Stills parity (VA6): every VTK still repointed, added, dropped or kept; R32/R33 keep `ResultsSession.render` and the snapshot render CLI; G2 keeps the VTK stills on Linux (WebGL2 is blocklisted under xvfb). | `internal_docs/plan_viewer_agent_stills_parity.md` |
| 2026-11-02 | "Our viewer is ladruno only": `.mpco` and native `results.h5` are not viewer inputs. | #2655 |

## Surface by surface

| Qt surface | Rows | Covered or better | Partial | Gap by design / ruled | Real gaps |
|---|---|---|---|---|---|
| `g.model.viewer()` (`model_viewer.py`) | 32 | 4 | 7 | 11 | 10, all **moot by the 2026-12-16 ruling** |
| `g.mesh.viewer()` (`mesh_viewer.py`) | 43 | 17 | 11 | 6 | 9 |
| `Results.viewer()`, `show_web`, `serve_web`, animation, director | 59 | 33 (+3 app-only) | 6 | 4 | 13 |

## Gaps

The 2026-12-16 ruling retires the Qt side whatever these rows say, so no row
blocks the deletion. A **build** row becomes an apeGmshViewer slice after it; a
**drop** row is gone. The "keep a Python path" option no longer exists.

| # | Gap | Where it lives today | Recommendation |
|---|---|---|---|
| M1 | Masses are never drawn (data already in `model.h5 /masses`) | `mesh_viewer.py:1369`, `ui/mass_tab.py` | build (reader exists, renderer only) |
| M2 | MP constraints never drawn (data in `/constraints`) | `mesh_viewer.py:1495`, `ui/constraints_tab.py` | build |
| M3 | Node / element ID labels in the viewport; node XYZ readout | `mesh_viewer.py:949,988`; `ui/mesh_tabs.py:76` | build |
| M4 | Colour by element type, by part, by partition; mesh quality | `core/color_mode_controller.py` | drop (quality needs live gmsh; partitioned runs write no model.h5) |
| M5 | Explode, tangent/normal probes, origin markers, theme editor, nav-style roster | various | drop |
| L1 | A Python one-liner that opens the app: `g.mesh.viewer()`, `Results.viewer()`, `python -m apeGmsh.viewers` | `Mesh.py:148`, `Results.py:1908`, `viewers/__main__.py` | build: repoint all three to launch apeGmshViewer on the written `model.h5` / `.ladruno` |
| R1 | Video / GIF export (`Results.export_animation`, studio `animate`, 4 showcase scripts) | `Results.py:2165`, `viewers/animation.py`, `studio/_verbs.py:122` | goes with VTK; an app frame-sequence capture is a later slice only if asked for |
| R2 | Several tiled mesh panes with time link | `viewers/session/_host.py:144` | drop (one viewport + `variants:compare`) |
| R3 | Gauss-point and group/label history plots | `viewers/session/_plots.py:182,219` | build (`/plots` rows already stored, VU9b) |
| R4 | `show_web` / `serve_web` (trame, notebooks, browser) | `web_viewer.py`, `backends/trame.py` | drop (ledger row `v4-web-viewer-trame`) |
| R5 | Custom scalar definitions (ADR 0076), sand, beam fiber scatter, isochrones | `Results.py:2374`, `viewers/diagrams/` | drop, except beam fibers if you use them |
| R6 | Interactive screenshot button | `viewers/session/_window.py:21` | build (small) |
| S1 | The studio host embeds `ModelViewer` / `MeshViewer` to share picks with an agent | `studio/_host.py:181,188` | retire the viewer hosting; keep the rest of studio (MCP, `lookup`, `profile`, `assess`, replay). The amendment to ADR 0095 that V5 already names |

## What the deletion has to cut through

- `results/session/` (the ADR 0098 document) imports `viewers.core.selection`
  and `viewers.scene_ir` at import time, and its `render` is VTK. With R32/R33
  overridden, it goes unless something outside the viewers still needs it
  (studio uses `results.session.Contour`).
- `viewers/render.py` and `_stills.py` feed `fem.render()`, `g.mesh.render()`,
  `g.model.render()`, `results.render()`, `render_pack` and `assess`. They are
  repointed to `apeGmsh.agent_view.render_stills` (apeGmshViewer) or removed.
  Consequence: no stills where WebGL2 is unavailable (Linux CI under xvfb).
- `apeGmsh/__init__.py:101-103` re-exports `MeshViewer`, `ModelViewer`, settings
  and the theme editor; `sections/_builder_gui.py` and `sections/_inspector.py`
  use `viewers.ui._qt_env`.
- About 200 test files, 4 showcase scripts, and `scripts/make_viewer_results_fixtures.py`
  (which generates the app's parity fixtures) import the Qt side.
- 69 docs and examples pages call `.viewer()`, `show_web`, `export_animation`,
  `.session()` or `apeGmsh.viewers`.

## What a model must declare for the app to show it

This is what agents keep missing. The app reads files, so nothing shows until
the script writes them.

| To see | The script must |
|---|---|
| anything | reach `g.end()` (or leave the `with` block) with a `model_name` or `save_to=`; or call `g.save()` / `fem.to_h5()`. A partitioned run or an MPI rank other than 0 writes nothing unless `save_to=` is given |
| colour by physical group, the PG legend, hide by group | declare physical groups **and** mesh |
| colour by structural role | set a `role` attribute on the physical groups (no writer emits it yet) |
| loads, supports | `g.loads` (neutral `/loads`) and/or `apeSees` patterns and `fix` |
| the inspector chain, declaration names, patterns, stages, λ(t), hide/isolate by declaration | `apeSees(fem).h5(<the same model.h5>)` — the `/opensees` zone. `g.save()` alone does not write it |
| any result | `<stem>.ladruno` beside `<stem>.h5`, carrying the ADR 0122 provenance stamp. The live route and the MPCO converter stamp it; a hand-run deck must call `stamp_provenance` |
| nodal contour, deformed shape, node history, vectors | `recorder ladruno -N displacement` (or the field you want) |
| Gauss / element contours, principal glyphs, von Mises | `-E stresses` / `strains` with every tensor component, and the `element_index_space="fem"` stamp |
| beam line diagrams | `-E section.force`, `section.deformation`, `localForce` or `basicForce`, plus geomTransf in `/opensees` |
| reactions | `-N reactionForce`, plus supports in `/opensees` |
| clip planes, caps | a mesh (caps need volume cells) |
| the pre-mesh geometry layer | nothing extra: `<stem>.geometry.h5` is written at `end()`; it draws but cannot be picked |
