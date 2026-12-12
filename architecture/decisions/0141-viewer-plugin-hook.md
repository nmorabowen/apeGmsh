# ADR 0141 — A plugin hook for apeGmshViewer: external tools in sandboxed tool windows, found through a Python entry point

**Status:** Proposed (2026-12-11). A draft for the print-physics program's phase 3 (B5). No
code lands with it. The maintainer accepts it, amended or not, before the implementation
starts.

**Owner:** nmora

**Program:** apeBambu `docs/PRINT_PHYSICS_PROGRAM.md` §2 ("Viewer by file format, not by
merging") and B5. apeBambu wants panels that only make sense for printing: support-tree
paths from G-code, and the printed part against the model. apeGmsh must not depend on
apeBambu, and must not know a printer exists.

**Builds on** [ADR 0112](0112-files-are-the-model-and-a-read-only-app.md) (files are the
model; a read-only app), [ADR 0130](0130-states-quantities-and-the-user-results-file.md)
(`<stem>.user.h5`), [ADR 0131](0131-all-in-ladruno.md) (one results format),
[ADR 0137](0137-apegmshviewer-large-models-and-tool-hosting.md) (the tool contract and the
sandboxed tool window).

## Context

The program's plan proposed a Python entry-point group `apegmsh.viewer_plugins` and, on
the TypeScript side, "a named layer type in the part-file schema". Two facts reshape that:

1. **The viewer is an Electron app, not Python.** A Python entry point cannot put a panel
   in it. Python can only tell the app where a plugin's files are.
2. **The seam already exists.** ADR 0137 defines a *tool*: a definition written once,
   placed in a sandboxed tool window (`sandbox: true`, `contextIsolation`, no Node). It
   sees only a small serialisable `ToolContext` and acts only through checked `ToolEvent`s
   and data `ToolRequest`s that main answers. The registry
   (`apeGmshViewer/src/tools/registry.ts`) is a static map of the built-in tools today.

   The "part file" in today's schema (`src/schema/partFile.ts`) is something else: a
   partitioned run's `<stem>.part-<N>.ladruno`. It is not an extension point.

So the hook has two halves. One carries the **data**, through the files the viewer
already reads. The other carries the **panel**, as an ADR 0137 tool loaded from outside the
app.

## Decision (proposed)

### D1 — Data travels in apeGmsh's files, never through the plugin

A plugin's numbers reach the viewer the way every other number does:

- **Fields on the mesh** go in as results on the model's own mesh: overhang angle, support
  coverage, layer time, temperature, failure tags. apeBambu writes the model with
  `FEMData.to_h5` (ADR 0139). It writes the fields as element or node results. FE results
  stay in `.ladruno` (ADR 0131). Fields that no solver produced go in the `.user.h5` user
  results of ADR 0130, if its zone can hold a per-element scalar with no solver run (Q1).
- **Geometry that is not the mesh** (support-tree polylines from G-code) is a plugin's own
  sidecar file, `<stem>.<plugin id>.h5`. The viewer pairs it by stem, as ADR 0134 pairs
  `.particles.h5`. The viewer opens it read-only and passes it to the plugin's tool only
  through `ToolRequest`s. It never interprets the file.

The ADR 0139 scalar-per-element overlay (the program's B4, third bullet) is then the
viewer's ordinary contour on a user result.

### D2 — Panels are external ADR 0137 tools, in sandboxed windows only

- A plugin ships a **tool bundle**: one ES module exporting a `ToolDefinition`, plus a
  manifest `apegmsh-tool.json` with `id` (namespaced, `<package>.<tool>`), `title`,
  `contract` (the `ToolContext` version it was written for), `entry`, and the sidecar
  suffixes it reads.
- The registry gains **external** entries next to the built-in `TOOLS`. An external tool:
  - is always `cost: "heavy"`, so it mounts only in a separate sandboxed tool window
    (ADR 0137 D11), never in the model window's page or dock;
  - gets the same `ToolContext` and sends only the `ToolEvent`s that the model window's
    `checkToolEvent` admits. A plugin cannot widen that list;
  - reads data only through `ToolRequest`s, now including "read this dataset from the
    paired `<stem>.<id>.h5`", which main serves. The tool never sees a path.
- A manifest whose `contract` the app does not support is listed and refused by name. It
  is not loaded.

### D3 — Discovery: a Python entry point writes the app's plugin index

- A Python package advertises its tool bundles in the entry-point group
  `apegmsh.viewer_plugins`. Each entry returns the bundle's folder inside the installed
  package.
- `python -m apeGmsh plugins sync` reads the group and writes the user's plugin index
  (`<user config>/apeGmshViewer/plugins.json`: id, folder, the manifest's hash). The app
  reads the index at start. It runs no Python.
- The app loads a bundle only if its manifest's hash still matches the index. A changed
  bundle needs a new `sync`. Q2 covers how the user approves a plugin the first time.

## Open questions

- **Q1 — the home of non-solver fields.** Can ADR 0130's `.user.h5` hold a per-element
  scalar that no stage produced? Or do these fields need a zone of their own, by amendment?
- **Q2 — trust.** Sandboxing limits what a tool can do. Should the user still confirm
  each new plugin id in the app, and should the hash in the index be signed?
- **Q3 — the contract's stability.** ADR 0137's `ToolContext` is internal today. Opening it
  to external code freezes its shape: it needs a version and a deprecation rule.
- **Q4 — the dock.** Light external tools in the model window's dock (ADR 0137 H5) would
  run outside the sandbox. They are excluded here; revisit only with Q2 settled.

## Alternatives rejected

- **Python panels** (a Qt or web panel served by the plugin). The Qt viewers are frozen
  (ADR 0112 D8), and a second UI stack splits the one viewer.
- **Plugins in apeGmshViewer's source tree.** apeGmsh would then depend on apeBambu's
  release pace, which the program's two-library decision rules out.
- **Plugin code with Node access.** It breaks ADR 0137's sandbox, which is what makes it
  safe to load code apeGmsh did not write.

## References

- `apeGmshViewer/src/tools/contract.ts`, `registry.ts`, `host.ts`; ADR 0137 D9–D11.
- ADR 0134 D1 (pairing a sidecar by stem); apeBambu `docs/PRINT_PHYSICS_PROGRAM.md` §2.
