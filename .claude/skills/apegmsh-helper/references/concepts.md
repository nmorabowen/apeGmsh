# apeGmsh — mental model, usual suspects, version facts

Moved out of SKILL.md (SK1-S3). Read the heading you need, not the whole file.

## Mental model

Four concepts, in this order:

**1. A session (`g`) owns a single Gmsh kernel.** Open it with
`g.begin()` / `g.end()` or a `with apeGmsh(...) as g:` block. Every
composite — `g.model`, `g.mesh`, `g.loads`, `g.masses`, `g.constraints`,
`g.embed`, `g.rebar`, `g.decouple_node`, etc. — is a thin namespace that talks
to that shared kernel.
At the top level the session *is* the assembly — `apeGmsh.Assembly` does
**not** exist (a deliberate v1.0 guard). OpenSees is **not** a session
composite (`g.opensees` was removed) — it is the separate post-session
bridge `apeSees(fem)`.

> To build one model out of several saved `model.h5` files, use
> **Assembly v2** (ADR 0117), a sub-path import: `from apeGmsh.assembly
> import Assembly` → `.instance(label, "part.h5", translate=, rotate=,
> partition_rank=)` → `.tie(...)` / couplings → `.bridge(ndm, ndf)`, which
> returns one ordinary `apeSees`. Every instance is namespaced
> `{label}.{name}` (no host), its model content (mesh, groups, materials,
> sections, element specs) travels, and supports, loads and the analysis
> are declared on the bridge. See `references/compose.md` §"Assembly v2".
> The v1 path (`g.compose`, `FEMData.compose`, `Assembly.add / couple /
> materialize`) was removed without deprecation (ADR 0117 D7, AS5-c).
> **Mixed element ORDER across parts (hex20 + hex8) needs one
> session per part** — `set_order` is session-global, and
> `Part` is geometry-only by contract (ADR 0085); order-mismatched
> interfaces want `tie(method="mortar", enforce="equation")` (ADR 0086) —
> see `references/compose.md` §"Independent meshes per part".

**2. Composites split by concern.** `g.model` splits into
`geometry / boolean / transforms / io / queries`. `g.mesh` splits into
`generation / sizing / field / structured / editing / queries /
partitioning`. The OpenSees bridge `apeSees(fem)` exposes typed namespaces
(`uniaxialMaterial / nDMaterial / section / geomTransf / beamIntegration /
element / timeSeries / pattern / recorder`) plus flat verbs (`model / fix /
mass / build / stage / tcl / py / h5 / run`). Every method has a home — you
rarely reach into `gmsh.*`.

**3. `FEMData` is the solver contract.** When the mesh is ready, call
`fem = g.mesh.queries.get_fem_data(dim=3)` (or `dim=2`, or `None` for all
dims). The returned `FEMData` is an immutable snapshot with `fem.nodes`,
`fem.elements`, `fem.info`, `fem.inspect`. It works without a live Gmsh
session, round-trips through `model.h5` (`to_h5` / `from_h5`), composes into
larger assemblies, and every solver bridge consumes it. **Turn coordinates
into labels with the `.select()` chain** — `g.model.select(...)` pre-mesh,
`fem.nodes.select(...)` / `fem.elements.select(...)` / `g.mesh_selection.select(...)`
post-mesh; never raw tags (see `references/api-cheatsheet.md`).

**4. MP constraints + per-node ndf emit automatically.** When the snapshot
carries multi-point constraints (`fem.nodes.constraints`,
`fem.elements.constraints`) the `apeSees(fem)` bridge auto-emits the matching
`equalDOF` / `rigidLink` / `rigidDiaphragm` / `ASDEmbeddedNodeElement` deck
lines (and an `ops.constraints.Transformation()` handler when present); per-node
ndf is inferred from element classes and wired in too. **Do not hand-emit
these** — it double-constrains the model. (Shipped v2.0.0, ADR 0022.) The
same is true of the side-lists that emit *elements* rather than MP equations:
`fem.elements.contacts` and `fem.elements.interfaces`
(`g.constraints.interface()`, the unilateral + slip-capped coincident-pair
`zeroLength` bed — ADR 0093).

## When things go wrong: the usual suspects

1. **`RuntimeError: session is already open`** — `begin()` called twice, or a
   crashed notebook cell left Gmsh initialized. Fix: `gmsh.finalize()` or
   restart the kernel. Prefer the `with` form.
2. **Physical group resolves to wrong dimension** — `g.physical.add(1, ...)`
   and `g.physical.add(2, ...)` are different groups. Keep PG names
   dimension-unique so `apeSees(fem)` `pg=` selectors resolve unambiguously.
3. **"No label, physical group, or part named X"** — resolution order is
   `label → physical group → part label`; the name exists in none. Inspect
   with `g.labels.get_all()`, `g.physical.summary()`, `g.parts.labels()`.
4. **`fem.elements.connectivity` raises `TypeError`** — the mesh has multiple
   element types. Iterate `for group in fem.elements:` or filter with
   `fem.elements.select(element_type="tet4").connectivity` (or
   `.result().resolve(element_type=...)` for a mixed selection).
5. **Labels without physical groups** — labels on the main session don't
   auto-promote to PGs (only `Part` sessions do). Call
   `g.labels.promote_to_physical("name")` or add `g.physical.add(...)`.
6. **Reaching for `from_native` / `from_mpco`** — they are retiring;
   read `.ladruno` (`references/results.md` §1).
7. **Don't open a viewer to check a solve — and don't capture the human's
   screen.** After `get_fem_data` / `Results.from_*`,
   `report = fem.assess()` / `results.assess(figures=True)`; print
   `report.text`; `read_file` each PNG in `report.figures`; act on
   `severity="error"`. Inspect is inventory, not the verdict. Extra
   stills go under `.apegmsh/visors/` (`references/results.md` §5) —
   never OS-screenshot the desktop or the live viewer. apeGmshViewer is for
   humans who asked to look (`references/viewer.md`). See `references/assess.md`.

Which reference covers a given failure: `BridgeError` / staged / ndf →
`opensees-bridge.md`; `MalformedH5Error` / `SchemaVersionError` →
`fem-broker.md`; finding codes / after-solve check → `assess.md`;
`LineageError` / viewer crash → `results.md`;
`MeshRecipeError` / selection → `api-cheatsheet.md`; `GeometryValidationError`
→ `gotchas.md`; `SectionMeshError` / `CompositeSectionError` /
`SectionAnalysisError` → `section-properties.md`.

## Version & layout facts you can rely on

These are the anti-hallucination guardrails — the removed/renamed surfaces an
agent most often gets wrong. Everything quantitative (schema integers, full
signatures) lives in the references.

- **Version is v2.0.0** (`pyproject.toml`). A stale editable install may report
  `v1.6.0` as `apeGmsh.__version__` — trust the source, not the install.
  Anything claiming "v1.0" is stale. v2.0.0 shipped the three-broker chain
  `FEMData ⊂ OpenSeesModel ⊂ Results`, auto MP-constraint emission, and deleted
  `BindError`.
- **Work from the latest apeGmsh.** At session open, pull (or upgrade) the
  checkout behind the install, then verify the import actually points at it —
  `apeGmsh.__file__` + `apeGmsh.__version__` — before the first run. After a
  pull the environment can still silently resolve a stale install (multi-entry
  `PYTHONPATH`, a forgotten editable install elsewhere); a session debugged
  against a stale library is wasted.
- **Removed/renamed** (never recommend these): `g.mass` → `g.masses`;
  `g.opensees` → the post-session `apeSees(fem)` bridge; `g.node_ndf` → ndf is
  inferred from element classes + `ops.ndf` for element-less nodes (ADR
  0048/0049, see `opensees-bridge.md`); flat v0.x forms (`g.add_point`,
  `g.model.fuse`, `g.initialize`) → sub-composite forms; the attribute
  `apeGmsh.apeGmshViewer` (the desktop app is a separate install: `viewer.md`).
  The legacy `ResultsViewer` is **deleted**. All Qt/PyVista viewers
  (`results.viewer()`, `g.model.viewer()`, `g.mesh.viewer()`, `show_web`,
  `export_animation`, `.session()`, `python -m apeGmsh.viewers`) are being
  **retired** (maintainer ruling 2026-12-16): apeGmshViewer is the only viewer.
- **One results format, `.ladruno`** (ADR 0131), and a set's files
  (`.h5`, `.ladruno`, `.user.h5`, `.workspace.h5`): `references/results.md` §1.
- **Removed (ADR 0116):** the plotly preview (`apeGmsh.preview`,
  `g.model.preview`, `g.mesh.preview`), `GeomTransfViewer`,
  `apeGmsh.sensitivity` and the import banner. Inline pictures are
  `g.plot` (matplotlib) or `render(...)` stills.
- **Sidecar modules** (separate imports, NOT session composites):
  `from apeGmsh.hpc import Cluster, Job` (remote SLURM, pairs with
  `ops.run_remote`), `from apeGmsh.studio import SelectionEnvelope`
  (`python -m apeGmsh.studio script.py --phase model` — stops before
  `generate()`; `.apegmsh/selection.json` + `names.json` + `runs.jsonl`;
  `--status` inspects them, ADR 0095). Details in `api-cheatsheet.md`.
- **Schema constants** live in `fem-broker.md` (neutral + bridge zones, ADR
  0023) and the results session-snapshot version in `results.md` — they
  drift, so read the number from there, not from memory.

Before claiming a method or signature exists, call MCP `lookup(symbol)`
or run `python -m apeGmsh.studio.lookup SYMBOL` (ADR 0096). If that
misses, read `references/api-cheatsheet.md` (the matching heading).
Do not `Read` `src/apeGmsh/studio/_api_index.json`.
`src/apeGmsh/` is for maintaining the library, not for writing a
model script.

Promotion (ADR 0096 S5): a MCP `lookup` **miss** (`kind=miss`, not
ambiguous) that repeats ≥3 times in the **model-cwd**
`.apegmsh/mcp_calls.jsonl` is eligible for a reviewed index/router
PR. `--promote` prints that list and writes nothing. A skill error
(skill vs index) owes a PR after one confirmation. Working ImageMage
steps stay comments in *that* `.py` and/or a Recommendation in
`workflows.md` — never a required pipeline. Propose a PR; do not
write `skills/apegmsh/` or run `sync_skill.py` in-session; do not
edit `.claude/skills/apegmsh-helper/`.
