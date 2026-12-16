---
name: apegmsh
description: >
  The end-to-end structural FEM pipeline in Python: geometry, mesh (Gmsh), FEMData snapshot,
  typed OpenSees model via apeSees(fem), run, .ladruno results, apeGmshViewer. Use for any
  code that imports apeGmsh or works in its repo to build, analyse or look at a model.
  TRIGGER: from apeGmsh import apeGmsh/Part/FEMData/Results;
  g.model/g.mesh/g.physical/g.loads/g.masses/g.constraints/g.rebar; apeSees and ops.*
  primitives, stages, emit (tcl/py/h5/run); model.h5; Assembly v2; Results, .ladruno,
  .user.h5; emit/solve performance; 'FEA mesh', 'OpenSees from gmsh', 'show my results'.
  SKIP: raw gmsh unrelated to apeGmsh (gmsh-structural); OpenSees C++/Tcl without apeGmsh
  (opensees-expert); changing apeGmsh itself (AGENTS.md task guides).
---

# apeGmsh — the structural FEM pipeline, not a bare mesher

## Mental model

1. apeGmsh is **geometry → mesh → `FEMData` → `apeSees(fem)` → run → `.ladruno` → apeGmshViewer**. Gmsh is step two of six.
2. A session `g` owns one Gmsh kernel; `g.model`, `g.mesh`, `g.physical`, `g.loads`, `g.masses`, `g.constraints` are namespaces on it. Describe the model once, with labels and physical groups, never raw tags.
3. `fem = g.mesh.queries.get_fem_data(dim=...)` is the immutable, solver-agnostic snapshot; it persists to `model.h5`.
4. OpenSees is **not** a session composite: it is the post-session typed bridge `apeSees(fem)` (materials, sections, elements, patterns, stages, recorders, emit/run). MP constraints and per-node ndf emit automatically.
5. Results are one format, `.ladruno`, read with `Results.from_ladruno`; the only viewer is the apeGmshViewer desktop app.

## Rules, each with its reason

1. **A model that will be analysed goes through `apeSees(fem)`; never hand-write openseespy or Tcl beside apeGmsh.** The bridge emits constraints, ndf, masses and recorders consistently; a hand-written deck double-constrains and cannot be read back or viewed. Typed primitives: `references/opensees-bridge.md`.
2. **Declare for the viewer while you build the model.** apeGmshViewer reads files, so a feature exists only if the script wrote it: `ops.h5(<same model.h5>)` for the inspector, patterns, stages and λ(t) (`g.save()` alone omits `/opensees`); physical groups for colour and hide; `-N` / `-E` recorder tokens for each result view; the provenance stamp on `.ladruno`. The full table is `references/viewer.md` §0.
3. **Performance is decided at build time.** For large models: partition (`g.mesh.partitioning`), emit with `ops.tcl(path, per_rank=True, stream=True)`, and leave the `with apeGmsh` block before emitting (it frees the Gmsh heap). Solver choice, ordering, threading and profiling belong to the `opensees-performance` skill (OpenSees runtime) and `references/ladruno.md` (fork solvers, `ops.profiler`). Emit recipes: `references/opensees-bridge.md`, "Streaming emit".
4. **Labels and physical groups, not tags or coordinates.** Use `.select()` chains; keep physical-group names dimension-unique so `pg=` resolves.
5. **Never `g.opensees`, `g.mass`, `Assembly.add`, `from_native`, `from_mpco`.** Removed or retiring; `references/concepts.md` lists the rest.
6. **Never open a viewer to check a solve.** Use `fem.assess()` / `results.assess(figures=True)`, then read the PNGs (`references/assess.md`). The Qt and PyVista viewers (`results.viewer()`, `g.model.viewer()`, `g.mesh.viewer()`, `show_web`, `export_animation`, `.session()`, `python -m apeGmsh.viewers`) are **being retired**: do not recommend them. apeGmshViewer is the viewer, and its window is the human's.
7. **Signatures from the index, not from `src/`.** Run MCP `lookup(symbol)` or `python -m apeGmsh.studio.lookup SYMBOL`; read `src/` only when changing apeGmsh itself (ADR 0096).
8. **Work on the latest checkout** and verify `apeGmsh.__file__` / `__version__` before the first run: a stale editable install wastes the session.

## Skeleton (executed)

Every apeGmsh script follows the same skeleton. Learn this, and everything
else is filling in blanks:

<!-- reference-script: skeleton.py -->
```python
# verified: tests/test_femdata_from_h5.py::test_session_save_then_from_h5
#           tests/opensees/integration/test_runnable_deck.py::test_tcl_deck_contains_constraint_lines
from apeGmsh import apeGmsh
from apeGmsh.opensees import apeSees

# DATA (SI: m, N, kg, s)
LENGTH = 10.0  # m, cantilever span along x
WIDTH = 5.0  # m
DEPTH = 2.0  # m
DENSITY = 2400.0  # kg/m^3
GRAVITY = (0.0, 0.0, -9.81)  # m/s^2
YOUNG = 30e9  # Pa
POISSON = 0.2  # -
MESH_SIZE = 0.5  # m
X_AXIS = (1.0, 0.0, 0.0)  # normal of both end faces
FACE_TOL = 1e-6  # m
TIP_NODE_FORCE = (0.0, 0.0, -5e4)  # N, at every Tip node

with apeGmsh(model_name="my_model", units="N_m_s", save_to="my_model.h5") as g:
    # GEOMETRY (occ) → PHYSICAL GROUPS (dim-unique names) → pre-mesh
    # LOADS/MASSES/CONSTRAINTS (on labels/PGs) → MESH → SNAPSHOT (workflows.md §1).
    g.model.geometry.add_box(0.0, 0.0, 0.0, LENGTH, WIDTH, DEPTH, label="body")
    g.physical.add_volume("body", name="Body")
    g.model.select(None, dim=2).on_plane((0.0, 0.0, 0.0), X_AXIS, tol=FACE_TOL).to_physical("Base")
    g.model.select(None, dim=2).on_plane((LENGTH, 0.0, 0.0), X_AXIS, tol=FACE_TOL).to_physical("Tip")
    with g.loads.case("dead"):
        g.loads.gravity("Body", g=GRAVITY, density=DENSITY)
    g.masses.volume("Body", density=DENSITY)
    g.mesh.sizing.set_global_size(MESH_SIZE)
    g.mesh.generation.generate(dim=3)
    fem = g.mesh.queries.get_fem_data(dim=3)   # the solver contract; autosaved on exit
    print(fem.info)

assert fem.nodes.select(pg="Base").ids and fem.nodes.select(pg="Tip").ids

# OPENSEES (optional): post-session bridge. Loads are OPT-IN via p.from_model
# (ADR 0051); masses and fixities are restated; MP constraints + ndf auto-emit.
ops = apeSees(fem)
ops.model(ndm=3, ndf=3)
conc = ops.nDMaterial.ElasticIsotropic(E=YOUNG, nu=POISSON)   # no rho: g.masses carries it
ops.element.FourNodeTetrahedron(pg="Body", material=conc)
ops.fix(pg="Base", dofs=(1, 1, 1))
ops.mass_from_model()
with ops.pattern.Plain(series=ops.timeSeries.Linear()) as p:
    p.from_model("dead")
    p.load(pg="Tip", forces=TIP_NODE_FORCE)
ops.py("model.py")     # or ops.tcl / ops.h5 / ops.run
```

This is the **happy path**. For anything more involved (multi-part assembly,
coupled shell + frame, pushover, staged SSI, reading results back), read the
matching reference — don't improvise.

## Routing: one task, one file

| Task | Read only |
|---|---|
| First script / session skeleton | `references/workflows.md` |
| Writing a model script (shape, naming, checks) | `references/model-scripts.md` |
| Public composite signature | MCP `lookup(symbol)` / `python -m apeGmsh.studio.lookup SYMBOL` |
| Public API map (headings) | `references/api-cheatsheet.md` |
| FEMData / `model.h5` | `references/fem-broker.md` |
| Building levels and grid lines (`g.building`, `fem.building`) | `references/fem-broker.md` |
| `apeSees` / stages / emit / emit performance | `references/opensees-bridge.md` |
| What the viewer shows, and what the script must declare | `references/viewer.md` |
| After mesh or solve check | `references/assess.md` |
| Results / combinations / `.user.h5` / stills | `references/results.md` |
| Assembly / compose readers / `from_h5` | `references/compose.md` |
| Rebar cages | `references/rebar.md` |
| ETABS / analytical import | `references/interop.md` |
| Section properties / fiber section | `references/section-properties.md` |
| Studies (variants) | `references/variants.md` |
| Ladruno fork-only (solvers, profiler, elements) | `references/ladruno.md` |
| Build failed / anti-pattern | `references/gotchas.md` |
| Mental model detail, usual suspects, removed names, version facts | `references/concepts.md` |
| Studio replay / MCP wiring / picks | `references/studio.md` |

Run `lookup` for signatures; run `python scripts/lint_model_script.py <script>`
before returning a script (rules in `references/model-scripts.md`). For
humans: the docs learning path at <https://nmorabowen.github.io/apeGmsh/>,
then `references/model-scripts.md`. The Changelog Unreleased section is the
moving truth; `internal_docs/` is unpublished.
