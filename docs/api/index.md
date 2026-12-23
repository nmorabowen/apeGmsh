# API Reference

Auto-generated from module docstrings by [mkdocstrings](https://mkdocstrings.github.io/).

The reference is organized per top-level composite, mirroring the
session object's layout:

| Page | Access | Purpose |
|---|---|---|
| [Session](session.md)          | `apeGmsh(...)` | Top-level session lifecycle and composite wiring |
| [Model](model.md)              | `g.model`      | OCC geometry (`geometry`, `boolean`, `transforms`, `io`, `queries`) |
| [Parts](parts.md)              | `g.parts`      | Part registry and assembly bookkeeping |
| [Mesh](mesh.md)                | `g.mesh`       | Meshing (`generation`, `sizing`, `field`, `structured`, `editing`, `queries`, `partitioning`) |
| [Constraints](constraints.md)  | `g.constraints`| Solver-agnostic constraint defs, records, resolver |
| [Loads](loads.md)              | `g.loads`      | Load defs, records, resolver |
| [Masses](masses.md)            | `g.masses`     | Mass defs, records, resolver |
| [FEM Broker](fem.md)           | `g.mesh.queries.get_fem_data()` | `FEMData` snapshot container |
| [OpenSees](opensees.md)        | `apeSees(fem)` | OpenSees bridge — post-session explicit-constructor (`nDMaterial`, `element`, `fix`, `mass`, `pattern`, recorders, `tcl`/`py`/`h5`/`run`) |
| [Results](results.md)          | `Results`      | Post-processing container |
| [Selection](selection.md)      | `.select()`    | Unified daisy-chainable selection idiom across all four levels |
| [Viz](viz.md)                  | `g.plot`, etc. | Matplotlib, inspection, VTK export |

!!! note
    Private members (names starting with `_`) are filtered out by
    default. Sub-composite implementation modules (`_mesh_generation`,
    `_model_geometry`, etc.) are documented under their parent
    composite page.

## Utilities

Top-level helpers re-exported from `apeGmsh` that don't have a
dedicated composite page:

- `apeGmsh.workdir` — context manager for the working directory.
- `apeGmsh.agent_view` — stills drawn by apeGmshViewer from a view spec
  (`render_stills`); the methods that open the app are on their owners
  (`g.mesh.viewer()`, `FEMData.viewer()`, `Results.viewer()`). See
  [Open a model or a run in apeGmshViewer](../how-to/view-in-apegmshviewer.md).
