# Session — `apeGmsh`

The top-level session object. Owns a single Gmsh kernel and wires
all composites (`model`, `mesh`, `parts`, `constraints`, `loads`,
`masses`, …). The OpenSees bridge is **not** a session composite —
import it explicitly via `from apeGmsh.opensees import apeSees`.

A `Part`, or a second session, can be opened while a session is open. When it
ends, its Gmsh model is removed, with the Gmsh views that show data on its mesh,
and the model that was current before is current again; a `SessionModelWarning`
says so when that model no longer exists or Gmsh cannot reach it. If that model was the one of a session that
has ended too, an open session is current. See [The session](../concepts/session.md#holding-it-open).

## Native persistence

The session can persist the **neutral zone** (the solver-agnostic
`FEMData` snapshot — nodes, elements, physical groups, labels,
loads, masses, constraints) to a native `model.h5`. Two write
paths are exposed on the session:

```python
# Autosave: write the neutral zone on context-manager exit
with apeGmsh(model_name="Tower", save_to="model.h5") as g:
    g.model.geometry.add_box(0, 0, 0, 1, 1, 1, label="body")
    g.physical.add_volume("body", name="body")
    g.mesh.generation.generate(3)
# model.h5 now exists

# Manual: write at any point inside the session
with apeGmsh(model_name="Tower") as g:
    ...
    g.save("model.h5")        # explicit path
```

`apeGmsh(save_to=..., overwrite=True)` configures autosave at
construction; the file is written on `end()` / context exit.
`overwrite=False` makes a pre-existing target fail-loud on save.
`g.save(path=None)` writes immediately and returns the resolved
`Path`; with no argument it reuses `save_to`, and raises
`RuntimeError` if neither a path nor `save_to` was supplied.

Without `save_to`, `end()` still writes: `model.h5` goes to the
conventional path `<dir>/<model_name>.h5` (with `<dir>` the running
script's directory, or `$APEGMSH_ARTIFACT_DIR`), and the geometry
sibling `<model_name>.geometry.h5` beside it. The default `model_name`
is the running script's stem, so `python frame.py` leaves `frame.h5`
next to `frame.py`. In a notebook, under `python -c` or from stdin
there is no script: the session has no name, nothing is written
automatically, and one warning says so; pass `model_name=` or
`save_to=<file>`. A parameter sweep that wants to keep each run's
output sets `model_name` per run, because a later run of the same
script replaces the file, while a file another script wrote at that
path is kept (one warning). A notebook's cells are not scripts, so a
notebook replaces the file on every run: give each notebook its own
`model_name`. Under MPI only rank 0 writes automatically, and a mesh
partitioned with `g.mesh.partitioning` gets no automatic write; an
explicit `save_to=` is written regardless of either, and a composed model
is not partitioned for this purpose and writes.

Both paths write the **neutral zone only**. The OpenSees zone
(typed primitives, recorders, analysis chain) is written
separately by the bridge via `apeSees(fem).h5(path)` — see the
[OpenSees bridge](opensees.md) page.

### Chain-phase reassembly

`apeGmsh.from_h5(path, *, model_name=None, verbose=False)` rebuilds
a session **directly from a `model.h5`**, skipping the Gmsh build
entirely. The returned session is a *chain-phase* session: it has
no live kernel, so geometry/meshing verbs are unavailable, but it
can still `save` and feed the bridge.

```python
g = apeGmsh.from_h5("model.h5")        # no gmsh; loads the neutral zone
ops = apeSees(g.mesh.queries.get_fem_data(dim=3))
```

## Building levels and grid lines

`g.building` declares the levels and grid lines a reader navigates a
building by (ADR 0143).
The next snapshot carries them as `fem.building`, and `model.h5` stores
them in its `/building` zone. They change no analysis, and move none of
`snapshot_id`, `fem_hash` and the model hash; the file's content hash
does change, because its `/building` zone does.

```python
g.building.levels([0.0, 3.5, 7.0], names=["Base", "L1", "Roof"])
g.building.grid("A", (0.0, -1.0), (0.0, 31.0), family="letters")
g.building.grid_lines(["1", "2", "3"], [0.0, 6.0, 12.0],
                      family="numbers", axis="y", extent=(-1.0, 13.0))
fem = g.mesh.queries.get_fem_data()     # fem.building holds all three
```

`grid_lines` places line *k* at `x' = offsets[k]` (`axis="x"`) or
`y' = offsets[k]` (`axis="y"`) in a plan frame turned `angle` degrees
about `+z` at `origin`, so a skewed family is one call with `angle=30`.
`levels()` runs once until `g.building.clear()`, and `tol` defaults to
`1e-6` of the mesh's bounding-box diagonal, resolved when the snapshot is
taken. A refused declaration raises `BuildingError`, whose `reason` names
the rule. A rule that reads `tol` runs again then, so `get_fem_data()`
can raise it: `levels([0, 1e-6, 10])` passes the verb before any
snapshot exists, and is refused when the snapshot freezes.
A `from_h5` session can add grid lines to the registration its file
carries.

## Composition

Composing saved models is
[`Assembly`](../how-to/assemble-saved-models.md) (`from apeGmsh.assembly
import Assembly`, [ADR 0117](https://github.com/nmorabowen/apeGmsh/blob/main/architecture/decisions/0117-assembly-compose-v2.md)):
`instance` places a saved `model.h5` under a namespaced label, the tie
and coupling verbs join instances by dotted port, and `bridge` builds
one `apeSees`. The session-level `g.compose` and the v1 `Assembly`
verbs (`add`, `couple(part_a, part_b, ports=)`, `materialize`) were
removed in AS5-c.

The session keeps the compose **readers**, which open any composed
file, an assembly archive included:

```python
g = apeGmsh.from_h5("stack.h5")      # an archive written by asm.h5(...)
g.compose_list()                     # -> (ComposedModule, ...)
g.compose_tree()                     # nested-compose hierarchy
g.compose_inspect("pier.h5")         # header of a file, without composing it
```

`g.compose_inspect(path)` returns a dict (`fem_hash`,
`neutral_schema_version`, `tag_span_max`, `pg_inventory`,
`label_inventory`, `record_counts`, `compose_tree`, …).
`g.compose_list()` enumerates the modules composed into the file the
session holds; `g.compose_tree()` returns their nested-compose
hierarchy.

## Package

::: apeGmsh

## Session class

::: apeGmsh._core.apeGmsh

## Base

::: apeGmsh._session._SessionBase
