# Audit: hard-coded geometric tolerances (2026-12-04)

Prompted by CGAL's design rule: put every floating-point decision in a named
*predicate* that owns its own precision, so that two code paths never answer the
same geometric question differently. This audit checks how far apeGmsh is from that.

**Status:** F1 and F2 are fixed by PR #3204, which adds this audit. Their text below
records the code as it was before that fix. F3 and F4 are open.

## Method

An AST scan of `src/apeGmsh` (studio examples excluded) for function defaults,
dataclass fields and module constants whose name contains `tol`, `tolerance` or `eps`.
It found about 300 sites. Most are not geometric: material integrator tolerances
(`tol_f`, `tol_r`), solver tolerances, eigenvalue `rtol`, and plot `zero_tol`. Those are
dimensionless or in force units and are out of scope. The rest fall into three groups.

| Group | Examples | Units? |
|---|---|---|
| A. Absolute length used as **coincidence** | `equal_dof`, `periodic`, `rigid_link`, `penalty`, `interface`, `node_to_surface`, `embed`, `reinforce`, `select`, `nodes_on_plane`, `find_coincident_node_pairs`, all `cuts.*` (1e-6); `rebind_physical_groups` (1e-4); `_nearest_tag`, `sections._classify` (1e-3) | absolute; safe in both m and mm only because 1e-6 is far below any real feature and far above float noise |
| B. Absolute length used as **reach / search distance** | `tie`, `tied_contact` (1.0), `rigid_diaphragm.plane_tolerance` (1.0), `H5DRM.distance_tolerance` (1.0), sweep cap detection `TOL = 0.1` | **unit-sensitive**: 1.0 is a millimetre in an mm model and a metre in an m model |
| C. Already **relative** to model size | seam coincidence `1e-6 × bbox diag` (`ConstraintsComposite.py:546`), `Labels.py:177` (`1e-7 × diag`), heal tolerance from `_model_bbox_diag()` (`_model_io.py:33`), `EmbedmentsComposite.py:73`, `model_data._COORD_TOL_FRACTION × shortest edge`, `station_box.TOLERANCE_FRACTION`, `modal._SHARED_NODE_ATOL_FRAC` | unit-free |

## Findings

### F1. `sweep()` silently drops its end caps for short sweeps in metre models (confirmed)

`core/_model_geometry.py:713`: `TOL = 0.1` is an absolute length. When the path chord
is ≤ 0.1, cap detection is skipped and `start_cap` / `end_cap` come back `None` with
no warning. Probe (square profile, straight path):

| Path length | Result |
|---|---|
| 0.05 (50 mm in m units) | `start_cap=None end_cap=None` |
| 0.5 | caps found |
| 50 (mm units) | caps found |

A 50 mm stiffener or plate built in metres therefore has no caps to tie or load. The
check only guards against a zero-length chord, so a relative guard
(`path_len > 1e-9 × bbox diag`) or a plain `> 0` would keep the intent.

### F2. `embedded()` has three different defaults depending on the entry point

The tolerance here is a dimensionless barycentric excess, so units are not the issue.
The default is.

| Entry point | Default | Meaning |
|---|---|---|
| `EmbeddedDef` (`_kernel/defs/constraints.py:724`); its docstring calls `0.0` "the default" | `0.0` | strictly inside, fail-loud |
| `Assembly.embedded` (`assembly/_assembly.py:483`) | `0.0` | strictly inside |
| `g.constraints.embedded` (`core/ConstraintsComposite.py:3328`) | `1.0` | 100 % extrapolation accepted: the pre-Phase-2 behaviour the fail-loud gate was added to stop |

The same rebar model is refused under `Assembly` and accepted with negative
shape-function weights under `g.constraints`. Either the public verb should default to
`0.0`, or the def and its docstring should say that `1.0` is the public default and why.

### F3. Reach-distance defaults of 1.0 are unit-sensitive (group B)

`tie`, `tied_contact`, `rigid_diaphragm` and `H5DRM` default to 1.0 model units. The
docstrings of `rigid_diaphragm` and `tied_contact` already say **Unit-sensitive**, but the
default still changes meaning by a factor of 1000 between mm and m. In metres,
`rigid_diaphragm` collects every `slave_label` node within ±1 m of the floor plane (the
whole thickness of a solid slab, plus any drop beam). In mm it collects a 1 mm band.
`apeGmsh(units=...)` already exists (it warns `UnitNotDeclaredWarning` when omitted),
so a declared system could supply the length scale. Otherwise a fraction of the
label's own bbox would do.

### F4. Coincidence is decided by at least four different rules (group A vs C)

"Do these two points coincide?" is answered by an absolute `1e-6` in the constraint
verbs and `FEMData.find_coincident_node_pairs`, by `1e-6 × joint bbox diag` for seams,
by `1e-7 × diag` in `Labels`, and by `1e-3 × shortest edge` in `opensees/model_data`.
At least six modules compute their own bbox diagonal (`_model_io._model_bbox_diag`,
`ConstraintsComposite.py:598`, `EmbedmentsComposite.py:73`, `Labels.py:185`,
`_model_geometry.py:1739`, `mesh/_geometry_h5_io.py:226`, `interop/strut_tie.py:308`).
No failure was reproduced, but two stages can disagree on the same node pair: the seam
check (relative) and a later `equal_dof` (absolute 1e-6). On a 10 km site model,
`1e-6 × diag` is 1 cm, far wider than the absolute rule.

## Recommendation

1. Fix F1 and F2 directly (done in PR #3204).
2. For F3 and F4, follow CGAL's pattern: one small module (say
   `_kernel/geometry/_predicates.py`) exposing `model_length_scale()`, `coincident(a, b)`
   and `on_plane(x, plane)`, with a single documented relative rule. Migrate the group A
   and C call sites to it. Keep explicit user `tolerance=` arguments as overrides, so
   the public API does not change.
3. Changing the group B defaults is a behaviour change: it needs an ADR and a
   CHANGELOG fragment, not a drive-by edit.
