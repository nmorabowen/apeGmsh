# ADR 0091 — Bernstein-aware consistent load reduction (`basis=` on field loads)

**Status:** Accepted (2026-08-10). Extends the ADR 0050 authoring surface
and the ADR 0051 record contract; changes no bridge behavior. Trigger:
the TIMs T2 incident (2026-08-10) on the Ladruno fork's Bézier elements.

## Context

`reduction="consistent"` integrates a distributed load against the
**Lagrange** shape functions of the gmsh element
(`_kernel/_consistent_quadrature.py`). For a quadratic tri6 face under
uniform `q` that gives corners ~0 and midsides `q·A/3` — correct when the
target element's DOFs are **nodal values** (TenNodeTetrahedron,
SixNodeTri).

The Ladruno fork's `BezierTet10` / `BezierTri6` interpret the same gmsh
connectivity as Bernstein **control values** (straight-sided v1: control
points coincide with the gmsh nodes, connectivity verbatim — see
`opensees/element/solid.py` and `apeGmsh._basis`). Applying the
Lagrange-consistent vector to control values represents a strongly
oscillatory traction: the resultant is exact (partition of unity), but
locally it spikes. On a 3775-element strip-footing deck this drove
near-surface DruckerPrager Gauss points into apex/tension and the run
diverged at first yield, while TenNodeTetrahedron on the identical mesh
converged (TIMs T2). The correct vector is `f_a = ∫ t·B_a dΓ` with the
Bernstein basis `B` in the same Gauss loop; for a quadratic Bernstein
simplex every basis function integrates to `measure/n` (`A/6` per tri6
face node, `L/3` per line3 node, `V/10` per tet10 node), so uniform `q`
maps to **equal** control-point loads. With that vector the same deck
converges the full surcharge in one step.

**Where could the reduction learn the target element family?** Nowhere,
by design: loads resolve session-side into `NodalLoadRecord`s at
`get_fem_data()` time (ADR 0050), while the element family is chosen
later on the bridge (`ops.element.BezierTet10(pg=...)`, ADR 0051 opt-in
`p.from_model`). A post-hoc remap on the bridge is impossible — the
Lagrange→Bernstein map mixes nodes *within a face*, and the per-node
records have already accumulated across faces. So the seam is
**authoring-side**, like `reduction=` itself.

## Decision

1. **`basis="lagrange" | "bernstein"`** on the field-load verbs whose
   consistent quadrature it changes: `g.loads.line`,
   `g.loads.surface.pressure/traction/shear`. Default `"lagrange"`
   (existing behavior, bit-identical). Stored on `LoadDef.basis`; defs
   are not persisted, so no schema change.
2. **Quadrature branch** in `_consistent_quadrature.py`: Bernstein
   line3 + tri6 shape functions (values *and* derivatives — the
   Jacobian uses the element's own Bernstein geometry map, identical to
   Lagrange on the straight-sided meshes v1 validates). Node-order
   contract, **verified against the fork sources** (`BezierTet10.cpp`
   `shapeFunctions`, `BezierTri6.cpp`): gmsh connectivity verbatim,
   corner `a` ↦ `L_a²`, midside of edge `(a,b)` ↦ `2·L_a·L_b`. The
   face-local assignment is orientation-independent (each face node's
   Bernstein function is the trace of its volumetric one), so the tri6
   surface-mesh node order needs no permutation.
3. **Fail-loud everywhere else**: `basis="bernstein"` with
   `reduction="tributary"` or `target_form="element"` raises at
   authoring (`_add_def`); a quad face (quad4/8/9) raises
   `NotImplementedError` (the fork Bézier family is simplex-only); an
   unknown basis string raises. Degree-1 targets (line2/tri3) are
   accepted — the bases coincide.
4. **Gravity / volume loads get no knob**: the equal split the
   tributary/consistent path already emits **is** the exact
   Bernstein-consistent vector for a constant body force
   (`∫B_a dV = V/10`, `∫B_a dA = A/6`). Documented on
   `resolve_gravity_consistent`. (For higher-order *Lagrange* elements
   the equal split remains the known resultant-exact approximation.)
5. **Bridge-side mismatch guard** *(second slice, same ADR)*:
   consistent reductions stamp their basis on each
   `NodalLoadRecord.basis` (`None` for every basis-insensitive path —
   point / tributary / resultants / gravity equal split; persisted as
   an additive `basis` column, neutral schema **2.28.0**,
   presence-probed so pre-2.28 files decode `None`; compose carries it
   via `dataclasses.replace`). At `build()`,
   `validate_load_basis_vs_elements` (next to the ADR 0054
   double-count guard) cross-references imported cases against the
   deck's element declarations and warns —
   `WarnLoadBasisMismatch`, fail-soft since the resultant is exact
   either way — when Lagrange-tagged records land on nodes owned
   **exclusively** by control-value elements (`BezierTet10`,
   `BezierTri6`, and `LadrunoUP` on tri6/tet10 Taylor–Hood meshes) or
   Bernstein-tagged records on nodes owned exclusively by nodal-value
   elements. Exclusive ownership exempts interface nodes shared by
   both families, killing the boundary false positive.

## Audit — other distributed→nodal conversions (T2 follow-through)

| Path | Bézier status |
| --- | --- |
| `LoadResolver.element_volume` (gravity/volume loads) | **Fixed here**: 10/20/27-node rows fell to the bounding-box volume (~6x overshoot on a tet10) — the isoparametric `∫\|J\|dξ` path `MassResolver` already had is now mirrored. Straight-sided Bézier = affine ⇒ exact. |
| Gravity/volume equal split | Bernstein-exact (see §4). |
| `g.masses` HRZ lumping (`MassResolver`, `_hrz.py`) | HRZ weights use **Lagrange** `∫N_I²`; the Bernstein-HRZ weights differ (tri6: corners 1/5 vs edge 2/15 of `ρA`). Both are positive, total-preserving diagonal approximations — no oscillatory-traction cliff, and the fork elements compute their own consistent/lumped mass from `rho` (`-cMass`), which is the recommended route for Bézier regions. **Documented, not changed.** |
| `surface.force_resultant_center_mass` / `face_sp` least-norm | Resultants, not fields — any statically equivalent split is admissible; equal split on control values preserves the resultant by partition of unity. No change. |
| `integrate_edge_scaled` (varying line loads) | Carries `basis=` too — the scalar field is sampled at the Gauss points and integrated against the selected basis. |

## Alternatives rejected

| Alternative | Why rejected |
| --- | --- |
| Bridge-side auto-remap when the pattern imports onto Bézier elements | Impossible post-accumulation (the basis change mixes nodes within a face; records have summed across faces). Re-resolving on the bridge would need mesh-side face connectivity + the resolver — a layering inversion of ADR 0050/0051. |
| Tag records with their basis and *warn* at `build()` on a mismatch | ~~Deferred (schema churn for a heuristic).~~ **Amended (Aug 2026, second slice): now ships as Decision §5** — the schema cost turned out to be one additive presence-probed column, and the guard closes the "knob forgotten" gap the first slice left open. Still a warning, never a `BridgeError` (the resultant is exact; elastic decks are legitimate). |
| Auto-detect: session-side elements know their gmsh type | The gmsh type (tet10) is the same for both targets — the *solver element* decides Lagrange vs Bernstein, and the session never knows it. |
| Guard as a hard `BridgeError` | A mismatched basis still carries the exact resultant — elastic runs give plausible (often acceptable) answers, and a mid-mesh interface region is genuinely ambiguous. Fail-soft matches the `WarnBodyForceDoubleCount` precedent. |

## Consequences

- Default path is bit-identical; only opt-in `basis="bernstein"` changes
  numbers. Defs stay session-only; the *record* tag (§5) is the one
  additive H5 column (neutral schema 2.28.0).
- `loads.summary()` gains a `basis` column.
- Guard gate: `tests/opensees/integration/test_load_basis_mismatch.py`
  — all four basis × family quadrants, the basis-`None` / unimported /
  interface exemptions, and the LadrunoUP Taylor–Hood coverage.
  Round-trip + pre-2.28-file decode:
  `tests/test_femdata_from_h5.py::test_nodal_loads_pre_2_28_file_reads_basis_none`.
- Incident gate:
  `tests/opensees/integration_ladruno/test_tims_strip_footing_gate.py`
  — the acceptance sweep above, on the real deck. Skips when the TIMs
  bundle is absent (`APEGMSH_TIMS_BUNDLE`); the two divergence controls
  are `slow` (a diverging leg burns all 40 Newton iterations: ~170 s
  `std`, ~27 s `bbar`, vs ~6-9 s for a converging Bernstein leg), so
  `-m 'ladruno_fork and not slow'` keeps the fork harness at ~9 s while
  still running the four Bernstein legs.
- Live gate: `tests/opensees/integration_ladruno/
  test_bezier_consistent_loads_live.py` — the Bernstein vector is the
  exact uniform-compression patch test on BezierTet10 (`u_z = -qL/E`
  at every top control point, rtol 1e-6) and the Lagrange vector on the
  same mesh visibly oscillates (the T2 mechanism, reproduced clean).
- Unit gate: `tests/test_consistent_reduction.py` — equal `A/6` / `L/3`
  Bernstein weights, unchanged Lagrange patterns, simplex-only refusal,
  authoring validation, and the tet10 isoparametric volume fix.

## Acceptance gates (TIMs, 2026-08-10)

Agreed with the field users whose incident motivated this. All three
were run against the branch on their reference mesh
(`r3_strip_far3.npz` — 7599 nodes, 3775 BezierTet10, 148 loaded top
tri6 faces) before merge, so an independent TIMs run is a
**confirmation, not a discovery**.

| Gate | Result |
| --- | --- |
| **1. Weights = A/6** | **Holds to 14 ULPs** on a unit face, 46 ULPs worst over the 148 graded reference faces. **Not bit-identical** — see the caveat below. All six control points equal, vertices included. |
| **2. Resultant preservation** | **Holds exactly.** Both bases total `30.000000000000` (→ `sum Fz = -300.000000` at q=10); the two branch totals are **bit-identical** summed over the reference mesh (1 ULP apart on a single face). |
| **3. Discriminator sweep** | **Passes.** BezierTet10 `std`/`-bbar` × σ_y `5.0`/`0.2`: all four legs converge the full surcharge in ONE step at `sum Rz = 300.0000`. The same four legs under the Lagrange vector all diverge. |

**The bit-exactness caveat (gate 1).** `==` against `A/6` fails, and no
implementation choice would fix it: the value is a 6-point Dunavant sum
whose rule constants are 15-digit decimal literals, so the quadrature
carries ~1e-16 relative error even though the closed form is exact in
exact arithmetic. Forcing bit-equality would mean special-casing the
uniform load — fitting the code to the test. The tests instead assert a
**ULP-scale bound** (60 ULPs, ~4x the measured worst), which is ~4
orders tighter than the surrounding `1e-12` conventions and would still
catch any real basis error, since those are O(1), not O(1e-15).

**Independent cross-check.** On the same mesh this branch's *Lagrange*
weights reproduce the bundle's own `trib` array to a max deviation of
**1.5e-15** (7212 / 7599 entries bit-identical), and the extracted top
surface satisfies Euler's formula (122 vertices − 269 edges + 148 faces
= 1). Since both bases run the same Gauss loop over the same extracted
faces, that validates the Bernstein numbers by construction.

## Related

- [ADR 0050](0050-dimension-indexed-loads-and-displacements.md) — the
  authoring surface this extends (reduction as a field-load property).
- [ADR 0051](0051-bridge-load-consumption.md) — why the bridge cannot
  branch (records are the contract; loads are opt-in imports).
- `apeGmsh._basis` — the pinned Bernstein node-order contract shared
  with the `.ladruno` reader.
- Ladruno fork `SRC/element/bezierTetrahedron/BezierTet10.cpp`,
  `SRC/element/bezierTriangle/BezierTri6.cpp` — the verified element
  conventions.

## Amendment 1 (2026-11-24): gravity and volume loads take `basis=`

Replaces Decision §4. It was right about Bézier elements and wrong about
everything else: `reduction="consistent"` on `g.loads.gravity` /
`g.loads.volume` returned the equal split for **every** element. On a
Lagrange `tet10` that is `W/10` per node, where the consistent vector is
`-W/20` per corner and `+W/5` per mid-edge node. `tri6`, `quad8`, `quad9`,
`hex20` and `hex27` were wrong in the same way, and so were distorted
`hex8`, `wedge6` and `quad4`. The user had asked for "consistent" by name
and nothing said it was not.

1. `reduction="consistent"` integrates `∫ N_i dΩ` against the Lagrange
   functions on the element's own (curved, distorted) map, for every
   element type the target walk accepts. Other types were already refused
   by name there (`element_topology(integrable=True)`).
2. `g.loads.gravity` and `g.loads.volume` take `basis="lagrange"`
   (default) or `"bernstein"`, as the other field loads do.
   `"bernstein"` is the equal split, bit-identical to before, and refuses
   non-simplex elements.
3. The records carry the basis when the target holds a quadratic element,
   so §5's guard covers body forces. On degree-1 elements the bases
   coincide and the tag stays `None`. No schema change.
4. `reduction="tributary"` (the default) is unchanged.

**The total weight can change too.** On `tri6`, `quad8` and
`quad9`, tributary takes the area of the straight-sided corner polygon
(`element_measure`). So does `basis="bernstein"` on `tri6`, the only one of
the three it accepts, and so did `"consistent"` until now. It now takes the true curved area, so the total weight moves and
not only the nodal shares: a unit disk of `tri6` meshed with
`set_global_size(0.5)` weighs 3.1416
instead of 3.1027 (exact: π), 1.3 % more. A warped (non-planar) `quad4` on a
surface in 3-D moves as well: tributary adds two flat triangles, the integral
takes the bilinear surface. Among the solids only a `hex8` with warped faces
moves: tributary sums a six-tetrahedron split, the integral takes the
trilinear volume. The other solid types keep their total.

§5's "the resultant is exact either way" therefore holds on straight-sided
elements only, for line and surface loads on curved edges and faces as well,
and the warning now says so.

**What changes for a Bézier deck.** One that says
`reduction="consistent"` on gravity or volume without a basis used to get
the Bernstein vector and now gets the Lagrange one, with
`WarnLoadBasisMismatch` at `build()`. The session cannot tell the two
families apart (Context, above), so one of the two needs to be said. The
default is the one the line and surface verbs already have. The cure is
`basis="bernstein"`, or the default tributary reduction.

This also closes the part of ADR 0054's deferral that asked for ramped
*consistent* gravity on quadratic continuum: the nodal route now carries
it. The equal split on a Bézier element is exact only when its
sides are straight, as §2 scopes it.

The amendment also corrects ADR 0050 §4, which says consistent volume/gravity is
"behaviorally identical to tributary for tet4/hex8": on a distorted `hex8`
the two differ.

Gate: `tests/test_consistent_body_force.py` (exact rational integrals for
every type, straight and curved; gmsh's own basis on a curved mesh; a P2
solve with a quadratic exact solution; the four guard quadrants).
