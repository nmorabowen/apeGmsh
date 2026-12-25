# Plan — CPML-1: `LadrunoCPML` (`33023`) Bridge Primitive & Multi-Layer PML Shell Generator

Implements `apeGmsh` support for **`LadrunoCPML`** (`ELE_TAG_LadrunoCPML = 33023`, shipped on `ladruno` in WP-199, PRs #995 and #996): the unified 2D/3D Complex-Frequency-Shifted Perfectly Matched Layer (CFS-PML / C-PML) continuum and coupled Biot $u\text{–}p$ (`-up`) wave-absorbing element.

Normative OpenSees-side specification:
- `Ladruno_implementation/199_ladruno_cpml_guide.md`
- `Ladruno_implementation/199_ladruno_cpml_apegmsh_emitter_guide.md`

---

## 1. Why `LadrunoCPML` Alongside `ASDAbsorbingBoundary` (ADR 0054)

`ASDAbsorbingBoundary2D/3D` (ADR 0054, slices AB-1..AB-5) is a 1-element-thick local Lysmer–Kuhlemeyer dashpot + 1D free-field column skin restricted to axis-aligned `Q4`/`H8` single-phase total-stress meshes. `LadrunoCPML` closes four major gaps that `ASDAbsorbingBoundary` cannot address:

1. **Evanescent & Grazing-Angle Rayleigh/Lamb Surface Wave Absorption**: CFS-PML complex coordinate stretching ($\kappa_m \ge 1, \alpha_m > 0, d_m \ge 0$) absorbs grazing-incidence body waves, Rayleigh/Lamb surface waves, and near-field evanescent modes to $< 1\%$ reflection without moving the boundary far from the source.
2. **Coupled Biot $u\text{–}p$ Poroelastic Wave Absorption (`-up` mode)**: Absorbs fast compressional ($P_1$), slow Biot diffusive ($P_2$), and shear ($S$) waves in saturated porous media (`3 DOFs` in 2D, `4 DOFs` in 3D, or heterogeneous Taylor–Hood vertex-linear $p$), bit-for-bit impedance-matched to `LadrunoUP` (`33017`) at the $\xi = 0$ interface.
3. **All 9 Continuum Topologies**: Supports `T3, Q4, T6, BT6` (2D) and `TET4, H8, TET10, BTET10, H20` (3D) — including unstructured tetrahedral (`TET4, TET10, BTET10`) and quadratic hex (`H20`) meshes — with zero auxiliary DOFs (`ndf = ndm` in single-phase; `ndf = ndm + 1` in `-up` mode) and zero `equalDOF` tie constraints.
4. **Arbitrary Oblique `-plane` Orientation & Simpler `-box` Classification**: In `-box` mode, `LadrunoCPML` evaluates penetration depth $\xi_m(\mathbf{x}_g)$ directly at each Gauss point, so faces, 2D corners, 3D edges, and 3D corners all share **one single `-box` definition** without needing 17 `btype` physical groups (`L, R, F, K, B, BLF, ...`). In `-plane` mode, it absorbs across any oblique boundary with outward normal $\hat{\mathbf{n}}$.

---

## 2. Implementation Slices

### Slice CPML-1a — Bridge Element `ops.element.LadrunoCPML` & Fork Registration

1. **Fork & Response Catalog Registration**:
   - Add `"LadrunoCPML"` and `"ladrunoCPML"` to `_FORK_ONLY_ELEMENTS` in `src/apeGmsh/opensees/emitter/live.py`.
   - Add `ELE_TAG_LadrunoCPML = 33023` to `src/apeGmsh/opensees/results/_response_catalog.py`.
2. **Typed Primitive `ops.element.LadrunoCPML`**:
   - Accept any of the 9 cell types (`tri3, quad4, tri6, tet4, hex8, tet10, hex20`) with `node_reorder = identity`.
   - Support both `box=(xMin, xMax, yMin, yMax[, zMin, zMax], Lx, Ly[, Lz])` and `plane=(x0, normal, L)` geometry modes (mutually exclusive, fail-loud at construction if neither or both are supplied).
   - Accept either `material=mat` (emits `-mat $matTag`) or inline `E=, nu=, rho=`.
   - Auto-append `-shape BT6` / `-shape BTET10` when `shape="BT6"` / `"BTET10"` is requested (for pairing with `BezierTri6`, `BezierTet10`, or `LadrunoUP` Taylor–Hood meshes).
   - **Coupled Biot `-up` mode (`up=True`)**:
     * Require `Kf > 0`, `poro in [0, 1)`, `rhoF >= 0`, and (`perm` XOR (`permH` and `gammaW`)).
     * Per-slot `ndf` resolution (`_ElemSpec.ndf_floor_per_slot`):
       - When `up=False`: all slots require `ndm`.
       - When `up=True` and `p_order="equal"` (default on `T3, Q4, TET4, H8`): all slots require `ndm + 1`.
       - When `up=True` and `p_order="linear"` (Taylor–Hood on `T6, BT6, TET10, BTET10, H20`): vertex slots (`0..nVert-1`) require `ndm + 1` and mid-edge slots (`nVert..nNodes-1`) require `ndm` (reusing ADR 0074 per-slot `ndf` machinery from `LadrunoUP`).
     * **General Unsymmetric Solver Gate**: When `up=True`, enforce the exact same general-solver gate as `LadrunoUP` (allow-list: `UmfPack`, `SparseGEN`, `FullGeneral`, `BandGeneral`, `Mumps`, `Pardiso` `-matrixType 11`; refuse `ProfileSPD` / `BandSPD`).
     * **Body-Force Unit Convention**: Document and validate that `body_force` is force/volume $[F/L^3]$ when `up=False` (matching `LadrunoBrick`) and acceleration $[L/T^2]$ when `up=True` (matching `LadrunoUP`).

### Slice CPML-1b — Multi-Element PML Shell Generator (`add_cpml_shell` & `add_plane_wave_box`)

Extend the geometry-time structured offset-shell core (`src/apeGmsh/geometry/absorbing_shell.py` and `src/apeGmsh/parts/plane_wave_box.py`):
1. **Multi-Layer Axis Subdivision (`n_pml_layers: int = 5`, `pml_thickness: float | tuple[float, ...]`)**:
   - On each active truncation face (`X-`, `X+`, `Y-`, `Y+`, `Z-`; `Z+` excluded for free-surface half-space models), add a segment of thickness $L_m$ subdivided into `n_pml_layers` transfinite elements.
2. **Physical Group Tagging**:
   - Unlike `ASDAbsorbingBoundary` (which emits up to 17 `btype` PGs per soil layer), `add_cpml_shell` tags all PML cells belonging to soil layer $k$ into a **single volume/surface PG** `"CPML"` (or `"CPML_layer_{k}"` for layered profiles).
   - Tag the outer boundary faces of the PML shell into `"CPML_Outer"` so the bridge can apply Dirichlet fixation (`ops.fix("CPML_Outer", ...)`).
   - Compute and return the exact `-box` tuple `(xMin, xMax, yMin, yMax[, zMin, zMax], Lx, Ly[, Lz])` on the result object (`CPMLShellResult.box_args`), setting `zMax = z_top + 10.0 * Lz` (or `yMax = y_top + 10.0 * Ly` in 2D) whenever the top face is a free surface so $\xi_{\text{top}} \equiv 0$.

### Slice CPML-1c — Staged Activation (`s.activate_absorbing()`) & Viewer Exclusion

1. **`s.activate_absorbing()` Extension**:
   - Include all `LadrunoCPML` element tags initialized with `stage=0` in `s.activate_absorbing()`, emitting `setParameter -val 1 -ele <tags> stage` between the static gravity/seepage stage and the transient dynamic stage.
2. **Viewer / Contour Filtering**:
   - Include `"LadrunoCPML"` in the absorber element set so the 3D viewport can toggle the PML shell independently of the interior soil domain.

### Slice CPML-1d — Pairing `LadrunoCPML` With Nonlinear & Pressure-Dependent Soil Layers

Because CFS-PML complex coordinate stretching requires linear superposition, `LadrunoCPML` is strictly linear elastic (or linear Biot poroelastic in `-up` mode) inside the absorbing shell:
1. **`-mat $nonlinearMatTag` Behavior**: Passing a nonlinear `NDMaterial` tag to `LadrunoCPML` queries `getInitialTangent()` **once at element creation** to extract the initial small-strain $(E_0, \nu_0, \rho)$; it does not run the plastic return map inside the PML.
2. **Elastic Buffer Ring Option (`buffer_layers: int = 2`)**: When the interior soil uses a nonlinear constitutive law (`PDMY02`, `PM4Sand`, `ManzariDafalias`, `ASDPlasticMaterial3D`, `LadrunoJ2`, `LadrunoConcrete3D`), `add_cpml_shell` / `add_plane_wave_box` should optionally tag a 2–4 element linear elastic buffer ring immediately inside $\xi = 0$ with the same small-strain $(E_0, \nu_0, \rho)$ so plastic yielding/liquefaction does not create a secant stiffness contrast right at the PML interface.
3. **Post-Gravity `setParameter ... E` Hook for Pressure-Dependent Soils**: When $G_{\max}(z) \propto (p'_0(z)/p_a)^{n_g}$ varies with overburden effective stress after the `-stage 0` static consolidation step, emit per-layer `setParameter -val $E_layer_k -ele {*}$cpmlLayerTags_k E` before emitting `setParameter -val 1 -ele {*}$allCpmlTags stage` so each PML layer matches the post-gravity small-strain impedance of the adjacent soil layer and latches $(\mathbf{u}_0, \mathbf{p}_0, \mathbf{f}_0)$ with zero dynamic unbalance jump.

