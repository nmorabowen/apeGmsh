### ADDED — Contract 2 minor-4 AEM reader and `apeGmshViewer` support (ADR 0142 Slice 5)

Implements the widened Contract 2 minor-4 specification (ADR 0142 Amendment — 2026-12-15, paired
with Ladruno OpenSees fork PR #1306 at commit `9b0265edc`) across both the Python results stack
and `apeGmshViewer`, while preserving full backward compatibility with frozen Mode-F minor-3 files:

- **Python reader (`src/apeGmsh/results/`):**
  - `LadrunoAemReader` (`readers/_ladruno_aem.py`) accepts `FORMAT_MINOR_VERSION = 4`, enforces
    minor-gated `<i4` (minor 4) vs `<i8` (minor 3) ID and `BLOCK_PAIRS` dtypes, validates
    `C2-AEM-NODETAG`, `C2-AEM-GEOM`, `C2-AEM-ENERGY` (forbidding legacy `ENERGY` on minor 4),
    `C2-AEM-ACTIVE`, `C2-AEM-STATE`, `C2-AEM-REBAR`, and `C2-AEM-CONTACTS` (with Round 10 N10 CSR
    tail clamping), and emits `AemSynthesizedGeometryWarning` when `GEOMETRY_SOURCE == "synthesized"`.
  - New frozen slabs (`_slabs.py`): `AemRebarSlab`, `AemContactSlab`, `ElementActiveSlab`, and
    `AemConversionLog`.
  - New facades (`_aem.py`, `_composites.py`, `Results.py`): `results.aem.rebars`,
    `results.aem.contacts`, `results.aem.conversions()`, `results.aem.format_minor_version()`,
    `results.elements.active(...)` (reading 2D `RESULTS/ON_ELEMENTS/ACTIVE/DATA`), and
    `results.reopen()` / `LadrunoReader.reopen()` for live SWMR `1 -> 4` minor bumps.
  - `is_debris` excludes inactive blocks (`ACTIVE == 0`), and `read_raw_energy()` reads canonical
    `RESULTS/ON_DOMAIN/energyBalance` on minor 4.
- **`apeGmshViewer` (`apeGmshViewer/src/`):**
  - `LadrunoAem` (`reader/ladrunoAem.ts`) and `openLadruno` (`reader/ladruno.ts`) read all minor-4
    datasets (`ACTIVE`, `CRACK_WIDTH`, `FORCE`, `STATE_CODE`, `MODEL/AEM_REBARS` + `ON_AEM_REBARS`,
    CSR `ON_AEM_CONTACTS`, `ON_DOMAIN/energyBalance`, and `ON_ELEMENTS/ACTIVE`).
  - `ResultsHost` (`main/results.ts`) includes `formatMinorVersion` and AEM counts in file identity
    so reopening a live SWMR file after a `1 -> 4` bump cleanly reloads the AEM stage.
  - `ACTIVE == 0` hides deactivated AEM blocks in `AemLayer` (collapsing triangles/edges in place
    and excluding inactive blocks from scalar ranges and debris) and hides deactivated FE elements
    via `elementMaskOf` (`renderer/visible.ts`).
  - Unified `#cracks` (`panels/cracks.ts`) adds a minor-4 field selector (`damage`, `crack width`,
    and 5-state categorical `state code` with wrapping swatches and live counts); `#springs`
    (`panels/springs.ts`, `renderer/springs.ts`) renders `AemArrowsLayer` glyphs for rebar axial
    stress/yield state and active contact forces (elevated onto the `+z` front face in 2D).
  - `#banner` surfaces the Round 14 Y2 synthesized-geometry notice when `GEOMETRY_SOURCE == "synthesized"`.
- **Fixtures & visual verification:**
  - Vendored six genuine fork minor-4 fixtures under `tests/fixtures/aem/fork_9b0265edc_v1m4/`
    (2D RC cantilever, 2D synthesized, 2D transient, Mode-F minor-3 parity twin, 3D live
    deactivation, and mixed FE+AEM `ON_ELEMENTS/ACTIVE`), with Python and TypeScript test suites,
    visual-check stills under `apeGmshViewer/screenshots/aem/`, and `MEASUREMENTS.md` rows.
