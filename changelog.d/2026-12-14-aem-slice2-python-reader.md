### ADDED — Unified `.ladruno` AEM Python reader (`results.aem`, ADR 0142 Slice 2)

- Added `ResultLevel.AEM_BLOCKS` and `ResultLevel.AEM_INTERFACES`, dense
  hyperslab-backed `AemBlockSlab` and `AemInterfaceSlab` (with `.output()` and
  `.item()`), and `results.aem` (`AemResultsComposite`) over
  `Results.from_ladruno` for `.ladruno` files at `FORMAT_MINOR_VERSION >= 3`.
- Added `_ladruno_aem.py` reusing `_ladruno_open` with strict `name in group`
  child probes (extended `tests/test_results_mpco_get_hazard.py`), exact 3D
  Rodrigues `R = exp([Log(R)]_x)` reconstruction (never linearly interpolating
  `Log(R)`), `is_debris` detached-debris detection (`>= 1` interface and all
  separated), and pure-AEM opening without `model_h5=`.
- Routed minor-3 AEM `ENERGY` + `ENERGY_BALANCE` through `Results.energy()`
  onto the canonical `KE / IE / DW / ULW / RES / ERR` schema (preserving
  `contact_work`, `removed_energy`, `initial_ke` and documenting the minor-3
  `removed_energy` closure caveat).
- Vendored fork-generated 2D and 3D `.ladruno` evidence fixtures under
  `tests/fixtures/aem/` with recorded fork SHA and `ladruno_format.validate()`
  proof.
