# Cross-rank constraint cost — ADR 0038 §"v1 scope gate"

Last run: 2026-08-17 23:34:44 UTC

## Thresholds (ADR 0038 §"v1 scope gate", 10k × 4 ranks)

- `deck_emit_sec     < 5.0`
- `deck_parse_py_sec < 2.0`
- `deck_lines        < 500_000`
- `peak_rss_mb       < 1500.0`

## Results

| interface_size | ranks | element_kind | deck_lines | deck_emit_sec | deck_parse_py_sec | peak_rss_mb | pass_at_10k×4 |
|---:|---:|---|---:|---:|---:|---:|:---:|
| 100 | 2 | tet_host_line_embed | 1_014 | 0.006 | 0.007 | 436.1 | — |
| 100 | 2 | hex_host_line_embed | 1_414 | 0.006 | 0.010 | 440.4 | — |
| 100 | 4 | tet_host_line_embed | 1_020 | 0.006 | 0.007 | 440.4 | — |
| 100 | 4 | hex_host_line_embed | 1_420 | 0.007 | 0.009 | 440.5 | — |
| 100 | 8 | tet_host_line_embed | 1_032 | 0.006 | 0.006 | 440.5 | — |
| 100 | 8 | hex_host_line_embed | 1_432 | 0.008 | 0.009 | 441.2 | — |
| 1_000 | 2 | tet_host_line_embed | 10_014 | 0.039 | 0.078 | 500.1 | — |
| 1_000 | 2 | hex_host_line_embed | 14_014 | 0.049 | 0.112 | 530.8 | — |
| 1_000 | 4 | tet_host_line_embed | 10_020 | 0.041 | 0.082 | 530.8 | — |
| 1_000 | 4 | hex_host_line_embed | 14_020 | 0.050 | 0.112 | 535.9 | — |
| 1_000 | 8 | tet_host_line_embed | 10_032 | 0.047 | 0.082 | 535.9 | — |
| 1_000 | 8 | hex_host_line_embed | 14_032 | 0.057 | 0.121 | 541.0 | — |
| 10_000 | 2 | tet_host_line_embed | 100_014 | 0.394 | 0.941 | 1107.9 | — |
| 10_000 | 2 | hex_host_line_embed | 140_014 | 0.520 | 1.317 | 1393.5 | — |
| 10_000 | 4 | tet_host_line_embed | 100_020 | 0.432 | 0.966 | 1393.5 | PASS |
| 10_000 | 4 | hex_host_line_embed | 140_020 | 0.547 | 1.382 | 1443.0 | PASS |
| 10_000 | 8 | tet_host_line_embed | 100_032 | 0.675 | 1.085 | 1443.0 | — |
| 10_000 | 8 | hex_host_line_embed | 140_032 | 0.678 | 1.557 | 1443.0 | — |
| 100_000 | 2 | tet_host_line_embed | 1_000_014 | 4.735 | 10.079 | 7114.0 | — |
| 100_000 | 2 | hex_host_line_embed | 1_400_014 | 5.691 | 15.015 | 9858.1 | — |
| 100_000 | 4 | tet_host_line_embed | 1_000_020 | 4.752 | 9.897 | 9858.1 | — |
| 100_000 | 4 | hex_host_line_embed | 1_400_020 | 6.497 | 14.128 | 9859.6 | — |
| 100_000 | 8 | tet_host_line_embed | 1_000_032 | 5.273 | 10.049 | 9859.6 | — |
| 100_000 | 8 | hex_host_line_embed | 1_400_032 | 6.794 | 14.437 | 9866.1 | — |

## Decision gate status

- `deck_emit_sec`     pass: **True**
- `deck_parse_py_sec` pass: **True**
- `deck_lines`        pass: **True**
- `peak_rss_mb`       pass: **True**

**Overall: PASS** — proceed to Phase 2 (full feature).
