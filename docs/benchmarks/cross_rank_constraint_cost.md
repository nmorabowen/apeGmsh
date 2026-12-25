# Cross-rank constraint cost — ADR 0038 §"v1 scope gate"

Last run: 2026-08-12 23:27:11 UTC

## Thresholds (ADR 0038 §"v1 scope gate", 10k × 4 ranks)

- `deck_emit_sec     < 5.0`
- `deck_parse_py_sec < 2.0`
- `deck_lines        < 500_000`
- `peak_rss_mb       < 1500.0`

## Results

| interface_size | ranks | element_kind | deck_lines | deck_emit_sec | deck_parse_py_sec | peak_rss_mb | pass_at_10k×4 |
|---:|---:|---|---:|---:|---:|---:|:---:|
| 100 | 2 | tet_host_line_embed | — | — | — | — | — |
| 100 | 2 | hex_host_line_embed | — | — | — | — | — |
| 100 | 4 | tet_host_line_embed | — | — | — | — | — |
| 100 | 4 | hex_host_line_embed | — | — | — | — | — |
| 100 | 8 | tet_host_line_embed | — | — | — | — | — |
| 100 | 8 | hex_host_line_embed | — | — | — | — | — |
| 1_000 | 2 | tet_host_line_embed | — | — | — | — | — |
| 1_000 | 2 | hex_host_line_embed | — | — | — | — | — |
| 1_000 | 4 | tet_host_line_embed | — | — | — | — | — |
| 1_000 | 4 | hex_host_line_embed | — | — | — | — | — |
| 1_000 | 8 | tet_host_line_embed | — | — | — | — | — |
| 1_000 | 8 | hex_host_line_embed | — | — | — | — | — |
| 10_000 | 2 | tet_host_line_embed | — | — | — | — | — |
| 10_000 | 2 | hex_host_line_embed | — | — | — | — | — |
| 10_000 | 4 | tet_host_line_embed | — | — | — | — | — |
| 10_000 | 4 | hex_host_line_embed | — | — | — | — | — |
| 10_000 | 8 | tet_host_line_embed | — | — | — | — | — |
| 10_000 | 8 | hex_host_line_embed | — | — | — | — | — |
| 100_000 | 2 | tet_host_line_embed | — | — | — | — | — |
| 100_000 | 2 | hex_host_line_embed | — | — | — | — | — |
| 100_000 | 4 | tet_host_line_embed | — | — | — | — | — |
| 100_000 | 4 | hex_host_line_embed | 1_400_020 | 7.144 | 49.530 | 6903.0 | — |
| 100_000 | 8 | tet_host_line_embed | — | — | — | — | — |
| 100_000 | 8 | hex_host_line_embed | — | — | — | — | — |

## Decision gate status

PENDING — gate cell (10k × 4 × tet_host_line_embed) did not run in this invocation.
