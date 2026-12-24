### FIXED — apeGmshViewer: ladrunoLayers.test.ts removes its temp directory (#3344)

The `edited()` helper in `test/results/ladrunoLayers.test.ts` made an
`agv-ladruno-layers-*` directory in the system temp folder and never removed
it, so every `npm test` left 3 behind. It now makes the directory through
`tempDir()` from `test/tmpdir.ts` (#3342), which removes it when the file's
tests end. No assertion changed.
