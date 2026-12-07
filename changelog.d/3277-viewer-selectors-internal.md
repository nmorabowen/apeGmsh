### CHANGED — apeGmshViewer: `windowContentOf` is deleted, and the selectors barrel stops exposing eight internal helpers (#3255)

`windowContentOf` built a second, test-only copy of each model-definition
window's rows. It is gone, with the `WindowRow` and `WindowContent` types
and `namedParams`, which only it used. Its tests now read each window's own
content builder (`stagesOf`, `analysisOf`, `patternsOf`, `recordersOf`,
`materialsOf`) and render the Search window's view. The `state/selectors.ts`
barrel no longer exports `baseName`, `quoted`, `jumpOf`,
`combinationContour`, `combinationDeform`, `compareUserContour`,
`differenceContour` or `userResultContour`, which only other selectors
call. The five contour and deform helpers and `jumpOf` now live in
`state/selectors/internal.ts`, which the barrel does not re-export.
`baseName` and `quoted` stay in `selectors/base.ts`, whose types alone the
barrel re-exports. `combinationShownOf` moves to `selectors/deform.ts`, so
no import cycle forms. No behaviour changed.
