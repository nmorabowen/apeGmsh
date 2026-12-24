### FIXED — apeGmshViewer: a line-station component named "constructor" or "toString" now reads as unknown (VR5-h, #3198)

`normalizeLineStationComponent` (`src/schema/lineStation.ts`) looked a name up
in a plain-object alias table, so a name inherited from `Object.prototype`
(`"constructor"`, `"toString"`, `"hasOwnProperty"`, `"__proto__"`) answered a
function or `Object.prototype` instead of `null`. The table is now a `Map`;
every alias and canonical name answers as before, and
`test/schema/lineStation.test.ts` holds each inherited name to `null`.
