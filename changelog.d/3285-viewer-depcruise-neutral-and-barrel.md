### ADDED — apeGmshViewer: lint keeps `src/schema/` and `src/mesh/` neutral, and the selectors barrel's hide is guarded (#3200, #3283)

Two new dependency-cruiser rules. `neutral-schema-mesh` refuses a value
import from `src/state/` or `src/reader/` into `src/schema/` or
`src/mesh/` (`import type` is exempt). Before it, a schema module that
re-exported a state value let the reader import that value through it,
and neither layer rule saw the edge. `selectors-internal-hidden` refuses
any import of `state/selectors/internal.ts` from outside
`state/selectors/`, the `state/selectors.ts` barrel included. A new test,
`test/state/selectorsBarrel.test.ts`, reads the barrel's exports with
the TypeScript checker and compares them with a committed list, so a
name the barrel gains, such as through a restored star export, fails the
suite. Each guard has a planted-violation test. No app
behaviour changed.
