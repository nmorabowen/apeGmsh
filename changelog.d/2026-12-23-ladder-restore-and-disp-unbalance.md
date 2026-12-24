### FIXED — a live strategy ladder that fails on every rung leaves the chain's own algorithm active; ADDED `ops.test.NormDispAndUnbalance`

`LiveOpsEmitter.analyze(strategy=...)` restored rung 0 after a rescue but not
when every rung failed. It returned the failing rc with the last fallback
still set, so a caller that cut its step and called `analyze` again started
from that fallback instead of the chain's algorithm. Exhaustion now restores
rung 0 before it returns the rc. The Tcl and Python decks are unchanged: they
abort when the ladder is exhausted, so nothing runs after it.

`ops.test.NormDispAndUnbalance(tol_disp=, tol_unbalance=, max_iter=,
print_flag=0)` types the stock OpenSees test that converges only when both the
displacement increment and the residual are below their tolerances.
`NormDispIncr` alone can accept a step that is out of equilibrium. It emits on
Tcl, Python, live and H5. `norm_type` exists as on the other tests, but any
value other than 2 raises `ValueError`: OpenSeesPy (stock 3.7.1 and the fork)
ignores `normType` for this test, while Tcl reads it, so the same model would
converge on different norms. `maxIncr` is not offered, because OpenSeesPy
stores `normType` and `maxIncr` over `maxIter` and `printFlag` when both are
given.

The two warnings about a displacement-increment tolerance that cannot be
reached (constraint handler `Lagrange`, and the Manzari-family materials) also
fire for the new test, since it needs that norm too.
