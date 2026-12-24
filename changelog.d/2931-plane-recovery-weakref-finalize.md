### FIXED — reading many `.ladruno` results in turn no longer rebuilds each model's plane types on every read, and a closed model is no longer kept in memory (#2931)

The out-of-plane recovery behind von Mises, principal stresses and mean
stress on 2-D results keys a model with no lineage `model_hash` (every
`.ladruno` broker, and a model composed in memory) on the object itself.
It used to hold the last 8 such models so their ids could not be reused.
With 9 or more of them read in turn, every read evicted one: its plane
types were rebuilt (a walk over every element) and its
`OutOfPlaneRecoveryWarning` fired again. Twelve models read four times
built 48 maps and raised 48 warnings where 12 were due. Up to 8 closed
models, with their `FEMData`, also stayed in memory.

Each such model now carries one `weakref.finalize` that drops its entries
when the model is collected, so an entry lives exactly as long as its
model. The same read builds 12 maps and raises 12 warnings, and nothing
holds a closed model. `OpenSeesModel` can now be weakly referenced; it is
still slotted and frozen, and compares as before.
