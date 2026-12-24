### CHANGED — `H5Emitter` refuses the four modal run-time verbs instead of dropping them (ADR 0114, #1841)

`eigen_feast`, `modal_properties`, `modal_response_history` and
`response_spectrum_analysis` called on an `H5Emitter` now raise
`H5RefusedVerb`. Before, the archive dropped the call and only counted it.
The message says that the command computes a run-time result, not part of the
model, and names the live `apeSees` call and `apeSees.modal_deck(...)`. No
`apeSees` method made these calls on an `H5Emitter`, so `ops.h5(...)`, the
automatic `model.h5` and the modal procedures behave as before. No written
byte and no schema changes. The verbs the archive still drops are `contact`,
`contact_plane`, `contact_surface` and `embedded_node`; each now carries a
reason and a review date in `verbs_ledger.txt`, and the lock checks both.
