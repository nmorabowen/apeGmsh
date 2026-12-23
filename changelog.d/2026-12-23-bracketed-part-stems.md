### FIXED — a bracket in a results file name no longer loses partitions, and the beam diagrams no longer hide a refusal (#2700)

A partitioned set named with glob characters is now found whole. `sw[1].part-0.mpco` was searched for with its `[1]` read as a character class, so `Results.from_mpco` / `from_ladruno` opened only the named part: fewer nodes, and a shared reaction missing the other ranks' share, with no warning. The user results digest (ADR 0130 A6) had the same gap. The `.ladruno` and `.mpco` readers, `convert_mpco`'s check for stray parts, the live route's list of files to replace, and the deck route's check for stale ranks all take the name literally now.

`reconstruct_beam_span_diagrams` lets a reader's refusal reach the caller instead of returning `{}`, which means "no beam end forces". This includes a results file with several stages and none picked: it now raises "Multiple stages present", and `results.stage(...)` picks one.
