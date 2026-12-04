### FIXED — partitioned reads return the serial read's order, not rank order

`Results.from_ladruno(<stem>.part-0.ladruno)` and `Results.from_mpco(<stem>.part-0.mpco)` stitched
element-level slabs (element, Gauss, line-station, fiber, layer, spring) by concatenating the
partitions rank by rank, so `.elements.get(ids=...)` came back grouped by rank: rank 0's elements, then
rank 1's. A serial file returns its rows in file order, ascending element id, so a caller that indexed
`.values` positionally read one element's result as another's while every total still matched. The
stitch now sorts its rows by element id (stable, so an element's Gauss points, stations, fibers and
layers keep their order); a partitioned read then equals the serial read of the same model when each
token's buckets hold non-interleaved, ascending id ranges (the common case). Node reads were already
in ascending id order. Neither path reorders to the order of a requested `ids=` list: align by the
slab's `node_ids` / `element_ids` / `element_index`, never by the request.
`tests/results/readers/test_multi_partition_read_order.py` pins the stitched order against serial reads.
