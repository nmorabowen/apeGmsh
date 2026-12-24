### FIXED — the published load examples for roofs, slabs and beams now act downwards (#3530)

The snow, slab, floor and deck pressure examples in the docs, the guides and
the docstrings used a negative magnitude, and the line-load examples a negative
magnitude along `(0, 0, -1)`. Both lift the structure: **a model copied from
them had the sign of those loads wrong.** A positive `surface.pressure` pushes
into the face (on a shell the sign follows the element normals), and a positive
`line` magnitude acts along its `direction`, which defaults to `-z`. Check any
script that started from these examples. No behaviour changed.
