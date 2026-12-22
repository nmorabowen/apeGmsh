### ADDED — `apeGmsh.mesh.aem`: a 2D mesh to a graph of rigid AEM blocks (ADR 0146 M1)

`build_block_graph(fem, regions, ...)` turns `tri3` and `quad4` cells into a
`BlockGraph`: blocks with exact mass and inertia, the interfaces between them,
supports, and the points where reinforcing bars cross. It refuses concave,
overlapping, sliver and higher-order cells by name, and warns about unbonded
gaps and irregular meshes. A block is held only when one of its faces lies on
the support, and a bar keeps its full area across every cut, also through mesh
nodes and along mesh lines. Nothing is written to a deck yet; that is slice M2.
