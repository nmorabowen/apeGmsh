### FIXED — a reinforced model's `.ladruno` can be stamped for element results

`stamp_provenance` withheld `element_index_space="fem"` from every `.ladruno` of a model with `g.reinforce` ties: the `LadrunoEmbeddedRebar` ties sit in the archive under `/opensees/constraints/embeddedRebar`, not in its element table, so their ids read as unknown, and apeGmshViewer then refused every element result of the run (damage, stresses, strains). The ties now count as bridge-minted elements, as they are.
