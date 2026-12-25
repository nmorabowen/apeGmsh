### FIXED — one element class with two integration rules reads back whole, each group at its own stations (#3510)

A recorder writes one `MODEL/ELEMENTS` group per element class and
integration rule, so a model whose columns and beams are all
`dispBeamColumn` on two `beamIntegration` rules has two groups of one class.
Two readers took the class alone for the group's identity, with no message:

- The FEMData read from a `.ladruno` or `.mpco` file kept the last group
  only. The groups of a class are now joined into one. When they hold
  different node counts (`LadrunoUP` T3 and Q4 in one mesh), a FEMData group
  cannot hold both: the first is kept, and `ElementNodeCountMixedWarning`
  names the elements left out. Bind the model with `model_h5=` to keep them.
- `.ladruno` line stations, fibre stations and Gauss points of every group
  took the first group's positions, with or without a bound model. Each
  bucket now takes the `GP_PARAM` of its own `[<rule>:<cust>]` group. The
  values were right; diagrams drawn from the second group's positions were
  not. MPCO stations were not affected.
