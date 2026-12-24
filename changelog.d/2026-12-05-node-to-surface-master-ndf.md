### FIXED — a 3-D `node_to_surface` master is emitted with ndf 6, the ndf of its phantoms

The master is `rigidLink beam`-ed to 6-DOF phantom nodes, so it must carry 6
DOFs too. A free-point master, touched by no element, used to take the
`ops.model` ndf (3 in a solid model): the deck wrote `node <m> x y z` with 3
DOFs, OpenSees rejected the links, and a 6-DOF `fix` on the master was refused
at build. `ops.ndf` could not help, because the master is a mesh node, not a
decoupled one. Inference now sizes these masters to 6. A master that an element
sizes to another ndf fails at build, naming the constraint.
