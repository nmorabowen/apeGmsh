### CHANGED — five fork features accept a build by its `ladrunoSchema` capability

The checks on ASD shell `-pDelta`, on `modalProperties` after `eigen -feast`, on
the `LadrunoMembrane` diaphragm options and on the 3-D partial `-beamUniform`
accepted a fork build only when its exact sha was listed, so each new build was
refused until a PR added it. They now also accept a build whose `ladrunoSchema`
v1 lists the matching capability: `asdShellPDelta`, `feastModalProperties`,
`membraneDiaphragmOptions`, `forceBeamPartialLoad` (the load on `forceBeamColumn`
alone) or `beam3dPartialLoad` (the load on any beam). The live route and the
emitted Tcl and Python decks ask the same question. Listed shas keep working,
stock behaves as before, and a build with no schema, a v0 or unknown schema, or a
list without the name is refused.
