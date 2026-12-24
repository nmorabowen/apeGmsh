### FIXED — a deck with a tet10 or a fork-only integrator no longer runs wrong on stock OpenSees (#3511)

Stock OpenSees accepts two kinds of type and gets them wrong without an
error. `TenNodeTetrahedron` comes out 6 times too soft (releases 3.7.0 through
3.8.0). A fork-only integrator (`LadrunoLoadControl`, `ExplicitBathe`, ...) is
replaced by another one in stock openseespy, after a printed warning; stock
`OpenSees.exe` stops at that line. The in-process run already refused both.
Now the decks do too.

- A deck with one of these types starts by checking that the running binary is
  the Ladruno fork, and stops with the message if it is not. A streamed deck
  checks a fork-only integrator just before its `integrator` line. This covers
  `ops.tcl`, `ops.py`, `ops.modal_deck`, partitioned, per-rank, streamed and
  staged decks, and `OpenSeesModel.from_h5(...).build("tcl" | "py")`.
- A stopped py deck exits with code 1. A stopped Tcl deck still exits with
  code 0, because `OpenSees.exe` returns 0 after any Tcl error: a script that
  runs one must look for the message. `ops.tcl(..., run=True)` raises.
- With `OpenSeesTarget(mode="stock")` the deck is not written: `ops.tcl` and
  `ops.py` raise `BridgeError`. On stock, mesh tet4 or hexahedra instead of
  tet10. This breaks a script that pinned stock and wrote such a deck.

Every other deck is unchanged, byte for byte.
