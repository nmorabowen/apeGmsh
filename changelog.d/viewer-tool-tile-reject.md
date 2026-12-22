### Fixed - apeGmshViewer: a tool tile's failed read is shown, and only the newest request answers

In the tool windows, a data request that rejected was never handled: Node history stayed on "Reading node ..." and Step
readout kept the previous step's range line. Both tiles now say why the read failed, and a node or step left and shown
again is read again. An answer or a failure of an older request (A, then B, then A again) no longer overwrites the
newer one. The tool data broker no longer leaves a failed read's rejection unhandled.
