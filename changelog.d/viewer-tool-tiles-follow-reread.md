### FIXED — apeGmshViewer: a tool tile follows the results file when a run rewrites it (#3457)

A Node history tile kept its old curve, and a Step readout tile its old range, until the node or the
step was left and picked again. The context the model window sends a tool now says which read of the
results file it is of (`ToolStep.reading`), so both tiles ask again when the file is read again, and
main never answers such a request with a read of the older file.
