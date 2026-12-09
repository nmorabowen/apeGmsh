### FIXED — apeGmshViewer: a refused results file puts its reason on the banner (#3275)

When the results host refused a results file (for example a part file
typed in another case than the disk's: "the directory holds this set's
parts as run.part-0.ladruno, ..."), the window showed only the header's
`results: <file> (not read)`, and the reason reached `--describe`'s
pairing but no banner line. `refusalsOf` now adds one refused line for a
failed results artifact, after the refused-zone lines:
`results file <name> was not read: <reason>`, the reason verbatim, or
"no reason was given" when the state holds none. The banner draws it in
the refused colour, closed and open, and `--describe`'s `banner` lists it
once, as the window does. The line goes when the file is read again
`ready`; while a retry is pending it stays. A failed model keeps its own
sentence on the empty card. The empty card lists `refusalsOf`, so a set
with no drawn mesh (a results file opened alone) shows the line there too.
