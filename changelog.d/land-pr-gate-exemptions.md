### The landing check covers the render contract's exemption lists (#3458)

`scripts/land_pr.py` check 13 refuses a pull request that raises a pin in
`apeGmshViewer/scripts/adr0145-baseline.json` without the maintainer's `ratchet-ok` label. That file now also
names the layers and classes `layers.test.ts` exempts (`layerExemptions`) and the cases of `ALLOCATES`
(`allocates`), so a new exemption, or one swapped for another, needs the label. Removing one does not.
