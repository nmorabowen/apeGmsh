### The landing check covers the render contract's exemption lists (#3458)

`scripts/land_pr.py` check 13 refuses a pull request that raises a pin in
`apeGmshViewer/scripts/adr0145-baseline.json` without the maintainer's `ratchet-ok` label. That file now also
names the layers and classes the layer contract exempts (`layerExemptions`), the cases of `ALLOCATES`
(`allocates`) and the pairs of `ORDER_BY_HISTORY` (`orderByHistory`), so a new exemption, or one swapped for
another, needs the label. Removing one does not.
