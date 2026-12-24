### FIXED — apeGmshViewer: contour levels band plain line elements too

With frame extrusion off, a beam whose two ends fell in different contour
bands showed a smooth blend between the band colours, because its colour was
interpolated in RGB between its ends. Plain lines now carry the contour's
ramp position at each end and look their colour up in the colormap per
pixel, as surfaces, extruded frames and section caps already did: hard band
edges at **levels** above 0, the colormap itself (never an off-ramp blend)
at 0, the same clamping in a **fixed** range, and the same no-data grey (#3195).
