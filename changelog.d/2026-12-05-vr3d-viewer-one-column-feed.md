### FIXED — apeGmshViewer: one column feed for combinations, user results and the difference (#3189)

The viewer read a User Combination, a user result, a compare variant's user
result and the difference of two variants through four near-copies of one
feed, and they disagreed. A read whose door failed at once (an older build
without the door) left a User Combination or a difference showing "loading"
for good, while the user-result feed said why it could not read. A difference
answered for a step already left could also replace the column of the step
shown. One `ColumnFeed` in `apeGmshViewer/src/renderer/contour.ts` now serves
all four: a door that fails, at once or later, is the same stated failure, and
only the latest read asked for is applied.

The renderer's bridge calls for these feeds, the set's `.user.h5` feed and the
variant study now live in `apeGmshViewer/src/effects.ts`. Nothing else on the
page changes.
