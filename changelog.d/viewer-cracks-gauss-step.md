### Changed: stepping with the Cracks or the Gauss points on costs a fifth to two fifths of what it did

On a synthetic building of 62k cells a step went from 420 to 88 ms (crack lines), 80 to 30 ms (crack ticks) and 153 to
41 ms (Gauss points), 25 ms of each the deformed shape alone; nothing drawn changes. What a step does not change (each node's row in
the results, the shells' frames and planes) is computed once per stage; the Gauss points are written into the buffer
they have; and only the points a step has a crack at are placed. (#3459)
