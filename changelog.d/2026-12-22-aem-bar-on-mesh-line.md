### FIXED — AEM bars on a mesh line keep their steel beside staggered openings

In the 2D block graph (ADR 0146), a bar lying exactly on a mesh line, with an
opening above it in one place and below it in another, lost its crossings beside
one of the openings without a warning. It now changes sides between them. The
two legs of a very narrow hairpin, and a sharp bend that passes just beyond a
face, now count as two crossings instead of none.
