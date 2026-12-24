### FIXED — force diagrams and spring nodes under the deformed shape; office-like test models (ADR 0145)

- With the deformed shape on, a loaded beam's force diagram was rebuilt from
  its length as drawn, stretched by the exaggerated displacement: the values
  between stations changed with the deformation scale (up to 27% of a beam's
  peak on the new fixture at a scale of 200), and the beam chart's distance
  axis stretched too. The length is now the undeformed one. Recorded station
  values were never affected.
- The overlays (spring arrows, hinges, supports, loads, reactions, vectors)
  could take a spring's second node to be at its first one, so what they drew
  on a column's base over a fixed ground stayed at the ground. Each node is now
  at its own displacement; the spring still draws collapsed (#3138).
- New fixture `office_building` (staged; shells, hinged frames, springs, links,
  diaphragms, cracks) in the viewer's layer suites, held to the deformed shape
  at every stage, and a generated model near 100k cells that CI runs through the deformed-shape and
  cost-per-gesture checks.
- New checks: every node by its own tag, spring arrows on the node that moves,
  hinges only on the elements the mesh draws, and a thick shell's faces along
  its deformed normal.
