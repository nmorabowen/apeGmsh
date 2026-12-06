### ADDED — `g.reinforce` / `g.rebar.place` `yield_pen=`: yield penetration on bonded `LadrunoEmbeddedRebar` ties (neutral 2.37.0)

`yield_pen=(eps_y, eps_su)` adds `-yieldPen epsY epsSu -barNodes n1 [n2]` to
every bonded tie. The fork reduces the bond by the MC2010 factor Ω_y, from
the axial strain of the bar segments that meet at the tie. `-barNodes` names
the tie's neighbours along the bar: two at an interior node, one at a bar
end. The resolver takes them from the bar mesh, so they are the far ends of
the `CorotTruss` segments `emit_elements=True` writes at that node.
`g.rebar.place` also takes a mapping keyed by bar designation (each member's
`db`) for cages with several bar sizes. Bond law only, and a node where more
than two bar segments meet is refused. Needs jaabell/OpenSees `ladruño`
`9696035a4` or later; an older build stops at `unknown option '-yieldPen'`.
The tie's `yieldPenetration` response records `[bar strain, max bar strain,
Ω_y]`.

The neutral zone moves to 2.37.0: the `/reinforce_ties` payload gains the
`yield_pen` and `bar_nodes` columns. An older file reads with yield
penetration off.
