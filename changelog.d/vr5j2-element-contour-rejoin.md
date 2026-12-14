### FIXED — apeGmshViewer: an element contour picked again after a nodal one draws instead of staying on "being joined" (#3326)

Colouring by an element field, then a nodal field, then the same element
field again left the view on "the element rows are being joined to the
mesh" for good. Leaving the element field drops its join from the state,
but the effects remembered the last field they had joined and never joined
it a second time. The effects now hold back only a join that is queued and
has not landed yet. Once it lands the state holds it, and a field the state
no longer holds is joined again. The same stall followed a join that landed
while another field was shown (the state drops such a verdict) when that
field was picked again later. A repeat event while the
join is held, or still queued, still joins nothing.
