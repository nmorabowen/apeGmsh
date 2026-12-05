### FIXED — `ModelData.oriented_elements` writes each element's own tag, so results read through its archive land on the right elements (#3230)

`ModelData` enriches `model.h5` for a hand-written deck whose element tags
are the fem element ids (ADR 0018). Its writer numbered the elements in
`/opensees/element_meta/ids` with the counter it also used for transform
tags: transform 1, then elements 2, 3, and so on. A results read with
`model_h5=` set to that archive translates the recorder's tags through
those ids, so `ids=[2]` returned the row of the element tagged 3 in the
deck.

Now each element's id in the archive is its fem element id, and the
counter numbers transforms only. Orienting one element twice, in one call
or across calls (also after `ModelData.from_h5`), raises `ValueError`
naming the element; so does orienting an element whose tag another record
of the archive already holds. An archive written before this fix still
loads with `ModelData.from_h5`, and `write()` carries its old ids
unchanged: rebuild it with `ModelData(fem).oriented_elements(...)` to get
correct ids.
