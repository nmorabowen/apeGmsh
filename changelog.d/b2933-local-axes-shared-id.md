### FIXED — `.ladruno` `read_local_axes(element_ids=...)` refuses an id that names two elements, like the other element reads

`results.elements.local_axes(ids=...)` (and `LadrunoReader.read_local_axes`)
relabelled every recorded frame first and filtered afterwards, so the
refusal of a shared id that the other element reads gained in #2929 never
ran for it. When an element emitted without a mesh id has an OpenSees tag
equal to a paired element's fem id, the two frames folded into one entry:
`ids=[1]` returned the paired element's frame, with only a collision
warning.

The filter now translates like every element read: a shared id raises
`ValueError` naming it, the other ids read only their own frames, and an
id with no recorded frame still falls back to the identity frame. An id
that is no element of the archive now also warns
`WarnElementFilterUnread`, as the other reads do. Archives written with
`element_tags="fem"`, or `sequential` archives written after #2936, have
no shared ids and read as before.
