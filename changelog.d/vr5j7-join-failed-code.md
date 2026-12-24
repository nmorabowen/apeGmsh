### FIXED — apeGmshViewer: an element contour whose join to the mesh threw twice is refused with its own code, `join-failed`, not `unknown-id` (#3337)

Since #3329, a join that throws twice in a row for the same field, read and
mesh is refused. The refusal carried the code `unknown-id`, which means the
rows name element ids the model does not have; a thrown join judged no id.
It now carries `join-failed`, so the agent still is named
`elements-1-refused-join-failed`. The banner text is unchanged: it already
gave the error. A real unknown id is still refused as `unknown-id`.
