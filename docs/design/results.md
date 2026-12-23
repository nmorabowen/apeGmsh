# Results system internals

This page explains how the results system is engineered beneath the
`Results` API — the three-broker chain that pairs numbers with the model
they came from, the reader protocol behind the constructors, the
recorder-spec seam and transcoder on the write side, and why the viewer
is a separate app that reads files.

The [concepts page](../concepts/results.md) covers what a `Results`
object does; this one covers why it is shaped that way. It is written
for contributors: every mechanism named here has an ADR, and the ADR
numbers (plain text throughout) are where the full trade-off records
live, under `architecture/decisions/`.

## The three-broker chain

The system's spine is an asymmetry: the bridge writes, a separate broker
reads, and `Results` carries that broker. `apeSees(fem)` is a pure
producer — it emits `model.h5` and never reads its own output back.
The read side is `OpenSeesModel` (ADR 0019), a frozen broker that
rehydrates the `/opensees/` zone of an archived file and carries the
embedded `FEMData` for the neutral zone. It has no mutable surface; to
author a model you return to the bridge. This split is what lets the
archive format evolve as an emit target without ever becoming the
bridge's input contract.

`Results` completes the chain (ADR 0020): every constructor requires
the model broker and stores it, so `results.model` → `model.fem` →
`FEMData` is named in the type system. The `TypeError` you get for
omitting `model=` is the pairing contract — the design deliberately
replaced procedural binding (the old `BindError` hash check, long
retired) with structural pairing. `bind()` still accepts any `FEMData`
without enforcing hash equality; the `snapshot_id` is computed and
stored as metadata, and the lineage chain *warns* on drift rather than
raising. Pairing a session `fem` with a results file remains the user's
responsibility; the model broker travels with the object so the viewer
and downstream tooling never have to re-derive it.

Two consequences follow. First, the **Composed-file pattern**: when
apeGmsh writes a native results file, `NativeWriter` embeds the full
`/opensees/` zone alongside the run data at file-open time (open, not
close — HDF5 fragments badly when the bulk lands during the closing
fsync). One `run.h5` answers both "what did you measure?" and "on what
model?", so a file emailed to a colleague is self-sufficient. MPCO is
the deliberate exception: it is the third-party-file case, the broker
is rehydrated in memory from the sibling `model.h5` you point at, and
nothing is copied into a derived file.

Second, the viewer is **file-mediated**. `results.viewer()` hands
apeGmshViewer paths, never objects: the app opens the model and the
results itself, in its own process, and pairs them by stem. Nothing of
the broker crosses that boundary.

## One spec, every write strategy

On the write side the pattern is declare → resolve → execute. Recorder
declarations are pure data — category, components, a `pg=`/`label=`/
`selection=`/`ids=` selector, a cadence. Resolution flattens them
against the bound `FEMData` into a frozen `ResolvedRecorderSpec`
(`results/spec/`): concrete ID arrays, shorthand components expanded to
canonical names, section metadata attached, the whole thing tagged with
the fem's `snapshot_id`. The spec is gmsh- and OpenSees-independent at
the type level — numpy and dataclasses only.

That frozenness is the seam: **anything that can walk a spec is a valid
execution strategy**, and the strategies are just its consumers.

- **Script emission** — `to_tcl_commands(model=model)` /
  `to_python_commands(model=model)` translate each record into
  `recorder Node …` / `recorder Element …` source inlined into an
  exported deck; the user runs OpenSees elsewhere and the spec doubles
  as the manifest for parsing the output. The built model is required:
  it maps element ids to OpenSees tags and each node's DOFs to its own
  layout (a 2-D frame's `rotation_z` is DOF 3).
- **Live recorders** — `spec.emit_recorders(out_dir, model=model)` pushes the same
  commands into the running openseespy domain via `ops.recorder(*args)`,
  with a per-stage filename prefix (`<stage>__…`) so multi-stage runs
  don't collide.
- **Live MPCO** — `spec.emit_mpco(path)` issues one in-process
  `recorder mpco` call, with a build-gate at `__enter__` that raises
  with a remediation pointer when the active build lacks the recorder.
- **Default route** — `spec.emit_default(path, model_h5=...)` returns
  a `LiveDefault` context manager that asks the bound module what it is
  at `__enter__` and picks one of the three strategies above: the fork's
  own `.ladruno` recorder (stamped with `model_h5`'s pairing, read with
  `Results.from_ladruno`), a live MPCO recorder on a stock build that
  has one (converted to `.ladruno` beside it and read with
  `Results.from_ladruno`), or live classic recorders over one stage (read
  with `Results.from_recorders`, after one `DefaultRouteWarning`). The
  MPCO route converts only when the stage kinds are facts, declared in
  `ops.stage` blocks; otherwise it refuses by name at `__enter__`, with
  no default kind. `read_deck_mpco` follows the same rule for a deck's
  `.mpco`, where an unstaged deck's run record can also make the kind a
  fact. `run.results()` opens whichever file the route wrote. Modal records have no default route:
  modes come from `EigenResult.to_native()` / `.results()` on stock, and
  from the fork's `.ladruno` on the fork.

Text and live emission cannot drift apart because they share one core.
`emit_logical()` turns a resolved record into `LogicalRecorder`
values — one classic recorder command in structured form, with element
ids as FEM ids and node DOFs as spatial slots, which is what the read
side keys on. `to_deck()` maps that object to what reaches OpenSees,
using the built model: element tags, and each slot at the DOF the nodes
carry it. `format_tcl` / `format_python` / `to_ops_args` are three
renderings of the mapped object (with `mpco_ops_args` playing the same
role for MPCO).
Cross-check tests assert the source-code form and the live-args form
agree, so a change to recorder argument shape lands in one place.

## Readers and the slab pipeline

Every constructor lands on the same contract: `ResultsReader`, a
`typing.Protocol` in `results/readers/_protocol.py`. It covers stage
discovery (`StageInfo` with a `kind` of static / transient / mode and
the mode-only eigenvalue attributes), per-level component discovery,
and a `read_*` method per topology level — nodes, elements,
line stations, gauss points, fibers, layers, springs. The composite
layer above — `results.nodes`, `results.elements.gauss`, and friends —
never branches on which backend it is talking to.

The protocol has earned its keep: there are now four reader families
behind it, one more than the design started with.

- **`NativeReader`** — apeGmsh's own HDF5, written by capture or by the
  transcoder.
- **`MPCOReader`** plus a multi-partition merger — parallel STKO runs
  write one `.mpco` per rank; the merger deduplicates boundary nodes by
  ID (one copy of kinematics, the sum of the per-rank reaction and
  unbalanced-load partials), concatenates elements, and presents one
  virtual reader. For
  composed models, where the OpenSees element tag diverges from the FEM
  element ID, an ops-tag ↔ fem-eid translator is attached at read time
  so the query API keeps speaking FEM IDs.
- **`LadrunoReader`** plus its own multi-partition merger — the Ladruno
  fork's canonical recorder writes a self-sufficient `.ladruno` file
  carrying its own geometry, so `model_h5=` is optional there: the
  broker can be synthesized from the file's own `MODEL` group. Adding
  this reader touched no composite code — the protocol working under a
  fourth implementer is the design's proof point. It reads each
  `DATA[T × nIds × nComp]` as a hyperslab of the requested steps, ids and
  components, so one entity's history never loads the whole array. The
  merger refuses a part set mixed from different runs: every
  `<stem>.part-N.ladruno` must report the same `NUM_PARTITIONS`, equal to
  the file count, and the same `INFO/RUN_ID` unless `RUN_ID_SCOPE` is
  `"process"` (files written before the fork added `RUN_ID` skip that
  check). A stage marked `EMPTY_PARTITION = 1`, a part that held none of
  the recorded nodes, joins the stitch as an empty contribution. Stages
  pair across parts by name when every part names them alike. A
  rank-local topology change can stamp ranks with different
  `MODEL_STAGE[<n>]` numbers for one stage, so when the names differ but
  the stage counts agree, stages pair by numeric stamp order with a
  `StageOrderMatchWarning`, and callers see the first non-empty part's
  names. Different stage counts are refused. The contract is the fork's
  `ladruno_schema_v1.md` §2.
- **`from_recorders`** is not a fourth on-disk format: it transcodes
  classic recorder output into a native file and opens *that* through
  `NativeReader`.

Readers hide two kinds of stitching. Element-level data is stored in
rectangular per-group tensors keyed by `(class_tag, int_rule)` — the
reader resolves which groups the requested elements live in, reads each,
and concatenates, so callers never see groups. Partition stitching works
the same way one level up. What comes out is a **slab**: a frozen
dataclass carrying the `values` array (time-first) plus the location
index that says what each column is. Slabs are read lazily through open
h5py handles; RAM is for queries, not storage, which is what keeps a
million-DOF multi-thousand-step file affordable.

The native schema itself is short to summarize: an embedded `FEMData`
snapshot under `/model/`, per-stage groups under `/stages/` each with
their own time vector and partitions, underscore-prefixed datasets for
index/metadata versus bare names for result components, natural
(not global) gauss coordinates, CSR-style flat arrays for fibers and
layers where per-element counts legitimately vary, and modes stored as
ordinary one-step stages with `kind="mode"` and the eigenvalue /
frequency / period in stage attributes — no separate modes machinery
anywhere in the pipeline.

## Transcoding and the cache

`RecorderTranscoder` is the bridge from classic recorder output to the
native schema. The spec serves as the manifest: it knows which files a
run produced and what each column means, so the parser can decode
headerless text output. Raw OpenSees tokens are renamed to the canonical
vocabulary on the way in, and the model's `/opensees/` zone is composed
into the transcoded file so downstream `from_native` behaves as if the
run had been captured natively. The current cut parses text (`.out`)
nodal records; element-level transcoding shares its unflattening logic
with the capture path and is tracked as a follow-up.

Transcoding is paid once. The cache root resolves to `<cwd>/results/`
(overridable via `APEGMSH_RESULTS_DIR` or an explicit kwarg), and the
cache key hashes the source files' mtime and size together with the
parser version and the fem `snapshot_id`. Unchanged inputs open the
cached HDF5 directly; touching a source file or bumping the parser
re-transcodes; a different fem simply keys a different cache entry.

## The viewer is a reader of files

apeGmshViewer is a separate desktop app (ADR 0112): read-only, written
against the HDF5 schema, and unable to import apeGmsh or run Python. It
reads results as a `.ladruno` only (ADR 0122), with the model beside it
under the same stem, and it trusts the pair only when the results carry
the provenance stamp that ties them to that model's hashes. A user file
(`<stem>.user.h5`) adds what Python computed after the run, such as
combinations, user results and modal tables, with staleness judged against
the same hashes.

This moves the seam that used to sit inside the viewer package out to the
file format. There is no scene IR and no render backend on the Python
side any more: what a picture can be is decided by what the files hold, so
a feature the app needs is a field a writer adds and the schema
documents. The stills follow the same road. `results.render(...)` and its
siblings write an `apegmsh-view/1` spec, run the app hidden
(`apeGmsh.agent_view.render_stills`), and read back the PNGs and a
manifest; the app's validator is the only judge of a spec, and its
refusals come back as Python errors with the reason.

The through-line of the whole system is the same move made four times:
freeze a contract at the boundary — the recorder spec, the reader
protocol, the model-reader contract, the file the viewer reads — and let
both sides vary independently. Adding a write strategy means consuming
the spec; adding a results format means implementing the reader
protocol; showing something new means writing it where the app reads.
None of them touches the layers on the other side of the seam.

---

*Next: [back to the Design overview](index.md).*
