# Plan: an opt-in building grid for apeGmshViewer (levels, grid lines, cuts)

Status: draft for discussion, rev 2 (2026-12-16). Not an ADR yet; S0 turns it
into one (next free number on `origin/main` was 0143 on 2026-12-15; re-check).

Rev 2 follows the owner's review: **cut first, not isolation**; building cuts
are **their own object**, not user section planes; and user section planes,
story cuts and elevations are all fed by **one plane kernel**. The six-plane
cap was measured (below) and is not a constraint of this viewer.

## The idea

A building model has two coordinate systems an engineer navigates by: **levels**
(Base, L1 … Roof) and **grid lines** (A, B, C … / 1, 2, 3 …, and often a skewed
family on top of an orthogonal one). If a model *registers* them, the viewer can
derive, from one small declaration:

- **story views**: the band between two levels, cut;
- **plan views**: a thin slab at one level, top camera, orthographic;
- **elevations**: a thin slab along one grid line, camera normal to it,
  orthographic, on any grid line, skewed ones included;
- **an overlay**: grid bubbles and level tags in the scene;
- **named navigation**: Spotlight `story 3`, `elev C`, and the same keys in the
  agent view spec ("elevation C at the last step").

Opt-in: a model with no registration shows no panel, overlay or command.

## What exists already

| Where | What | Relevance |
|---|---|---|
| `src/apeGmsh/opensees/building.py` | `StoryForces`, `StoryDrifts`, `levels_from_pgs`; `levels` (strictly increasing) + `names` (base first) | the registration's levels are this object, so tables and viewer agree on "Story 3" |
| `.user.h5 /entities/storeys` (ADR 0130 D8) | results-side storeys (node set, CM), drawn by `renderer/entities.ts` | seeded from the registration later (S6); not duplicated |
| `state/clip.ts`, `renderer/clip.ts`, caps, gizmos (ADR 0083) | user section planes: one shared `THREE.Plane[]` stamped on every material each frame; pick filter; cut-face caps | the renderer half of the kernel already exists; the state half is user-only today |
| `visibility.hidden: DeclPath[]`, `isolate` | hide/isolate per declaration | not touched by the cut-first route |
| `.workspace.h5` (ADR 0132) | user sets, plots, views | where a viewer-authored registration would live (S5) |
| `spec/spec.ts` `apegmsh-view/1` | agent shots, `clip` ≤ 6 | v2 names a story/elevation instead of raw planes |
| orthographic camera | exists (`viewport.ts`, `viewcube.ts`) | plans and elevations use it |

## Measured: the six-plane cap is inherited, not real here

`MAX_ACTIVE_PLANES = 6` (ADR 0083 C-LIMIT) came from the Qt/VTK viewer, where
clipping uses OpenGL user clip distances (6 guaranteed). three.js clips in the
fragment shader against a `vec4` uniform array, so the bounds are uniform space
and per-fragment cost.

Probe, 2026-12-16: three.js r186 + Electron 44.5.1 (the app's pins), app's
material kinds (`MeshStandardMaterial` vertex-coloured + `LineBasicMaterial`
edges), 864k triangles + 1.73M edge segments, 1600×1000, vsync off, a 1-pixel
`readPixels` per frame to force the GPU sync (`gl.finish()` does not block in
Chromium: a first run with it read ~0 ms and was discarded). Worst case: every
plane keeps every fragment, so each fragment runs every test. Machine: RTX 3070
through ANGLE/D3D11. **Not** the ledger machine of `MEASUREMENTS.md` (AMD 860M
integrated); S0 re-runs it there before the cap is changed.

| planes | median frame (ms), pass 1 / pass 2 | p90 (ms) |
|---|---|---|
| 0 | 1.7 / 2.2 | 2.9 / 3.0 |
| 6 | 2.2 / 2.1 | 3.0 / 3.0 |
| 12 | 2.2 / 1.8 | 3.0 / 2.4 |
| 24 | 2.3 / 2.1 | 3.4 / 2.8 |
| 32 | 2.0 / 2.5 | 3.4 / 3.3 |
| 48 | 2.6 / 2.3 | 3.9 / 3.7 |
| 64 | 2.5 / 2.9 | 3.8 / 4.2 |
| 96 | 3.5 / 3.5 | 4.9 / 4.7 |

- Up to 32 planes the cost is inside the run-to-run noise; 96 adds about 1.3 ms.
- Each new plane count compiles a new program (11–23 ms first frame), as the
  `renderer/clip.ts` header says; harmless unless the count changes every frame.
- Hard ceiling: 1000 planes compiled; 1100 failed with "FRAGMENT shader
  uniforms count exceeds MAX_FRAGMENT_UNIFORM_VECTORS(1024)". The WebGL2 floor
  for that limit is 224, shared with lights and material uniforms, so a portable
  cap stays well below it: **32** is proposed.
- Not measured: cut-face caps. They are sliced on the CPU, one slice per plane
  per step (V4e3), so their cost grows linearly with planes and is the real
  budget. Building cuts may need caps off by default, or capped only on the
  planes that bound the view.

Probe source: session scratchpad `clipprobe/` (not committed); S0 moves it into
the measure harness (`renderer/harness/planes.ts`) so the ledger can carry it.

## Decisions to make (S0)

**D1: where the registration lives.** Authored in Python, written to `model.h5`
under an optional `/building` zone, because the same levels feed `StoryForces`
and `StoryDrifts` and the viewer only reads files (ADR 0112). The viewer may
author or override one in `.workspace.h5` (S5). Inference is a suggestion only.

**D2: what is stored.** The declaration, never any membership:

- `levels`: `name`, `elevation` (strictly increasing, base first);
- `grids`: `name`, `family`, `p0`, `p1` (a plan segment at **any angle**). A
  family is a set of lines read together ("letters", "numbers", "skew-1"); it
  orders the lines for next/previous and places bubbles. Arcs later;
- `up`: the vertical axis, default `+z`;
- `tol`: default `1e-6 ×` model diagonal, as `building.py`.

It does not enter `fem_hash`: it changes no analysis.

**D3: one plane kernel (the owner's requirement).** Every cut in the viewer,
whether a user's section plane, a story band, a plan slab or an elevation,
comes from one source of planes, with one renderer path:

```
ReferencePlane   { id, source: "user" | "level" | "grid", name, normal, point }
                     user:  made and moved in the Section planes panel
                     level: normal = up,           point at the elevation
                     grid:  normal = up × (p1−p0), point = p0   (any angle)

Cut              { id, kind, planes: [ReferencePlane id + offset + side] }
                     halfspace  1 plane   (today's user section plane)
                     band       2 planes  (story i: level i−1 and level i)
                     slab       2 planes  (plan at level i ± t, elevation on grid g ± t)
                     box        band ∩ slab (story 3 on grid C), up to 6

active cuts ──► one THREE.Plane[] (renderer/clip.ts, unchanged in kind)
            ──► pick filter, cut-face caps, gizmos, overlay, view spec
            ──► (later) membership: "elements inside this cut", the isolation route
```

- The state half of `state/clip.ts` generalises from "user planes" to
  "reference planes + cuts"; user planes become the `user` source. The renderer
  half stays as it is: one shared array, stamped per frame.
- Building cuts are their own objects: listed in the Building panel, never in
  the Section planes panel, and they never take a user plane's slot. The user
  can still nudge a building cut (offset, thickness) without turning it into a
  user plane.
- three.js discards a fragment outside **any** plane (union of discards), so a
  set of planes keeps the intersection of half-spaces: a band, a slab or a box
  is just their planes together. "Story 3 or story 5" is not one plane set; it
  is out of scope.
- Isolation by membership is **not** a separate system: when it comes, it is a
  query of the same kernel ("elements whose nodes all lie inside cut K"), for
  picking whole elements. Not in the first slices.

**D4: the plane budget.** Raise `MAX_ACTIVE_PLANES` from 6 to 32 (agreed with
the owner, 2026-12-16) after the ledger-machine run. The cap counts only planes
cutting at the same moment; registered levels and grid lines are declarations
and have no limit. User planes and building cuts draw from one budget
that the panel shows. ADR 0083 C-LIMIT is amended, not removed. The view spec's
`MAX_CLIP` follows.

**D5: how cuts look (the owner's requirement: beautiful, clean, functional).**
Today's section-plane gizmo (`renderer/gizmo.ts`) is the model to move away from,
and since the kernel is shared, the fix applies to user planes as well:

- *The arrow is sized in world units*: `ARROW_LEN_FRAC = 0.22` of the box
  diagonal, the cone `TIP_RADIUS_FRAC = 0.09` of that, drawn with
  `depthTest: false` over everything. On a 60 m building that is a 13 m arrow
  on top of the model. **Change:** handles get a constant **screen** size (a
  few tens of pixels, scaled per frame from the camera distance, as CAD
  gizmos do), with a thin shaft and a small head. They show only while the cut
  is being edited, or on hover.
- *The plane is a filled sheet*: a quad at `QUAD_OPACITY = 0.25`, 6 % larger
  than the cross-section, shown by default (`showGizmos: true`). It veils
  whatever sits behind it. **Change:** no fill at rest. The plane shows as a
  thin outline where it meets the model's box (a section trace), and a faint
  fill appears only while it is dragged.
- *Building cuts read like drawings, not tools*: an elevation is looked at
  along its own plane, so it needs no visible plane at all. Other views show
  it the way a plan shows a section mark: a line trace with small direction
  ticks at its ends, labelled with the grid name. A story band shows as two
  faint level lines on the model's silhouette, not as two sheets.
- *Grid bubbles and level tags* are screen-space labels at a constant pixel
  size, using the theme's tokens (`theme/tokens.ts`), so they stay legible at
  any zoom and never scale with the model.
- *Proof*: before and after stills through the capture harness, judged against
  this list (`apegmsh-viewers-visual-check`); no slice that draws a cut lands
  without them.

**D6: where the user meets levels and grids (the owner's requirement:
coherent and manageable).** The app's chrome already splits by purpose
(`renderer/index.html`): the **left rail** says *how* to draw (display, deform,
contour, loads…), the **right rail** says *what and where* (Section planes,
Inspector, Sources), the **phase bar** says *when*. Levels and grids are
"where", so they go on the right, beside the planes they share a kernel with.

- **One Building card in the right rail, above Section planes**, hidden when
  the model registers nothing. Its parts, top to bottom:
  1. *Where you are*: the active building view in one line ("Story 3 · Grid C,
     elevation"), with ✕ to clear it and return to the full model.
  2. *A small plan of the grid*: the grid lines drawn in 2-D at their true
     angles (skewed families included), with their bubbles. Click a line for
     its elevation, an intersection for nothing yet (reserved). This is how a
     skewed line stays findable: by where it is, not by its name in a list.
  3. *A level ladder*: the levels as a vertical list, top level first (the
     order of the building), each row `name · elevation`. Click a row for the
     story below it; a second control on the row for the plan at that level.
  4. *Grid lists by family*: collapsible, one family per group, for models
     with many lines; a filter box when there are more than ~20 rows.
- **One building view at a time.** Choosing another replaces it; story × grid
  (a box) is one view made by choosing a level and a grid line while the
  other is active. User section planes stay independent, in their own card.
  That keeps the state the user must track to one line (part 1).
- **The same verbs everywhere.** The card, Spotlight (`story 3`, `plan L2`,
  `elev C`) and keys (PgUp / PgDn step the story; `[` / `]` step the grid line
  within its family) dispatch the same events, so the three never disagree.
- **In the viewport only what helps reading**: bubbles and level tags (D5),
  shown while a building view is active or when the overlay toggle is on; no
  floating controls on the canvas.
- **Scale**: 60 levels and 40 grid lines must stay usable: the ladder and the
  lists scroll inside the card, the card collapses like the others, and the
  plan diagram is the shortcut that does not grow with the count.

## Slices

| Slice | What | Depends on | Size |
|---|---|---|---|
| **S0** | ADR 0143 (D1–D4), h5-schema `/building` zone, the probe in the measure harness and its ledger row on the AMD 860M | — | doc + small |
| **S1** | Plane kernel: `state/clip.ts` to reference planes + cuts, user planes as the `user` source, cap raised; no behaviour change for users (the existing clip tests are the oracle) | S0 | M |
| **S1b** | Cut visuals (D5) on today's user planes: screen-sized handles, no fill at rest, section trace; before/after stills | S1 | M |
| **S2** | Python `g.building.levels(...)`, `g.building.grid(...)` / `grid_lines(...)`, writer + reader; viewer reader + state slice | S0 | M |
| **S3** | Building card (D6): where-you-are line, plan diagram, level ladder, grids by family; a row is a cut (story band, plan slab, elevation slab) with its camera (orthographic, top or normal to the grid line); combine story × grid as a box | S1, S2 | L |
| **S4** | Overlay: grid lines with bubbles, level tags, clipped like everything else | S2 | M |
| **S5** | Spotlight (`story 3`, `plan L2`, `elev C`), view spec `apegmsh-view/2` keys; viewer authoring/override in `.workspace.h5`, "detect levels" as a suggestion | S3 | M |
| **S6** | Membership query on the kernel (isolate / make set from a cut); story drift profile plot; seed `.user.h5` storeys | S3 | M |

S1 can start before S2: it is a refactor proven by today's tests.

## Staffing: which agent, which effort, per slice

From the program roster (`internal_docs/program/PROGRAM.md` §2), under its
rules: Opus builds and reviews semantic slices, a mechanical slice proven by
its own check needs no reviewer, and an irreversible format gets two
independent architect briefs that the maintainer ratifies. Fable appears only
where that rule asks for it (the second, independent brief).

| Slice | Class | Design | Build | Review | Human step |
|---|---|---|---|---|---|
| S0 probe | mechanical | — | `prog-mechanic` (Sonnet, medium): move the probe into `renderer/harness/planes.ts`, add `measure --planes=N` | none (its output is the proof) | **maintainer** runs it on the AMD 860M machine and commits the ledger row; accepts ADR 0143 |
| S1 kernel | semantic | — (D3 is the design) | `prog-builder-opus` (Opus, high) | `prog-reviewer-opus` (Opus, high) | — |
| S2 `g.building` + `/building` zone | semantic, **irreversible format** | `prog-architect-opus` (Opus, max) **and** `prog-architect-fable` (Fable, xhigh), independent briefs on the zone layout only | `prog-builder-opus` (Opus, high) | `prog-reviewer-opus` | maintainer ratifies the zone layout |
| S1b + S3 + S4 visuals | semantic, UI | `viewer-ui-designer` (Opus): **one** brief covering D5 and D6 (handles, traces, card, bubbles), with wireframes and acceptance criteria, written once before S1b | `prog-builder-opus` (Opus, high), one slice at a time | `prog-reviewer-opus` + before/after stills (`apegmsh-viewers-visual-check`) | maintainer looks at the stills |
| S5 Spotlight, keys, `apegmsh-view/2`, workspace override | semantic; the view-spec v2 grammar is an **external contract** | both architects on the `apegmsh-view/2` keys only | `prog-builder-opus` (Opus, high) | `prog-reviewer-opus` | maintainer ratifies the v2 keys |
| S6 membership, drift plot, storey seeding | semantic | — | `prog-builder-opus` (Opus, high) | `prog-reviewer-opus` | — |
| Checks across the link | measurement | — | `prog-auditor` (Haiku, low): the plane-cost row after S1 and S1b, and the "no change for users" claim of S1 | — | — |

**The orchestrator** for the link is Opus at high: the first slices set the
kernel that everything after them depends on. **Parallel lanes:** S0 ∥ S1 ∥
S2 ∥ the design brief. S1b, then S3 and S4, follow the brief. At most three
workers run at once (PROGRAM.md §1: 3–4 sessions).

**Why not cheaper.** S1 changes the one path every cut goes through, and its
oracle is behaviour that must not change, so it gets Opus at high, not Sonnet.
The UI slices are judged by eye against a brief, which is where a weaker model
produces the oversized arrow this ADR is fixing. **Why not dearer.** No slice
outside the two formats needs an architect, and no worker needs max effort.

## Edge cases the ADR must answer

- Skewed grids: handled by D2/D3 (the plane's normal comes from the segment).
  Elements offset from a grid line: widen that cut's thickness.
- Split levels, mezzanines: they are levels; the bands are thin but well defined.
- Sloped roofs, ramps, braces across stories: a cut shows them as they cross;
  no membership rule has to decide.
- Up axis not `z`: `up` in D2.
- Deformed shape: cuts are defined on the reference geometry, as user planes
  are today (ADR 0083).
- Multi-tower: global levels in v1; a `tower` key later if asked.

## Open questions for the owner

1. ~~Python verb home~~: decided 2026-12-16, `g.building` (ADR 0143 D1).
2. Should `StoryForces` / `StoryDrifts` default to the registered levels?
3. Cut-face caps on building cuts: off by default, or on for the bounding
   planes only?
