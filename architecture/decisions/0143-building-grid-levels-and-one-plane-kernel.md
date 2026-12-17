# ADR 0143 — An opt-in building grid for apeGmshViewer: registered levels and grid lines, cut through one plane kernel

**Status:** Accepted (2026-12-16, by the maintainer, as written; open question 1 decided
the same day). Proposed 2026-12-16. No code lands with it; S1 starts on acceptance. The
cap change of D4 still waits for the ledger-machine run.

**Owner:** nmora

**Builds on** [ADR 0083](0083-results-viewer-section-planes.md) (section planes, C-LIMIT),
[ADR 0112](0112-files-are-the-model-and-a-read-only-app.md) (files are the model; a
read-only app), [ADR 0128](0128-agent-views-in-apegmshviewer.md) (the view spec),
[ADR 0130](0130-states-quantities-and-the-user-results-file.md) D8 (results-side storeys),
[ADR 0132](0132-workspace-file-and-variants-manifest.md) (the workspace file).

**Working notes:** [`internal_docs/plan_apegmshviewer_building_grid.md`](../../internal_docs/plan_apegmshviewer_building_grid.md),
the plan this ADR was drawn from (rev 2, after the owner's review).

## Context

apeGmsh is general-purpose, but most of its models are buildings, and an engineer
navigates a building by two coordinate systems the viewer does not know: **levels**
(Base, L1 … Roof) and **grid lines** (A, B, C …, 1, 2, 3 …, often with a skewed family
on top of an orthogonal one). Looking at level 3, or at the elevation on grid C, today
means placing section planes by hand, one model at a time.

Four facts shape the answer:

1. **The Python side already speaks levels.** `src/apeGmsh/opensees/building.py`
   (`StoryForces`, `StoryDrifts`, `StoryDisplacements`, `levels_from_pgs`) takes
   `levels`, strictly increasing elevations, and `names`, base first. Its free-body rule
   puts an element lying in a level's plane in the story *below*. Whatever "Story 3"
   means in the viewer should mean the same in those tables.
2. **The viewer already cuts.** ADR 0083's section planes (`state/clip.ts`,
   `renderer/clip.ts`) keep one `THREE.Plane[]` that every drawn material shares, stamped
   per frame, with a pick filter, cut-face caps and gizmos. The renderer half of what a
   building view needs exists; the state half knows only the user's planes.
3. **The six-plane cap is inherited, not a limit of this renderer.** `MAX_ACTIVE_PLANES
   = 6` (ADR 0083 C-LIMIT) is the OpenGL minimum of *user clip distances*, which the
   Qt/VTK viewer used. three.js clips in the fragment shader against a `vec4` uniform
   array; its limits are uniform space and per-fragment cost. Measured on 2026-12-16
   (three.js r186 and Electron 44.5.1, the app's pins; the app's material kinds;
   864k triangles and 1.73M edge segments at 1600×1000, vsync off, a 1-pixel
   `readPixels` per frame to force the GPU sync, every plane keeping every fragment;
   RTX 3070 through ANGLE/D3D11):

   | active planes | 0 | 6 | 12 | 24 | 32 | 48 | 64 | 96 |
   |---|---|---|---|---|---|---|---|---|
   | median frame (ms), two passes | 1.7 / 2.2 | 2.2 / 2.1 | 2.2 / 1.8 | 2.3 / 2.1 | 2.0 / 2.5 | 2.6 / 2.3 | 2.5 / 2.9 | 3.5 / 3.5 |

   Up to 32 planes the cost is within run-to-run noise. 1000 planes compiled. At 1100,
   the shader failed: "FRAGMENT shader uniforms count exceeds
   MAX_FRAGMENT_UNIFORM_VECTORS(1024)". (A first run timed with `gl.finish()` read about
   0 ms and was discarded: Chromium does not block on it.) The ledger machine of
   `apeGmshViewer/MEASUREMENTS.md`, an AMD 860M integrated GPU, has not run it.
4. **Today's cut visuals obstruct.** `renderer/gizmo.ts` sizes the arrow in world units
   (`ARROW_LEN_FRAC = 0.22` of the box diagonal, so about 13 m on a 60 m building) and
   draws it with `depthTest: false` over the model. Every plane also draws a filled quad
   (`QUAD_OPACITY = 0.25`, 6 % larger than the cross-section), on by default, which
   veils what lies behind it.

## Decision (proposed)

### D1 — The registration is authored in Python and stored in `model.h5`

A model may carry an optional `/building` zone in `model.h5`, written by apeGmsh, read by
the viewer. Without the zone the feature does not exist for that model: no card, no
overlay, no commands, no keys.

The Python verb is a new session composite, **`g.building`** (decided by the owner,
2026-12-16), beside `g.loads`, `g.masses` and `g.constraints`: `g.building.levels(...)`,
`g.building.grid(...)`, `g.building.grid_lines(...)`. Like the other composites, what
it declares travels into `FEMData` and from there to `model.h5`, so a reloaded model
(`FEMData.from_h5`) still carries it.

It lives in the model file, not the workspace, because the same levels feed
`StoryForces` and `StoryDrifts`, and the viewer only reads files (ADR 0112). The viewer
may later author or override a registration in `<stem>.workspace.h5` (S5), for a model
imported from elsewhere. Inferring levels from node elevations is offered only as a
suggestion the user accepts. It is never the source: a mezzanine or a transfer slab
breaks any clustering rule without saying so.

### D2 — Only the declaration is stored, never membership

- `levels`: `name`, `elevation`; strictly increasing, base first, the same contract as
  `building.py` (`_check_levels`, `_level_names`).
- `grids`: `name`, `family`, `p0`, `p1`. Each grid line is a plan segment at **any
  angle**. A family is a set of lines read together ("letters", "numbers", "skew-1"); it
  orders the lines for next and previous, and places their bubbles. Arcs are out of v1.
- `up`: the vertical axis, default `+z`.
- `tol`: default `1e-6` × model diagonal, as `building.py`.

The zone does not enter `fem_hash` ([ADR 0133](0133-fem-hash-pairing-for-femdata-archives.md)),
because it changes no analysis. The h5-schema minor bump and the exact dataset layout
are part of S2.

### D3 — One plane kernel feeds every cut

Every cut in the viewer comes from one source of planes and one renderer path. That
covers a user's section plane, a story band, a plan slab and an elevation.

```
ReferencePlane  { id, source: "user" | "level" | "grid", name, normal, point }
                    user:  made and moved in the Section planes card
                    level: normal = up,             point at the elevation
                    grid:  normal = up × (p1 − p0), point = p0   (any angle)

Cut             { id, kind, planes: [reference plane id, offset, side] }
                    halfspace  1 plane   (today's user section plane)
                    band       2 planes  (story i: level i−1 and level i)
                    slab       2 planes  (plan at level i ± t; elevation on grid g ± t)
                    box        band ∩ slab (story 3 on grid C), up to 6

active cuts ─► one THREE.Plane[] (renderer/clip.ts, unchanged in kind)
            ─► pick filter, cut-face caps, gizmos, overlay, view spec
            ─► later: membership ("elements inside cut K"), the isolation route
```

- `state/clip.ts` changes from holding user planes to holding reference planes and
  cuts, and user planes become the `user` source. The renderer half stays one shared
  array stamped per frame.
- three.js discards a fragment outside **any** plane, so a set of planes keeps the
  intersection of their half-spaces. A band, a slab or a box is therefore just its
  planes taken together. "Story 3 or story 5" is not a plane set and is out of scope.
- **Cut first.** A building view is a cut, not a hide/isolate by membership. A cut
  handles skewed grids, sloped members and braces that cross stories by geometry alone,
  so no rule has to decide where each element belongs. Isolation, when it comes (S6),
  is a query on the same kernel, not a second system.
- Building cuts are their own objects. They are listed in the Building card, never in
  Section planes, and they never take a user plane's slot. The user can nudge one
  (offset, thickness) without turning it into a user plane.
- Cuts are defined on the reference geometry, as user planes are (ADR 0083).

### D4 — The plane budget is 32 active planes

`MAX_ACTIVE_PLANES` goes from 6 to **32** (agreed with the owner, 2026-12-16), once the
probe has run on the ledger machine and its row is in `MEASUREMENTS.md`. The cap counts
planes cutting at the same moment. Registered levels and grid lines are declarations and
have no cap. User planes and building cuts draw from one budget, and the Section planes
card shows it. The view spec's `MAX_CLIP` follows. When this is accepted, ADR 0083
C-LIMIT is amended by a dated note, not rewritten.

The headroom (≥ 1000 planes on the measured GPU) is not used, because WebGL2 guarantees
only 224 fragment uniform vectors, and lights and materials share them.

Cut-face caps are the real cost and are not yet measured: they are sliced on the CPU,
once per plane per step (V4e3). A building cut draws caps only on the planes that bound
the view, or none by default (open question 3).

### D5 — Cuts look like drawings: clean, quiet, legible

This applies to user planes too, because the kernel is shared.

- **Handles have a constant screen size.** They are a few tens of pixels, rescaled each
  frame from the camera distance, with a thin shaft and a small head. They show only
  while a cut is edited, or under the pointer. They are never sized from the model's box.
- **A plane at rest draws no fill.** It shows as a thin outline where it meets the
  model's box, a section trace. A faint fill shows only while the plane is dragged.
- **Building cuts read like drawing marks.** An elevation is viewed along its own
  plane, so it shows no plane. Other views show it as a section mark on a plan does: a
  line with small direction ticks at its ends, labelled with the grid name. A story band
  shows as two faint level lines, not two sheets.
- **Grid bubbles and level tags are screen-space labels.** They keep a constant pixel
  size and use the theme's tokens (`theme/tokens.ts`), so they never grow with the
  model.
- **Proof.** Every slice that draws a cut lands with before-and-after stills from the
  capture harness, judged against this list (the `apegmsh-viewers-visual-check` guide).

### D6 — Where the user meets levels and grids

The chrome already splits by purpose (`renderer/index.html`): the left rail is *how* to
draw, the right rail is *what and where* (Section planes, Inspector, Sources), and the
phase bar is *when*. Levels and grids answer "where", and they share a kernel with the
section planes, so they go in the right rail.

- **One Building card, above Section planes.** It is hidden without a registration, and
  holds, top to bottom:
  1. *Where you are*: the active building view in one line ("Story 3 · Grid C,
     elevation"), with ✕ to return to the full model.
  2. *A small plan of the grid*: the lines in 2-D at their true angles, skewed families
     included, with bubbles. A click on a line opens its elevation. A skewed line is
     found by where it is, not by its name.
  3. *A level ladder*: top level first, each row `name · elevation`. A click on a row
     shows the story below it; a second control on the row shows the plan at that level.
  4. *Grid lists by family*: collapsible, with a filter box beyond about 20 rows.
- **One building view at a time.** Choosing another replaces it. Story × grid is one
  view (a box), made by choosing a level and a grid line. User section planes stay
  independent, in their own card.
- **The same verbs everywhere.** The card, Spotlight (`story 3`, `plan L2`, `elev C`)
  and keys (PgUp / PgDn step the story; `[` / `]` step the grid line within its family)
  dispatch the same events. Choosing a view also sets its camera: orthographic, from the
  top for a plan, normal to the grid line for an elevation.
- **Nothing floats on the canvas** but bubbles and level tags (D5), shown while a
  building view is active or when the overlay toggle is on.
- **It scales to 60 levels and 40 grid lines.** The ladder and lists scroll inside the
  card, and the plan diagram does not grow with the count.

## Slices

| Slice | What | Depends on |
|---|---|---|
| S0 | This ADR; the clip probe moved into the measure harness (`renderer/harness/planes.ts`) and run on the ledger machine | — |
| S1 | Plane kernel: `state/clip.ts` to reference planes and cuts, user planes as the `user` source, cap raised (D3, D4). No change users can see; today's clip tests are the oracle | S0 |
| S1b | Cut visuals (D5) on today's user planes, with stills | S1 |
| S2 | Python: the `g.building` composite (`levels` / `grid` / `grid_lines`), the `/building` writer and reader, h5-schema bump; the viewer's reader and state slice | S0 |
| S3 | Building card (D6) and building cuts with their cameras | S1, S2 |
| S4 | Overlay: grid lines, bubbles, level tags | S2 |
| S5 | Spotlight verbs and keys; `apegmsh-view/2` keys `story` / `plan` / `elevation`; authoring and override in `.workspace.h5`; "detect levels" as a suggestion | S3 |
| S6 | Membership query on the kernel (isolate, make a set from a cut); story drift profile plot; `.user.h5` storeys seeded from the registration | S3 |

S1 and S2 are independent and can run in parallel.

## Open questions

1. ~~Where the Python verb lives~~: decided 2026-12-16, `g.building` (D1).
2. ~~Defaults in `building.py`~~: decided 2026-12-16, no implicit default; the
   extractors accept `fem.building` explicitly (Amendment 1, S6).
3. ~~Caps on building cuts~~: decided 2026-12-16, off by default (Amendment 2).

## Amendment 1 (2026-12-16): the `/building` zone, ratified

The maintainer ratified the reconciled zone proposal
([`internal_docs/proposal_building_zone.md`](../../internal_docs/proposal_building_zone.md),
drawn from two independent architect briefs kept beside it) on 2026-12-16. It
changes D2 as follows; everything else in D1–D6 stands.

- **D2's "h5-schema minor bump" is withdrawn.** `/building` is its own root zone with
  its own key, `/meta/building_schema_version` `1.0.0` (floor `1.0.0`), present iff the
  group is, as ADR 0112 D2 requires. The neutral and `/opensees` versions do not move.
- **Layout (1.0):** columnar, vlen UTF-8, no integers. `@up` (`"+z"` only in 1.0),
  `@tol` (resolved when the snapshot freezes and stored), `levels/{name, elevation}`,
  `grids/{name, family, p0, p1}` with `p0`, `p1` as `(G,2)` plan points. `family` is
  required.
- **Refusal is whole-zone**, with one reason list spelled the same in Python and
  TypeScript; the app still opens the model.
- **Hashes:** `fem.building` rides beside `fem.provenance` and enters no hash;
  `_artifact_policy.content_hash` writes the zone so P4 stays exact. Compose and
  `Assembly` carry the host's registration only, warning for each instance's.
- **Open question 2 is closed:** no implicit default in `StoryForces` / `StoryDrifts` /
  `StoryDisplacements`; they accept `fem.building` explicitly (S6).
- **S2 splits** into S2a (format and carriage), S2b (the `g.building` verb), S2c (the
  app's reader, parallel with S2b) and S2d (Assembly carry, skill).

## Amendment 2 (2026-12-16): the design brief's defaults, accepted

The maintainer accepted the six defaults of the design brief
([`internal_docs/design_apegmshviewer_building_grid.md`](../../internal_docs/design_apegmshviewer_building_grid.md),
section 6) on 2026-12-16. Two of them change D6 as written:

- **Grid-step keys are `,` / `.`**, not `[` / `]`: `]` already toggles the right rail
  (`ui/collapse.ts`), and `[` / `]` need AltGr on a Spanish layout. PgUp / PgDn stay.
- **The plan diagram and the level ladder sit side by side** in the Building card, not
  stacked; the "where you are" line moves into the card header, so it survives collapse.

The other four: caps on building cuts are **off** by default (closes open question 3);
the camera moves to a plan or elevation with a **220 ms ease-out** tween (instant under
reduced motion and in stills); the default slab depth is **¼ of the smaller adjacent
story height** for a plan and **¼ of the spacing to the nearest parallel line of the
same family** for an elevation (1 % of the model diagonal without one), editable; and
the Section planes "gizmo" controls are **renamed** ("edit", "Show traces").

## Alternatives rejected

- **Isolation by membership as the foundation.** It needs an element-level mask beside
  `visibility.hidden: DeclPath[]` and a rule for every element. Braces, ramps, sloped
  roofs, offset columns and skewed grids each need a special case. It stays possible
  later as a query on the kernel (D3).
- **Building cuts as user section planes.** They would compete for the user's slots,
  clutter the Section planes card, and lose their meaning (a name, a level) once made.
- **Levels inferred from node elevations as the source.** Wrong without saying so on
  mezzanines, transfer slabs and stepped foundations. It is kept as a suggestion (S5).
- **Keeping the cap at 6.** A story-on-grid box alone takes 6 planes, leaving none for the
  user. The cap protects nothing the renderer needs (Context, fact 3).

## References

- `src/apeGmsh/opensees/building.py` (levels, names, the free-body rule)
- `apeGmshViewer/src/state/clip.ts`, `apeGmshViewer/src/renderer/clip.ts`,
  `apeGmshViewer/src/renderer/gizmo.ts`
- `apeGmshViewer/src/renderer/index.html` (the rails)
- `apeGmshViewer/src/reader/userEntities.ts` (ADR 0130 D8 storeys)
- `apeGmshViewer/MEASUREMENTS.md` (V4e1–V4e3: six planes in the scrub)
