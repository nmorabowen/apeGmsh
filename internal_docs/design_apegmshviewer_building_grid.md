# Design brief: cuts that read like drawings, and the Building card (apeGmshViewer)

Status: design for ADR 0143 D5 and D6, written before S1b (2026-12-16). Builders of S1b,
S3 and S4 implement from it; stills are judged against §5. It designs the Electron /
three.js viewer in `apeGmshViewer/`, not the Qt viewers.

## 1. Context

ADR 0143 gives the viewer one plane kernel (D3) feeding user section planes and building
cuts (story band, plan slab, elevation slab, story × grid box). D5 says how every cut
looks; D6 says where the user meets levels and grids. The owner's requirement: today's
cut visuals have no fidelity or aesthetics (the arrow is gigantic, the plane veils the
view); the new design must be beautiful, clean and functional, and levels and grids must
be coherent and manageable.

What is wrong today, from the code:

- `renderer/gizmo.ts:44` sizes the arrow at `ARROW_LEN_FRAC = 0.22` of the box diagonal
  (13 m on a 60 m building) and draws it with `depthTest: false` (`:224`).
- `gizmo.ts:56,221` draws every plane as a quad at `QUAD_OPACITY = 0.25`, 6 % larger than
  the section (`QUAD_MARGIN`, `:40`), on by default. It veils whatever lies behind it.
- `gizmo.ts:35,221-224` and `caps.ts:40,48-51` read `DARK` / `DARK_ROLE` directly, so the
  light theme draws dark-theme gizmos and caps. Every colour below comes from the active
  theme's token table (`themeTokens(mode)`).
- `ui/collapse.ts:100` already binds `]` to collapsing the right rail. D6 assigns `[` / `]`
  to grid stepping. That collides; §6 Q1 resolves it.

Ownership: S1b owns §3.0 and §3.1 (tokens, user planes, caps). S3 owns §3.2 (story band),
§3.3 (building cut marks), §3.5 (the card) and §4 (cameras). S4 owns §3.4 (overlay). The
global keys in §3.5.6 land in S5 (ADR 0143 slices); they are designed here so S5 needs no
second brief.

The layout facts this design sits in (`renderer/style.css`): the right rail is fixed at
470 px (`#rail`, `:192`), its cards pad 10 / 12 px, so a card's content is 446 px wide.
Section planes takes at most 45 % of the rail (`#planes`, `:494`). The left rail is 292 px.
At a 1280 px window the free canvas between the rails is about 480 px, so nothing in this
design widens chrome. Labels on the canvas keep out of the rails (§3.4.4).

## 2. Options considered

**Handles**

- World-sized arrow, smaller fraction: still grows with the model and shrinks to nothing
  when zoomed out. Loses: D5 says never sized from the box.
- Screen-sized 3-D arrow with a cone tip that rotates (today's mapping, rescaled): a drag
  on an arrowhead that turns the plane surprises everyone. Loses on function.
- **Screen-sized arrow that slides, plus a ring knob past its tip that swings. Chosen.**

**Plane at rest**

- Fill at lower opacity: still a sheet over the model. Loses: D5, no fill at rest.
- Nothing at rest: a plane the user cannot see is a plane the user forgets. Loses.
- **A 1.25 px trace where the plane meets the reference box. Chosen.**

**Canvas labels**

- Sprites or text meshes in the scene: resampled glyphs, a font atlas per DPR, no CSS
  tokens. Loses on fidelity.
- **A DOM overlay layer above the canvas, below the cards. Chosen**: Archivo Narrow at its
  hinting, CSS variables for the theme, DPR for free, and `capturePage` stills include it.

**Building card layout**

- Stacked: where-line, plan, ladder, lists: about 560 px tall before the lists scroll, more
  than half the rail. Loses on height.
- Plan diagram as a floating canvas widget: D6 says nothing floats on the canvas but
  bubbles and tags. Loses.
- **Where-line in the card header; plan diagram and ladder side by side in one band; grid
  lists below. Chosen** (§6 Q2 asks the owner, since D6 says "top to bottom").

**Where the overlay toggle lives**

- Always in the card header: while a view is active it changes nothing on screen, which
  breaks INV-2 (0087, by analogy: a control renders only when it acts).
- **On the where-line in the full-model state only. Chosen**: in a view the overlay is
  shown anyway (D6), so there the toggle would be dead.

## 3. The design

### 3.0 Tokens

Every value comes from `theme/tokens.ts`. S1b adds these names to `DARK` and `LIGHT`
(`ThemeTokens` keeps the two tables in step), each **pointing at an existing value**, so
the renderer and the stylesheet read purpose names, never reused unrelated ones:

| new token | role | dark | light |
|---|---|---|---|
| `cutTrace` | user plane trace at rest | `muted` #8B919C | `muted` #454D59 |
| `cutTraceHot` | trace under the pointer, in edit or drag | `text` #E6E8EC | `text` #111318 |
| `cutTraceIdle` | trace of an inactive plane, or with Apply cuts off | `dropBorder` rgba(255,255,255,0.18) | `dropBorder` rgba(24,27,32,0.36) |
| `cutFill` | drag-time fill colour (alpha below) | `text` #E6E8EC | `text` #111318 |
| `handle` | arrow and knob core | `text` #E6E8EC | `text` #111318 |
| `handleRim` | 1.5 px rim around every handle part | `edge` #0B0C0F | `bg1` #FFFFFF |
| `handleHot` | the hovered or dragged handle part | `selection` #E69F00 | `selection` #E69F00 |
| `gridLine` | grid lines on the canvas | `muted` | `muted` |
| `levelLine` | level lines, the level rule | `dropBorder` | `dropBorder` |
| `markLine` | section mark (an active building cut seen from off-axis) | `text` | `text` |
| `bubbleFill` | bubble and tag backdrop | `panel` rgba(30,33,40,0.92) | `panel` rgba(255,255,255,0.92) |
| `bubbleInk` | bubble stroke and text | `text` | `text` |
| `bubbleSelected` | selected bubble stroke, look-direction ticks | `selection` #E69F00 | `selection` #E69F00 |
| `capFill` | flat cap fill (no contour) | `DARK_ROLE.concrete` | `LIGHT_ROLE.concrete` |
| `capEdge` | the cut outline on a cap | `edge` #0B0C0F | `edge` #111318 |

One number is not a colour and lives beside `QUAD_OPACITY`'s replacement in the renderer:
`CUT_FILL_ALPHA = 0.07` (both themes).

The selected state never relies on `accent` alone: in the light theme `accent` (#181B20) is
nearly `text` (#111318), so "selected" is always a width or weight step **and**
`bubbleSelected`. Orange on white fails 3:1 on its own, so every orange mark keeps its
`handleRim` or ink stroke beside it.

### 3.1 User section planes (S1b)

#### 3.1.1 States of one plane

```
 state       trace                           handles   fill
 ---------   ------------------------------  -------   ------------------------
 at rest     1.25 px solid  cutTrace         none      none
 inactive    1.25 px dash 6/4  cutTraceIdle  none      none
 hover       1.5 px solid   cutTraceHot      shown     none
 edit        1.5 px solid   cutTraceHot      shown     none
 dragging    1.5 px solid   cutTraceHot      shown     cutFill @ 0.07, the trace polygon
```

- **The trace** is the polygon where the plane meets the reference (undeformed) box,
  grown by 1 % of the box diagonal on every side so it never lies on a facade's edge
  lines. Three to six segments. Drawn with `LineSegments2` / `LineMaterial`,
  `worldUnits: false`, resolution in CSS px (the `viewport.ts:1286` `makeLines`
  precedent), so widths are CSS px at any DPR. Depth-tested: the part behind the model
  is hidden, so the trace reads as being in space, not pasted on.
- **"Apply cuts" off**: every trace draws as inactive (dashed). Nothing cuts, and the
  dash says so.
- **The fill** appears once a drag passes the click slop (`CLICK_SLOP_PX`), from the
  canvas or from the card's slider (`PlanesHost.sliding`). It covers the trace polygon
  exactly (no `QUAD_MARGIN`), `depthWrite: false`, depth-tested. It fades out over
  150 ms after release.
- **No quad at rest means no quad to grab.** A press on the plane's interior is a model
  pick, never a gizmo press. Only the handles grab.

#### 3.1.2 Handles: the pixel contract

All sizes in CSS px. Device px = CSS px × DPR: the arrow is 48 px at DPR 1 and 96 device px
at DPR 2, the same physical size. The contract binds; the technique does not. Recommended:
draw the handles as 2-D SVG in the overlay layer (§3.4.1) at the projected anchor, which
makes them pixel-exact and themed by CSS variables. The other way is three.js meshes scaled
each frame by world-per-pixel at the anchor's depth (`navigation.ts:178` computes it).

```
                         knob: ring Ø10, stroke 1.5
                               ( )            <- 8 px past the tip
                                ^             head: 12 long, 9 wide at the base
                               /█\
                                ║             shaft: 36 long, 2 wide
                                ║
                                ║
   ─────────────────────────────●──────────── trace (1.5 px, cutTraceHot)
                              anchor
   every part carries a 1.5 px handleRim outline
```

| part | size (CSS px) | hit area |
|---|---|---|
| shaft | 36 long, 2 wide | 6 px either side of the axis |
| head | 12 long, 9 wide at the base | 9 px radius about its centroid |
| arrow (shaft + head) | 48 from the anchor | translate |
| knob | ring Ø 10, stroke 1.5, centred 8 px past the tip (61 px from the anchor) | 10 px radius; rotate; wins over the arrow |
| rim | 1.5 around every part, `handleRim` | — |
| face-on glyph | circle Ø 14, stroke 2; a Ø 4 dot (kept side toward the eye) or an 8 px cross (away) | 10 px radius; translate |

- **Direction.** The arrow points to the kept side (the flip folded in, as today).
- **Foreshortening.** The drawn length is 48 × √(1 − (n·v)²), v the view direction. Below
  14 px (the normal within about 17° of the view) the arrow is replaced by the face-on
  glyph (the drafting ⊙ / ⊗), and the knob sits 22 px to screen-right of it. The translate
  drag keeps today's floor (`DRAG_MIN_SEPARATION`), so it still works.
- **Anchor.** The box centre projected onto the plane (today's `centre`). If that point
  falls outside the free canvas rect (§3.4.4), the anchor becomes the point of the plane
  under the free rect's centre, clamped into the trace polygon. A handle is never off
  screen while its trace is on screen.
- **Gestures.** The arrow (shaft, head or face-on glyph) slides the plane along its
  normal: today's translate, unchanged in maths. The knob swings it: today's trackball
  about the frozen anchor, with radius the knob's world distance at the press. Only the
  drawn part that maps to rotate changes, from the cone tip to the knob. The harness's
  `gizmo-3` / `gizmo-4` presses move from the quad and the tip to the shaft and the knob.
- **Hover.** The part under the pointer turns `handleHot`, the shaft goes to 3 px, and
  the cursor is `move` (arrow) or `grab` (knob), as today.
- **Depth.** Handles draw over the model (as today); at 48 px they no longer hide it.

#### 3.1.3 When handles show

- **Edit.** The row's control in the Section planes card that today reads "gizmo"
  (`planes.ts:193`) becomes **edit**, and it is exclusive: turning one plane's edit on turns
  the others off. A newly added plane enters edit. Its handles stay shown while edit is on.
  The store keeps `ClipPlane.gizmo` (the reducer enforces at most one true), so the view
  spec does not change.
- **Hover.** The pointer within 6 px of a trace (or over a handle) shows that plane's
  handles, fading in over 120 ms. They stay while the pointer is within 24 px of any
  handle part, then fade out over 120 ms after a 400 ms grace, so the pointer can travel
  from the trace to the knob.
- **The footer toggle** "Show plane gizmos" (`planes.ts:149`) becomes **Show traces**
  (`showGizmos` keeps its field name). Off: no traces at rest; edit and hover still
  show the trace and handles of the plane being worked on.
- Building cuts have no canvas handles in v1. They are nudged by the card's fields
  (§3.5.2).

#### 3.1.4 Caps

The caps keep their geometry, trims and timing (`caps.ts`). Two changes:

- The flat fill is `capFill` of the active theme. Today it is `DARK_ROLE.concrete` in both
  (`caps.ts:48`).
- Each cap draws its cut outline: the boundary edges of the slice (edges used by one
  triangle), 1 px `capEdge`, `LineMaterial` in CSS px. The cut solid then reads as a
  section in a drawing: a fill bounded by ink. A contoured cap keeps its contour and gains
  the same outline.

No hatching in v1. Caps on building cuts: off by default (§6 Q3, ADR 0143 open question 3).

### 3.2 Story-band level lines (S3)

A story band shows as two faint level lines, not two sheets (D5):

- each line is the trace of its level plane on the reference box grown by 1 %, 1 px solid
  `levelLine`;
- each carries a level tag (§3.4.3) at its screen-rightmost corner;
- the band's lower plane sits `tol` above level i−1 and its upper plane `tol` above level i,
  so story i holds the slab and beams in level i's plane and not those of level i−1. That
  is `building.py`'s free-body rule (an element in a level's plane belongs to the part
  below), so "Story 3" means the same in the viewer and in `StoryForces`.

### 3.3 Building cut marks (S3)

A building view is looked at along its own planes, so on its own camera it draws **no
plane**. When the user orbits away (the view direction more than 2° off the view's own
axis), the cut shows as the mark a drawing uses:

```
 elevation on grid C, seen from off-axis (on the base level)

        (C)                                       (C)      <- bubbles, selected style
         │                                         │
    ▼────┼──── 2 px markLine ──────────────────────┼────▼  <- look-direction ticks
    ┆    ┆                                         ┆    ┆
    └ 1 px levelLine at ±t (slab bounds), same length ┘
```

| element | spec |
|---|---|
| mark line | the grid segment extended 12 px past each end, 2 px solid `markLine`, drawn at the lowest level's elevation (the box floor when a box view is active) |
| ticks | at each end a 14 px stub perpendicular to the line, toward the look direction, ending in a filled triangle 8 long × 7 wide, `bubbleSelected` with a 1 px `bubbleInk` edge |
| label | the grid bubble at each end in the selected style (§3.4.2); the mark and the bubble are one object |
| slab bounds | two lines parallel to the mark at ±t, same length, 1 px `levelLine` |
| plan slab, off-axis | its level trace drawn 2 px `markLine`, its tag in the selected style, and two downward ticks (stub and triangle as above) at the trace's two screen-extreme corners |
| story band | §3.2: it is already drawn as marks, so off-axis changes nothing |
| box | the elevation's mark at the box floor plus the band's two level lines |

### 3.4 Overlay: grid lines, bubbles, level tags (S4)

#### 3.4.1 Layer and visibility

- One DOM layer, `#building-overlay`, after `#viewport` in `index.html`:
  `position: fixed; inset: 0; pointer-events: none`, below every card. Lines are drawn in
  three.js (depth and clipping like the model); bubbles, tags and handles are DOM/SVG in
  this layer, repositioned each rendered frame.
- **Shown** while a building view is active, or with no view when the where-line's
  **Show grid** toggle is on (§3.5.2). Hidden without a registration (D1).
- It is part of the drawing, not chrome: it shows in `data-still-chrome="model"` stills too.
- Grid lines and level lines are clipped by the active cut like the model, except the
  view's own reference lines (the crossing grids and the levels in an elevation, the grids
  in a plan), which are exempt so the drawing keeps its datums.

#### 3.4.2 Grid lines and bubbles

| element | spec |
|---|---|
| grid line | 1 px long dash 12 / 4, `gridLine`; the dash pattern holds in CSS px (exact in orthographic, at the orbit target's depth in perspective) |
| overshoot | the line runs 10 px past its end, then meets its bubble |
| bubble | circle Ø 22, stroke 1.25 `bubbleInk`, fill `bubbleFill`; name in Archivo Narrow 600 12 px, `bubbleInk`, centred, tabular numerals |
| long name | above 3 characters the circle becomes a pill: height 22, width text + 12, radius 11 |
| hover (from a list row or a diagram line) | stroke 2, the line 1.5 px `bubbleInk` |
| selected (the view's grid line) | stroke 2 `bubbleSelected`, name weight 700 |

Where the lines are drawn:

| view | grid lines | bubbles |
|---|---|---|
| full model, toggle on | every line, at the lowest level's elevation | both ends |
| story band | every line, at the band's floor level | both ends |
| plan at level i | every line, at the slab's top plane (above everything the slab keeps) | both ends |
| elevation / box on grid g | each line of another family that crosses g within both segments, drawn as a vertical line on the slab's near face, from the lowest to the highest drawn level plus overshoot | top end only |

Placement at both ends: the bubble's centre lies on the line's screen extension at
overshoot + 11 px past the projected endpoint, so the circle is tangent to the line's end.
An end whose bubble would fall outside the free rect slides inward along the line until
it is inside by 8 px; if it cannot get inside within 120 px, it is not drawn. A line
wholly outside the free rect draws no bubble.

#### 3.4.3 Level tags

```
  ───────────────────────────────── ▽ L3  +12.00
                                    ^ 8×7 triangle on the line, 6 px past the end
```

| element | spec |
|---|---|
| glyph | the level datum ▽: a filled triangle 8 wide × 7 tall, `bubbleInk`, its point on the line, 6 px past the line's right end |
| name | 4 px after the glyph, Archivo Narrow 600 12 px, `bubbleInk` |
| elevation | 6 px after the name, Archivo Narrow 400 12 px, `muted`, tabular, signed, two decimals ("+12.00", "±0.00"); no unit (the header carries units) |
| backdrop | a pill: `bubbleFill`, 1 px `line` border, radius 4, padding 1 / 6; height 18 |
| selected (the band's two levels, the plan's level) | name weight 700, glyph `bubbleSelected` with a 1 px `bubbleInk` edge |

Where the tags are drawn:

| view | level lines | tags |
|---|---|---|
| full model, toggle on | a **level rule**: one 1 px `levelLine` along the reference box's vertical edge that projects furthest to screen-right, with an 8 px tick to the right at each level | right of each tick |
| story band | the two traces (§3.2) | at each trace's screen-rightmost corner |
| plan | none (the where-line says which level) | none |
| elevation / box | each level as a horizontal 1 px `levelLine` across the drawing, 12 px overshoot | at the right end |

#### 3.4.4 Collisions

The rule is deterministic, so the same camera and state always give the same still.

1. **Obstacles first.** The free rect is the canvas minus the visible cards: left-rail
   cards, `#rail`, `#viewcube`, `#header`, `#phase`, `#scale-stack`, with 8 px clearance
   (their client rects; the same set `chromeAt` tests). Labels avoid them as in §3.4.2.
2. **Priority**, placed in this order: selected > hovered > family ends (the first and
   last line of each family; base and top level) > the rest, in family order, then line
   order.
3. **A bubble that overlaps** a placed label (2 px gap) steps out once along its own line
   by 26 px (two rows; a leader continues the dash). If it still overlaps, it is hidden;
   its line stays drawn, and hovering the line in the card shows the bubble.
4. **A level tag that overlaps** is hidden; its line or tick stays. The scan runs bottom
   up, so the kept tags are at least 20 px apart.
5. **Bubbles win over tags** at the same priority.
6. **During a camera tween** (§4.3) the kept set is frozen and only positions move; it is
   recomputed on the tween's last frame. Nothing flickers mid-flight.

At 60 levels in an elevation, about 13 px per story at a full-height fit, this keeps every
other tag or fewer. At 40 grid lines in plan it keeps first, last and an even stride,
staggered.

### 3.5 The Building card (S3)

#### 3.5.1 Placement

`<aside id="building" hidden>` in `#rail`, before `#planes` (D6: above Section planes). The
same card grammar as `#planes`: padding 10 / 12, radius 10, `panel` and `line`,
`flex: 0 1 auto`, `max-height: 50%`, collapsible through the shared `h3:first-child` rule
(`style.css:581`). When the rail is short, the grid lists shrink first (to 3 rows), then
the ladder band; the header never scrolls away.

#### 3.5.2 Wireframe: story × grid (box) active, 446 px content

```
┌ #building ──────────────────────────────────────────────────────────────────────┐
│ ▾ BUILDING                         Story 3 · Grid C, elevation              [✕] │ h3, 22
│ Depth ± [ 0.750 ]   Offset [ 0.000 ]                          [Other side]      │ 24, slab/box only
│ ┌ plan 208 × 208 ───────────────┐  ┌ ladder 226 × 208, scrolls ───────────────┐ │
│ │  (1)   (2)    (3)    (4)  (S1)│  │  Roof      +42.00                 [Plan] │ │ 24 / row
│ │   ┆     ┆      ┆      ┆   ╱   │  │  L12       +38.50                 [Plan] │ │
│ │(A)┼┄┄┄┄┄┼┄┄┄┄┄┄┼┄┄┄┄┄┄┼┄┄╱┄┄  │  │  ...                                     │ │
│ │   ┆  ┌──┼──────┼──┐   ┆ ╱     │  │▌ L3        +12.00                 [Plan] │ │ selected story
│ │(B)┼┄┄│┄┄┼┄┄┄┄┄┄┼┄┄│┄┄┄┼╱┄┄┄   │  │╎ L2         +8.50                 [Plan] │ │ its floor
│ │   ┆  └──┼──────┼──┘   ╱       │  │  L1         +4.25                 [Plan] │ │
│ │(C)━━━━━━━━━━━━━━━━━━━━━━━━━▶  │  │  Base       ±0.00                 [Plan] │ │
│ │ Grid S2 · 30°                 │  └──────────────────────────────────────────┘ │
│ └───────────────────────────────┘                                               │
│ Grid lines                                     [ Filter grid lines          ]   │ filter only > 20 rows
│ ▾ Letters · 6                                                                   │
│    (A)  +0.00                                                                   │ 22 / row
│    (B)  +6.00                                                                   │
│  ▌ (C) +12.00                                                                   │ selected
│ ▸ Numbers · 12                                                                  │
│ ▸ Skew · 4                                                     ∠ 30°            │
└─────────────────────────────────────────────────────────────────────────────────┘
```

**Header and where-line (part 1).** Part 1 sits in the `h3`, so a collapsed card still
says where you are. The title is authored "Building" (CSS uppercases it, as every card).
The view text sits right-aligned, normal case, 13 px `text`, ellipsised (the
`.planes-count` pattern), with ✕ (the `.window-close` look) at the end. The ✕ stops
propagation so it never collapses the card.

| state | header right side | line 2 (nudge row) |
|---|---|---|
| no view | "Full model" `muted`, and **Show grid** (`.legend-all` look, `.on` when on) | absent |
| story i | "Story 3 · L2 → L3" ✕ | absent (a band has nothing to nudge) |
| plan at Lk | "Plan L2" ✕ | Depth, Offset |
| elevation on g | "Grid C, elevation" ✕ | Depth, Offset, Other side |
| box | "Story 3 · Grid C, elevation" ✕ | Depth, Offset, Other side |

The nudge row uses the `.plane-number` fields: Depth is the slab half-thickness t, Offset
moves the slab centre along its normal. No units (INV-5, by analogy); the header carries
them. **Other side** puts the elevation camera on the other side of the grid line (§4.2).
These are D3's "nudge without turning it into a user plane".

**Plan diagram (part 2)**, an SVG 208 × 208:

- Frame: the union of all grid segments and the reference box's plan rectangle, padded
  16 px for bubbles, uniform scale. Plan axes: e1 = the horizontal world axis with the
  lowest index, e2 = up × e1; e1 points right and e2 up, the same as the plan camera
  (§4.2), so the diagram and the canvas always agree.
- The model's plan rectangle: fill `faint`, 1 px `line`.
- Lines: 1 px `muted`, solid, at their true angles. A skewed family draws exactly like
  the others; its angle is what tells it apart.
- Bubbles: Ø 14, stroke 1, Archivo Narrow 600 10 px, at **one** end per family: the end
  whose outward direction points most to the diagram's left or top, the same end for
  every line of the family. When the family's spacing on the diagram is under 15 px, only
  the first, last, every k-th, the hovered and the selected line get one.
- Hit targets: the line nearest the pointer by perpendicular distance, within 6 px of it
  (segment plus its bubble), or within 9 px of a bubble's centre. Two lines within 1 px of
  each other: the later family wins, and the caption names it. A click on a crossing picks
  the nearest line, never "the intersection" (reserved, plan §D6).
- Hover: the line goes 2 px `text`, its bubble filled `hover`, and a caption at the
  diagram's bottom-left, 11 px `muted`, names it: "Grid S2 · 30°" (the angle only for
  lines off the plan axes). The canvas overlay highlights the same line (§3.4.2).
- Selected (the view's grid line): 2 px `bubbleSelected`, selected bubble, and a 6 px
  look-direction triangle at each end (§3.3), so the diagram shows which side the camera
  is on.
- The diagram's size never changes with the count (D6).

**Level ladder (part 3)**, 226 wide, 208 tall, rows 24 px, top level first:

- A row is `name` (600 13 px), `elevation` (400 13 px `muted`, tabular, signed, two
  decimals) and a **Plan** button (`.legend-mode` button look) at the right.
- The row body means "the story below this level" (D6). Hover: `hover` background, and
  the row below gets a 3 px `dropBorder` bar at its left edge, so the band's two levels
  read as a bracket before the click. `title`: "Story 3: L2 → L3, h = 3.75".
- **The base row has no story below it**: its body is not interactive (no hover, default
  cursor). Only its Plan button acts (INV-2, by analogy).
- Selected story i: row Li gets `accentWash` and a 3 px `bubbleSelected` bar at the left;
  row Li−1 gets the 3 px `dropBorder` bar (the floor of the bracket).
- Selected plan at Lk: that row's Plan button is `.on`; the row gets no bar.
- 60 levels scroll inside the 208 px (about 8.5 rows). The selected row is kept in view
  (`scrollIntoView({block: "nearest"})`) on every change, including key steps.

**Grid lists (part 4)**:

- Section title "Grid lines" (the `.window-section` look). The **filter box** appears only
  when the registration has more than 20 grid lines: a text input, 13 px, placeholder
  "Filter grid lines", matching names case-insensitively. A family with no match shows
  "· 0" and stays collapsed.
- One collapsible group per family, in registration order: `▾ Letters · 6`. Default:
  all expanded when the total is ≤ 20 lines; otherwise all collapsed except the family of
  the selected line.
- Row, 22 px: a mini bubble (Ø 16, 600 10 px) holding the name; then the line's offset
  from the family's first line along the family normal (`muted`, tabular, signed); for a
  family whose lines are not parallel, the angle instead ("∠ 30°"). Click: the elevation
  on that line. Hover: linked to the diagram and the canvas (same highlight).
- Selected: `accentWash` and the 3 px `bubbleSelected` bar.
- The list region scrolls, capped at 220 px.

#### 3.5.3 States

| registration | what the card holds |
|---|---|
| none | the card is hidden; no overlay, no keys (D1) |
| levels only | header; the ladder at full content width (446); no diagram, no lists |
| grids only | header; the diagram on the left of the band, nothing on the right; the lists; no Plan buttons anywhere (no level to plan) |
| one level | the ladder has one row (base): a Plan button, no story |
| levels and grids | as the wireframe |

| view | diagram | ladder | lists | canvas |
|---|---|---|---|---|
| none | no selection | no selection | no selection | full model; overlay if Show grid is on |
| story i | no selection | bracket Li / Li−1 | no selection | band cut, §3.2, overlay |
| plan Lk | no selection | Plan `.on` on Lk | no selection | slab cut, top ortho camera, overlay |
| elevation g | g selected, look ticks | no selection | g selected | slab cut, normal ortho camera, overlay |
| box i × g | g selected | bracket Li / Li−1 | g selected | box cut, elevation camera |

#### 3.5.4 Composition rules: one view at a time

A click combines with or replaces the view. The same table drives keys and Spotlight
(D6: the same verbs everywhere).

| current | click a story row | click Plan | click a grid line |
|---|---|---|---|
| none | story | plan | elevation |
| story i | same i: none; other: story | plan (replaces) | box i × g |
| plan k | story (replaces) | same k: none; other: plan | elevation (replaces; a plan ∩ an elevation is a line, not a view) |
| elevation g | box i × g | plan (replaces) | same g: none; other: elevation |
| box i × g | same i: elevation g; other: box | plan (replaces) | same g: story i; other: box |

Clicking the selected part again removes it: once from a single view, once per part from a
box. ✕ always returns to the full model.

#### 3.5.5 Scale: 60 levels, 40 grid lines

The card's height does not grow: the band is 208 px whatever the count, and the lists cap
at 220 px. The diagram thins its bubbles (§3.5.2), never its lines. Lines closer than 3 px
on the diagram are still drawn, and the lists and the caption are how such a line is
told apart. Collapsed families keep 40 lines to a few rows.

#### 3.5.6 Keyboard and focus

Card focus (S3):

- Three tab stops: the ladder, the diagram, the lists (the filter box first when present).
  Each is one stop with a roving tabindex inside, never 60 stops.
- Ladder: ↑ / ↓ move focus between rows; Enter or Space selects the story; `P` selects the
  plan of the focused row.
- Diagram: ← / → move between lines of a family, ↑ / ↓ between families; the focused line
  takes the hover style and its caption; Enter selects the elevation.
- Lists: ↑ / ↓ move between rows; ← / → collapse or expand a family header; Enter selects.
- Focus ring: 1.5 px `bubbleSelected` outline, offset 1 px.

Global keys (S5), active when a registration exists, focus is not in an input, select or
textarea, and Spotlight is closed:

| key | does |
|---|---|
| PgUp / PgDn | step the level component up or down: story → story ± 1; plan → plan ± 1; box → box with story ± 1; none or elevation → story 1 (PgUp) or the top story (PgDn), composed by §3.5.4 |
| grid step: `.` / `,` (§6 Q1; D6 says `]` / `[`) | step the grid component within its family: elevation → next/previous line; box → box with the next line; none or story → the first or last line of the first family, composed by §3.5.4; plan → elevation (replaces) |

Steps clamp at the ends and do not wrap. Esc stays "clear selection" (`bindings.ts:44`);
it does not clear the view. ✕ and Spotlight do.

## 4. Interaction walkthroughs

### 4.1 Flows

**W1 — Open a registered model.**
1. Drop `model.h5` with `/building`. The rail shows Building (header "Full model",
   Show grid off), then Section planes, Inspector, Sources. No overlay on the canvas.
2. Click Show grid. Grid lines appear at the base, with bubbles at both ends and the level
   rule on the box's right edge. The header is unchanged.

**W2 — Look at story 3.**
1. Hover row L3 in the ladder. Row L2 gets its floor bar, the bracket.
2. Click. The model is cut to the band (L2, L3]. The camera keeps its heading and
   projection and frames the band (§4.2, 220 ms). Two faint level lines with tags L2 and
   L3 appear. The header reads "Story 3 · L2 → L3" ✕. The Section planes count reads
   "2 / 32 cutting".
3. PgUp (S5). Story 4: the bracket moves up a row and the camera slides up one story.

**W3 — Story 3 on grid C (box).**
1. From W2, click line C in the diagram. The cut becomes the box: band ∩ the C slab. The
   camera turns orthographic and normal to C (220 ms). The header reads
   "Story 3 · Grid C, elevation" ✕, and the nudge row appears. The ladder keeps its
   bracket; the diagram and list select C.
2. Click C again. The box drops its grid and returns to story 3, with the story's camera.

**W4 — Elevation on a skewed line.**
1. In the diagram, hover the 30° line. The caption reads "Grid S2 · 30°" and the canvas
   highlights the same line.
2. Click it. The elevation slab cuts along S2. The camera looks normal to S2, with p0 on
   the left. Crossing lines of the other families draw as verticals with bubbles on top,
   and the levels draw as horizontal lines with tags on the right.
3. Click Other side. The camera moves to the other face of S2; the cut is unchanged.

**W5 — Plan at L2.**
1. Click Plan on row L2. The slab L2 ± t cuts. The camera goes orthographic, top, e1 right
   and e2 up, matching the diagram. Grid lines show at the slab's top with bubbles at both
   ends. The header reads "Plan L2" ✕.
2. Raise Depth from its default. The slab thickens and nothing else changes. It is still
   a building cut, not a user plane.

**W6 — Clear.** Click ✕. The cut goes away. The camera returns (220 ms) to the pose and
projection it had before the first building view of this run (§4.2). The overlay goes
unless Show grid is on. The header reads "Full model".

**W7 — Switch views.** In the elevation on C, click Plan on L5. The plan replaces the
elevation (§3.5.4). One tween, from the elevation pose to the plan pose. The diagram
clears its selection and the ladder marks L5's Plan.

**W8 — A user plane beside a building view (S1b with S3).**
1. In story 3, click Add plane Z in Section planes. A new plane appears in edit: a
   1.5 px trace and the 48 px arrow with its knob. The count reads "3 / 32 cutting".
2. Drag the shaft. The faint fill appears past the slop, and the plane slides. Release:
   the fill fades and the caps re-slice.
3. Click edit off. The trace drops to 1.25 px `cutTrace`, the handles go. Hover the trace:
   the handles fade in. Move the pointer away: they fade out.
4. The story band is untouched throughout. The two kinds share the budget, never a list.

**W9 — Orbit off a view.** In the elevation on C, orbit 30°. The cut stays, and so does
the orthographic projection. The section mark appears at the base, with ticks pointing
the way the elevation looks and selected C bubbles. Orbit back within 2°: the mark goes.

### 4.2 Cameras

| view | projection | direction | frame |
|---|---|---|---|
| story | unchanged | heading unchanged | fit the band's box (the model's plan extent × the band) |
| plan Lk | orthographic | looking down −up; e1 right, e2 up | the slab's box, 8 % margin, grown by each grid line's run clipped to the box plus 8 % of its plan diagonal per side, then 40 px of label room (reworded 2026-12-16 by the orchestrator's ruling on S4, #3396: bubbles need room to be tangent, and the clip keeps long lines from turning the plan into a site view) |
| elevation g | orthographic | the camera on the −n side, n = up × (p1 − p0), so p0 is on the left, p1 on the right and up is up; Other side puts it on +n (p1 left) | the slab's box, 8 % margin |
| box | as elevation | as elevation | the box |

- **Fits** use the same framing as the `f` key (`frameSelection`): about the canvas
  centre.
- **The return pose.** Entering a building view from the full model saves the pose and
  projection. Stepping or switching views never overwrites it. ✕ restores it.
- **Orbiting in a view** is free. The view keeps its cut; the camera is the user's until
  the next choice.

### 4.3 Animation

- 220 ms, cubic ease-out: target and distance interpolate linearly, orientation slerps.
- A change of projection happens on the first frame, with the orthographic frustum matched
  to the perspective's visible height at the target, so the model does not jump in size.
- The cut applies on the first frame, and the camera moves to it.
- A key held on auto-repeat restarts the tween from the current pose, at 120 ms.
- **Instant** under `prefers-reduced-motion`, in the capture harness, and in agent renders
  (`apegmsh-view`), so stills never catch a frame in flight.
- The ViewCube keeps its instant snap; this brief does not change it.

## 5. Acceptance criteria

Fixtures: S2 provides `building_grid` (12 levels; families Letters A–F and Numbers 1–8,
orthogonal; Skew S1–S3 at 30°; a 60 × 40 m frame with solids in the core) and
`building_stress` (60 levels; 40 lines in three families). Unless a criterion says
otherwise, stills are 1600 × 1000 at DPR 1, in dark and light. Sizes are measured on the
still, ±1 px, or ±2 px for lengths over 30 px.

### S1b — user plane visuals

1. `cut-1-rest`: one Z plane at 55 %, edit off. A closed trace polygon, 1.25 px, colour
   `cutTrace`. No fill pixel inside it: the model inside the trace matches a no-plane
   still of the same cut. No handle.
2. `cut-2-edit-side`: the same plane in edit, seen side-on (normal in the screen plane).
   From the anchor, shaft and head measure 48 px, and the knob ring is Ø 10 centred 61 px
   from the anchor. In `cut-2-edit` (iso) the lengths are foreshortened per §3.1.2, to
   48·√(1−(n·v)²) px (about 42 px on the fixture), because the foreshortening shows which
   way the normal points. Repeated at 4× zoom-in and at 4× zoom-out: the same pixel sizes.
   (Reworded 2026-12-16 by the maintainer's decision on S1b, #3383: foreshortening kept.)
3. `cut-2-edit.dpr2` (DPR 2): the same parts measure 96, 20 and 122 device px.
4. `cut-3-mid-drag`: a real press on the shaft, held after a move. Fill present inside the
   trace polygon at alpha 0.07 ± 0.02 (measured against `cut-1-rest`); nothing outside it.
   The press began on the shaft, not on the plane's interior.
5. `cut-4-rotated`: a real press on the knob, moved, released. The normal tilted, and the
   anchor stayed on the plane (today's 1e-6 check).
6. `cut-5-face-on`: camera along the normal. The face-on glyph shows (Ø 14 circle with dot
   or cross), with no arrow longer than 14 px.
7. `cut-6-inactive`: the plane unchecked. Its trace is dashed in `cutTraceIdle`, and the
   model is uncut.
8. `cut-7-press-interior`: a click inside the trace, away from the handles, selects the
   element under it (a pick), and the plane does not move.
9. `cut-8-caps`: a solid cut, caps on, no contour. The cap fill is `capFill` of the theme
   (light ≠ dark) and a 1 px `capEdge` outline bounds every cap polygon.
10. Light theme: no handle, trace or cap pixel uses a `DARK`-only value. `gizmo.ts` and
    `caps.ts` import no `DARK*` constant (grep).
11. Section planes card: the row control reads "edit", and turning it on for plane 2
    turns plane 1's off. The footer reads "Show traces".
12. Each still above ships beside its "before" (today's `gizmo-*` stills) in the PR.

### S3 — Building card and building cuts

1. `building-1-none`: on a model without `/building`, no `#building` card, no overlay
   layer content, and PgUp does nothing.
2. `building-2-card`: `building_grid`, no view. The card sits above Section planes. The
   header reads "Full model" with a Show grid toggle and no ✕. Diagram 208 × 208, ladder
   rows 24 px with Roof on top. No nudge row.
3. `building-3-story`: story 3. The header reads "Story 3 · L2 → L3" ✕. The ladder
   brackets L3 (selected bar) and L2 (floor bar). The canvas shows exactly two level
   traces, 1 px `levelLine`, and the model above L3 and at or below L2's plane is cut
   away: the L2 floor slab is absent, the L3 slab present.
4. `building-4-box`: story 3 × grid C. The camera is orthographic, C's line is vertical
   on screen with p0 left. The header reads "Story 3 · Grid C, elevation". The nudge row
   shows Depth, Offset and Other side. The diagram draws C at 2 px `bubbleSelected` with
   look triangles.
5. `building-5-skew-elevation`: an elevation on S2. The camera is normal to S2 (an S2
   member's projected length equals its true length × the pixel scale, ±1 %). Crossing
   lines draw vertical with top bubbles.
6. `building-6-plan`: plan L2. Top ortho, e1 right. The diagram and the canvas agree in
   orientation: grid A runs the same way in both.
7. `building-7-offaxis`: box view, orbited 30°. The section mark: a 2 px `markLine` with
   14 px ticks and triangles, selected C bubbles at both ends, and slab bounds at ±t.
   No filled plane anywhere.
8. `building-8-cleared`: after ✕, the camera pose equals the pre-view pose (position and
   target within 1e-6 of the radius) and the projection is restored.
9. `building-9-stress`: `building_stress`. The card's height equals the
   `building_grid` card's ±24 px. The ladder scrolls with the selected row in view, and
   the diagram is still 208 × 208.
10. `building-10-levels-only` and `building-11-grids-only`: the absent parts are absent
    (no empty diagram frame, no Plan buttons without levels). The base row's body has no
    hover style.
11. The Section planes header counts building cut planes: a box view (four planes) plus
    one user plane reads "5 / 32 cutting".
12. Composition: the §3.5.4 table as a state-level test, every cell.
13. The 220 ms tween does not run in the harness: the still after a click equals the
    still after a 500 ms wait (RGB diff).

### S4 — overlay

1. `overlay-1-plan`: plan view of `building_grid`. Every bubble is Ø 22 ± 1, stroke 1.25,
   Archivo Narrow 600 12 px, tangent to its line 10 px past the end. Bubbles at both ends.
   Grid lines are 1 px dashed 12 / 4.
2. `overlay-2-zoom`: the same view zoomed 4× in and out. Bubble and tag pixel sizes are
   unchanged.
3. `overlay-3-elevation`: elevation on C. Level lines are horizontal, 1 px `levelLine`;
   tags at the right end with ▽ 8 × 7, name 600, elevation `muted` "+12.00" form; crossing
   grids have top bubbles only.
4. `overlay-4-stress-elev`: `building_stress` elevation at full-height fit. No two
   visible labels overlap. Base and roof tags are present, and kept tags are ≥ 20 px
   apart.
5. `overlay-5-stress-plan`: 40 lines in plan. No two visible bubbles overlap, the first
   and last bubble of every family are present, and no bubble draws under a card's
   rect.
6. `overlay-6-rail`: the camera panned so that grid lines run under the right rail. No
   bubble pixel lies inside `#rail`'s rect + 8 px; bubbles slid inward along their lines.
7. `overlay-7-full-toggle`: no view, Show grid on. Grid lines at the base, the level rule on
   the box's screen-rightmost vertical edge with 8 px ticks. Toggle off: none of them.
8. `overlay-8-model-chrome`: a `data-still-chrome="model"` still of a story view still
   shows the tags.
9. Determinism: two captures of the same state are identical (RGB diff, the PIL RGBA trap
   avoided).
10. Light and dark stills of 1, 3 and 5: every label colour is its token's value in that
    theme.

## 6. Open questions

**All six defaults accepted by the maintainer, 2026-12-16 (ADR 0143 Amendment 2).**

1. **Grid-step keys.** D6 names `[` / `]`, but `]` already toggles the right rail
   (`ui/collapse.ts:100`). Rebinding the rail toggle breaks a shipped key. On a Spanish
   layout, `[` and `]` also need AltGr, which Windows reports as Ctrl+Alt (worth checking
   on the owner's keyboard). **Default: `,` / `.`** (unshifted on US, ES and LatAm
   layouts), with D6 amended by a dated note.
2. **Plan diagram and ladder side by side.** D6 lists the parts "top to bottom". Side by
   side saves about 210 px of rail height and keeps the reading order (left, then down).
   **Default: side by side**; stacking changes nothing else in this brief.
3. **Caps on building cuts** (ADR 0143 open question 3). **Default: off.** An elevation's
   near-face cap would fill every solid wall it crosses, a heavy poché over the frame. A
   user who wants it adds a user plane, which caps under "Contour on cut face".
4. **Camera tween.** **Default: 220 ms ease-out**, instant under reduced motion and in
   stills. A 90° turn from iso to an elevation without one loses the user's bearings. The
   ViewCube's instant snap stays as it is.
5. **Default slab depth t.** **Default: plan t = ¼ of the smaller adjacent story height;
   elevation t = ¼ of the spacing to the nearest parallel line of the same family, or 1 %
   of the model diagonal for a line with no parallel neighbour.** Both are editable in
   the nudge row.
6. **Renaming the Section planes controls** ("gizmo" → "edit", exclusive; "Show plane
   gizmos" → "Show traces"). **Default: rename.** Behind those labels the controls now do
   something else, and INV-5 (by analogy) names the user's concept.
