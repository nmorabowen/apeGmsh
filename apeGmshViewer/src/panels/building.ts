// The Building card (ADR 0143 D6, S3; design brief
// internal_docs/design_apegmshviewer_building_grid.md §3.5): above Section
// planes, shown only for a model with a `/building` registration. The header
// carries the where-you-are line, so a collapsed card still says where the
// view is; below it, for a plan or an elevation, the nudge row (Depth, Offset,
// Other side); then the plan diagram and the level ladder side by side
// (Amendment 2), and the grid lines by family.
//
// Every control dispatches the clip slice's building events
// (state/buildingView.ts composes them, §3.5.4); the card holds only what is
// the panel's own: the line under the pointer, the focused rows, the families
// the user folded and the filter text. The canvas side (the cut's marks and
// the camera) is renderer/buildingMarks.ts and renderer/buildingCamera.ts; the
// overlay "Show grid" turns on is S4's.
//
// The pure parts (the diagram's layout and hit test, the ladder's and the
// lists' rows) are exported plain data, tested in Node.

import { whereLine, type Box } from "../state/selectors.ts";
import type { State, Store } from "../state/store.ts";
import type { BuildingFamily, BuildingState, BuildingView } from "../state/types.ts";
import { byId, el, listen } from "../ui/dom.ts";

type Ready = Extract<BuildingState, { status: "ready" }>;
type Px = [number, number];

/** The diagram's side (CSS px, §3.5.2: it never grows with the count); its padding for the bubbles. */
export const DIAGRAM_PX = 208;
const DIAGRAM_PAD = 16;
/** A diagram bubble's radius; the spacing under which a family thins its bubbles (§3.5.2). */
const BUBBLE_R = 7;
const THIN_BELOW = 15;
/** Hit radii (§3.5.2): about a line, about a bubble's centre; two lines this close are a tie the later family wins. */
const HIT_LINE = 6;
const HIT_BUBBLE = 9;
const HIT_TIE = 1;
/** The lists show a filter box past this many grid lines, and fold every family but the selected one's (§3.5.2). */
export const FILTER_ABOVE = 20;

/** A signed elevation or offset, two decimals: "+12.00", "±0.00", "-4.25" (§3.4.3). */
export function signed(x: number): string {
  const r = Math.round(x * 100) / 100;
  if (r === 0) return "±0.00";
  return `${r > 0 ? "+" : "-"}${Math.abs(r).toFixed(2)}`;
}

/** A plan direction's angle from e1 (+x), in whole degrees folded to [0, 180). */
const angleOf = (dx: number, dy: number): number => {
  const a = (Math.atan2(dy, dx) * 180) / Math.PI;
  return Math.round(((a % 180) + 180) % 180) % 180;
};
const offAxes = (deg: number): boolean => deg !== 0 && deg !== 90;

// ---- the level ladder (§3.5.2 part 3) -----------------------------------------------

/** One ladder row, top level first. */
interface LadderRow {
  level: string;
  elevation: string;
  /** the story below this level (1-based): what the row's body chooses; null for the base row, whose body does nothing */
  story: number | null;
  /** the row body's tooltip: "Story 3: L2 → L3, h = 3.75" */
  title: string | null;
  /** `story`: the top of the selected story; `floor`: its bottom */
  mark: "story" | "floor" | null;
  /** the row's Plan button is on (the view is this level's plan) */
  planOn: boolean;
}

export function ladderRows(b: Ready, view: BuildingView | null): LadderRow[] {
  const lv = b.registration.levels;
  const rows = lv.map((l, k): LadderRow => {
    const story = k > 0 ? k : null;
    const st = story === null ? null : b.stories[story - 1]!;
    const h = st ? Math.round((st.top.elevation - st.bottom.elevation) * 100) / 100 : 0;
    return {
      level: l.name,
      elevation: signed(l.elevation),
      story,
      title: st ? `Story ${story}: ${st.bottom.name} → ${st.top.name}, h = ${h}` : null,
      mark: view?.story != null && view.story === k ? "story" : view?.story != null && view.story === k + 1 ? "floor" : null,
      planOn: view?.plan === l.name,
    };
  });
  return rows.reverse();
}

// ---- the grid lists (§3.5.2 part 4) ---------------------------------------------------

interface FamilyGroup {
  name: string;
  /** the lines the filter keeps (all without one) */
  count: number;
  /** a parallel family off the plan axes: "∠ 30°" beside its name */
  angle: string | null;
  rows: { name: string; detail: string; selected: boolean }[];
}

/** Whether every line of `f` runs one way (their directions within PARALLEL of each other). */
const PARALLEL = 1 - 1e-6;
function directionOf(p0: readonly number[], p1: readonly number[]): Px {
  const dx = p1[0]! - p0[0]!, dy = p1[1]! - p0[1]!;
  const m = Math.hypot(dx, dy);
  return [dx / m, dy / m];
}
function parallel(f: BuildingFamily): boolean {
  const d0 = directionOf(f.grids[0]!.p0, f.grids[0]!.p1);
  return f.grids.every((g) => {
    const d = directionOf(g.p0, g.p1);
    return Math.abs(d[0] * d0[0] + d[1] * d0[1]) >= PARALLEL;
  });
}

/**
 * The families in registration order, each with its rows: a parallel family's
 * rows give each line's offset from the family's first along the family
 * normal (`up × direction`), a family that is not parallel gives each line's
 * angle instead. `filter` keeps the names that contain it, case ignored.
 */
export function familyGroups(b: Ready, view: BuildingView | null, filter: string): FamilyGroup[] {
  const q = filter.trim().toLowerCase();
  return b.families.map((f) => {
    const par = parallel(f);
    const d0 = directionOf(f.grids[0]!.p0, f.grids[0]!.p1);
    const n: Px = [-d0[1], d0[0]];
    const o0 = n[0] * f.grids[0]!.p0[0] + n[1] * f.grids[0]!.p0[1];
    const deg = angleOf(d0[0], d0[1]);
    const rows = f.grids
      .filter((g) => !q || g.name.toLowerCase().includes(q))
      .map((g) => {
        const d = directionOf(g.p0, g.p1);
        const detail = par ? signed(n[0] * g.p0[0] + n[1] * g.p0[1] - o0) : `∠ ${angleOf(d[0], d[1])}°`;
        return { name: g.name, detail, selected: view?.grid === g.name };
      });
    return { name: f.name, count: rows.length, angle: par && offAxes(deg) ? `∠ ${deg}°` : null, rows };
  });
}

/** Whether a family is folded: the user's choice, else unfolded when the registration has at most FILTER_ABOVE lines, else only the selected line's family is open (§3.5.2). */
export function familyFolded(b: Ready, view: BuildingView | null, name: string, toggled: ReadonlySet<string>, count: number): boolean {
  if (count === 0) return true;
  const total = b.registration.grids.length;
  const fallback = total <= FILTER_ABOVE ? false : !b.families.some((f) => f.name === name && f.grids.some((g) => g.name === view?.grid));
  return toggled.has(name) ? !fallback : fallback;
}

// ---- the plan diagram (§3.5.2 part 2) -------------------------------------------------

interface DiagramLine {
  name: string;
  family: string;
  /** family index, line index within it */
  fi: number;
  li: number;
  a: Px;
  b: Px;
  /** the bubble's centre, at the family's chosen end, or null where the family thins it out */
  bubble: Px | null;
  /** the caption: "Grid S2 · 30°" (the angle only off the plan axes) */
  caption: string;
}

interface DiagramLayout {
  /** the model's plan rectangle, or null with no model box */
  rect: { x: number; y: number; w: number; h: number } | null;
  lines: DiagramLine[];
}

/**
 * The diagram (§3.5.2): the union of the grid segments and the model's plan
 * rectangle, padded for the bubbles, at one scale; e1 (+x) right and e2 (+y)
 * up, as the plan camera shows them. Each family's bubbles sit at the one end
 * whose outward direction points most left or up; a family whose lines are
 * under THIN_BELOW px apart keeps the first, the last, every k-th, the
 * hovered and the selected line's, and drops a k-th bubble that falls within
 * one diameter of a bubble it must keep (S3 review F4: O over M, 15 over 13).
 */
export function diagramLayout(b: Ready, box: Box | null, hovered: string | null, selected: string | null): DiagramLayout {
  const xs: number[] = [], ys: number[] = [];
  for (const g of b.registration.grids) xs.push(g.p0[0], g.p1[0]), ys.push(g.p0[1], g.p1[1]);
  if (box) xs.push(box.lo[0], box.hi[0]), ys.push(box.lo[1], box.hi[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const span = DIAGRAM_PX - 2 * DIAGRAM_PAD;
  const s = span / Math.max(x1 - x0, y1 - y0, 1e-9);
  const cx = DIAGRAM_PX / 2, cy = DIAGRAM_PX / 2, mx = (x0 + x1) / 2, my = (y0 + y1) / 2;
  const px = (x: number, y: number): Px => [cx + s * (x - mx), cy - s * (y - my)];
  const rect = box ? (() => {
    const [ax, ay] = px(box.lo[0], box.hi[1]);
    return { x: ax, y: ay, w: s * (box.hi[0] - box.lo[0]), h: s * (box.hi[1] - box.lo[1]) };
  })() : null;
  const lines: DiagramLine[] = [];
  b.families.forEach((f, fi) => {
    const first = f.grids[0]!;
    const a0 = px(first.p0[0], first.p0[1]), b0 = px(first.p1[0], first.p1[1]);
    const L = Math.hypot(b0[0] - a0[0], b0[1] - a0[1]) || 1;
    const o: Px = [(b0[0] - a0[0]) / L, (b0[1] - a0[1]) / L];
    // Outward at p1 is +o, at p0 -o; screen y runs down, so "left or up" scores -x - y.
    const atP1 = -o[0] - o[1] > o[0] + o[1];
    const ends = f.grids.map((g) => {
      const a = px(g.p0[0], g.p0[1]), bb = px(g.p1[0], g.p1[1]);
      const len = Math.hypot(bb[0] - a[0], bb[1] - a[1]) || 1;
      const u: Px = [(bb[0] - a[0]) / len, (bb[1] - a[1]) / len];
      const end = atP1 ? bb : a, out: Px = atP1 ? u : [-u[0], -u[1]];
      return { a, b: bb, bubble: [end[0] + BUBBLE_R * out[0], end[1] + BUBBLE_R * out[1]] as Px };
    });
    let gap = Infinity;
    for (let i = 1; i < ends.length; i++) gap = Math.min(gap, Math.hypot(ends[i]!.bubble[0] - ends[i - 1]!.bubble[0], ends[i]!.bubble[1] - ends[i - 1]!.bubble[1]));
    const k = gap < THIN_BELOW ? Math.ceil(THIN_BELOW / Math.max(gap, 1e-9)) : 1;
    const must = (li: number) => li === 0 || li === f.grids.length - 1 || f.grids[li]!.name === hovered || f.grids[li]!.name === selected;
    const kept = ends.filter((_, li) => must(li)).map((e) => e.bubble);
    const clear = (p: Px) => kept.every((q) => q === p || Math.hypot(q[0] - p[0], q[1] - p[1]) >= 2 * BUBBLE_R);
    f.grids.forEach((g, li) => {
      const e = ends[li]!;
      const keep = k === 1 || must(li) || (li % k === 0 && clear(e.bubble));
      const d = directionOf(g.p0, g.p1);
      const deg = angleOf(d[0], d[1]);
      lines.push({ name: g.name, family: f.name, fi, li, a: e.a, b: e.b, bubble: keep ? e.bubble : null, caption: `Grid ${g.name}${offAxes(deg) ? ` · ${deg}°` : ""}` });
    });
  });
  return { rect, lines };
}

/** The distance from `p` to the segment a-b, in px. */
function segmentDistance(p: Px, a: Px, b: Px): number {
  const dx = b[0] - a[0], dy = b[1] - a[1];
  const l2 = dx * dx + dy * dy;
  const t = l2 > 0 ? Math.min(1, Math.max(0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2)) : 0;
  return Math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy);
}

/**
 * The line a pointer at `p` (diagram px) picks (§3.5.2): the nearest by
 * perpendicular distance within HIT_LINE px, or one whose bubble centre is
 * within HIT_BUBBLE px; two within HIT_TIE px of each other go to the later
 * family. A crossing picks the nearer line, never the intersection.
 */
export function diagramHit(layout: DiagramLayout, p: Px): DiagramLine | null {
  let best: { line: DiagramLine; d: number } | null = null;
  for (const line of layout.lines) {
    const db = line.bubble ? Math.hypot(p[0] - line.bubble[0], p[1] - line.bubble[1]) : Infinity;
    const d = db <= HIT_BUBBLE ? 0 : segmentDistance(p, line.a, line.b);
    if (d > HIT_LINE) continue;
    if (!best || d < best.d - HIT_TIE || (Math.abs(d - best.d) <= HIT_TIE && line.fi > best.line.fi)) best = { line, d };
  }
  return best?.line ?? null;
}

// ---- the card -------------------------------------------------------------------------

/** What the card needs of the viewport. */
interface BuildingHost {
  /** the reference (undeformed) model's box: the diagram's plan rectangle; null with no mesh */
  box: () => Box | null;
  /** the grid line hovered in the card (a list row, a diagram line), or null: the canvas overlay highlights it too (ADR 0143 S4, §3.4.2) */
  hoverGrid: (name: string | null) => void;
}

const SVG = "http://www.w3.org/2000/svg";
const svg = <K extends keyof SVGElementTagNameMap>(tag: K, attrs: Record<string, string | number>): SVGElementTagNameMap[K] => {
  const e = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, String(v));
  return e;
};

/** What the card's structure depends on: it is rebuilt when this changes. */
function shapeOf(s: State, box: Box | null, folded: ReadonlySet<string>, filter: string): string {
  return JSON.stringify([s.building.status === "ready" ? s.building.registration : s.building.status, s.clip.view, s.clip.showGrid, s.clip.notice, box, [...folded], filter]);
}

export function mountBuilding(store: Store, host: BuildingHost): () => void {
  const panel = byId("building");
  let unlisten: (() => void)[] = [];
  /** The families whose fold the user flipped from its default (view state, not a model fact). */
  const toggled = new Set<string>();
  let filter = "";
  let hovered: string | null = null;
  /** The roving focus of each tab stop: a ladder row's level, a diagram line, a list row or family header. */
  let focusLevel: string | null = null;
  let focusLine: string | null = null;
  let focusRow: string | null = null;
  let last = "";
  /** Repaint the hover in place (the diagram's line and bubble, the caption, the lists' row): no rebuild, so focus stays. */
  let paintHover: () => void = () => {};

  const on = <K extends keyof HTMLElementEventMap>(t: HTMLElement, type: K, fn: (e: HTMLElementEventMap[K]) => void) => unlisten.push(listen(t, type, fn));
  const choose = (part: { kind: "story"; index: number } | { kind: "plan"; level: string } | { kind: "grid"; name: string }) => store.dispatch({ type: "chooseBuildingView", part });
  const setHover = (name: string | null) => {
    if (hovered === name) return;
    hovered = name;
    paintHover();
    host.hoverGrid(name);
  };

  const render = (s: State) => {
    const b = s.building;
    const box = s.mesh && b.status === "ready" ? host.box() : null;
    const shape = shapeOf(s, box, toggled, filter);
    if (shape === last) return;
    last = shape;
    const hadFocus = panel.contains(document.activeElement) ? (document.activeElement as HTMLElement).dataset["focusKey"] ?? null : null;
    for (const u of unlisten) u();
    unlisten = [];
    paintHover = () => {};
    panel.hidden = b.status !== "ready" || s.mesh === null;
    if (panel.hidden || b.status !== "ready") return panel.replaceChildren();
    const view = s.clip.view;

    // Part 1: the header and its where-you-are line (§3.5.2).
    const head = el("h3", undefined, "Building");
    const where = el("span", "building-where" + (view ? "" : " none"), whereLine(view, b));
    where.title = whereLine(view, b);
    head.append(where);
    if (view === null) {
      const grid = el("button", "legend-all building-show-grid" + (s.clip.showGrid ? " on" : ""), "Show grid");
      grid.title = "the grid lines, their bubbles and the level rule on the canvas with no building view (the overlay)";
      on(grid, "click", (e) => {
        e.stopPropagation();
        store.dispatch({ type: "setShowGrid", on: !store.get().clip.showGrid });
      });
      head.append(grid);
    } else {
      const x = el("button", "window-close building-clear", "✕");
      x.title = "back to the full model";
      // Never the card's collapse: the header's click toggles it (ui/collapse.ts).
      on(x, "click", (e) => {
        e.stopPropagation();
        store.dispatch({ type: "clearBuildingView" });
      });
      head.append(x);
    }
    panel.replaceChildren(head);
    if (s.clip.notice) panel.append(el("div", "planes-notice", s.clip.notice));

    // The nudge row: a plan or an elevation (and a box) only.
    if (view && view.depth !== null) panel.append(nudgeRow(view));

    // Part 2 and 3: the diagram and the ladder, side by side; a part with nothing to show is absent (§3.5.3).
    const band = el("div", "building-band");
    const hasGrids = b.registration.grids.length > 0, hasLevels = b.registration.levels.length > 0;
    if (hasGrids) band.append(diagram(b, box, view));
    if (hasLevels) band.append(ladder(b, view, !hasGrids));
    panel.append(band);

    // Part 4: the grid lists.
    if (hasGrids) panel.append(lists(b, view));
    // The selected rows in view: a story's floor bar first, then its top (both, when the ladder is tall enough), or a plan's row.
    for (const r of panel.querySelectorAll<HTMLElement>(".building-ladder .floor, .building-ladder .selected, .building-ladder .plan-on")) r.scrollIntoView?.({ block: "nearest" });
    if (hadFocus) panel.querySelector<HTMLElement>(`[data-focus-key="${CSS.escape(hadFocus)}"]`)?.focus();
  };

  const nudgeRow = (view: BuildingView): HTMLElement => {
    const row = el("div", "building-nudge");
    const field = (label: string, value: number, title: string, send: (v: number) => void) => {
      const f = el("input", "plane-number");
      f.value = String(Number(value.toPrecision(6)));
      f.title = title;
      on(f, "change", () => send(Number(f.value.trim() || NaN)));
      row.append(el("span", "planes-label", label), f);
    };
    field("Depth ±", view.depth!, "the slab's half-thickness about its plane", (depth) => store.dispatch({ type: "setBuildingDepth", depth }));
    field("Offset", view.offset, "the slab's centre moved along its normal", (offset) => store.dispatch({ type: "setBuildingOffset", offset }));
    if (view.grid !== null) {
      const other = el("button", "legend-all building-other" + (view.otherSide ? " on" : ""), "Other side");
      other.title = "look at the elevation from the grid line's other side";
      on(other, "click", () => store.dispatch({ type: "setBuildingOtherSide", on: !view.otherSide }));
      row.append(other);
    }
    return row;
  };

  const diagram = (b: Ready, box: Box | null, view: BuildingView | null): HTMLElement => {
    const wrap = el("div", "building-plan");
    wrap.tabIndex = 0;
    wrap.dataset["focusKey"] = "diagram";
    wrap.setAttribute("role", "group");
    wrap.setAttribute("aria-label", "plan of the grid lines");
    const root = svg("svg", { width: DIAGRAM_PX, height: DIAGRAM_PX, viewBox: `0 0 ${DIAGRAM_PX} ${DIAGRAM_PX}` });
    const caption = el("div", "building-caption");
    wrap.append(root, caption);
    const selected = view?.grid ?? null;
    const draw = () => {
      const layout = diagramLayout(b, box, hovered ?? focusLine, selected);
      root.replaceChildren();
      if (layout.rect) root.append(svg("rect", { class: "bp-model", x: layout.rect.x, y: layout.rect.y, width: layout.rect.w, height: layout.rect.h }));
      // The selected line last, over the others.
      const order = [...layout.lines].sort((p, q) => Number(p.name === selected) - Number(q.name === selected));
      for (const l of order) {
        const cls = l.name === selected ? " selected" : l.name === (hovered ?? focusLine) ? " hot" : "";
        root.append(svg("line", { class: "bp-line" + cls, x1: l.a[0], y1: l.a[1], x2: l.b[0], y2: l.b[1] }));
        if (l.name === selected) {
          // The look direction at each end (§3.5.2, §3.3): a 6 px triangle pointing the way the camera looks.
          // The camera stands on the -n side of n = up × (p1 - p0) and looks along +n (Other side: along -n);
          // with the diagram's y down, +n on screen is (dy, -dx) / L of the drawn segment.
          const dx = l.b[0] - l.a[0], dy = l.b[1] - l.a[1], L = Math.hypot(dx, dy) || 1;
          const side = view?.otherSide ? -1 : 1;
          const nx = (dy / L) * side, ny = (-dx / L) * side;
          for (const e of [l.a, l.b]) {
            const tip: Px = [e[0] + 6 * nx, e[1] + 6 * ny];
            root.append(svg("polygon", { class: "bp-look", points: `${e[0] + 3 * (dx / L)},${e[1] + 3 * (dy / L)} ${e[0] - 3 * (dx / L)},${e[1] - 3 * (dy / L)} ${tip[0]},${tip[1]}` }));
          }
        }
        if (l.bubble) {
          root.append(svg("circle", { class: "bp-bubble" + cls, cx: l.bubble[0], cy: l.bubble[1], r: BUBBLE_R }));
          const t = svg("text", { class: "bp-name" + cls, x: l.bubble[0], y: l.bubble[1] });
          t.textContent = l.name;
          root.append(t);
        }
      }
      const hot = layout.lines.find((l) => l.name === (hovered ?? focusLine));
      caption.textContent = hot ? hot.caption : "";
    };
    draw();
    const prevPaint = paintHover;
    paintHover = () => {
      prevPaint();
      draw();
    };
    const at = (e: MouseEvent): DiagramLine | null => {
      const r = root.getBoundingClientRect();
      return diagramHit(diagramLayout(b, box, hovered, selected), [e.clientX - r.left, e.clientY - r.top]);
    };
    on(wrap, "pointermove", (e) => {
      const l = at(e);
      wrap.style.cursor = l ? "pointer" : "default";
      setHover(l?.name ?? null);
    });
    on(wrap, "pointerleave", () => setHover(null));
    on(wrap, "click", (e) => {
      const l = at(e);
      if (l) choose({ kind: "grid", name: l.name });
    });
    // §3.5.6: ← / → between the lines of a family, ↑ / ↓ between families; Enter the elevation.
    on(wrap, "keydown", (e) => {
      const fams = b.families;
      let fi = fams.findIndex((f) => f.grids.some((g) => g.name === focusLine));
      let li = fi < 0 ? -1 : fams[fi]!.grids.findIndex((g) => g.name === focusLine);
      if (e.key === "Enter" && focusLine) {
        e.preventDefault();
        choose({ kind: "grid", name: focusLine });
        return;
      }
      if (!["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(e.key)) return;
      e.preventDefault();
      if (fi < 0) [fi, li] = [0, 0];
      else if (e.key === "ArrowRight") li = Math.min(li + 1, fams[fi]!.grids.length - 1);
      else if (e.key === "ArrowLeft") li = Math.max(li - 1, 0);
      else {
        fi = Math.min(Math.max(fi + (e.key === "ArrowDown" ? 1 : -1), 0), fams.length - 1);
        li = Math.min(li, fams[fi]!.grids.length - 1);
      }
      focusLine = fams[fi]!.grids[li]!.name;
      paintHover();
    });
    on(wrap, "blur", () => {
      focusLine = null;
      paintHover();
    });
    return wrap;
  };

  const ladder = (b: Ready, view: BuildingView | null, full: boolean): HTMLElement => {
    const box = el("div", "building-ladder" + (full ? " full" : ""));
    box.setAttribute("role", "listbox");
    box.setAttribute("aria-label", "levels");
    const rows = ladderRows(b, view);
    if (focusLevel === null || !rows.some((r) => r.level === focusLevel)) focusLevel = rows.find((r) => r.mark === "story" || r.planOn)?.level ?? rows[0]?.level ?? null;
    const items: HTMLElement[] = [];
    for (const r of rows) {
      const row = el("div", "ladder-row" + (r.story === null ? " base" : "") + (r.mark === "story" ? " selected" : r.mark === "floor" ? " floor" : "") + (r.planOn ? " plan-on" : ""));
      row.setAttribute("role", "option");
      row.tabIndex = r.level === focusLevel ? 0 : -1;
      row.dataset["focusKey"] = `level:${r.level}`;
      if (r.title) row.title = r.title;
      row.append(el("span", "ladder-name", r.level), el("span", "ladder-elev", r.elevation));
      {
        const plan = el("button", "ladder-plan" + (r.planOn ? " on" : ""), "Plan");
        plan.tabIndex = -1;
        plan.title = `the plan at ${r.level}`;
        on(plan, "click", (e) => {
          e.stopPropagation();
          choose({ kind: "plan", level: r.level });
        });
        row.append(plan);
      }
      if (r.story !== null) {
        const index = r.story;
        on(row, "click", () => choose({ kind: "story", index }));
      }
      on(row, "focus", () => {
        focusLevel = r.level;
        for (const x of items) x.tabIndex = x === row ? 0 : -1;
      });
      // §3.5.6: ↑ / ↓ between rows; Enter or Space the story; P the plan.
      on(row, "keydown", (e) => {
        const i = items.indexOf(row);
        if (e.key === "ArrowDown" || e.key === "ArrowUp") {
          e.preventDefault();
          items[Math.min(Math.max(i + (e.key === "ArrowDown" ? 1 : -1), 0), items.length - 1)]?.focus();
        } else if ((e.key === "Enter" || e.key === " ") && r.story !== null) {
          e.preventDefault();
          choose({ kind: "story", index: r.story });
        } else if (e.key === "p" || e.key === "P") {
          e.preventDefault();
          choose({ kind: "plan", level: r.level });
        }
      });
      items.push(row);
      box.append(row);
    }
    return box;
  };

  const lists = (b: Ready, view: BuildingView | null): HTMLElement => {
    const wrap = el("div", "building-lists");
    const head = el("div", "window-section building-lists-head", "Grid lines");
    wrap.append(head);
    if (b.registration.grids.length > FILTER_ABOVE) {
      const f = el("input", "building-filter");
      f.placeholder = "Filter grid lines";
      f.value = filter;
      f.dataset["focusKey"] = "filter";
      on(f, "input", () => {
        filter = f.value;
        render(store.get());
      });
      head.append(f);
    }
    const body = el("div", "building-list-body");
    const items: HTMLElement[] = [];
    const rowEls = new Map<string, HTMLElement>();
    for (const g of familyGroups(b, view, filter)) {
      const folded = familyFolded(b, view, g.name, toggled, g.count);
      const fh = el("div", "family-head");
      fh.dataset["focusKey"] = `family:${g.name}`;
      fh.append(el("span", "family-name", `${folded ? "▸" : "▾"} ${g.name} · ${g.count}`));
      if (g.angle) fh.append(el("span", "family-angle", g.angle));
      const flip = () => {
        if (g.count === 0) return;
        if (toggled.has(g.name)) toggled.delete(g.name);
        else toggled.add(g.name);
        render(store.get());
      };
      on(fh, "click", flip);
      items.push(fh);
      body.append(fh);
      on(fh, "keydown", (e) => {
        if ((e.key === "ArrowLeft" && !folded) || (e.key === "ArrowRight" && folded)) {
          e.preventDefault();
          flip();
        }
      });
      if (folded) continue;
      for (const r of g.rows) {
        const row = el("div", "grid-row" + (r.selected ? " selected" : ""));
        row.dataset["focusKey"] = `grid:${r.name}`;
        row.append(el("span", "mini-bubble" + (r.name.length > 3 ? " pill" : ""), r.name), el("span", "grid-detail", r.detail));
        on(row, "click", () => choose({ kind: "grid", name: r.name }));
        on(row, "pointerenter", () => setHover(r.name));
        on(row, "pointerleave", () => setHover(null));
        on(row, "keydown", (e) => {
          if (e.key === "Enter") {
            e.preventDefault();
            choose({ kind: "grid", name: r.name });
          }
        });
        rowEls.set(r.name, row);
        items.push(row);
        body.append(row);
      }
    }
    // One tab stop with a roving tabindex (§3.5.6): the focused item, else the selected row, else the first.
    const key = focusRow ?? (view?.grid ? `grid:${view.grid}` : null);
    const stop = items.find((x) => x.dataset["focusKey"] === key) ?? items[0];
    for (const x of items) {
      x.tabIndex = x === stop ? 0 : -1;
      on(x, "focus", () => {
        focusRow = x.dataset["focusKey"] ?? null;
        for (const y of items) y.tabIndex = y === x ? 0 : -1;
      });
      on(x, "keydown", (e) => {
        if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
        e.preventDefault();
        const i = items.indexOf(x);
        items[Math.min(Math.max(i + (e.key === "ArrowDown" ? 1 : -1), 0), items.length - 1)]?.focus();
      });
    }
    const prevPaint = paintHover;
    paintHover = () => {
      prevPaint();
      for (const [name, row] of rowEls) row.classList.toggle("hot", name === hovered);
    };
    wrap.append(body);
    return wrap;
  };

  const unsubscribe = store.subscribe((s) => render(s));
  render(store.get());
  return () => {
    unsubscribe();
    for (const u of unlisten) u();
  };
}
