// The capture harness: the building overlay stills of ADR 0143 S4 (the
// design brief's §5 "S4 — overlay").

import { OVERLAY, overlayGeometry, worldPerPx, type BubbleLayout, type OverlayLayout } from "../buildingOverlay.ts";
import { chromeRects, type Rect } from "../gizmo.ts";
import * as THREE from "three";
import type { CameraPose } from "../../state/types.ts";
import { themeTokens } from "../../theme/tokens.ts";
import { painted, until, type HarnessContext } from "./context.ts";

/** The brief's still size (§5): 1600 × 1000 at DPR 1. */
const STILL: [number, number] = [1600, 1000];

/**
 * `pose` zoomed by `keep` about the world point `at` (the target when null), which keeps its pixel: the eye and the target move
 * toward `at`, and the eye's distance to the target scales by `keep` (an orthographic pose's distance is its frustum).
 */
const zoomed = (pose: CameraPose, keep: number, at: readonly number[] | null = null): CameraPose => {
  const p = at ?? pose.target;
  const target = [0, 1, 2].map((i) => p[i]! + keep * (pose.target[i]! - p[i]!));
  const eye = [0, 1, 2].map((i) => target[i]! + keep * (pose.eye[i]! - pose.target[i]!));
  return { ...pose, eye: eye as unknown as CameraPose["eye"], target: target as unknown as CameraPose["target"] };
};

const overlaps = (a: Rect, b: Rect) => a.left < b.right && a.right > b.left && a.top < b.bottom && a.bottom > b.top;
const bubbleRect = (b: BubbleLayout): Rect => ({ left: b.c[0] - b.w / 2, right: b.c[0] + b.w / 2, top: b.c[1] - OVERLAY.bubbleR, bottom: b.c[1] + OVERLAY.bubbleR });

/**
 * The S4 stills, by a fixed rule, at 1600 × 1000, the light ones `.light`.
 * A model with no registration gets none, and the step checks the overlay
 * draws nothing. On a model with grid line C and level L2
 * (fixtures/building_grid.h5): plan L2 (`overlay-1-plan`, both themes), the
 * same zoomed 4× in and out (`overlay-2-zoom-in`, `overlay-2-zoom-out`), the
 * elevation on C (`overlay-3-elevation`, both themes) and it zoomed
 * (`overlay-2-elev-zoom-in`, `-out`), plan L2 panned under the right rail
 * (`overlay-6-rail`), no view with Show grid on and off
 * (`overlay-7-full-toggle`, `overlay-7-full-toggle-off`), story 3 in a
 * `data-still-chrome="model"` still (`overlay-8-model-chrome`), and plan L2
 * twice (`overlay-9-determinism-a`, `-b`). On a model with more than 40
 * levels (building_stress): the elevation on C at its full-height fit
 * (`overlay-4-stress-elev`) and plan L30 (`overlay-5-stress-plan`, both
 * themes). Each step checks what it can read (the layout, the SVG's
 * colours, the chrome's rects) and throws on a miss; each still's layout is
 * logged (`S4-LAYOUT <name> <json>`) for the pixel measurements.
 */
export async function captureOverlay(ctx: HarnessContext, settle: (ms?: number) => Promise<unknown>) {
  const { store, viewport, bridge } = ctx;
  const s0 = store.get();
  if (!s0.mesh) return;
  const fail = (what: string): never => {
    throw new Error(`capture (overlay): ${what}`);
  };
  const layer = document.getElementById("building-overlay");
  if (!layer) fail("#building-overlay is not in the viewport");
  if (s0.building.status !== "ready") {
    // D1: without a registration nothing is drawn, and the layer is not displayed.
    viewport.renderNow();
    if (viewport.building.overlay.shown || viewport.building.overlay.last || layer!.style.display !== "none") fail("a model without /building draws the overlay");
    return;
  }
  if (typeof bridge.captureResize === "function") {
    await bridge.captureResize(STILL[0], STILL[1]);
    await until(`overlay: the capture window to take ${STILL.join("x")}`, () => window.innerWidth === STILL[0] && window.innerHeight === STILL[1], 5000);
  }
  const reg = s0.building.registration;
  const pxPerWorld = () => 1 / worldPerPx(viewport.camera, viewport.gizmoView().height, viewport.nav.target);
  const lay = (): OverlayLayout => viewport.building.overlay.last ?? fail("the overlay drew nothing");
  const still = async (name: string, theme: "dark" | "light") => {
    await settle(250);
    viewport.renderNow();
    await painted();
    await painted();
    const L = lay();
    checkColours(name, theme);
    const canvas = viewport.renderer.domElement.getBoundingClientRect();
    const rail = document.getElementById("rail")?.getBoundingClientRect();
    console.info(`S4-LAYOUT ${name}${theme === "light" ? ".light" : ""} ${JSON.stringify({ bubbles: L.bubbles, tags: L.tags, ticks: L.ticks, missing: L.missing, canvas: [canvas.left, canvas.top], rail: rail ? [rail.left, rail.top, rail.right, rail.bottom] : null, chrome: document.body.dataset["stillChrome"] ?? null })}`);
    await bridge.captureStill(name + (theme === "light" ? ".light" : ""));
    return L;
  };
  /** Criterion 10: every label's colour is its token's value in the theme shown. */
  const checkColours = (name: string, theme: "dark" | "light") => {
    const t = themeTokens(theme);
    for (const r of layer!.querySelectorAll<SVGRectElement>("rect.overlay-bubble")) {
      const want = r.classList.contains("selected") ? t.bubbleSelected : t.bubbleInk;
      if (r.getAttribute("stroke") !== want || r.getAttribute("fill") !== t.bubbleFill) fail(`${name}: bubble ${r.dataset["name"]} is ${r.getAttribute("stroke")} on ${r.getAttribute("fill")}`);
    }
    for (const r of layer!.querySelectorAll<SVGRectElement>("rect.overlay-tag")) {
      if (r.getAttribute("fill") !== t.bubbleFill || r.getAttribute("stroke") !== t.line) fail(`${name}: tag ${r.dataset["name"]} is ${r.getAttribute("stroke")} on ${r.getAttribute("fill")}`);
    }
  };
  /** No two visible labels overlap. */
  const noOverlap = (name: string, L: OverlayLayout) => {
    const rects = [...L.bubbles.map(bubbleRect), ...L.tags.map((t) => t.pill)];
    for (let i = 0; i < rects.length; i++) for (let j = i + 1; j < rects.length; j++) if (overlaps(rects[i]!, rects[j]!)) fail(`${name}: labels ${i} and ${j} overlap`);
  };
  /** No bubble under a card (the chrome's rects, 8 px clearance). */
  const clearOfChrome = (name: string, L: OverlayLayout) => {
    const view = viewport.gizmoView();
    for (const c of chromeRects(document, view)) {
      const grown = { left: c.left - 8, top: c.top - 8, right: c.right + 8, bottom: c.bottom + 8 };
      for (const b of L.bubbles) if (overlaps(bubbleRect(b), grown)) fail(`${name}: bubble ${b.name} under the chrome at ${JSON.stringify(c)}`);
    }
  };
  /**
   * Criterion 1, read off the page: each drawn bubble's box is 22 × 22 (a pill 22 high), its label Archivo Narrow 600 12 px, and its
   * centre 10 + 11 px past its line's projected end (fewer when it slid inward, never more). Returns how many sit tangent and how many slid.
   */
  const bubblesSized = (name: string, L: OverlayLayout) => {
    const rects = [...layer!.querySelectorAll<SVGRectElement>("rect.overlay-bubble")];
    if (!rects.length || rects.length !== L.bubbles.length) fail(`${name}: ${rects.length} bubbles drawn for ${L.bubbles.length} laid out`);
    for (const r of rects) {
      const box = r.getBoundingClientRect();
      const sw = Number(r.getAttribute("stroke-width"));
      // The client box is the geometry's (the stroke not included): Ø 22 is it grown by the stroke.
      const w = box.width + sw, h = box.height + sw;
      if (Math.abs(h - 22) > 1e-3 || ((r.dataset["name"] ?? "").length <= OVERLAY.circleChars && Math.abs(w - 22) > 1e-3)) fail(`${name}: bubble ${r.dataset["name"]} is ${w} x ${h}`);
      if (sw !== OVERLAY.bubbleStroke && sw !== OVERLAY.bubbleStrokeHot) fail(`${name}: bubble stroke ${sw}`);
    }
    for (const t of layer!.querySelectorAll<SVGTextElement>("text")) {
      const cs = getComputedStyle(t);
      if (!cs.fontFamily.includes("Archivo Narrow") || cs.fontSize !== "12px" || !["400", "600", "700"].includes(cs.fontWeight)) fail(`${name}: a label in ${cs.fontWeight} ${cs.fontSize} ${cs.fontFamily}`);
    }
    const s = store.get();
    if (s.building.status !== "ready") return { tangent: 0, slid: 0 };
    const g = overlayGeometry(s.clip.view, s.clip.showGrid, s.building, viewport.sliderBox()!)!;
    const v = new THREE.Vector3();
    const { width, height } = viewport.gizmoView();
    const px = (p: readonly number[]): [number, number] => (v.set(p[0]!, p[1]!, p[2]!).project(viewport.camera), [((v.x + 1) / 2) * width, ((1 - v.y) / 2) * height]);
    let tangent = 0, slid = 0;
    for (const b of L.bubbles) {
      if (b.leader || b.name.length > OVERLAY.circleChars) continue;
      const [line, end] = [g.grids.find((x) => x.name === b.name)!, b.key.endsWith(":0") ? 0 : 1];
      // The signed distance past the end, along the line's outward direction on screen (a bubble that slid far goes negative).
      const [E, O] = end ? [px(line.b), px(line.a)] : [px(line.a), px(line.b)];
      const m = Math.hypot(E[0] - O[0], E[1] - O[1]) || 1;
      const d = ((b.c[0] - E[0]) * (E[0] - O[0]) + (b.c[1] - E[1]) * (E[1] - O[1])) / m;
      const off = Math.abs((b.c[0] - E[0]) * (E[1] - O[1]) - (b.c[1] - E[1]) * (E[0] - O[0])) / m;
      if (d > OVERLAY.overshoot + OVERLAY.bubbleR + 1 || off > 1) fail(`${name}: bubble ${b.key} is ${d} px past its line's end, ${off} px off it`);
      if (d >= OVERLAY.overshoot + OVERLAY.bubbleR - 1) tangent++;
      else slid++;
    }
    console.info(`S4-TANGENT ${name} ${tangent} ${slid}`);
    return { tangent, slid };
  };
  /** The maintainer's ruling on #3396: every level line of an elevation starts 24 px left of the leftmost crossing grid line. */
  const levelStart = (name: string, L: OverlayLayout) => {
    const v = new THREE.Vector3();
    const { width } = viewport.gizmoView();
    const x = (p: readonly number[]) => (v.set(p[0]!, p[1]!, p[2]!).project(viewport.camera), ((v.x + 1) / 2) * width);
    const grids = [...L.grid, ...L.hot];
    if (!grids.length || !L.level.length) fail(`${name}: ${grids.length} crossing lines and ${L.level.length} level lines`);
    const gx = Math.min(...grids.flatMap(([a, b]) => [x(a), x(b)]));
    const past = L.level.map(([a, b]) => gx - Math.min(x(a), x(b)));
    console.info(`S4-LEVEL-LEFT ${name} ${Math.min(...past).toFixed(3)} ${Math.max(...past).toFixed(3)} ${past.length}`);
    for (const d of past) if (Math.abs(d - OVERLAY.levelPastGrid) > 0.5) fail(`${name}: a level line starts ${d} px left of the leftmost crossing grid line, not ${OVERLAY.levelPastGrid}`);
  };
  const choose = (part: { kind: "story"; index: number } | { kind: "plan"; level: string } | { kind: "grid"; name: string }) => store.dispatch({ type: "chooseBuildingView", part });
  const reset = () => {
    store.dispatch({ type: "clearBuildingView" });
    store.dispatch({ type: "setShowGrid", on: false });
    store.dispatch({ type: "setCamera", to: ctx.baseline?.camera ?? "home" });
  };

  if (reg.levels.length > 40) {
    // building_stress: 60 levels, 40 lines.
    store.dispatch({ type: "setTheme", theme: "dark" });
    reset();
    choose({ kind: "grid", name: "C" });
    const e = await still("overlay-4-stress-elev", "dark");
    noOverlap("overlay-4", e);
    levelStart("overlay-4", e);
    const tags = e.tags.map((t) => t.name);
    if (!tags.includes(reg.levels[0]!.name) || !tags.includes(reg.levels.at(-1)!.name)) fail(`overlay-4: base or roof tag missing (${tags.join(", ")})`);
    const ys = e.tags.map((t) => t.at[1]).sort((a, b) => a - b);
    for (let i = 1; i < ys.length; i++) if (ys[i]! - ys[i - 1]! < 20 - 1e-6) fail(`overlay-4: kept tags ${ys[i]! - ys[i - 1]!} px apart`);
    for (const theme of ["dark", "light"] as const) {
      store.dispatch({ type: "setTheme", theme });
      reset();
      choose({ kind: "plan", level: "L30" });
      const p = await still("overlay-5-stress-plan", theme);
      noOverlap("overlay-5", p);
      clearOfChrome("overlay-5", p);
      bubblesSized("overlay-5", p);
      const families = [...new Set(reg.grids.map((g) => g.family))];
      for (const f of families) {
        const lines = reg.grids.filter((g) => g.family === f);
        for (const g of [lines[0]!, lines.at(-1)!]) if (!p.bubbles.some((b) => b.name === g.name)) fail(`overlay-5: family ${f}'s end line ${g.name} has no bubble`);
      }
    }
    reset();
    store.dispatch({ type: "setTheme", theme: "dark" });
    return;
  }
  if (!reg.grids.some((g) => g.name === "C") || !reg.levels.some((l) => l.name === "L2") || s0.building.stories.length < 3) return;

  for (const theme of ["dark", "light"] as const) {
    store.dispatch({ type: "setTheme", theme });
    reset();
    // Criterion 1: plan L2, bubbles at both ends of every line.
    choose({ kind: "plan", level: "L2" });
    const plan = await still("overlay-1-plan", theme);
    // The plan keeps 40 px of room past the slab's box (buildingCamera.ts PLAN_LABEL_ROOM): every bubble drawn is tangent, none slid.
    const sized = bubblesSized("overlay-1", plan);
    if (sized.slid !== 0 || sized.tangent < 1) fail(`overlay-1: ${sized.slid} bubbles slid and ${sized.tangent} are tangent; the plan's framing leaves room for all to be tangent`);
    noOverlap("overlay-1", plan);
    // Both ends of every line, except an end that collides where the step-out cannot clear it either (§3.4.4 rule 3);
    // and every family's first and last line keeps at least one bubble.
    const why = new Map(plan.missing.map((m) => [m.key, m.why]));
    for (const g of reg.grids) {
      for (const end of [0, 1]) {
        const key = `b:${g.name}:${end}`;
        if (!plan.bubbles.some((b) => b.key === key) && why.get(key) !== "collision") fail(`overlay-1: line ${g.name} has no bubble at end ${end} (${why.get(key) ?? "never laid out"})`);
      }
    }
    for (const f of new Set(reg.grids.map((g) => g.family))) {
      const of = reg.grids.filter((g) => g.family === f);
      for (const g of [of[0]!, of.at(-1)!]) if (!plan.bubbles.some((b) => b.name === g.name)) fail(`overlay-1: family ${f}'s end line ${g.name} has no bubble`);
    }
    if (theme === "dark") {
      // Criterion 2: zoomed 4× in and out, the same pixel sizes (and the view did zoom: its px per world unit 4× and ¼).
      const scale0 = pxPerWorld();
      const pose = store.get().camera.pose!;
      // In about the grid's corner beyond A and 1 (so line ends stay on the canvas), out about the centre.
      const g0 = reg.grids[0]!, z0 = pose.target[2];
      const corner = [g0.p0[0], Math.min(...reg.grids.map((g) => Math.min(g.p0[1], g.p1[1]))), z0];
      for (const [name, keep, at] of [["overlay-2-zoom-in", 0.25, corner], ["overlay-2-zoom-out", 4, null]] as const) {
        store.dispatch({ type: "setCamera", to: zoomed(pose, keep, at) });
        const z = await still(name, theme);
        bubblesSized(name, z);
        if (Math.abs(pxPerWorld() / scale0 - 1 / keep) > 1e-6) fail(`${name}: the view did not zoom ${1 / keep}x`);
        store.dispatch({ type: "setCamera", to: pose });
        viewport.renderNow();
      }
      // Criterion 9: two captures of the same state.
      await still("overlay-9-determinism-a", theme);
      await still("overlay-9-determinism-b", theme);
      // Criterion 6: panned so the lines run under the right rail; the bubbles slide inward, clear of it. The pan puts the
      // plan's rightmost bubble 24 px past the rail's 8 px clearance (it depends on the plan's framing, so it is read here).
      const gv = viewport.gizmoView(), canvasLeft = viewport.renderer.domElement.getBoundingClientRect().left, railLeft = document.getElementById("rail")!.getBoundingClientRect().left;
      const rightmost = Math.max(...plan.bubbles.map((b) => canvasLeft + b.c[0] + b.w / 2));
      const shift = (railLeft - 8 - rightmost + 24) * worldPerPx(viewport.camera, gv.height, viewport.nav.target);
      store.dispatch({ type: "setCamera", to: { eye: [pose.eye[0] - shift, pose.eye[1], pose.eye[2]], target: [pose.target[0] - shift, pose.target[1], pose.target[2]], up: pose.up } });
      const rail = await still("overlay-6-rail", theme);
      clearOfChrome("overlay-6", rail);
      // Read off the page: no drawn bubble's box (its stroke included) reaches #rail's rect grown 8 px.
      const r = document.getElementById("rail")!.getBoundingClientRect();
      for (const el of layer!.querySelectorAll<SVGRectElement>("rect.overlay-bubble")) {
        const b = el.getBoundingClientRect(), sw = Number(el.getAttribute("stroke-width")) / 2;
        for (const c of document.getElementById("rail")!.children) {
          const k = c.getBoundingClientRect();
          // 0.01 px: the rect is written to two decimals (drawLabels), so an edge exactly 8 px away reads 8.005 off.
        const e = 0.01;
        if (!(c as HTMLElement).hidden && k.width > 0 && b.right + sw > k.left - 8 + e && b.left - sw < k.right + 8 - e && b.bottom + sw > k.top - 8 + e && b.top - sw < k.bottom + 8 - e) fail(`overlay-6: bubble ${el.dataset["name"]} within 8 px of the rail card at ${k.left}`);
        }
      }
      const { slid } = bubblesSized("overlay-6", rail);
      if (slid < 1) fail("overlay-6: no bubble slid inward off the rail");
      if (r.width <= 0) fail("overlay-6: the rail is not shown");
      store.dispatch({ type: "setCamera", to: pose });
    }
    // Criterion 3: the elevation on C: horizontal level lines with tags at the right end; crossing lines with top bubbles only.
    reset();
    choose({ kind: "grid", name: "C" });
    const elev = await still("overlay-3-elevation", theme);
    noOverlap("overlay-3", elev);
    levelStart(`overlay-3${theme === "light" ? ".light" : ""}`, elev);
    if (elev.bubbles.some((b) => b.key.endsWith(":0"))) fail("overlay-3: a crossing line has a bottom bubble");
    if (!elev.tags.length) fail("overlay-3: no level tag");
    for (const t of elev.tags) if (!/^(\+|-)\d+\.\d\d$|^±0\.00$/.test(t.elevation)) fail(`overlay-3: tag ${t.name} reads ${t.elevation}`);
    if (theme === "dark") {
      const pose = store.get().camera.pose!;
      // In about the middle level's right end (the tags' column stays on the canvas), out about the centre.
      const st = store.get();
      const eg = st.building.status === "ready" ? overlayGeometry(st.clip.view, false, st.building, viewport.sliderBox()!) : null;
      const mid = eg?.levels.kind === "lines" ? eg.levels.lines[Math.floor(eg.levels.lines.length / 2)]!.b : null;
      for (const [name, keep, at] of [["overlay-2-elev-zoom-in", 0.25, mid], ["overlay-2-elev-zoom-out", 4, null]] as const) {
        store.dispatch({ type: "setCamera", to: zoomed(pose, keep, at) });
        const z = await still(name, theme);
        if (!z.tags.length) fail(`${name}: no tag`);
        store.dispatch({ type: "setCamera", to: pose });
        viewport.renderNow();
      }
      // Criterion 7: no view, Show grid on: the lines at the base and the level rule; off: nothing.
      reset();
      await settle(250);
      viewport.renderNow();
      await painted();
      await bridge.captureStill("overlay-7-full-before");
      // The same state once more: the renderer's own noise floor, which the toggle-off still is read against.
      await settle(250);
      viewport.renderNow();
      await painted();
      await bridge.captureStill("overlay-7-full-before-again");
      store.dispatch({ type: "setShowGrid", on: true });
      const full = await still("overlay-7-full-toggle", theme);
      if (full.ticks.length !== reg.levels.length || full.level.length !== 1) fail(`overlay-7: ${full.ticks.length} ticks and ${full.level.length} rule segments`);
      // The rule stands on the box's vertical edge that projects furthest to screen-right.
      const box = viewport.sliderBox()!, cam = viewport.camera, { width } = viewport.gizmoView();
      const zMid = (reg.levels[0]!.elevation + reg.levels.at(-1)!.elevation) / 2;
      const xs = [box.lo[0], box.hi[0]].flatMap((x) => [box.lo[1], box.hi[1]].map((y) => ({ x, y, px: ((new THREE.Vector3(x, y, zMid).project(cam).x + 1) / 2) * width })));
      const right = xs.reduce((a, b) => (b.px > a.px ? b : a));
      if (full.level[0]![0][0] !== right.x || full.level[0]![0][1] !== right.y) fail(`overlay-7: the rule stands at ${full.level[0]![0]}, not the screen-rightmost edge ${right.x}, ${right.y}`);
      for (const [a, b] of full.ticks) if (Math.abs(b[0] - a[0] - OVERLAY.ruleTick) > 1e-6 || b[1] !== a[1]) fail("overlay-7: a tick is not 8 px to the right");
      store.dispatch({ type: "setShowGrid", on: false });
      await settle(250);
      viewport.renderNow();
      if (viewport.building.overlay.shown || viewport.building.overlay.last || layer!.style.display !== "none") fail("overlay-7: Show grid off still draws the overlay");
      await painted();
      await bridge.captureStill("overlay-7-full-toggle-off");
      // Criterion 8: a data-still-chrome="model" still of story 3 shows the tags.
      choose({ kind: "story", index: 3 });
      document.body.dataset["stillChrome"] = "model";
      try {
        const st = await still("overlay-8-model-chrome", theme);
        if (st.tags.length !== 2 || getComputedStyle(layer!).display === "none") fail(`overlay-8: ${st.tags.length} tags in a model-chrome still`);
      } finally {
        delete document.body.dataset["stillChrome"];
      }
    }
  }
  reset();
  store.dispatch({ type: "setTheme", theme: "dark" });
}
