// The capture harness: the Building card and building cut stills of ADR 0143
// S3 (the design brief's §5 "S3 — Building card and building cuts").

import type { CameraPose } from "../../state/types.ts";
import { painted, type HarnessContext } from "./context.ts";

/**
 * The S3 stills, by a fixed rule, from the camera the model opened on, once
 * per theme (the light ones `.light`). A model with no registration gets one,
 * `building-1-none`, and the step checks there is no card and no mark. A
 * registered model gets `building-2-card` (no view); a model with story 3 and
 * grid line C (fixtures/building_grid.h5) the views after it: story 3
 * (`building-3-story`), story 3 × C (`building-4-box`), the elevation on S2
 * (`building-5-skew-elevation`), plan L2 (`building-6-plan`), the box orbited
 * 30° (`building-7-offaxis`) and ✕ (`building-8-cleared`), then the click
 * and the same view 500 ms later (`building-13-click`, `building-13-wait`,
 * criterion 13, with `building-13-wait-again` 500 ms after that: the noise
 * floor of two stills of one settled view); a model with more than 40 levels (building_stress) story 45
 * (`building-9-stress-story`). Each step checks what it can read itself (the
 * card's sizes, the header, the projection, the pose ✕ restores) and throws
 * on a miss, so a wrong still never reaches review.
 */
export async function captureBuilding(ctx: HarnessContext, settle: (ms?: number) => Promise<unknown>) {
  const { store, viewport, bridge } = ctx;
  const s0 = store.get();
  if (!s0.mesh) return;
  const card = document.getElementById("building");
  if (!card) throw new Error("capture: #building is missing from index.html");
  const fail = (what: string): never => {
    throw new Error(`capture (building): ${what}`);
  };
  for (const theme of ["dark", "light"] as const) {
    store.dispatch({ type: "setTheme", theme });
    store.dispatch({ type: "clearBuildingView" });
    store.dispatch({ type: "setCamera", to: ctx.baseline?.camera ?? "home" });
    const suffix = theme === "light" ? ".light" : "";
    const still = async (name: string, ms = 300) => {
      await settle(ms);
      viewport.renderNow();
      await painted();
      await painted();
      await bridge.captureStill(name + suffix);
    };
    if (s0.building.status !== "ready") {
      // Criterion 1: no card and no mark.
      await settle();
      viewport.renderNow();
      if (!card.hidden) fail("a model without /building shows the Building card");
      if (viewport.building.marks.traceCount !== 0 || viewport.building.marks.shown) fail("a model without /building draws a building mark");
      await still("building-1-none");
      continue;
    }
    const reg = s0.building.registration;
    const header = () => card.querySelector("h3")?.textContent ?? "";
    // Criterion 2: the card above Section planes, "Full model" with Show grid and no ✕, no nudge row, the 208 px diagram, 24 px rows, the top level first.
    await settle();
    if (card.hidden) fail("a registered model hides the Building card");
    const planes = document.getElementById("planes");
    if (planes && card.compareDocumentPosition(planes) !== Node.DOCUMENT_POSITION_FOLLOWING) fail("the Building card is not above Section planes");
    if (!header().includes("Full model") || !card.querySelector(".building-show-grid") || card.querySelector(".building-clear")) fail(`the no-view header reads ${JSON.stringify(header())}`);
    if (card.querySelector(".building-nudge")) fail("a nudge row with no view");
    const svg = card.querySelector(".building-plan svg")?.getBoundingClientRect();
    if (reg.grids.length && (!svg || Math.round(svg.width) !== 208 || Math.round(svg.height) !== 208)) fail(`the diagram is ${svg?.width} x ${svg?.height}`);
    if (!reg.grids.length && card.querySelector(".building-plan")) fail("an empty diagram frame on a model with no grid lines");
    const rows = [...card.querySelectorAll<HTMLElement>(".ladder-row")];
    if (reg.levels.length && (rows.length !== reg.levels.length || rows.some((r) => Math.round(r.getBoundingClientRect().height) !== 24))) fail("the ladder rows are not one 24 px row a level");
    if (rows[0] && !rows[0].textContent?.startsWith(reg.levels.at(-1)!.name)) fail(`the ladder's first row is ${rows[0].textContent}`);
    await still("building-2-card");

    const choose = (part: Parameters<typeof store.dispatch>[0] & { type: "chooseBuildingView" }) => store.dispatch(part);
    if (reg.levels.length > 40) {
      // Criterion 9: the ladder scrolls with the selected row in view, the diagram still 208.
      choose({ type: "chooseBuildingView", part: { kind: "story", index: 45 } });
      await settle();
      const sel = card.querySelector(".ladder-row.selected")?.getBoundingClientRect();
      const lad = card.querySelector(".building-ladder")?.getBoundingClientRect();
      if (!sel || !lad || sel.top < lad.top - 1 || sel.bottom > lad.bottom + 1) fail("story 45's row is not in view");
      await still("building-9-stress-story");
      continue;
    }
    const hasStory3 = s0.building.stories.length >= 3, hasC = reg.grids.some((g) => g.name === "C"), hasS2 = reg.grids.some((g) => g.name === "S2");
    if (!hasStory3 || !hasC || !hasS2) continue;
    const opened: CameraPose = viewport.currentPose();
    const projection0 = viewport.projection;
    // Criterion 3: story 3, its two traces.
    choose({ type: "chooseBuildingView", part: { kind: "story", index: 3 } });
    await settle();
    const s3 = store.get().building.status === "ready" ? reg.levels : [];
    if (header() !== `Building${`Story 3 · ${s3[2]!.name} → ${s3[3]!.name}`}✕`) fail(`story 3's header reads ${JSON.stringify(header())}`);
    if (viewport.building.marks.traceCount !== 8) fail(`story 3 draws ${viewport.building.marks.traceCount / 4} level traces`);
    await still("building-3-story");
    // Criterion 4: story 3 × C, orthographic, the nudge row.
    choose({ type: "chooseBuildingView", part: { kind: "grid", name: "C" } });
    await settle();
    if (viewport.projection !== "orthographic") fail("the box is not orthographic");
    if (!header().includes("Story 3 · Grid C, elevation")) fail(`the box's header reads ${JSON.stringify(header())}`);
    if (!card.querySelector(".building-nudge") || !card.querySelector(".building-other")) fail("the box shows no nudge row with Other side");
    if (!card.querySelector(".bp-line.selected") || card.querySelectorAll(".bp-look").length !== 2) fail("the diagram does not draw C selected with its look triangles");
    await still("building-4-box");
    // Criterion 7: the box orbited 30°: the mark.
    store.dispatch({ type: "setCamera", to: { yaw: viewport.nav.heading.yaw + Math.PI / 6, tilt: viewport.nav.heading.tilt - Math.PI / 12 } });
    await settle();
    viewport.renderNow();
    if (!viewport.building.marks.shown) fail("orbited 30°, the box shows no section mark");
    await still("building-7-offaxis");
    // Criterion 5: the elevation on S2.
    store.dispatch({ type: "clearBuildingView" });
    choose({ type: "chooseBuildingView", part: { kind: "grid", name: "S2" } });
    await settle();
    viewport.renderNow();
    if (viewport.building.marks.shown) fail("on its own camera the S2 elevation draws a mark");
    await still("building-5-skew-elevation");
    // Criterion 6: plan L2.
    choose({ type: "chooseBuildingView", part: { kind: "plan", level: "L2" } });
    await settle();
    if (viewport.projection !== "orthographic") fail("the plan is not orthographic");
    await still("building-6-plan");
    // Criterion 8: ✕ puts back the pose and projection the first view was entered from.
    card.querySelector<HTMLElement>(".building-clear")?.click();
    await settle();
    const back = viewport.currentPose();
    const r = store.get().mesh!.radius;
    const off = Math.max(...[0, 1, 2].flatMap((i) => [Math.abs(back.eye[i]! - opened.eye[i]!), Math.abs(back.target[i]! - opened.target[i]!)]));
    if (off > 1e-6 * r) fail(`✕ left the camera ${off} from where it was (radius ${r})`);
    if (viewport.projection !== projection0) fail(`✕ left the projection ${viewport.projection}, not ${projection0}`);
    await still("building-8-cleared");
    // Criterion 13: the still right after a click and 500 ms later (the harness's camera never tweens).
    card.querySelector<HTMLElement>(".ladder-row:not(.base)")?.click();
    await still("building-13-click", 0);
    const clicked = viewport.currentPose();
    await still("building-13-wait", 500);
    // The camera did not move after the click: the pose is the same to the bit (a tween in flight would move it).
    if (JSON.stringify(viewport.currentPose()) !== JSON.stringify(clicked)) fail("the camera moved after the click: a tween ran in the harness");
    // The same view once more: two stills of one settled view differ by the renderer's own few-pixel noise, the floor criterion 13's diff is read against.
    await still("building-13-wait-again", 500);
    store.dispatch({ type: "clearBuildingView" });
  }
  store.dispatch({ type: "setTheme", theme: "dark" });
}
