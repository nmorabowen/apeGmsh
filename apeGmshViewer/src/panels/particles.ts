// The Particles card (`#particles`; ADR 0134 D5, Amendment 5): the controls of the MPM points
// layer, and the particle pick and history.
//
// - Show and grid switches, the stage (when the file has more than one), the output slider.
// - Colour: by body, one plain colour, or any field component.
// - Bodies: each body's colour and a show box; a hidden body is neither drawn nor picked.
// - Picks: a click on a particle in the viewport picks it (Shift adds, Ctrl takes out). Each
//   picked particle lists its id, its body and every field's values at the output shown.
// - History: one field component of the picked particles against output time, on the shared
//   chart (ui/chart.ts), the first pick solid and the others dashed, the output shown marked.
//
// The view is state/particleCard.ts `particleCardOf`. The card is built in two parts: the controls,
// rebuilt when what they offer changes, and the live part (output text, picks, chart), rebuilt
// when the output or a read changes, so a dragged output slider is never replaced under the pointer.
//
// Follows ADR 0112 D6 (`panel-allow-list`): imports only `store`, `selectors`, `types` and `ui/`.

import { parseColourValue, particleCardOf, type ParticleCard } from "../state/selectors.ts";
import type { State, Store } from "../state/store.ts";
import type { Event } from "../state/types.ts";
import { xyPlot, xySwatch } from "../ui/chart.ts";
import { byId, el, listen } from "../ui/dom.ts";

function select(cls: string, title: string, options: readonly { value: string; label: string }[], value: string | null, on: (v: string) => void, unlisten: (() => void)[]): HTMLSelectElement {
  const s = el("select", cls);
  s.title = title;
  for (const o of options) {
    const opt = el("option", undefined, o.label);
    opt.value = o.value;
    opt.selected = o.value === value;
    s.append(opt);
  }
  unlisten.push(listen(s, "change", () => on(s.value)));
  return s;
}

/** The controls: what they offer and hold, never the output (the slider's value is set in place). */
function renderParticleControls(c: ParticleCard, dispatch: (e: Event) => void, unlisten: (() => void)[]): HTMLElement[] {
  const out: HTMLElement[] = [el("h3", "particles-header", "Particles")];
  const row = el("div", "legend-mode particles-modes");
  const show = el("button", "particles-show" + (c.on ? " on" : ""), "Show");
  show.title = "Draw the particles";
  const grid = el("button", "particles-grid" + (c.grid ? " on" : ""), "Grid");
  grid.title = "Draw the background grid's outline";
  unlisten.push(listen(show, "click", () => dispatch({ type: "setParticlesOn", on: !c.on })), listen(grid, "click", () => dispatch({ type: "setParticleGrid", on: !c.grid })));
  row.append(show, grid);
  if (c.stages.length > 1) {
    row.append(select("particles-stage", "the particle stage shown", c.stages.map((x) => ({ value: String(x.index), label: x.label })), String(c.stage), (v) => dispatch({ type: "setParticleStage", stage: Number(v) }), unlisten));
  }
  out.push(row);
  if (c.nOutputs > 1) {
    const slider = el("input", "particles-output");
    slider.type = "range";
    slider.min = "0";
    slider.max = String(c.nOutputs - 1);
    slider.step = "1";
    slider.value = String(c.output);
    slider.title = "the output shown";
    unlisten.push(listen(slider, "input", () => dispatch({ type: "setParticleOutput", output: Number(slider.value) })));
    out.push(slider);
  }
  const colourRow = el("div", "particles-colour-row");
  colourRow.append(
    el("span", "particles-label", "Colour"),
    select(
      "particles-colour",
      "what colours the particles",
      c.colours,
      c.colour,
      (v) => {
        if (v === "body") return dispatch({ type: "setParticleByBody", on: true });
        dispatch({ type: "setParticleColour", colour: v === "plain" ? null : parseColourValue(v) });
        dispatch({ type: "setParticleByBody", on: false });
      },
      unlisten,
    ),
  );
  out.push(colourRow);
  if (c.bodies.length > 0) {
    const list = el("div", "particles-bodies");
    for (const b of c.bodies) {
      const label = el("label", "particles-body");
      const box = el("input");
      box.type = "checkbox";
      box.checked = b.shown;
      box.title = `draw and pick ${b.label}`;
      unlisten.push(listen(box, "change", () => dispatch({ type: "setParticleBodyShown", body: b.id, shown: box.checked })));
      const chip = el("span", "particles-swatch");
      chip.style.background = b.colour;
      label.append(box, chip, el("span", undefined, b.label));
      list.append(label);
    }
    out.push(list);
  }
  return out;
}

/** The live part: the output shown, the picks with their values, the history menu and chart. */
function renderParticleLive(c: ParticleCard, dispatch: (e: Event) => void, unlisten: (() => void)[]): HTMLElement {
  const box = el("div", "particles-live");
  box.append(el("div", "particles-now", c.outputText));
  const head = el("div", "particles-pick-head");
  head.append(el("span", "particles-label", `Picked (${c.picks.length})`));
  if (c.picks.length > 0) {
    const clear = el("button", "particles-clear", "clear");
    clear.title = "Clear the picked particles";
    unlisten.push(listen(clear, "click", () => dispatch({ type: "pickParticles", ids: [], mode: "replace" })));
    head.append(clear);
  }
  box.append(head);
  for (const pk of c.picks) {
    const line = el("div", "particles-pick-line");
    const drop = el("button", "particles-drop", "×");
    drop.title = `Take particle ${pk.id} out of the picks`;
    unlisten.push(listen(drop, "click", () => dispatch({ type: "pickParticles", ids: [pk.id], mode: "remove" })));
    line.append(xySwatch(pk.dash), el("span", "particles-pick-id", pk.text), drop);
    box.append(line);
  }
  if (c.pickNote) box.append(el("div", "particles-note", c.pickNote));
  if (c.historyShown) {
    const histRow = el("div", "particles-colour-row");
    const rel = el("button", "particles-relative" + (c.relative ? " on" : ""), "Δ");
    rel.title = "Plot the change from the first output (POSITION becomes displacement)";
    unlisten.push(listen(rel, "click", () => dispatch({ type: "setParticleHistoryRelative", on: !c.relative })));
    histRow.append(
      el("span", "particles-label", "History"),
      select("particles-history", "the field component, or the global series, plotted against time", c.histories, c.history, (v) => {
        // Amendment 6: `series:<name>/<c>` is a global series (RESULTS/ON_DOMAIN); any other value a particle field.
        const sv = v.startsWith("series:") ? parseColourValue(v.slice("series:".length)) : null;
        dispatch(sv ? { type: "setParticleSeries", series: { name: sv.field, component: sv.component } } : { type: "setParticleHistory", history: parseColourValue(v) });
      }, unlisten),
      rel,
    );
    box.append(histRow);
  }
  const drawn = c.curves.filter((x) => x.xs.length > 0);
  if (drawn.length > 0) {
    const [main, ...rest] = drawn;
    const plot = xyPlot({
      xs: main!.xs,
      ys: main!.ys,
      xName: c.xName,
      yName: c.yName,
      title: c.title,
      ...(main!.mark !== undefined ? { mark: main!.mark } : {}),
      others: rest.map((x) => ({ xs: x.xs, ys: x.ys, dash: x.dash ?? 0 })),
    });
    const chart = el("div", "particles-chart");
    chart.append(plot);
    box.append(chart);
  }
  if (c.historyNote) box.append(el("div", "particles-note", c.historyNote));
  // The values at the output shown, below the chart: the chart stays in view on a short card.
  for (const pk of c.picks) {
    if (pk.values.length === 0) continue;
    const item = el("div", "particles-pick");
    item.append(el("div", "particles-pick-line", `particle ${pk.id}`));
    for (const v of pk.values) item.append(el("div", "particles-value", `${v.label}: ${v.text}`));
    box.append(item);
  }
  return box;
}

/** What rebuilds the controls (`controls`) and the live part (`live`). */
function particleCardKeys(c: ParticleCard | null): { controls: string; live: string } {
  if (c === null) return { controls: "", live: "" };
  const { output: _o, outputText, picks, pickNote, histories: _h, historyShown, history, title, relative, curves, historyNote, xName: _x, yName, ...rest } = c;
  return { controls: JSON.stringify(rest), live: JSON.stringify([outputText, picks, pickNote, historyShown, history, title, relative, curves, historyNote, yName]) };
}

export function mountParticles(store: Store): () => void {
  const panel = byId("particles");
  let controlUnlisten: (() => void)[] = [];
  let liveUnlisten: (() => void)[] = [];
  let lastControls: string | null = null;
  let lastLive: string | null = null;
  const dispatch = (e: Event) => store.dispatch(e);
  const render = (s: State) => {
    const c = particleCardOf(s);
    const { controls, live } = particleCardKeys(c);
    if (c === null) {
      if (lastControls === null && panel.hidden) return;
      for (const u of [...controlUnlisten, ...liveUnlisten]) u();
      controlUnlisten = [];
      liveUnlisten = [];
      lastControls = lastLive = null;
      panel.hidden = true;
      panel.replaceChildren();
      return;
    }
    panel.hidden = false;
    if (controls !== lastControls) {
      for (const u of [...controlUnlisten, ...liveUnlisten]) u();
      controlUnlisten = [];
      liveUnlisten = [];
      panel.replaceChildren(...renderParticleControls(c, dispatch, controlUnlisten), renderParticleLive(c, dispatch, liveUnlisten));
      lastControls = controls;
      lastLive = live;
      return;
    }
    const slider = panel.querySelector<HTMLInputElement>(".particles-output");
    if (slider && slider.value !== String(c.output)) slider.value = String(c.output);
    if (live === lastLive) return;
    for (const u of liveUnlisten) u();
    liveUnlisten = [];
    panel.querySelector(".particles-live")?.replaceWith(renderParticleLive(c, dispatch, liveUnlisten));
    lastLive = live;
  };
  render(store.get());
  const unsubscribe = store.subscribe((s) => render(s));
  return () => {
    unsubscribe();
    for (const u of [...controlUnlisten, ...liveUnlisten]) u();
  };
}
