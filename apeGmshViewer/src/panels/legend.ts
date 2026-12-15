// Legend panel (the Physical groups card): colour by physical group or by the
// structural role the file records, and its rows. A click on a group's row
// hides or shows it (`setHidden`); "show all" clears the hidden set. It
// dispatches events and reads selectors, nothing else. ADR 0130 D1 (VU3b):
// the field picker lists two groups, Results (what the recorder wrote) and
// User Results (the set's `.user.h5` entries). VU16: a state-free nodal user
// result is picked there and drawn as a contour; any other is listed only.
//
// This module also fills the Display card (what is drawn, and the contour
// colormap), the Deformed card, the Contour card (V4c1: the switch, the field
// and its component, the Gauss draw mode, what the file refuses and the no-data
// colour), and the contour scale in the viewport, which
// shows whenever a contour is drawn, whether or not the cards are open, and
// holds the colour range controls.

import {
  activeAemStage,
  contourFieldsOf,
  contourView,
  deformOf,
  deformView,
  fmtValue,
  GHOST_OPACITY,
  isHidden,
  legendEntryColour,
  legendOf,
  NO_DATA_RGB,
  gaussNotesOf,
  gaussUnavailable,
  NODE_SIZE_MAX,
  NODE_SIZE_MIN,
  fixedRangeFrom,
  rampCss,
  rampParts,
  rangeKindOf,
  rangeOptionsOf,
  resolveFieldUnits,
  roleLegendOf,
  scaleLabel,
  userResultPickOf,
  type ContourView,
} from "../state/selectors.ts";
import type { State, Store } from "../state/store.ts";
import type { AemBlockField, ColourBy, ContourRange, ContourSource, GaussMode, LegendEntry, UserResult } from "../state/types.ts";
import { isHeadingToggleTarget, toggleCardCollapse } from "../ui/collapse.ts";
import { byId, el, listen } from "../ui/dom.ts";
import { fillScale, mountScaleChrome, type ScaleChrome } from "../ui/scaleChrome.ts";
import { mountColormaps } from "./legend/colormaps.ts";

export { fmtValue, rampCss } from "../state/selectors.ts";

const MODES: readonly { by: ColourBy; label: string }[] = [
  { by: "group", label: "by group" },
  { by: "role", label: "by role" },
  { by: "contour", label: "contour" },
];

const css = (rgb: readonly number[]): string => `rgb(${rgb.map((c) => Math.round(c * 255)).join(",")})`;

/**
 * What the contour legend states, as plain lines (tested in Node; the DOM
 * below shows them). V4c2a: an element field also states its topology (the
 * Qt name and the averaging in words) and, when the component's name says so,
 * that its axes are local.
 */
/** The most intervals between ticks the scale's width holds (9 ticks). */
export const MAX_TICK_INTERVALS = 8;

/**
 * Where the scale's ticks sit, as fractions of the range. Banded: on band
 * edges, every edge while they fit, else every s-th edge for the smallest s
 * that divides the levels into at most MAX_TICK_INTERVALS steps (12 levels:
 * every second). Levels no such s divides, and a continuous ramp: the quarters.
 */
export function tickFractions(levels: number): number[] {
  for (let s = 1; levels >= 2 && s < levels; s++) {
    if (levels % s === 0 && levels / s <= MAX_TICK_INTERVALS) return Array.from({ length: levels / s + 1 }, (_, k) => (k * s) / levels);
  }
  return [0, 0.25, 0.5, 0.75, 1];
}

export function contourLines(
  s: State,
  v: Extract<ContourView, { state: "ready" | "element" | "combination" | "difference" | "user" }>,
): { title: string; min: string; max: string; ticks: string[]; range: string; units: string; state: string | null; loading: boolean; topology: string | null; axes: string | null } {
  const c = v.clim;
  const constant = c.min !== null && c.max !== null && c.min === c.max;
  const stageKind = s.phase.at?.kind === "results" ? s.results?.stages[s.phase.at.stage]?.kind : undefined;
  // VU16: a user result's columns are named by its writer (footfall's `footfall_ratio`), so no unit is inferred from a name.
  const u =
    v.state === "user"
      ? { factor: 1, unit: null, note: "as the user file stores it: its writer names the columns, so no unit is converted" }
      : resolveFieldUnits(v.field, s.contour.source, s.contour.sourceUnits, s.contour.targetUnits, stageKind, s.contour.declaredUnits);
  const unitSuffix = u.unit ? ` [${u.unit}]` : "";
  // VU7b-2: a User Combination's scale names the combination, and says when it can be no deformed shape.
  // VU10: a difference's scale names the window variant and the compare variant it subtracts.
  const what = v.state === "combination" ? `${v.name} · ` : v.state === "difference" ? `${v.window} − ${v.compare} · ` : "";
  const at = tickFractions(rampParts(v.cmap).levels);
  return {
    title: `${what}${v.field} · ${v.component.label}${unitSuffix}`,
    min: c.min === null ? "no finite value" : fmtValue(c.min * u.factor),
    max: c.max === null ? "" : constant ? "(constant)" : fmtValue(c.max * u.factor),
    // The scale is the only colour bar, so it also says when there is no range to show.
    ticks: c.min === null || c.max === null ? ["no finite value"] : constant ? [fmtValue(c.min * u.factor), "(constant)"] : at.map((f) => fmtValue((c.min! + (c.max! - c.min!) * f) * u.factor)),
    range: c.label,
    units: u.note,
    state:
      v.state === "user"
        ? `User result, one state: ${v.finite.toLocaleString()} of ${v.nodes.toLocaleString()} nodes hold a value; contour only, never a deformed shape`
        : v.state === "difference"
        ? "Difference: window minus compare (read-only)"
        : v.state === "combination"
        ? v.signed
          ? "User Combination: signed"
          : "User Combination: unsigned, shown as a contour only (ADR 0130 D4)"
        : v.stepFailed !== null
          ? `step ${s.phase.at?.kind === "results" ? s.phase.at.step + 1 : "?"}: its range could not be measured (${v.stepFailed})`
          : !v.stepMeasured
          ? `step ${s.phase.at?.kind === "results" ? s.phase.at.step + 1 : "?"} loading`
          : null,
    // VR5-j8: a step whose range failed is not loading: the legend states the failure as a note.
    loading: v.state !== "user" && v.state !== "difference" && v.state !== "combination" && !v.stepMeasured && v.stepFailed === null,
    topology: v.state === "element" ? v.topologyLabel : null,
    axes: v.state === "element" && v.component.local ? "Axes: local (the component's name says so)." : null,
  };
}

/** The element-field draw modes: flat per cell (V4c2a), and carried to the nodes (V4c2b). */
const GAUSS_MODES: readonly { mode: GaussMode; label: string; title: string }[] = [
  { mode: "cell", label: "per cell", title: "flat per cell: gauss_cell (one Gauss point), or the element mean of its Gauss points (an app presentation, no Qt equivalent)" },
  {
    mode: "cell_averaged",
    label: "cell, averaged at nodes",
    title: "gauss_cell_averaged: one-point cell values averaged to the nodes across elements (with several Gauss points, each element's mean: an app presentation, no Qt equivalent)",
  },
  { mode: "node", label: "at nodes", title: "gauss_node: the Gauss points extrapolated to the element corners (least squares) and averaged at the nodes across elements" },
  { mode: "node_discrete", label: "at nodes, per element", title: "gauss_node_discrete: the Gauss points extrapolated to each element's corners, no averaging (jumps between elements show)" },
];

/** The 2-D/3-D surface opacity presets in the legend: opaque (1), dimmed (0.35), or hidden (0, neither drawn nor picked). */
export const SURFACE_OPACITY_PRESETS: readonly { readonly label: "solid" | "ghost" | "off"; readonly opacity: number; readonly title: string }[] = [
  { label: "solid", opacity: 1, title: "opaque 2-D/3-D mesh surfaces (opacity 1)" },
  { label: "ghost", opacity: 0.35, title: "dimmed 2-D/3-D mesh surfaces (opacity 0.35)" },
  { label: "off", opacity: 0, title: "hide 2-D/3-D mesh surfaces so 1-D elements can be seen and picked directly (opacity 0)" },
];

export function mountLegend(store: Store, subscribeTheme?: (fn: () => void) => () => void): () => void {
  const legend = byId("legend");
  const display = byId("display");
  const deformCard = byId("deform");
  const viewportScale = byId("viewport-scale");
  const contourCard = byId("contour");
  let scaleChrome: ScaleChrome | null = null;
  const colormaps = mountColormaps(store);
  let refusalsOpen = false;
  let unlisten: (() => void)[] = [];
  // The Contour card and the scale have their own listeners: they rebuild on every step, the other cards do not.
  let contourUnlisten: (() => void)[] = [];
  // Turning contour off returns to the mode it was turned on from.
  let lastBy: "group" | "role" = "group";
  let lastAemColour: AemBlockField = "|u|";
  let contourHead: HTMLElement | null = null;
  // The Deformed card too: its state changes without the group rows changing.
  let deformUnlisten: (() => void)[] = [];
  let deformHead: HTMLElement | null = null;
  let lastDeformLoading: string | null = null;
  let lastContour = "";
  let lastDeform = "";
  let lastTheme = "";
  let lastAemStruct = "";
  let aemNoteEl: HTMLElement | null = null;
  const aemStructSig = (x: State): string => (x.aem ? `${x.aem.path}|${x.aem.status}|${x.aem.stage}|${x.aem.on}` : "");
  const syncAemNote = (x: State): void => {
    if (!aemNoteEl) return;
    const st = activeAemStage(x);
    if (!st || !x.aem) return;
    const f = x.aem.frame;
    const debris = f?.status === "ready" && f.debrisBlocks > 0 ? ` · ${f.debrisBlocks.toLocaleString()} debris` : "";
    const text = `${st.numBlocks.toLocaleString()} rigid blocks${debris}`;
    if (aemNoteEl.textContent !== text) aemNoteEl.textContent = text;
  };
  type SizeControls = { slider: HTMLInputElement; label: HTMLElement; auto: HTMLElement; of: (s: State) => { size: number | null; auto: boolean } };
  let sizeControls: SizeControls[] = [];
  // Updated in place: rebuilding the card under a dragged slider would drop the drag.
  const syncSizeControls = (s: State) => {
    for (const c of sizeControls) {
      const { size, auto } = c.of(s);
      if (size !== null) c.slider.value = String(size);
      c.label.textContent = size === null ? "" : `${size} px`;
      c.auto.className = "node-auto" + (auto ? " on" : "");
    }
  };
  let lastGauss = "";
  const render = (s: State, prev: State | null) => {
    const theme = document.documentElement?.dataset?.["theme"] === "light" ? "light" : "dark";
    const contour = s.visibility.colourBy === "contour";
    if (s.visibility.colourBy !== "contour") lastBy = s.visibility.colourBy;
    syncSizeControls(s);
    const gaussSig = `${s.gaussPoints.on}|${gaussUnavailable(s) ?? ""}|${gaussNotesOf(s).join("|")}`;
    if (
      prev &&
      theme === lastTheme &&
      s.mesh === prev.mesh &&
      s.visibility.hidden === prev.visibility.hidden &&
      s.visibility.colourBy === prev.visibility.colourBy &&
      s.visibility.edges === prev.visibility.edges &&
      s.visibility.opacity === prev.visibility.opacity &&
      s.visibility.extrudeFrames === prev.visibility.extrudeFrames &&
      s.visibility.showOffsets === prev.visibility.showOffsets &&
      s.nodes.on === prev.nodes.on &&
      s.supports === prev.supports &&
      aemStructSig(s) === lastAemStruct &&
      gaussSig === lastGauss
    ) {
      // (V4d) The cards follow the deformed shape's state in every mode, and the Contour card alone follows
      // the pick, the step and the ranges: a step rebuilds it, never the group rows under the pointer.
      const resultsOn = (x: State) => x.phase.axis.some((k) => k.kind === "results") || activeAemStage(x) !== null;
      if (resultsOn(s) === resultsOn(prev)) {
        if (deformSignature(s) !== lastDeform) {
          lastDeform = deformSignature(s);
          renderDeform(s);
        } else syncDeformLoading(s);
        if ((contour || (s.mesh === null && activeAemStage(s) !== null)) && contourSignature(s) !== lastContour) {
          renderContourCard(s);
        } else {
          syncAemNote(s);
        }
        return;
      }
    }
    lastTheme = theme;
    lastGauss = gaussSig;
    lastAemStruct = aemStructSig(s);
    lastDeform = deformSignature(s);
    for (const u of unlisten) u();
    unlisten = [];
    const aem = activeAemStage(s);
    if (s.aem?.colour) lastAemColour = s.aem.colour;
    legend.hidden = s.mesh === null;
    viewportScale.hidden = true;
    const byRole = s.visibility.colourBy === "role";
    const head = el("h3", undefined, byRole ? "Structural roles" : "Physical groups");
    legend.replaceChildren(head);
    if (!byRole && s.visibility.hidden.length) {
      const all = el("button", "legend-all", "show all");
      unlisten.push(listen(all, "click", () => store.dispatch({ type: "showAll" })));
      head.append(all);
    }
    const modes = el("div", "legend-mode");
    // Contour colouring is switched on its own card; these two colour by the declarations.
    for (const m of MODES.filter((x) => x.by !== "contour")) {
      const b = el("button", s.visibility.colourBy === m.by ? "on" : "", m.label);
      unlisten.push(listen(b, "click", () => store.dispatch({ type: "setColourBy", by: m.by })));
      modes.append(b);
    }
    legend.append(modes);
    display.hidden = s.mesh === null && aem === null;
    display.replaceChildren(el("h3", undefined, "Display"));
    const labelled = (label: string, row: HTMLElement) => {
      const line = el("div", "display-row");
      line.append(el("span", "display-label", label), row);
      display.append(line);
    };
    const pendingBtn = (label: string, why: string) => {
      const b = el("button", undefined, label);
      b.disabled = true;
      b.title = why;
      return b;
    };
    if ((s.mesh && (s.mesh.counts.faceCells > 0 || s.mesh.counts.solidCells > 0)) || (s.mesh === null && aem !== null)) {
      const surfacesOn = s.visibility.opacity > 0;
      const meshRow = el("div", "legend-mode legend-mesh");
      const edgesBtn = el("button", "mesh-edges" + (s.visibility.edges && surfacesOn ? " on" : ""), "edges");
      edgesBtn.disabled = !surfacesOn;
      edgesBtn.title =
        s.mesh === null && aem !== null
          ? surfacesOn
            ? "toggle block outline edges (E)"
            : "block outline edges are hidden while blocks are off"
          : surfacesOn
            ? "toggle mesh outline edges (E)"
            : "mesh outline edges are hidden while 2-D/3-D surfaces are off";
      unlisten.push(listen(edgesBtn, "click", () => store.dispatch({ type: "setEdges", on: !store.get().visibility.edges })));
      meshRow.append(edgesBtn);
      for (const p of SURFACE_OPACITY_PRESETS) {
        const active = Math.abs(s.visibility.opacity - p.opacity) < 1e-6;
        const b = el("button", `mesh-opacity-${p.label}` + (active ? " on" : ""), p.label);
        b.title = p.title;
        unlisten.push(listen(b, "click", () => store.dispatch({ type: "setOpacity", value: p.opacity })));
        meshRow.append(b);
      }
      labelled(s.mesh === null && aem !== null ? "Blocks" : "Mesh", meshRow);
    }
    if (s.mesh !== null) {
      const fe = s.mesh?.frameExtrusion;
      const frameRow = el("div", "legend-mode legend-frames");
      const extrudeBtn = el("button", "frame-extrude" + (s.visibility.extrudeFrames ? " on" : ""), "extrude");
      // One toggle for both: frames by their cross-section, shells and membranes by their section thickness.
      const frames = Boolean(fe?.hasExtrudableFrames), shells = Boolean(s.mesh?.shellThickness);
      extrudeBtn.disabled = !frames && !shells;
      extrudeBtn.title =
        frames && shells ? "toggle 3-D extrusion: frame cross-sections and shell / membrane thickness"
        : frames ? "toggle 3-D frame cross-section extrusion"
        : shells ? "toggle shell / membrane thickness extrusion"
        : "this model has no frames with a recorded section and no shells or membranes with a recorded thickness to extrude";
      unlisten.push(listen(extrudeBtn, "click", () => store.dispatch({ type: "toggleExtrudeFrames" })));
      const offsetsBtn = el("button", "frame-offsets" + (s.visibility.showOffsets ? " on" : ""), "offsets");
      offsetsBtn.disabled = !fe?.hasJointOffsets;
      offsetsBtn.title = fe?.hasJointOffsets ? "toggle rigid joint-offset links (-jntOffset / InsertionPoint / -endZones)" : "this model records no rigid joint offsets";
      unlisten.push(listen(offsetsBtn, "click", () => store.dispatch({ type: "toggleShowOffsets" })));
      frameRow.append(extrudeBtn, offsetsBtn);
      labelled("Frames", frameRow);
      if (fe && s.visibility.extrudeFrames && fe.extrusionSkippedUnoriented > 0) {
        const n = fe.extrusionSkippedUnoriented;
        display.append(
          el(
            "div",
            "legend-note",
            `${n.toLocaleString()} frame ${n === 1 ? "element" : "elements"} drawn as 1-D ${n === 1 ? "line" : "lines"} (no 3-D section orientation / vecxz recorded).`,
          ),
        );
      }
      const nodesRow = el("div", "legend-mode");
      const nodesOn = s.nodes.on;
      const showNodes = el("button", "node-show" + (nodesOn ? " on" : ""), "show");
      showNodes.title = "toggle the node markers";
      unlisten.push(listen(showNodes, "click", () => store.dispatch({ type: "setNodes", on: !store.get().nodes.on })));
      nodesRow.append(showNodes, pendingBtn("numbers", "not built yet"));
      labelled("Nodes", nodesRow);
      sizeControls = [];
      const sizeRow = (what: string, of: SizeControls["of"], set: (size: number | null) => void) => {
        const row = el("div", "node-size-row");
        const slider = el("input", "node-size");
        slider.type = "range";
        slider.min = String(NODE_SIZE_MIN);
        slider.max = String(NODE_SIZE_MAX);
        slider.step = "1";
        slider.title = `${what} marker size on screen`;
        unlisten.push(listen(slider, "input", () => set(Number(slider.value))));
        const label = el("span", "node-size-label");
        const auto = el("button", "node-auto", "auto");
        auto.title = "let the app choose the size for this model";
        unlisten.push(listen(auto, "click", () => set(null)));
        row.append(slider, label, auto);
        labelled("Size", row);
        sizeControls.push({ slider, label, auto, of });
      };
      if (nodesOn) sizeRow("node", (x) => x.nodes, (size) => store.dispatch({ type: "setNodeSize", size }));
      // Gauss points and beam stations: results data, so the row says why it cannot when no stage records them.
      const gaussOn = s.gaussPoints.on;
      const why = gaussUnavailable(s);
      const gaussRow = el("div", "legend-mode");
      const showGauss = el("button", "gauss-show" + (gaussOn ? " on" : ""), "show");
      showGauss.disabled = why !== null && !gaussOn;
      showGauss.title = why ?? "toggle the Gauss point and beam station markers";
      unlisten.push(listen(showGauss, "click", () => store.dispatch({ type: "setGaussPoints", on: !store.get().gaussPoints.on })));
      gaussRow.append(showGauss);
      labelled("Gauss", gaussRow);
      if (gaussOn) {
        sizeRow("Gauss point", (x) => x.gaussPoints, (size) => store.dispatch({ type: "setGaussSize", size }));
        if (why) display.append(el("div", "legend-note", `${why}.`));
        for (const n of gaussNotesOf(s)) display.append(el("div", "legend-note", n));
      }
      syncSizeControls(s);
      const supportsRow = el("div", "legend-mode");
      // BC: the restraint glyphs at the supports (renderer/loads.ts SupportsLayer), from the model alone.
      const bc = el("button", "supports-show" + (s.supports.on ? " on" : ""), "BC");
      bc.title = "draw the supports: an arrow into the node per restrained translation, a half circle per restrained rotation";
      unlisten.push(listen(bc, "click", () => store.dispatch({ type: "setSupports", on: !store.get().supports.on })));
      supportsRow.append(bc);
      labelled("Supports", supportsRow);
    } else {
      sizeControls = [];
    }
    // The colormap control is mounted once and moved here on each rebuild, so an editor in use survives it.
    labelled("Contour", colormaps.root);
    deformCard.hidden = !s.phase.axis.some((k) => k.kind === "results") && aem === null;
    renderContourCard(s);
    let rows: LegendEntry[];
    if (byRole) {
      const r = roleLegendOf(s);
      rows = r?.legend ?? [];
      if (r && !r.fileHasRoles) {
        legend.append(el("div", "legend-note", "The file records no structural role (no role attribute on its physical groups), so nothing is coloured by role; every element is drawn as unassigned."));
      }
    } else rows = legendOf(s);
    for (const e of rows) {
      const hidden = !byRole && isHidden(s, e.decl);
      const row = el("div", "legend-row" + (hidden ? " hidden-group" : "") + (!byRole && e.decl ? " clickable" : ""));
      const chip = el("span", "chip" + (e.cue ? ` ${e.cue}` : ""));
      const rgb = legendEntryColour(e, theme);
      chip.style.backgroundColor = css(rgb);
      row.append(chip, el("span", undefined, e.name), el("span", "legend-count", e.elements.toLocaleString()));
      if (!byRole && e.decl) {
        const decl = e.decl;
        row.title = "click to hide or show";
        unlisten.push(listen(row, "click", () => store.dispatch({ type: "setHidden", decls: [decl], hidden: !isHidden(store.get(), decl) })));
      }
      legend.append(row);
    }
    renderDeform(s);
  };

  /**
   * V4d: the deformed shape's controls and what it shows: the toggle (off
   * with the reason when there is nothing to deform by), the scale (stated
   * in words whenever it is not 1), the reference ghost, and the drawn nodes
   * left undeformed. Shown once results are on the phase axis.
   */
  const renderDeform = (s: State) => {
    if (!s.phase.axis.some((k) => k.kind === "results") && activeAemStage(s) === null) return;
    for (const u of deformUnlisten) u();
    deformUnlisten = [];
    const lines = deformLines(s);
    const box = deformCard;
    deformHead = el("h3", undefined, "Deformed");
    box.replaceChildren(deformHead);
    lastDeformLoading = null;
    syncDeformLoading(s);
    const modes = el("div", "legend-mode deform-modes");
    const on = el("button", "deform-toggle" + (s.deform.on ? " on" : ""), "deformed");
    on.disabled = !lines.available && !s.deform.on;
    if (lines.why) on.title = lines.why;
    const ghost = el("button", "deform-ghost" + (s.deform.ghost ? " on" : ""), "reference ghost");
    ghost.title = `the undeformed mesh behind the deformed one, at ${GHOST_OPACITY} opacity`;
    ghost.disabled = !s.deform.on;
    deformUnlisten.push(
      listen(on, "click", () => store.dispatch({ type: "setDeform", on: !store.get().deform.on })),
      listen(ghost, "click", () => store.dispatch({ type: "setReferenceGhost", on: !store.get().deform.ghost })),
    );
    modes.append(on, ghost);
    box.append(modes);
    const row = el("div", "deform-scale-row");
    const scale = el("input", "deform-scale");
    scale.type = "number";
    scale.step = "any";
    scale.min = "0";
    scale.value = String(s.deform.scale);
    scale.title = "deformation scale: positions are x + scale · u (1 is true scale)";
    deformUnlisten.push(
      listen(scale, "change", () => {
        const v = Number(scale.value);
        if (Number.isFinite(v) && v > 0) store.dispatch({ type: "setDeformScale", scale: v });
        else scale.setCustomValidity("the scale must be a number above 0");
      }),
    );
    row.append(el("span", undefined, "scale"), scale, el("span", "deform-scale-label" + (s.deform.scale !== 1 ? " scaled" : ""), lines.scale));
    box.append(row);
    if (s.mesh !== null) {
      // Measured from a step (1-based here, as the phase bar counts): a pushover's first step carries gravity.
      const baseRow = el("div", "deform-scale-row deform-baseline-row");
      const base = el("input", "deform-baseline");
      base.type = "number";
      base.step = "1";
      base.min = "1";
      base.placeholder = "recorded";
      base.value = s.deform.baseline === null ? "" : String(s.deform.baseline + 1);
      base.title = "draw the displacement since this step (u − u at that step); empty: the displacement as recorded";
      base.disabled = !s.deform.on;
      deformUnlisten.push(
        listen(base, "change", () => {
          const t = base.value.trim();
          const v = Number(t);
          if (t === "") store.dispatch({ type: "setDeformBaseline", step: null });
          else if (Number.isInteger(v) && v >= 1) store.dispatch({ type: "setDeformBaseline", step: v - 1 });
          else base.setCustomValidity("a step number from 1, or empty");
        }),
      );
      baseRow.append(el("span", undefined, "relative to step"), base);
      box.append(baseRow);
    }
    for (const n of lines.notes) box.append(el("div", "legend-note" + (n.refused ? " refused-field" : ""), n.text));
    if (lines.partial) {
      const m = el("div", "legend-row deform-missing");
      const chip = el("span", "deform-marker");
      chip.style.backgroundColor = css(NO_DATA_RGB);
      m.append(chip, el("span", undefined, lines.partial));
      box.append(m);
    }
  };

  /** A step on its way, in the Deformed heading: the card itself, and a scale being typed in it, stay. */
  const syncDeformLoading = (s: State) => {
    const text = deformLines(s).loading;
    if (text === lastDeformLoading) return;
    lastDeformLoading = text;
    deformHead?.querySelector?.(".step-pending")?.remove();
    if (text) deformHead?.append(el("span", "step-pending", text));
  };

  /** The Contour card: its switch, then (while on) the field, its draw mode and what the file refuses; and the viewport scale. */
  const renderContourCard = (s: State) => {
    for (const u of contourUnlisten) u();
    contourUnlisten = [];
    const aem = activeAemStage(s);
    const contour = s.visibility.colourBy === "contour";
    viewportScale.hidden = true;
    contourCard.hidden = s.mesh === null && aem === null;
    contourHead = el("h3", undefined, "Contour");
    contourCard.replaceChildren(contourHead);
    if (s.mesh === null && aem !== null && s.aem) {
      const aemOn = s.aem.colour !== null;
      const contourRow = el("div", "legend-mode");
      const contourBtn = el("button", "contour-toggle" + (aemOn ? " on" : ""), "contour");
      contourBtn.title = aemOn ? "draw AEM blocks in plain concrete tint" : "colour AEM blocks by a block scalar field";
      contourUnlisten.push(
        listen(contourBtn, "click", () => {
          const cur = store.get().aem;
          if (!cur) return;
          if (cur.colour !== null) {
            lastAemColour = cur.colour;
            store.dispatch({ type: "setAemColour", colour: null });
          } else {
            const st = cur.stages[cur.stage];
            const pick = st?.fields.some((f) => f.id === lastAemColour) ? lastAemColour : "|u|";
            store.dispatch({ type: "setAemColour", colour: pick });
          }
        }),
      );
      contourRow.append(contourBtn);
      contourCard.append(contourRow);
      if (aemOn) {
        const row = el("div", "contour-pick");
        const field = el("select", "contour-field aem-contour-field");
        field.title = "AEM rigid-block scalar field";
        for (const f of aem.fields) {
          const o = el("option", undefined, f.label);
          o.value = f.id;
          o.selected = f.id === s.aem.colour;
          field.append(o);
        }
        contourUnlisten.push(
          listen(field, "change", () => {
            const val = field.value as AemBlockField;
            lastAemColour = val;
            store.dispatch({ type: "setAemColour", colour: val });
          }),
        );
        row.append(field);
        contourCard.append(row);
      }
      aemNoteEl = el("div", "legend-note", "");
      syncAemNote(s);
      contourCard.append(aemNoteEl);
      lastContour = contourSignature(s);
      scaleChrome?.clamp();
      return;
    }
    aemNoteEl = null;
    const contourRow = el("div", "legend-mode");
    const contourBtn = el("button", "contour-toggle" + (contour ? " on" : ""), "contour");
    contourBtn.title = contour ? `colour ${lastBy === "role" ? "by structural role" : "by physical group"} again` : "colour the model by a result field";
    contourUnlisten.push(listen(contourBtn, "click", () => store.dispatch({ type: "setColourBy", by: store.get().visibility.colourBy === "contour" ? lastBy : "contour" })));
    contourRow.append(contourBtn);
    contourCard.append(contourRow);
    lastContour = contour ? contourSignature(s) : "";
    if (contour) renderContour(s);
    scaleChrome?.clamp();
  };

  const renderContour = (s: State) => {
    const v = contourView(s);
    const picker = contourFieldsOf(s);
    // V4c2a: one list of nodal fields, then element (Gauss) fields; an option's value names its source.
    const options: { source: ContourSource; name: string; components: { key: string; label: string }[] }[] = [
      ...(picker?.fields ?? []).map((f) => ({ source: "nodal" as const, name: f.name, components: f.components })),
      ...(picker?.elements ?? []).map((f) => ({ source: "element" as const, name: f.name, components: f.components })),
    ];
    const valueOf = (source: ContourSource, name: string) => `${source}:${name}`;
    const user = userResultsGroup(s);
    // VU16: a user result that can be drawn is an option too; it is never offered over a User Combination.
    const onCombination = s.phase.at?.kind === "combination";
    for (const r of user?.rows ?? []) {
      if (r.pick && !onCombination) options.push({ source: "user", name: r.pick.name, components: r.pick.components.map((k) => ({ key: k, label: k })) });
    }
    if (options.length || user) {
      const row = el("div", "contour-pick");
      const field = el("select", "contour-field");
      field.title = "field: Results (nodal, or element Gauss points), or User Results";
      if (s.contour.field === null || !options.length) {
        // Nothing picked (a re-read cleared the pick, or only User Results are listed): a placeholder, so picking the first field is a change.
        const o = el("option", undefined, "pick a field");
        o.disabled = true;
        o.selected = true;
        field.append(o);
      }
      // ADR 0130 D1: the Results group, by source, then the User Results group.
      for (const source of ["nodal", "element"] as const) {
        const of = options.filter((x) => x.source === source);
        if (!of.length) continue;
        const group = el("optgroup");
        group.label =
          s.phase.at?.kind === "combination"
            ? `User Combination ${s.phase.at.name} · nodal`
            : source === "nodal"
              ? "Results · nodal"
              : picker?.elementsVerified
                ? "Results · element (Gauss points)"
                : "Results · element (Gauss points, unverified file)";
        for (const f of of) {
          const o = el("option", undefined, f.name);
          o.value = valueOf(f.source, f.name);
          o.selected = f.source === s.contour.source && f.name === s.contour.field;
          group.append(o);
        }
        field.append(group);
      }
      if (user) {
        // VU16: a state-free nodal user result is picked here; any other row is disabled and says why.
        const group = el("optgroup");
        group.label = user.label;
        for (const r of user.rows) {
          const o = el("option", undefined, r.text);
          o.title = r.title;
          if (r.pick && !onCombination) {
            o.value = valueOf("user", r.pick.name);
            o.selected = s.contour.source === "user" && s.contour.field === r.pick.name;
          } else {
            o.disabled = true;
            if (r.pick) o.title = `${r.title}; not drawn over User Combination ${s.phase.at?.kind === "combination" ? s.phase.at.name : ""}`;
          }
          group.append(o);
        }
        field.append(group);
      }
      row.append(field);
      const current = options.find((f) => f.source === s.contour.source && f.name === s.contour.field) ?? options[0];
      if (current) {
        const comp = el("select", "contour-component");
        comp.title = "component";
        for (const c of current.components) {
          const o = el("option", undefined, c.label);
          o.value = c.key;
          o.selected = c.key === s.contour.component;
          comp.append(o);
        }
        contourUnlisten.push(listen(comp, "change", () => store.dispatch({ type: "setContourField", field: current.name, component: comp.value, source: current.source })));
        row.append(comp);
      }
      contourUnlisten.push(
        listen(field, "change", () => {
          const f = options.find((x) => valueOf(x.source, x.name) === field.value);
          if (!f) throw new Error(`contour picker: ${JSON.stringify(field.value)} is not a Results field or a user result`);
          store.dispatch({ type: "setContourField", field: f.name, component: f.components[0]!.key, source: f.source });
        }),
      );
      contourCard.append(row);
      // The User Results group, spelled out: a closed picker shows one option, and a still shows none.
      if (user) {
        const box = el("div", "user-results");
        box.append(el("div", "legend-note user-results-head", user.label));
        for (const r of user.rows) {
          const line = el("div", "legend-note user-result" + (r.refused ? " refused-field" : ""), r.text);
          line.title = r.title;
          if (r.stale) line.style.cssText = "color: var(--interp-text);";
          box.append(line);
        }
        if (user.note) box.append(el("div", "legend-note", user.note));
        contourCard.append(box);
      }
    }
    // What the file cannot give is stated in a count that opens, so a long list leaves the field readout in view.
    const refusals: string[] = [];
    for (const r of picker?.refused ?? []) refusals.push(`${r.component}: not read (${r.reason})`);
    for (const f of picker?.fields ?? []) {
      if (f.magnitudeRefused) refusals.push(`${f.name} magnitude: refused, ${f.magnitudeRefused}`);
    }
    for (const f of picker?.elements ?? []) {
      if (f.refused) refusals.push(`element field ${f.name}: refused, ${f.refused}`);
    }
    if (refusals.length) {
      const box = el("details", "legend-refusals");
      box.open = refusalsOpen;
      box.append(el("summary", "legend-note refused-field", `${refusals.length} ${refusals.length === 1 ? "field" : "fields"} refused`));
      for (const r of refusals) box.append(el("div", "legend-note refused-field", r));
      contourUnlisten.push(listen(box, "toggle", () => { refusalsOpen = box.open; }));
      contourCard.append(box);
    }
    if (s.contour.source === "element") {
      const modes = el("div", "legend-mode contour-gauss");
      for (const m of GAUSS_MODES) {
        const b = el("button", s.contour.gauss === m.mode ? "on" : "", m.label);
        b.title = m.title;
        contourUnlisten.push(listen(b, "click", () => store.dispatch({ type: "setContourGauss", mode: m.mode })));
        modes.append(b);
      }
      contourCard.append(modes);
    }
    if (v.state !== "ready" && v.state !== "element" && v.state !== "combination" && v.state !== "difference" && v.state !== "user") {
      const note =
        v.state === "unavailable"
          ? `Nothing to colour: ${v.reason}.`
          : v.state === "refused"
            ? `Refused: ${v.reason}.`
            : v.state === "not-yet"
              ? `Not drawn: ${v.reason}.`
              : "";
      contourCard.append(el("div", "legend-note" + (v.state === "refused" ? " refused-field" : ""), note));
      contourCard.append(noDataRow());
      return;
    }
    const lines = contourLines(s, v);
    // The unit choice lives in the header; this field's own provenance note
    // (e.g. "not declared — select source") stays with the scale it describes.
    fillScale(viewportScale, { title: lines.title, tooltip: lines.units, ramp: rampCss(v.cmap), ticks: lines.ticks, range: lines.range }, contourUnlisten, () => {
      render(store.get(), null);
      scaleChrome?.clamp();
      scaleChrome?.save();
    });
    viewportScale.hidden = false;
    scaleChrome?.clamp();
    if (lines.topology) contourCard.append(el("div", "legend-note contour-topology", lines.topology));
    if (lines.axes) contourCard.append(el("div", "legend-note contour-axes", lines.axes));
    // A step on its way is said in the heading, which every step leaves the same height: a line here would move the cards below.
    if (lines.state && lines.loading) contourHead?.append(el("span", "step-pending", lines.state));
    else if (lines.state) contourCard.append(el("div", "legend-note", lines.state));
    // VR5-j8: a failed step range is said in the heading too, which a collapsed card still shows (renderer/style.css);
    // the note above gives why.
    if ((v.state === "ready" || v.state === "element") && v.stepFailed !== null) {
      contourHead?.append(el("span", "step-pending refused-field", `step ${s.phase.at?.kind === "results" ? s.phase.at.step + 1 : "?"}: range failed`));
    }
    contourCard.append(noDataRow());

    const modes = el("div", "legend-mode contour-modes");
    // VF2-d (#2956): the one range rule (state/contour.ts `rangeOptionsOf`), which the command palette offers too.
    for (const m of rangeOptionsOf(rangeKindOf(s), s.contour.range)) {
      const b = el("button", m.on ? "on" : "", m.label);
      if (m.title) b.title = m.title;
      contourUnlisten.push(
        listen(b, "click", () => {
          // The view's own range: it leaves a fixed range for `m.range`; otherwise there is nothing to change.
          if (m.own && store.get().contour.range !== "fixed") return;
          if (m.range !== "fixed") return store.dispatch({ type: "setContourRange", range: m.range });
          // A fixed range starts from the stored one, else the range shown, when it has one (selectors `fixedRangeFrom`, the palette's too).
          const from = fixedRangeFrom(store.get());
          if (from) store.dispatch({ type: "setContourRange", range: "fixed", fixed: from });
        }),
      );
      modes.append(b);
    }
    // The range is set where it is read: on the scale in the viewport.
    viewportScale.append(modes);
    if (s.contour.range === "fixed" && s.contour.fixed) {
      const box = el("div", "contour-fixed");
      const lo = el("input", "contour-fixed-min");
      const hi = el("input", "contour-fixed-max");
      for (const [i, val, t] of [[lo, s.contour.fixed.min, "min"], [hi, s.contour.fixed.max, "max"]] as const) {
        i.type = "number";
        i.value = String(val);
        i.title = t;
        i.step = "any";
      }
      const apply = () => {
        const min = Number(lo.value), max = Number(hi.value);
        if (Number.isFinite(min) && Number.isFinite(max) && min < max) store.dispatch({ type: "setContourRange", range: "fixed", fixed: { min, max } });
        else lo.setCustomValidity("min must be below max");
      };
      contourUnlisten.push(listen(lo, "change", apply), listen(hi, "change", apply));
      box.append(lo, hi);
      viewportScale.append(box);
    }
    scaleChrome?.clamp();
  };

  // The cards this module fills collapse from their headers like the others (ui/collapse.ts).
  const unlistenCards = [display, deformCard, contourCard].map((card) =>
    listen(card, "click", (e: MouseEvent) => {
      if (isHeadingToggleTarget(e.target instanceof Element ? e.target : null, card)) toggleCardCollapse(card);
    }),
  );
  // Only a real window has a place to drag in; the Node tests mount this panel without one.
  scaleChrome = typeof window === "undefined" ? null : mountScaleChrome(viewportScale, "apegmsh.viewer.contourScale");

  render(store.get(), null);
  const unsubscribe = store.subscribe(render);
  const unsubTheme = subscribeTheme?.(() => {
    const theme = document.documentElement.dataset["theme"] === "light" ? "light" : "dark";
    if (theme !== lastTheme) render(store.get(), null);
  });
  return () => {
    unsubscribe();
    unsubTheme?.();
    for (const u of unlistenCards) u();
    for (const u of contourUnlisten) u();
    for (const u of deformUnlisten) u();
    scaleChrome?.dispose();
    colormaps.dispose();
    for (const u of unlisten) u();
  };
}

function noDataRow(): HTMLElement {
  const row = el("div", "legend-row");
  const chip = el("span", "chip");
  chip.style.backgroundColor = css(NO_DATA_RGB);
  const text = el("span", "contour-nodata", "no data");
  text.title =
    "a node the field does not record (not in its _ids, or NaN) is never zero and never taken from a neighbour: " +
    "every face or line that touches one is drawn in this grey over its whole area, including its part next to recorded nodes. " +
    "For an element field: a drawn element no group of the field records, or one with a non-finite Gauss value, is drawn in this grey";
  row.append(chip, text);
  return row;
}

/**
 * What the deformed-shape section states (V4d), as plain data (tested in
 * Node; the DOM above shows it): whether the toggle can turn on and why not,
 * the scale in words, the notes, and the drawn nodes left undeformed.
 */
export function deformLines(s: State): {
  available: boolean;
  why: string | null;
  scale: string;
  notes: { text: string; refused: boolean }[];
  /** the step on its way, said in the card's heading: it comes and goes with every step */
  loading: string | null;
  partial: string | null;
} {
  const aem = activeAemStage(s);
  if (s.mesh === null && aem !== null) {
    return {
      available: true,
      why: null,
      scale: scaleLabel(s.deform.scale),
      notes: [
        {
          text:
            aem.ndm === 3
              ? "3-D rigid blocks: scale applies before Rodrigues SO(3) rotation."
              : "2-D rigid blocks: x0 + scale · u + R(scale · rz) · v.",
          refused: false,
        },
      ],
      loading: s.aem?.frame?.status === "loading" ? `step ${(s.aem.output ?? 0) + 1} loading` : null,
      partial: null,
    };
  }
  const a = deformOf(s);
  const v = deformView(s);
  const notes: { text: string; refused: boolean }[] = [];
  if (!a.ok) notes.push({ text: `${s.deform.on ? "Not drawn" : "Unavailable"}: ${a.reason}.`, refused: a.state === "refused" });
  else if (a.draw.note) notes.push({ text: a.draw.note, refused: false });
  return {
    available: a.ok,
    why: a.ok ? null : a.reason,
    scale: scaleLabel(s.deform.scale),
    notes,
    loading: v.state === "loading" ? `step ${s.phase.at?.kind === "results" ? s.phase.at.step + 1 : "?"} loading` : null,
    partial:
      v.state === "partial"
        ? `${v.missing.toLocaleString()} of ${v.drawn.toLocaleString()} drawn nodes have no displacement: drawn undeformed, marked`
        : null,
  };
}

/** What the deformed-shape section shows, as one string (the step's keys left out, so a scrub does not rebuild it). */
function deformSignature(s: State): string {
  const aem = activeAemStage(s);
  return JSON.stringify([s.phase.axis.some((k) => k.kind === "results"), aem?.id ?? null, aem?.ndm ?? null, s.deform.on, s.deform.scale, s.deform.ghost, s.deform.baseline, { ...deformLines(s), loading: null }]);
}

const TARGET_WORD: Readonly<Record<UserResult["target"], string>> = { nodes: "nodal", elements: "element", entities: "entity", domain: "whole model" };

/** One row of the User Results group; `pick` is set when the row can be drawn as a contour (VU16). */
export interface UserResultRow {
  text: string;
  title: string;
  stale: boolean;
  refused: boolean;
  pick: { name: string; components: string[] } | null;
}

/**
 * ADR 0130 D1, D7: the contour picker's User Results group, from the set's
 * `.user.h5`: one row per entry (its target, per state or state-free, and
 * stale with the reason, A6) and one per refused entry, or the zone's refusal.
 * VU16: a state-free nodal entry can be picked (`pick`; a stale one is picked
 * and refused with its reason); any other is listed only, and the title says
 * why (selectors `userResultPickOf`). Null when the file has none.
 */
export function userResultsGroup(s: State): { label: string; rows: UserResultRow[]; note: string | null } | null {
  const u = s.user;
  if (u?.status !== "ready" || u.info.results === null) return null;
  const r = u.info.results;
  const file = u.path.split(/[\\/]/).pop() ?? u.path;
  if (!r.ok) return { label: "User Results", rows: [{ text: "refused", title: `/results of ${file}: ${r.reason}`, stale: false, refused: true, pick: null }], note: null };
  let listed = 0;
  const rows: UserResultRow[] = r.items.map((x) => {
    const what = `${TARGET_WORD[x.target]}, ${x.perState ? "per state" : "state-free"}`;
    const p = userResultPickOf(s, x.name);
    if (!p.ok) listed++;
    return {
      text: `${x.name} (${what}${x.stale.stale ? ", stale" : ""})`,
      title:
        `${x.name}: a ${what} user result of ${file}${x.linear ? ", linear" : ""}, on the ${x.basis === "results" ? "results" : "model"} basis` +
        `${x.stale.stale ? `; stale: ${x.stale.reason || "no reason given"}` : ""}${p.ok ? "" : `; not drawn: ${p.reason}`}`,
      stale: x.stale.stale,
      refused: false,
      pick: p.ok ? { name: x.name, components: [...x.components] } : null,
    };
  });
  for (const x of r.refused) rows.push({ text: `${x.name || "(no name)"} (refused, ${x.reason})`, title: `${x.name}: refused, ${x.reason}: ${x.detail}`, stale: false, refused: true, pick: null });
  return { label: "User Results", rows, note: listed ? "A state-free nodal user result is drawn as a contour; a per-state or non-nodal one is listed only." : null };
}

/** What the contour legend shows, as one string: it is rebuilt only when this changes. */
function contourSignature(s: State): string {
  const aem = activeAemStage(s);
  if (s.mesh === null && aem !== null && s.aem) {
    return JSON.stringify(["aem", aem.id, s.aem.colour, s.contour.cmap]);
  }
  const v = contourView(s);
  const picker = contourFieldsOf(s);
  return JSON.stringify([
    userResultsGroup(s),
    v.state === "ready" || v.state === "element" || v.state === "combination" || v.state === "difference" || v.state === "user" ? contourLines(s, v) : v,
    v.state === "ready" || v.state === "element" || v.state === "combination" || v.state === "difference" || v.state === "user" ? v.cmap : null,
    picker,
    s.contour.source,
    s.contour.gauss,
    s.contour.field,
    s.contour.component,
    s.contour.range,
    s.contour.fixed,
    s.contour.declaredUnits,
    s.contour.sourceUnits,
    s.contour.targetUnits,
  ]);
}

