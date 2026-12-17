// Header panel: the model file's name and counts, the sibling
// artifacts whose paths are known, the global Display Units control,
// and the Spotlight (Ctrl+K) trigger pill. Renders from selectors alone.

import {
  modelSummary,
  resolveFieldUnits,
  UNIT_DISPLAY_OPTIONS,
  UNIT_SYSTEM_IDS,
  UNIT_SYSTEMS,
} from "../state/selectors.ts";
import type { State, Store } from "../state/store.ts";
import type { UnitDisplay, UnitSystemId } from "../state/types.ts";
import { byId, el, listen } from "../ui/dom.ts";

export function mountHeader(store: Store): () => void {
  const header = byId("header");
  const name = byId("file-name");
  const stats = byId("file-stats");
  const unitsWrap = el("div", "header-units");
  const pill = el("button", "spotlight-pill", "Search · Ctrl+K");
  pill.title = "Open Spotlight command & search palette (Ctrl+K)";
  const offPill = listen(pill, "click", () => store.dispatch({ type: "openSpotlight" }));
  header.append(unitsWrap, pill);

  const unitUnsubs: Array<() => void> = [];
  const clearUnitUnsubs = () => {
    while (unitUnsubs.length) unitUnsubs.pop()!();
  };

  let lastUnitsKey: string | null = null;
  let lastArtifacts: State["artifacts"] | null = null;
  let lastResults: State["results"] | null = null;
  let lastParticles: State["particles"] | null = null;
  let lastAem: State["aem"] | null = null;

  const render = (s: State, prev: State | null) => {
    const unitsKey = `${s.contour.declaredUnits ?? ""}|${s.contour.sourceUnits ?? ""}|${s.contour.targetUnits}`;
    const unitsChanged = !prev || unitsKey !== lastUnitsKey;
    const artifactsChanged =
      !prev ||
      s.artifacts !== lastArtifacts ||
      s.results !== lastResults ||
      s.particles !== lastParticles ||
      s.aem !== lastAem;
    if (!unitsChanged && !artifactsChanged) return;

    const summary = modelSummary(s);
    const resArt = s.artifacts.results;
    const hasResultsOnly =
      summary === null && (s.results !== null || (resArt !== null && resArt.status === "ready"));
    // ADR 0134 D5: a particle set opened alone has its header too: its name and the Units control.
    const setOnly = summary === null && !hasResultsOnly && s.particles?.status === "ready" && s.particles.source === "set" ? s.particles : null;
    const aemOnly = summary === null && s.aem?.status === "ready" && s.aem.stages.length > 0 ? s.aem : null;
    header.hidden = summary === null && !hasResultsOnly && setOnly === null && aemOnly === null;
    if (header.hidden) {
      lastUnitsKey = null;
      lastArtifacts = null;
      lastResults = null;
      lastParticles = null;
      lastAem = null;
      return;
    }

    if (artifactsChanged) {
      lastArtifacts = s.artifacts;
      lastResults = s.results;
      lastParticles = s.particles;
      lastAem = s.aem;
      if (setOnly) {
        const file = setOnly.path.split(/[\\/]/).pop() ?? setOnly.path;
        const n = setOnly.stages[0]?.counts[0] ?? 0;
        name.textContent = file;
        stats.replaceChildren(`particle set · ${n.toLocaleString()} ${n === 1 ? "particle" : "particles"}`);
        document.title = `${file} - apeGmshViewer`;
      } else if (aemOnly) {
        const file = aemOnly.path.split(/[\\/]/).pop() ?? aemOnly.path;
        const st = aemOnly.stages[aemOnly.stage] ?? aemOnly.stages[0]!;
        const parts = [`${st.ndm}D AEM`, `${st.numBlocks.toLocaleString()} ${st.numBlocks === 1 ? "block" : "blocks"}`];
        if (st.numInterfaces > 0) {
          parts.push(`${st.numInterfaces.toLocaleString()} ${st.numInterfaces === 1 ? "interface" : "interfaces"}`);
        }
        name.textContent = file;
        stats.replaceChildren(parts.join(" · "));
        document.title = `${file} - apeGmshViewer`;
      } else if (summary) {
        name.textContent = summary.name;
        stats.replaceChildren(summary.stats);
        for (const k of ["geometry", "results"] as const) {
          const a = s.artifacts[k];
          if (!a) continue;
          const file = a.path.split(/[\\/]/).pop() ?? a.path;
          stats.append(
            " · ",
            el("span", "sibling", `${k}: ${file}${a.status === "ready" ? "" : " (not read)"}`),
          );
        }
        document.title = `${summary.name} - apeGmshViewer`;
      } else {
        const rPath = s.results?.path ?? resArt?.path ?? "results.h5";
        const rFile = rPath.split(/[\\/]/).pop() ?? rPath;
        name.textContent = rFile;
        const stageCount = s.results?.stages.length ?? 0;
        const stageLabel = s.results
          ? `${stageCount} ${stageCount === 1 ? "stage" : "stages"} · results ${s.results.version}`
          : "results";
        stats.replaceChildren(stageLabel);
        document.title = `${rFile} - apeGmshViewer`;
      }
    }

    if (unitsChanged) {
      lastUnitsKey = unitsKey;
      clearUnitUnsubs();
      unitsWrap.replaceChildren();
      const u = resolveFieldUnits(
        "displacement",
        "nodal",
        s.contour.sourceUnits,
        s.contour.targetUnits,
        undefined,
        s.contour.declaredUnits,
      );
      unitsWrap.title = u.note;

      if (s.contour.declaredUnits === null) {
        const srcLabel = el("label", "header-units-label", "Native");
        srcLabel.title = u.note;
        const srcSelect = el("select", "header-units-source");
        srcSelect.title = u.note;
        const noneOpt = el("option", undefined, "unknown (no conversion)");
        noneOpt.value = "";
        noneOpt.selected = s.contour.sourceUnits === null;
        srcSelect.append(noneOpt);
        for (const id of UNIT_SYSTEM_IDS) {
          const o = el("option", undefined, UNIT_SYSTEMS[id].label);
          o.value = id;
          o.selected = id === s.contour.sourceUnits;
          srcSelect.append(o);
        }
        unitUnsubs.push(
          listen(srcSelect, "change", () => {
            const val = (srcSelect.value || null) as UnitSystemId | null;
            store.dispatch({ type: "setContourUnits", source: val, sourceUnits: val });
          }),
        );
        srcLabel.append(srcSelect);
        unitsWrap.append(srcLabel);
      }

      const dstLabel = el("label", "header-units-label", "Units");
      dstLabel.title = u.note;
      const dstSelect = el("select", "header-units-target");
      dstSelect.title = u.note;
      for (const opt of UNIT_DISPLAY_OPTIONS) {
        const label =
          opt.value !== "as_stored" && opt.value === s.contour.declaredUnits
            ? `${opt.label} (native)`
            : opt.label;
        const o = el("option", undefined, label);
        o.value = opt.value;
        o.selected = opt.value === s.contour.targetUnits;
        dstSelect.append(o);
      }
      unitUnsubs.push(
        listen(dstSelect, "change", () => {
          const val = dstSelect.value as UnitDisplay;
          store.dispatch({ type: "setContourUnits", target: val, targetUnits: val });
        }),
      );
      dstLabel.append(dstSelect);
      unitsWrap.append(dstLabel);
    }
  };
  render(store.get(), null);
  const unsubscribe = store.subscribe(render);
  return () => {
    unsubscribe();
    clearUnitUnsubs();
    offPill();
    unitsWrap.remove();
    pill.remove();
  };
}
