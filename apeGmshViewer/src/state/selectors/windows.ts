// Split from state/selectors.ts (VR4-f): a pure move; the barrel re-exports every name.
import { type AnalysisDef, type DeclRecord, type DefObject, type Definitions, type StageDef, type State, type WindowContent, type WindowKind, type WindowRow } from "../types.ts";
import { declOfTag } from "../declTags.ts";
import { searchResultsOf } from "../search.ts";
import { namedParams, recorderDecls, shortValue } from "./sources.ts";

const stageSection = (st: StageDef): string => `stage ${st.index} · ${st.name}`;
const countOf = (o: DefObject, table: string): number => o.tables[table]?.rows.length ?? 0;
const CHAIN = ["analysis", "integrator", "algorithm", "test", "system", "numberer", "handler"] as const;

function analysisRow(a: AnalysisDef, section: string): WindowRow {
  const t = a.attrs;
  const chain = CHAIN.filter((k) => t[k] !== undefined).map((k) => {
    const args = t[`${k}_args`];
    return `${k}=${shortValue(t[k])}` + (args === undefined ? "" : `(${(Array.isArray(args) ? args : [args]).map((x) => shortValue(x)).join(", ")})`);
  });
  const title = (["analysis", "integrator", "algorithm"] as const).filter((k) => t[k] !== undefined).map((k) => shortValue(t[k])).join(" · ");
  return { key: a.path, section, title: title || "(no chain tokens)", detail: chain.join(" · "), h5: a.path, declKey: null, select: null };
}

function patternRow(defs: Definitions, p: DefObject, section: string): WindowRow {
  const d = declOfTag(defs, "pattern", p.tag);
  const ref = p.attrs["series_ref"];
  const parts = [
    `${p.type} tag ${p.tag ?? "?"}`,
    typeof ref === "string" ? `series ${ref.slice(ref.lastIndexOf("/") + 1)}` : "",
    countOf(p, "loads") ? `${countOf(p, "loads")} loads` : "",
    countOf(p, "sps") ? `${countOf(p, "sps")} sps` : "",
    countOf(p, "element_loads") ? `${countOf(p, "element_loads")} element loads` : "",
    countOf(p, "sp_holds") ? `${countOf(p, "sp_holds")} holds` : "",
  ];
  return { key: p.path, section, title: d?.name || p.groupName, detail: parts.filter(Boolean).join(" · "), h5: p.path, declKey: d?.key ?? null, select: null };
}

function recorderRow(r: DefObject, section: string, d: DeclRecord | undefined): WindowRow {
  const file = r.attrs["file"], kind = r.attrs["kind"];
  const parts = [r.type, typeof file === "string" ? file : "", typeof kind === "string" ? kind : ""];
  return { key: r.path, section, title: d?.name || r.groupName, detail: parts.filter(Boolean).join(" · "), h5: r.path, declKey: d?.key ?? null, select: null };
}

const MATERIAL_KINDS: ReadonlySet<string> = new Set(["uniaxialMaterial", "nDMaterial", "section"]);

/**
 * What each model-definition window lists, from the store alone (ADR 0112
 * D6): the five V3c0 placeholders show these rows, and the V3 slice that owns
 * a window renders them in full. A row that is a declaration of the store (a
 * material or a section) carries it in `select`, which a click dispatches.
 */
export function windowContentOf(s: State, kind: WindowKind): WindowContent {
  const model = s.artifacts.model;
  if (!model || model.status !== "ready") return { rows: [], note: "no model is open" };
  const defs = s.definitions;
  if (kind === "materials") {
    const rows: WindowRow[] = Object.values(s.decls)
      .filter((d) => MATERIAL_KINDS.has(d.kind))
      .map((d) => {
        const rec = defs ? declOfTag(defs, d.kind, d.tag) : null;
        const named = namedParams(rec);
        const positional = d.params.map((x) => shortValue(x)).join(" ");
        return {
          key: d.h5,
          section: d.kind,
          title: d.name,
          detail: `${d.type} tag ${d.tag ?? "?"}` + (named ? ` · ${named}` : positional ? ` · ${positional}` : ""),
          h5: d.h5,
          declKey: rec?.key ?? null,
          select: d.path,
        };
      });
    return { rows, note: rows.length ? null : "the model declares no material or section" };
  }
  if (kind === "search") {
    const res = searchResultsOf(s);
    const rows: WindowRow[] = res.matched.slice(0, 200).map((d) => ({
      key: d.path,
      section: d.kind,
      title: d.name,
      detail: `${d.type}` + (d.tag !== null ? ` tag ${d.tag}` : d.element?.femId !== null && d.element?.femId !== undefined ? ` #${d.element.femId}` : ""),
      h5: d.h5,
      declKey: d.path,
      select: d.path,
    }));
    return {
      rows,
      note: res.total === 0 ? "no declarations match the current search" : `${res.total} matching declarations (${res.elementCount} elements)`,
    };
  }
  if (!defs) return { rows: [], note: "the model has no /opensees zone" };
  const rows: WindowRow[] = [];
  switch (kind) {
    case "stages": {
      for (const st of defs.stages) {
        const steps = st.attrs["analyze_steps"], dt = st.attrs["analyze_dt"];
        const parts = [
          steps !== undefined ? `${shortValue(steps)} steps` : "",
          dt !== undefined ? `dt ${shortValue(dt)}` : "static",
          `${st.patterns.length} patterns`,
          `${st.recorders.length} recorders`,
          st.bcs.fix ? `${st.bcs.fix.rows.length} fix` : "",
          ...st.other,
        ];
        rows.push({ key: st.path, section: "stages", title: `${st.index} · ${st.name}`, detail: parts.filter(Boolean).join(" · "), h5: st.path, declKey: null, select: null });
      }
      const seq = s.sequence;
      const seqNote =
        seq.status === "ready" ? `/sequence ${seq.version}: ${seq.stages.rows.length} stages, ${seq.changes.rows.length} changes` :
        seq.status === "refused" ? `/sequence ${seq.version} was not read (${seq.reason})` :
        "this file has no /sequence zone; the stages are read from /opensees/stages";
      const none = defs.analysis ? "unstaged model: one implicit stage, from /opensees/analysis" : "the model declares no stage";
      return { rows, note: rows.length ? seqNote : `${none}; ${seqNote}` };
    }
    case "analysis":
      if (defs.analysis) rows.push(analysisRow(defs.analysis, "global"));
      for (const st of defs.stages) if (st.analysis) rows.push(analysisRow(st.analysis, stageSection(st)));
      return { rows, note: rows.length ? null : "the model declares no analysis" };
    case "patterns": {
      for (const p of defs.patterns) rows.push(patternRow(defs, p, "global"));
      for (const st of defs.stages) for (const p of st.patterns) rows.push(patternRow(defs, p, stageSection(st)));
      for (const t of defs.timeSeries) {
        const d = declOfTag(defs, "timeSeries", t.tag);
        const named = namedParams(d);
        rows.push({ key: t.path, section: "time series", title: d?.name || t.groupName, detail: `${t.type} tag ${t.tag ?? "?"}` + (named ? ` · ${named}` : ""), h5: t.path, declKey: d?.key ?? null, select: null });
      }
      return { rows, note: rows.length ? null : "the model declares no pattern or time series" };
    }
    case "recorders": {
      const global = recorderDecls(defs, defs.recorders, "recorders");
      for (const r of defs.recorders) rows.push(recorderRow(r, "global", global.get(r.path)));
      for (const st of defs.stages) {
        const staged = recorderDecls(defs, st.recorders, `stages/stage_${String(st.index).padStart(3, "0")}/recorders`);
        for (const r of st.recorders) rows.push(recorderRow(r, stageSection(st), staged.get(r.path)));
      }
      return { rows, note: rows.length ? null : "the model declares no recorder" };
    }
    default: {
      const unknown: never = kind;
      throw new Error(`windowContentOf: unknown window ${JSON.stringify(unknown)}`);
    }
  }
}
