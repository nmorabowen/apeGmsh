import { rangeKindOf, rangeOptionsOf } from "./contour.ts";
import { parseSearchText, type ParsedTerm } from "./search.ts";
import { type DeclPath, type Event, type SearchClause, type SpotlightMode, type State } from "./types.ts";

export interface SpotlightAction {
  readonly events: readonly Event[];
  readonly close: boolean;
  readonly nextMode?: SpotlightMode;
  readonly tabClause?: Omit<SearchClause, "id">;
  readonly tabClauses?: readonly Omit<SearchClause, "id">[];
  readonly shiftEvents?: readonly Event[];
  readonly shiftMode?: SpotlightMode;
  readonly altEvents?: readonly Event[];
  readonly ctrlEvents?: readonly Event[];
}

export interface SpotlightItem {
  readonly id: string;
  readonly category: "command" | "search" | "filter" | "group" | "declaration" | "element" | "value";
  readonly section: string;
  readonly badge: string;
  readonly title: string;
  readonly detail: string;
  readonly subtitle: string;
  readonly active?: boolean;
  readonly decl?: DeclPath;
  readonly events: readonly Event[];
  readonly keepOpen?: boolean;
  readonly tabClause?: Omit<SearchClause, "id">;
  readonly tabClauses?: readonly Omit<SearchClause, "id">[];
  readonly shiftEvents?: readonly Event[];
  readonly altEvents?: readonly Event[];
  readonly ctrlEvents?: readonly Event[];
  readonly action: SpotlightAction;
}

export const SPOTLIGHT_ITEM_CAP = 32;

export const MODE_META: Readonly<Record<SpotlightMode, { label: string | null; placeholder: string }>> = {
  root: {
    label: null,
    placeholder: "Type a group/type (e.g. beam_V50x70 and beam_V95x70), a command (set opacity), or ? for help…",
  },
  help: {
    label: "Help & Examples",
    placeholder: "Filter help topics or press Enter on any example to try it…",
  },
  opacity: {
    label: "Set Opacity",
    placeholder: "Pick a preset opacity or type a number (0..1 or 0..100%)…",
  },
  colourBy: {
    label: "Colour By",
    placeholder: "Pick how the mesh is coloured…",
  },
  phase: {
    label: "Phase / Stage",
    placeholder: "Pick a phase or construction stage…",
  },
  step: {
    label: "Result Step",
    placeholder: "Pick a result step or type a 1-based step number…",
  },
  contourField: {
    label: "Contour Field",
    placeholder: "Filter nodal or element (Gauss) contour fields…",
  },
  contourGauss: {
    label: "Element Contour Mode",
    placeholder: "Pick how element (Gauss) fields are drawn…",
  },
  contourRange: {
    label: "Contour Range",
    placeholder: "Pick history, step, or type `min max` for a fixed range…",
  },
  contourCmap: {
    label: "Contour Colormap",
    placeholder: "Pick a colormap…",
  },
  contourUnits: {
    label: "Contour Units",
    placeholder: "Pick display units or native file units (baseUnits)…",
  },
  deformScale: {
    label: "Deform Scale",
    placeholder: "Pick a preset scale or type a positive number…",
  },
  windows: {
    label: "Windows",
    placeholder: "Open or close a window…",
  },
  planes: {
    label: "Section Planes",
    placeholder: "Add, flip, toggle, or set offset of section planes…",
  },
  selectionActions: {
    label: "Action on Matched Set",
    placeholder: "Type hide, isolate, show, or add — then press Enter…",
  },
};

export function normText(s: string): string {
  return s
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase();
}

export function makeItem(spec: {
  id: string;
  category: SpotlightItem["category"];
  section: string;
  badge: string;
  title: string;
  detail: string;
  active?: boolean;
  decl?: DeclPath;
  action: SpotlightAction;
}): SpotlightItem {
  const tabClause = spec.action.tabClause ?? spec.action.tabClauses?.[0];
  const tabClauses = spec.action.tabClauses ?? (spec.action.tabClause ? [spec.action.tabClause] : undefined);
  return {
    id: spec.id,
    category: spec.category,
    section: spec.section,
    badge: spec.badge,
    title: spec.title,
    detail: spec.detail,
    subtitle: spec.detail,
    ...(spec.active !== undefined ? { active: spec.active } : {}),
    ...(spec.decl !== undefined ? { decl: spec.decl } : {}),
    events: spec.action.events,
    keepOpen: !spec.action.close,
    ...(tabClause !== undefined ? { tabClause } : {}),
    ...(tabClauses !== undefined ? { tabClauses } : {}),
    ...(spec.action.shiftEvents !== undefined ? { shiftEvents: spec.action.shiftEvents } : {}),
    ...(spec.action.altEvents !== undefined ? { altEvents: spec.action.altEvents } : {}),
    ...(spec.action.ctrlEvents !== undefined ? { ctrlEvents: spec.action.ctrlEvents } : {}),
    action: spec.action,
  };
}

export function wordStartsWith(haystack: string, tok: string): boolean {
  for (const w of haystack.split(/[^a-z0-9_.%?+-]+/)) {
    if (w && w.startsWith(tok)) return true;
  }
  return false;
}

export function scoreMatch(query: string, title: string, detail: string, keywords = ""): number {
  const q = normText(query).trim();
  if (!q) return 1;
  const t = normText(title);
  const d = normText(detail);
  const k = normText(keywords);

  const tokens = q.split(/\s+/).filter(Boolean);
  let total = 0;
  for (const tok of tokens) {
    if (t === tok) total += 120;
    else if (t.startsWith(tok)) total += 85;
    else if (wordStartsWith(t, tok)) total += 65;
    else if (wordStartsWith(k, tok)) total += 45;
    else if (t.includes(tok)) total += 35;
    else if (k.includes(tok)) total += 25;
    else if (d.includes(tok)) total += 20;
    else return 0;
  }
  return total;
}

export function drillDownItem(id: string, badge: string, title: string, detail: string, mode: SpotlightMode, section = "Commands"): SpotlightItem {
  return makeItem({
    id,
    category: "command",
    section,
    badge,
    title,
    detail,
    action: { events: [{ type: "setSpotlightMode", mode }], close: false, nextMode: mode },
  });
}

/** The root entry to the contour range list, named by the mode the list marks on (VF2 #2949). */
export function contourRangeEntry(s: State): { item: SpotlightItem; keywords: string } {
  const kind = rangeKindOf(s);
  const on = rangeOptionsOf(kind, s.contour.range).find((r) => r.on);
  if (!on) throw new Error(`no contour range option is on for ${kind} at ${s.contour.range}`);
  return {
    item: drillDownItem(
      "cmd:contour-range",
      "contour",
      `Set Contour Range… (currently ${on.label})`,
      kind === "steps"
        ? "Switch between whole-history, current step, or custom fixed min/max range"
        : `Switch between this ${kind === "difference" ? "difference's step" : "result's own"} range and a custom fixed min/max range`,
      "contourRange",
    ),
    keywords: "set contour range clim history step fixed min max own",
  };
}

export function commandItem(
  id: string,
  badge: string,
  title: string,
  detail: string,
  events: readonly Event[],
  active = false,
  altEvents?: readonly Event[],
  section = "Commands",
): SpotlightItem {
  return makeItem({
    id,
    category: "command",
    section,
    badge,
    title,
    detail,
    active,
    action: { events, close: true, ...(altEvents ? { altEvents } : {}) },
  });
}

export function activeResultsStage(s: State) {
  const at = s.phase.at;
  if (at?.kind !== "results" || !s.results) return null;
  const st = s.results.stages[at.stage];
  if (!st || st.time.length === 0) return null;
  return { stageIndex: at.stage, step: at.step, steps: st.time.length, stage: st };
}

export function queryTermsOfSpotlight(s: State): ParsedTerm[] {
  const cleaned = s.spotlight.query
    .trim()
    .replace(/^(?:select|find|filter|hide|isolate)\s+(?!(?:stage|selection|all)\b)/i, "");
  return parseSearchText(cleaned);
}

export function activeSpotlightTerms(s: State): ParsedTerm[] {
  const fromClauses: ParsedTerm[] = s.spotlight.clauses.map((c) => ({
    join: c.join,
    negate: c.negate,
    field: c.field,
    op: c.op,
    ...(c.key !== undefined ? { key: c.key } : {}),
    value: c.value,
  }));
  if (s.spotlight.mode === "selectionActions" && fromClauses.length > 0) {
    return fromClauses;
  }
  return [...fromClauses, ...queryTermsOfSpotlight(s)];
}
