// Split from state/selectors.ts (VR4-f): a pure move; the barrel re-exports every name.
import { type DeclPath, type State } from "../types.ts";
import { type HingeCurve, type HingeSite, hingeCapacityOf, hingeCurveOf, FILE_HINGE_INSET, hingeMaterialDecl, hingeSitesIn } from "../hinges.ts";
import { type LadrunoElementJoin, joinLadrunoElements } from "../lineDiagram.ts";
import { resultsPairing } from "../activation.ts";

// -- the Hinges card ---------------------------------------------------------

/** How the results file's element rows join the model's elements, for the hinge reads. */
export function hingeJoinOf(s: State): LadrunoElementJoin {
  // Asked at every step and store event while the card is on, and it walks every declaration: kept until its inputs change.
  const m = hingeJoinMemo.get(s.decls);
  if (m && m.results === s.results && m.model === s.artifacts.model && m.lineage === s.lineage && m.definitions === s.definitions) return m.join;
  const join = joinLadrunoElements(s.decls, resultsPairing(s), s.results?.elementIndexSpace ?? null);
  hingeJoinMemo.set(s.decls, { results: s.results, model: s.artifacts.model, lineage: s.lineage, definitions: s.definitions, join });
  return join;
}
const hingeJoinMemo = new WeakMap<object, { results: unknown; model: unknown; lineage: unknown; definitions: unknown; join: LadrunoElementJoin }>();

/** The element the card plots: the last hinged element picked, the menu's, else the first hinged one. */
export function hingeFocusOf(s: State): DeclPath | null {
  const { sites, byDecl } = hingeSitesIn(s);
  for (let i = s.selection.decls.length - 1; i >= 0; i--) if (byDecl.has(s.selection.decls[i]!)) return s.selection.decls[i]!;
  for (let i = s.selection.picks.length - 1; i >= 0; i--) if (byDecl.has(s.selection.picks[i]!.decl)) return s.selection.picks[i]!.decl;
  if (s.hinges.element !== null && byDecl.has(s.hinges.element)) return s.hinges.element;
  return sites[0]?.decl ?? null;
}

/** What the effects must read for the card's plot, or null; or why nothing can be read. */
export function hingeHistoryWanted(s: State): { path: string; stage: number; stageId: string; element: number } | { refused: string } | null {
  const at = s.phase.at;
  if (!s.hinges.on || at?.kind !== "results" || !s.results) return null;
  const stage = s.results.stages[at.stage];
  const focus = hingeFocusOf(s);
  if (!stage || !focus || (stage.hinges ?? 0) === 0) return null;
  const join = hingeJoinOf(s);
  if (!join.ok) return { refused: join.reason };
  const element = hingeSitesIn(s).byDecl.get(focus)?.[0]?.element ?? join.byDeclPath.get(focus);
  if (element === undefined) return { refused: `${focus} has no element id in the results file's id space` };
  return { path: s.results.path, stage: at.stage, stageId: stage.id, element };
}

export interface HingeChart {
  readonly curve: HingeCurve;
  /** the step on screen, an index into the curve */
  readonly step: number;
  /** the moment capacity `model.h5` names for this hinge and axis, or null */
  readonly capacity: number | null;
}

export interface HingeView {
  readonly count: number;
  readonly refused: readonly string[];
  readonly elements: readonly { readonly decl: DeclPath; readonly label: string }[];
  readonly focus: DeclPath | null;
  readonly ends: readonly ("i" | "j")[];
  readonly end: "i" | "j" | null;
  readonly axes: readonly ("z" | "y")[];
  readonly axis: "z" | "y" | null;
  readonly site: HingeSite | null;
  readonly siteText: string | null;
  /** how the marker colours are scaled, in words; null off a results step */
  readonly scale: string | null;
  readonly chart: HingeChart | null;
  /** what is missing, by name */
  readonly notes: readonly string[];
}

/** Everything the Hinges card shows. */
export function hingeViewOf(s: State): HingeView {
  const sitesIn = hingeSitesIn(s);
  const { sites, byDecl, refused } = sitesIn;
  const elements = [...byDecl].map(([decl, list]) => ({ decl, label: `${list[0]!.type} ${list[0]!.tag}` }));
  const focus = hingeFocusOf(s);
  const here = (focus !== null ? byDecl.get(focus) : undefined) ?? [];
  const ends = (["i", "j"] as const).filter((e) => here.some((h) => h.end === e));
  const end = ends.includes(s.hinges.end) ? s.hinges.end : (ends[0] ?? null);
  const site = here.find((h) => h.end === end) ?? null;
  const axes = site ? (["z", "y"] as const).filter((a) => (a === "z" ? site.z : site.y) !== null) : [];
  const axis = axes.includes(s.hinges.axis) ? s.hinges.axis : (axes[0] ?? null);
  const notes: string[] = [];
  const capacity = site && axis ? hingeCapacityOf(s.decls, site, axis) : null;
  let siteText: string | null = null;
  if (site) {
    const where = sitesIn.fromFile && site.xi !== null ? `at end ${site.end}, position not recorded (drawn at xi = ${Number(site.xi.toPrecision(4))})` : site.xi !== null ? `at xi = ${Number(site.xi.toPrecision(4))}` : site.offset > 0 ? `${Number(site.offset.toPrecision(4))} from node ${site.end}` : `at node ${site.end}`;
    const mat = axis === "y" ? site.y : site.z;
    const d = mat ? hingeMaterialDecl(s.decls, mat) : undefined;
    siteText = `${site.biaxial ? "coupled biaxial hinge" : "hinge"} ${where}${d ? `, ${d.type} ${mat!.tag}` : ""}${capacity && "value" in capacity ? `, capacity ${Number(capacity.value.toPrecision(4))}` : ""}`;
  }
  if (capacity && "missing" in capacity) notes.push(`Capacity: ${capacity.missing}.`);
  if (sitesIn.fromFile) notes.push(`The model declares no hinges: they are the element ends whose hinge rotation the results file records. The file does not say where along the element each hinge is (an IMK end zone puts it at the column face): the marker is drawn ${FILE_HINGE_INSET} of the element length in from the end node, so it is not hidden inside a column.`);
  const at = s.phase.at;
  let chart: HingeChart | null = null;
  let scale: string | null = null;
  if (at?.kind === "results" && s.results) {
    const stage = s.results.stages[at.stage];
    if ((stage?.hinges ?? 0) === 0) notes.push("This stage does not record hingeSummary, so the hinges have no output here.");
    else {
      scale = s.hinges.colorBy === "capacity" ? "colour: 0 to 1 x capacity" : `colour: 0 to the ${s.hinges.colorBy === "rotation" ? "largest rotation" : "largest moment"} of the ${stage!.hingeStageRange ? "stage" : "step on screen (this stage is too large to scan)"}`;
      const wanted = hingeHistoryWanted(s);
      if (wanted && "refused" in wanted) notes.push(`Hinge output is not joined to the model: ${wanted.refused}.`);
      const h = s.hinges.history;
      if (wanted && !("refused" in wanted) && h && h.stage === wanted.stage && h.element === wanted.element && end && axis) {
        chart = { curve: hingeCurveOf(h, end, axis), step: Math.min(at.step, h.time.length - 1), capacity: capacity && "value" in capacity ? capacity.value : null };
      }
    }
    if (s.hinges.notice) notes.push(s.hinges.notice);
  }
  return { count: sites.length, refused, elements, focus, ends, end, axes, axis, site, siteText, scale, chart, notes };
}
