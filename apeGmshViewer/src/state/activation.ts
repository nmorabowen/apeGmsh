// Stage activation for a results picture (V4b, #1728; X3 cluster 3: it
// applies to every results picture of a staged model).
//
// Which elements exist while a results stage is shown comes from the paired
// model's `/sequence` zone (V3a): its element change rows, `activate element`
// (a stage's `owned_element_ids`: the elements its `s.activate(pgs=)` brings
// in) and `remove element` (a stage's `remove_element`). The rows give a
// count and the archive path they were read from (`source`); the tags are
// that dataset, which main reads (src/main/zones.ts, `StageElements`).
//
//   active(K) = everything - (owned by any stage - owned by stages <= K)
//                          - removed by stages <= K
//
// as Python's `viewers/data/_stage_activation.py::build_stage_activation`
// has it (read for its semantics, never imported): an element a later stage
// activates is hidden until then; a removal hides the element in the stage
// that removes it, and after. `activate group` rows are the same activation
// by physical-group name (`owned_element_ids` is its resolved list), so they
// add nothing; `activate absorbing`, `set material_stage` and every other
// pair change no element's existence. An op or what outside the /sequence
// 1.0.0 vocabulary, or any element row this code cannot apply, refuses the
// activation (`refused`, with the reason; never skipped):
// it might remove an element this code cannot see.
//
// A results stage pairs with a `/sequence` stage by name: h5-schema.md calls
// that a viewer convention, not a stored reference, so anything but one
// exact match is a typed state that draws every element and says why.
// Pure: tested in Node (test/results/activation.test.ts).
//
// VR1-c (#3162): the one place a stage is matched by name (`stageByName`, for
// /sequence and /opensees/stages alike), and the one `activationNow` /
// `inactiveElements` the viewport, the panels (through selectors.ts, which
// re-exports them) and the loads overlay (state/loads.ts, which cannot import
// selectors.ts) all read.

import { memoSelector } from "./memo.ts";
import { pairResults, type ResultsPairing } from "./results.ts";
import type { Definitions, SequenceZone, StageElements, State } from "./types.ts";

export type Activation =
  /** a unique name match: the tags of the elements that do not exist at that stage */
  | { state: "filtered"; row: number; name: string; inactiveTags: ReadonlySet<number> }
  /** the model has no stages: every element exists, which is correct, not a fallback */
  | { state: "unstaged" }
  /** two or more `/sequence` stages match, or the results stage has no name */
  | { state: "ambiguous"; reason: string }
  /** no `/sequence`, no stage of that name, or change rows that cannot be read without guessing */
  | { state: "absent"; reason: string }
  /** the `/sequence` element rows cannot be applied without guessing (an op this code does not know, a source or count that disagrees, a read error) */
  | { state: "refused"; reason: string }
  /**
   * the results pair with this model by fem_hash only: the mesh matches, the
   * OpenSees program is not proven to be the one that ran, so no `/sequence`
   * stage is joined to them (activationNow, below, decides it)
   */
  | { state: "unbound"; reason: string };

/** The `/sequence/changes` vocabulary (h5-schema.md, `/sequence`, "Changes"). */
const OPS: ReadonlySet<string> = new Set(["add", "remove", "activate", "set"]);
const WHATS: ReadonlySet<string> = new Set([
  "pattern", "recorder", "fix", "mass", "element", "group", "region",
  "rayleigh", "initial_stress", "absorbing", "material_stage", "constraint",
]);
/** The element rows and the stage dataset each one's source must name. */
const ELEMENT_SOURCE: Readonly<Record<string, string>> = { activate: "owned_element_ids", remove: "remove_element" };

function columns(t: { columns: string[] }, want: readonly string[], where: string): number[] | string {
  const at = want.map((c) => t.columns.indexOf(c));
  const missing = want.filter((_, i) => at[i] === -1);
  return missing.length ? `${where} has no ${missing.map((c) => `'${c}'`).join(", ")} column` : at;
}

/** A stage name looked up in a list of stage names: one exact match, or why there is none. */
export type StageMatch =
  | { state: "match"; at: number }
  /** the name is empty: it never pairs, not even with an unnamed first stage */
  | { state: "unnamed"; reason: string }
  | { state: "none"; reason: string }
  /** two or more stages carry the name: it pairs with none of them, never the first */
  | { state: "ambiguous"; reason: string };

/**
 * The one stage-by-name rule (VR1-c #3162): `name` pairs with the stage of
 * `names` that carries exactly that name, and with nothing when no stage or
 * more than one does, or when it is empty. Activation (/sequence), the loads
 * overlay and the span loads (/opensees/stages) all match through it, so a
 * name that appears twice is refused the same way in all three. `zone` names
 * the list in the reason (`/sequence`, `/opensees`).
 */
export function stageByName(names: readonly unknown[], name: string, zone: string): StageMatch {
  if (name === "") {
    return { state: "unnamed", reason: `the results stage has no name, so it pairs with no ${zone} stage (never with the first one)` };
  }
  const hits = names.flatMap((n, i) => (n === name ? [i] : []));
  if (hits.length === 0) {
    return { state: "none", reason: `no ${zone} stage is named ${JSON.stringify(name)}, so the results stage pairs with none` };
  }
  if (hits.length > 1) {
    return { state: "ambiguous", reason: `${hits.length} ${zone} stages are named ${JSON.stringify(name)} (rows ${hits.join(", ")}), so the results stage pairs with none of them` };
  }
  return { state: "match", at: hits[0]! };
}

/**
 * The activation of the results stage named `name` on the model whose
 * `/sequence` is `seq` (`stageElements` the tags its element rows name;
 * `definitions` the model's /opensees data, which tells an unstaged model
 * from one that predates `/sequence`).
 */
export function activationOf(
  seq: SequenceZone,
  stageElements: StageElements,
  definitions: Definitions | null,
  name: string,
): Activation {
  if (seq.status !== "ready") {
    // No /sequence to pair by name. A model whose /opensees has no stages is
    // unstaged all the same: there is nothing to activate.
    if (definitions && definitions.stages.length === 0) return { state: "unstaged" };
    const why = seq.status === "refused" ? `its /sequence ${seq.version} was not read (${seq.reason})` : "it has no /sequence zone";
    return { state: "absent", reason: `stage activation is not applied: ${why}, so its stages cannot be paired by name` };
  }
  const staged = seq.attrs["staged"];
  if (staged === 0 || seq.stages.rows.length === 0) return { state: "unstaged" };
  if (staged !== 1) return { state: "absent", reason: `stage activation is not applied: /sequence@staged is ${JSON.stringify(staged)}, not 0 or 1` };
  const sc = columns(seq.stages, ["order", "name"], "/sequence/stages");
  if (typeof sc === "string") return { state: "absent", reason: `stage activation is not applied: ${sc}` };
  const [oc, nc] = sc as [number, number];
  const hit = stageByName(seq.stages.rows.map((r) => r[nc]), name, "/sequence");
  if (hit.state === "none") return { state: "absent", reason: hit.reason };
  if (hit.state !== "match") return { state: "ambiguous", reason: hit.reason };
  const row = hit.at;
  const order = seq.stages.rows[row]![oc];
  if (typeof order !== "number" || !Number.isInteger(order)) {
    return { state: "absent", reason: `stage activation is not applied: /sequence/stages order[${row}] is ${JSON.stringify(order)}, not an integer` };
  }
  const tags = inactiveAt(seq, stageElements, order);
  if (typeof tags === "string") return { state: "refused", reason: tags };
  return { state: "filtered", row, name, inactiveTags: tags };
}

/** The tags inactive at stage order `k`, or why they cannot be known. */
function inactiveAt(seq: Extract<SequenceZone, { status: "ready" }>, stageElements: StageElements, k: number): Set<number> | string {
  const cc = columns(seq.changes, ["stage", "op", "what", "count", "source"], "/sequence/changes");
  if (typeof cc === "string") return cc;
  const [sc, opc, wc, cnt, src] = cc as [number, number, number, number, number];
  // The rows of each element source, and the counts they claim.
  const claimed = new Map<string, { stage: number; op: string; count: number }>();
  for (const [i, r] of seq.changes.rows.entries()) {
    const op = r[opc], what = r[wc], stage = r[sc], count = r[cnt], source = r[src];
    if (typeof op !== "string" || typeof what !== "string" || !OPS.has(op) || !WHATS.has(what)) {
      return `/sequence/changes row ${i} is (${JSON.stringify(op)}, ${JSON.stringify(what)}), outside the /sequence 1.0.0 vocabulary: it may change which elements exist`;
    }
    if (what !== "element") continue;
    const dataset = ELEMENT_SOURCE[op];
    if (!dataset) return `/sequence/changes row ${i} is (${op}, element), which this app does not know how to apply`;
    if (typeof stage !== "number" || typeof count !== "number" || typeof source !== "string") return `/sequence/changes row ${i} has a malformed stage, count or source`;
    const m = /^\/opensees\/stages\/stage_(\d+)\/([a-z_]+)$/.exec(source);
    if (!m || Number(m[1]) !== stage || m[2] !== dataset) {
      return `/sequence/changes row ${i} (${op} element, stage ${stage}) names ${JSON.stringify(source)}, not /opensees/stages/stage_${String(stage).padStart(3, "0")}/${dataset}`;
    }
    const prev = claimed.get(source);
    claimed.set(source, { stage, op, count: (prev?.count ?? 0) + count });
  }
  if (claimed.size === 0) return new Set();
  if (stageElements.status === "error") return stageElements.reason;
  if (stageElements.status === "none") return "the element tags of the /sequence element rows were not read";
  const owned = new Set<number>();
  const ownedSoFar = new Set<number>();
  const removed = new Set<number>();
  for (const [source, c] of claimed) {
    const tags = stageElements.sets[source];
    if (!tags) return `${source} was not read`;
    if (tags.length !== c.count) return `${source} holds ${tags.length} tags, and its /sequence rows count ${c.count}`;
    for (const t of tags) {
      if (c.op === "activate") {
        owned.add(t);
        if (c.stage <= k) ownedSoFar.add(t);
      } else if (c.stage <= k) removed.add(t);
    }
  }
  const out = new Set<number>(removed);
  for (const t of owned) if (!ownedSoFar.has(t)) out.add(t);
  return out;
}

/** The banner sentence for an activation that is not `filtered`/`unstaged`, or a note for `filtered`. */
export function activationNotice(a: Activation, resultsStage: string): string | null {
  switch (a.state) {
    case "filtered":
    case "unstaged":
      return null;
    case "ambiguous":
      return `Stage activation ambiguous for results stage ${JSON.stringify(resultsStage)}: ${a.reason}. Every element is drawn.`;
    case "absent":
      return `Stage activation absent for results stage ${JSON.stringify(resultsStage)}: ${a.reason}. Every element is drawn.`;
    case "refused":
      return `Stage activation refused for results stage ${JSON.stringify(resultsStage)}: ${a.reason}. Every element is drawn.`;
    case "unbound":
      return `Stage activation unbound for results stage ${JSON.stringify(resultsStage)}: ${a.reason}. Every element is drawn.`;
    default: {
      const unknown: never = a;
      throw new Error(`activationNotice: unknown activation ${JSON.stringify(unknown)}`);
    }
  }
}

// -- the stage on screen (VR1-c #3162: moved from selectors.ts and loads.ts) ----

/** Whether the read results file pairs with the loaded model by content (state/results.ts). */
export function resultsPairing(s: State): ResultsPairing {
  const m = s.artifacts.model;
  const ops = m?.zones["opensees"];
  const zone = ops?.status === "ready";
  // No decls group in a ready opensees zone reads as "absent" (h5-schema.md): the joins are not recorded.
  const programDecl = zone ? (s.definitions?.decls ? (s.definitions.decls.programDecl ?? "absent") : "absent") : null;
  const program = zone ? (s.definitions?.program ?? null) : null;
  return pairResults(m?.status === "ready" ? { lineage: s.lineage, openseesVersion: zone ? ops.version : null, programDecl, program } : null, s.results);
}

/**
 * The stage activation of the stage on screen, or null when there is none.
 *
 * On a results phase it is the results stage's, matched to `/sequence` by its
 * program name; results paired by fem_hash only are `unbound` (never joined
 * to a `/sequence` stage name), and hide nothing.
 *
 * Off the results phases the viewport draws every element, so the default is
 * null. `selected` is the loads overlay's variant (state/loads.ts): it also
 * reads the `/sequence` stage of a stage phase, else the one picked in the
 * stage list (`State.stage`), by that row's name through the same matcher.
 */
export function activationNow(s: State, selected = false): { activation: Activation; stageName: string } | null {
  const at = s.phase.at;
  let matchName: string;
  let stageName: string;
  let byFem = false;
  if (at?.kind === "results") {
    const st = s.results?.stages[at.stage];
    if (!st) return null;
    // A fem_hash pairing proves the mesh, not the program: joining /sequence
    // stage names to these results would be a guess, so it is not made.
    const p = resultsPairing(s);
    byFem = p.state === "paired" && p.by === "fem_hash";
    // W4d #2843: matched by the program name; `stageName` is the label shown (a display name may differ).
    matchName = st.programName;
    stageName = st.name;
  } else {
    if (!selected) return null;
    const row = at?.kind === "stage" ? at.index : s.stage;
    if (row === null || s.sequence.status !== "ready") return null;
    const nc = s.sequence.stages.columns.indexOf("name");
    const r = s.sequence.stages.rows[row];
    if (nc < 0 || !r) return null;
    matchName = stageName = String(r[nc] ?? "");
  }
  return activationSlot(s, matchName, stageName, byFem);
}

/**
 * `activationNow`'s memo: one slot both variants share. `selected` is not in the key, because the
 * computation does not read it: on a results phase both variants build the same key and return the
 * same object, and off the results phases only the `selected` variant reaches the memo.
 */
const activationSlot = memoSelector(
  (s: State, matchName: string, stageName: string, byFem: boolean) => [s.sequence, s.stageElements, s.definitions, matchName, stageName, byFem] as const,
  (_key, s, matchName, stageName, byFem): { activation: Activation; stageName: string } => {
    // An unstaged model has no activation to bind, so its pairing does not matter (#1754).
    const own = activationOf(s.sequence, s.stageElements, s.definitions, matchName);
    const activation: Activation =
      byFem && own.state !== "unstaged"
        ? {
            state: "unbound",
            reason: "the results pair with this model by fem_hash only (the mesh matches; they carry no model_hash), so they are not tied to this model's /sequence program",
          }
        : own;
    return { activation, stageName };
  },
);

type Filtered = Extract<Activation, { state: "filtered" }>;

/** `inactiveElements`'s memo, shared by both variants as `activationNow`'s is (the activation object is in its key). */
const inactiveSlot = memoSelector(
  (s: State, activation: Filtered, mesh: NonNullable<State["mesh"]>) => [activation, mesh, s.decls] as const,
  (_key, s, activation, mesh): { mask: Uint8Array; hidden: number; inactive: number } => {
    const tags = activation.inactiveTags;
    const mask = new Uint8Array(mesh.elements.length);
    mesh.elements.forEach((p, i) => {
      for (const m of s.decls[p]?.element?.metas ?? []) if (tags.has(m.tag)) mask[i] = 1;
    });
    return { mask, hidden: mask.reduce((n, v) => n + v, 0), inactive: tags.size };
  },
);

/**
 * The elements a `filtered` activation hides, as a mask over `mesh.elements`
 * (1 = not drawn); `hidden` counts the drawn elements it masks and
 * `inactive` the elements the stage does not have (a solid's interior
 * elements draw no face, so `hidden` can be the smaller). Null when the
 * phase shown has no `filtered` activation. The viewport draws through
 * renderer/visible.ts with it, the one visibility path; `selected` is
 * `activationNow`'s loads-overlay variant.
 */
export function inactiveElements(s: State, selected = false): { mask: Uint8Array; hidden: number; inactive: number } | null {
  const a = activationNow(s, selected);
  if (a?.activation.state === "filtered" && s.mesh) return inactiveSlot(s, a.activation, s.mesh);
  return unrunElements(s);
}

/**
 * On a results stage paired by `fem_hash` whose element ids are FEM ids, the model's cells the run
 * did not have: those whose FEM id the stage's `MODEL/ELEMENTS` does not list. A deck built with plain
 * `ops` on an apeGmsh mesh may leave mesh cells out (the shells a beam replaces); drawn, they would
 * stay undeformed and with no value. They are masked as a stage activation's inactive elements are.
 * Null anywhere else, or when the run has every cell.
 */
function unrunElements(s: State): { mask: Uint8Array; hidden: number; inactive: number } | null {
  const at = s.phase.at;
  if (at?.kind !== "results" || !s.mesh || !s.results) return null;
  const st = s.results.stages[at.stage];
  if (!st?.modelElements || st.elementIndexSpace !== "fem") return null;
  const p = resultsPairing(s);
  if (p.state !== "paired" || p.by !== "fem_hash") return null;
  return unrunSlot(s, st.modelElements, s.mesh);
}

const unrunSlot = memoSelector(
  (s: State, listed: readonly number[], mesh: NonNullable<State["mesh"]>) => [listed, mesh, s.decls] as const,
  (_key, s, listed, mesh): { mask: Uint8Array; hidden: number; inactive: number } | null => {
    const ran = new Set(listed);
    const mask = new Uint8Array(mesh.elements.length);
    let hidden = 0;
    mesh.elements.forEach((p, i) => {
      const id = s.decls[p]?.element?.femId;
      if (id !== null && id !== undefined && !ran.has(id)) {
        mask[i] = 1;
        hidden++;
      }
    });
    return hidden ? { mask, hidden, inactive: hidden } : null;
  },
);

/**
 * The inactive mask read over `count` elements. A mask of any other length
 * is refused (a RangeError naming both lengths), never clipped or padded: an
 * element past its end would be drawn as if it existed.
 */
export function inactiveMaskOver(inactive: { mask: Uint8Array } | null, count: number): Uint8Array | null {
  if (!inactive) return null;
  if (inactive.mask.length !== count) {
    throw new RangeError(`stage activation mask covers ${inactive.mask.length} elements and the mesh has ${count}: refused, not clipped`);
  }
  return inactive.mask;
}

/**
 * The `/opensees` stage whose patterns the loads overlay draws (its `index`,
 * or null for the global patterns), its label, and the results time. A
 * results stage is matched by its program name through `stageByName`, first
 * against /opensees/stages, then /sequence/stages; a name that list carries
 * twice pairs with no stage, and the label says why.
 */
export function resolveActiveStage(s: State): { index: number | null; label: string; time: number | null } {
  const at = s.phase.at;
  if (at?.kind === "results" && s.results) {
    const resSt = s.results.stages[at.stage];
    const time = resSt && resSt.kind !== "mode" && resSt.time[at.step] !== undefined ? resSt.time[at.step]! : null;
    let refused: string | null = null;
    // W4d #2843: matched by the program name; the label shows the stage's own (display) name.
    if (resSt && resSt.programName) {
      const defs = s.definitions?.stages ?? [];
      const d = stageByName(defs.map((st) => st.name), resSt.programName, "/opensees");
      if (d.state === "match") {
        const defMatch = defs[d.at]!;
        return { index: defMatch.index, label: `stage ${defMatch.index} · ${resSt.name || defMatch.name}`, time };
      }
      if (d.state === "ambiguous") refused = d.reason;
      else if (s.sequence.status === "ready") {
        const nameCol = s.sequence.stages.columns.indexOf("name");
        const orderCol = s.sequence.stages.columns.indexOf("order");
        if (nameCol >= 0) {
          const q = stageByName(s.sequence.stages.rows.map((r) => String(r[nameCol] ?? "")), resSt.programName, "/sequence");
          if (q.state === "match") {
            const ordCell = orderCol >= 0 ? s.sequence.stages.rows[q.at]![orderCol] : undefined;
            const ord = typeof ordCell === "number" ? ordCell : q.at;
            return { index: ord, label: `stage ${ord} · ${resSt.name || resSt.programName}`, time };
          }
          if (q.state === "ambiguous") refused = q.reason;
        }
      }
      if (refused !== null) return { index: null, label: `results · ${resSt.name || resSt.id} (refused: ${refused})`, time };
    }
    if (s.stage !== null) {
      return { index: s.stage, label: `stage ${s.stage}`, time };
    }
    return { index: null, label: resSt ? `results · ${resSt.name || resSt.id}` : "global patterns", time };
  }
  if (s.stage !== null) {
    const defSt = s.definitions?.stages.find((st) => st.index === s.stage);
    const label = defSt ? `stage ${defSt.index} · ${defSt.name}` : `stage ${s.stage}`;
    return { index: s.stage, label, time: null };
  }
  return { index: null, label: "global patterns", time: null };
}
