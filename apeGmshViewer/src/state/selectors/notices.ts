// Split from state/selectors.ts (VR4-f): a pure move; the barrel re-exports every name.
import { type ArtifactInfo, type LayerFailure, type SequenceZone, type State, type ZoneStatus } from "../types.ts";
import { activationNotice, activationNow, resultsPairing } from "../activation.ts";
import { indexOf } from "../search.ts";
import { memoryNotice } from "../memory.ts";
import { pairSessions } from "../../schema/geometry.ts";
import { pairingNotice, particleNotices } from "../results.ts";
import { aemNotices } from "../aem.ts";
import { toolNotices } from "../tools.ts";
import { type ContourView, baseName } from "./base.ts";
import { contourView } from "./contour.ts";
import { deformNotice } from "./deform.ts";

/** The header's summary of the model artifact, or null when none is loaded. */
export function modelSummary(s: State): { name: string; stats: string } | null {
  const a = s.artifacts.model;
  if (!a || a.status !== "ready") return null;
  const v = (z: string) => {
    const st = a.zones[z];
    return st?.status === "ready" ? st.version : null;
  };
  const ops = v("opensees");
  return {
    name: a.path.split(/[\\/]/).pop() ?? a.path,
    stats:
      `${a.counts.nodes.toLocaleString()} nodes · ${a.counts.cells.toLocaleString()} cells` +
      (a.counts.opsOnly ? ` (+${a.counts.opsOnly.toLocaleString()} OpenSees-only)` : "") +
      ` · neutral ${v("neutral") ?? "?"}` +
      (ops ? ` · opensees ${ops}` : " · no /opensees"),
  };
}

/** Loud reader and mesh warnings of every artifact. */
export function warningsOf(s: State): string[] {
  const out: string[] = [];
  for (const a of Object.values(s.artifacts)) if (a) out.push(...a.warnings);
  if (s.mesh) out.push(...s.mesh.warnings);
  return out;
}

/**
 * The zones a reader refused, as one sentence each (never a blank view), then
 * (VR5-u7, #3275) a results file the results host refused, with its reason
 * verbatim, then (#3471) the layers that could not be drawn. A failed model has its own surface (`failureOf`, the empty card).
 */
export function refusalsOf(s: State): string[] {
  const out: string[] = [];
  for (const [kind, a] of Object.entries(s.artifacts) as [string, ArtifactInfo | null][]) {
    if (!a) continue;
    for (const [zone, st] of Object.entries(a.zones) as [string, ZoneStatus][]) {
      if (st.status !== "refused") continue;
      out.push(
        `${kind} file written by ${st.newer ? "a newer" : "an older"} apeGmsh: its ${zone} zone is version ${st.version}, ` +
          `this app reads ${st.accepted} (${st.reason})`,
      );
    }
  }
  const r = s.artifacts.results;
  if (r?.status === "failed") out.push(`results file ${baseName(r.path)} was not read: ${r.error ?? "no reason was given"}`);
  out.push(...s.layerFailures.map(layerFailureLine));
  return out;
}

/** #3471: the line for a layer that threw while it was drawn, and so is hidden. */
export const layerFailureLine = (f: LayerFailure): string => `Not drawn, because of an error in the app: ${f.layer} (${f.why}). The rest of the picture is up to date.`;

/**
 * Whether the geometry sibling may be drawn, and the notice when it may not
 * (h5-schema.md, the pairing rule): it pairs with the model only when both
 * carry an equal `/meta/session_id`. With no model open it is drawn alone;
 * while the model is still loading it waits, with no notice.
 */
export function geometryPairing(s: State): { draw: boolean; notice: string | null } {
  const g = s.geometry;
  if (!g) return { draw: false, notice: null };
  const m = s.artifacts.model;
  if (!m) return { draw: true, notice: null };
  if (m.status !== "ready") return { draw: false, notice: null };
  const p = pairSessions(m.sessionId, g.sessionId, baseName(g.path));
  return p.paired ? { draw: true, notice: null } : { draw: false, notice: `Geometry not drawn: ${p.reason}.` };
}

/** The rows of `/sequence/stages`: what `State.stage` indexes (0 when the zone is not ready). */
export const stageCount = (seq: SequenceZone): number => (seq.status === "ready" ? seq.stages.rows.length : 0);

/**
 * What a `/sequence/stages` row is, to tell whether a re-read still has the
 * same stage at that index: its `order`, `name` and `source` cells (the
 * whole row when a column is missing). Null when the index is not a row.
 */
export function stageIdentity(seq: SequenceZone, index: number): string | null {
  if (seq.status !== "ready" || !Number.isInteger(index) || index < 0 || index >= seq.stages.rows.length) return null;
  const row = seq.stages.rows[index]!;
  const at = ["order", "name", "source"].map((c) => seq.stages.columns.indexOf(c));
  return JSON.stringify(at.includes(-1) ? row : at.map((i) => row[i]));
}

/** Notices that are not warnings: the stale-geometry notice, and (V4b) why results or their stage activation are not drawn. */
/** VU9a (ADR 0132 D6, OQ5): the banner line naming the file an unreadable workspace was renamed aside to. */
export function workspaceAsideNotice(aside: string): string {
  const name = aside.split(/[\\/]/).pop() ?? aside;
  const file = name.replace(/\.unreadable-[0-9TZ-]+$/, "");
  return `${file} was not a readable workspace: it was moved aside to ${name}, unchanged, before the save wrote a new ${file}. Nothing was overwritten.`;
}

export function noticesOf(s: State): string[] {
  const out: string[] = [];
  const n = geometryPairing(s).notice;
  if (n) out.push(n);
  // While the model of the set is still being read, "no model is open" would only flash.
  if (s.results && s.artifacts.model?.status !== "opened") {
    const p = pairingNotice(resultsPairing(s), baseName(s.results.path));
    if (p) out.push(p);
  }
  const a = activationNow(s);
  if (a) {
    const t = activationNotice(a.activation, a.stageName);
    if (t) out.push(t);
  }
  // V4c1: nodal components refused one by one on the stage shown, and a contour pick a re-read cleared.
  const at = s.phase.at;
  const st = at?.kind === "results" ? s.results?.stages[at.stage] : undefined;
  for (const r of st?.refusedNodal ?? []) out.push(`Nodal component ${r.component} not read: ${r.reason}.`);
  // V4c2a: element components refused one by one on the stage shown, and why a picked element field is not drawn.
  for (const g of st?.gauss ?? []) for (const r of g.refused) out.push(`Element component ${r.component} of group ${g.id} not read: ${r.reason}.`);
  const ev = contourView(s);
  if (ev.state === "refused") out.push(ev.code === "combination" || ev.code === "difference" || ev.code === "user" ? `Contour not drawn: ${ev.reason}.` : `Element contour refused: ${ev.reason}.`);
  // VF (#2940): a gauss_node pick drawn cell_averaged says so.
  if (ev.state === "element" && ev.fallback) out.push(fallbackNotice(ev));
  // VU10: a newer manifest's banner (ADR 0132 D2), and the nodes a difference cannot give a value.
  if (s.variants.study?.newer) out.push(s.variants.study.newer);
  // VU9a (ADR 0132 D2, D6): a newer workspace is shown read-only, and an unreadable one moved aside is named, once per rename.
  const ws = s.workspace;
  if (ws.read?.status === "ready" && ws.read.readOnly) out.push(ws.read.readOnly);
  if (ws.aside !== null) out.push(workspaceAsideNotice(ws.aside));
  if (ev.state === "difference" && ev.missing > 0) {
    out.push(`Difference: ${ev.missing.toLocaleString()} of ${ev.nodes.toLocaleString()} nodes have no value in one of the two variants; they are drawn as no data.`);
  }
  if (s.contour.notice) out.push(s.contour.notice);
  // V4d: drawn nodes the deformed shape leaves undeformed, or why it is not drawn.
  const d = deformNotice(s);
  if (d) out.push(d);
  // ADR 0134 D5: the particles drawn, how they are coloured, and what of them is not drawn.
  out.push(...particleNotices(s));
  // ADR 0142 D5: the AEM blocks/interfaces drawn, scalar range, and interface/debris counts.
  out.push(...aemNotices(s));
  // ADR 0137 D4 (#3057): memory short for the model on screen or being loaded.
  const mem = s.memory !== null && s.memory.path === s.artifacts.model?.path ? memoryNotice(s.memory) : null;
  if (mem) out.push(mem);
  // ADR 0137 H1: tool windows that stopped, were refused or are paused.
  out.push(...toolNotices(s));
  return out;
}

/** VF (#2940): the banner's line for the groups of a `gauss_node` contour drawn `cell_averaged` (their element means). */
export function fallbackNotice(v: Extract<ContourView, { state: "element" }>): string {
  const f = v.fallback;
  if (!f) throw new Error(`fallbackNotice: element field ${v.field} is drawn as asked (${v.topology})`);
  const extrapolated = v.groups.filter((g) => g.nGauss > 1 && !f.groups.includes(g.id)).map((g) => g.id);
  const rest = extrapolated.length ? ` Group(s) ${extrapolated.join(", ")} are extrapolated to the nodes (gauss_node) as asked.` : "";
  return (
    `Element contour ${v.field}: group(s) ${f.groups.join(", ")} cannot be extrapolated to the nodes (gauss_node), so each of their elements ` +
    `gives its mean to its corners (cell_averaged), averaged at the nodes.${rest} Why: ${f.reason}.`
  );
}
