// From a ModelFile to the `fileLoaded` payload: the declarations keyed by
// path, the name index, the render blobs and the artifact record. This is
// the one place that turns the reader's typed arrays into BlobRefs; after it
// runs, the state holds no array of the file.

import type { ElementRef } from "../chain/resolve.ts";
import { buildMesh, colourGroups, type MeshBuffers } from "../mesh/build.ts";
import { opsOnlyNodes } from "../mesh/membrane.ts";
import type { Group, ModelFile, OpsFamily, OpsObject, Param, SequenceZone } from "../model/types.ts";
import { runOfTag } from "../model/tagRuns.ts";
import { sourceOfRow, type ProvenanceZone } from "../schema/provenance.ts";
import type { BlobStore } from "./blobs.ts";
import { buildingState } from "./building.ts";
import { cellPath, elementLinks, objectDecl, objectPaths, opsRowPath, type Lookup } from "./decls.ts";
import { buildFrameExtrusion } from "./frameExtrusion.ts";
import { shellThicknessOf } from "./shellThickness.ts";
import { groupAdjacency } from "./adjacency.ts";
import { assignSlots, NO_GROUP, OPS_ONLY, slotColour } from "./palette.ts";
import { emptyRecord } from "./reduce.ts";
import type { ArtifactInfo, BlockInfo, Decl, DeclPath, DeclSource, ElementFacts, LegendEntry, Lineage, MeshInfo, ModelLoad, ProvenanceEntry, StageElements, ZoneStatus } from "./types.ts";
import { parseDeclaredUnits } from "./units.ts";

/** The legend rows that are not a physical group (build.ts names them). */
const NO_GROUP_ROW = "(no physical group)";
const OPS_ONLY_ROW = "(OpenSees-only, no cell)";

export const groupPath = (g: Group, kind: "physical_group" | "label"): DeclPath => `mesh/${kind}/${g.name}`;

function addName(names: Record<string, DeclPath[]>, name: string, path: DeclPath): void {
  (names[name] ??= []).push(path);
}

type ObjectIds = Map<OpsObject, { path: DeclPath; name: string; nameSource: string }>;

/**
 * Key each OpenSees object by the archive's own declaration key when the
 * file carries `/opensees/decls` (opensees 2.25+): the key of the run in
 * `decls/tags` that owns the object's `(family, tag)`, the same key
 * `/provenance` and `decl_params` use. Without it, the app would mint its
 * own `#k` (reader listing order, from 0) that disagrees with the archive's
 * (declaration order, from 1). A file below 2.25 keeps the listing keys.
 * Two objects of one declaration (a fan-out shares its spec's key) keep the
 * key for the first and take `<key>@<tag>` after it. An object no run owns is
 * refused (the reader already refuses such a file, read.ts), and so is a key
 * two objects would share: no declaration is ever overwritten.
 */
function archiveKeys(model: ModelFile, ids: ObjectIds): ObjectIds {
  const table = model.opensees?.definitions.decls;
  if (!table) return ids;
  const out: ObjectIds = new Map();
  const taken = new Set<DeclPath>();
  for (const [obj, id] of ids) {
    const run = runOfTag(table.tags, obj.family, obj.tag);
    if (!run) throw new Error(`${obj.path}: /opensees/decls/tags has no run for ${obj.family} ${obj.tag}`);
    const key = table.records[run.decl]!.key;
    const path = taken.has(key) ? `${key}@${obj.tag}` : key;
    if (taken.has(path)) throw new Error(`${obj.path}: declaration key ${path} is already taken by another object`);
    taken.add(path);
    out.set(obj, { ...id, path });
  }
  return out;
}

/** Build the declarations and the name index of a model. Exported for the tests; `loadModel` calls it. */
export function declarationsOf(model: ModelFile, blobs: BlobStore, warnings: string[]): { decls: Record<DeclPath, Decl>; names: Record<string, DeclPath[]> } {
  // Null-prototype records: a group or alias named `constructor` is a key, not Object.prototype's.
  const decls = emptyRecord<Decl>();
  const names = emptyRecord<DeclPath[]>();

  // Groups and labels: one decl each, their element ids as a blob.
  for (const [kind, list] of [["physical_group", model.physicalGroups], ["label", model.labels]] as const) {
    for (const g of list) {
      const path = groupPath(g, kind);
      if (path in decls) throw new Error(`${g.path}: a second ${kind} named "${g.name}"`);
      decls[path] = {
        path,
        kind,
        type: kind,
        name: g.name,
        nameSource: `${g.path} (group name)`,
        h5: g.path,
        tag: null,
        params: [g.dim, g.tag],
        refs: {},
        links: {},
        problems: [],
        fields: [
          { label: "dim", value: String(g.dim), source: `${g.path}@dim`, interpreted: false },
          { label: "tag", value: String(g.tag), source: `${g.path}@tag`, interpreted: false },
          { label: "elements", value: String(g.elementIds.length), source: `${g.path}/element_ids`, interpreted: false },
        ],
        group: { dim: g.dim, tag: g.tag, count: g.elementIds.length, ids: blobs.put(`model${g.path}/element_ids`, g.elementIds) },
      };
      addName(names, g.name, path);
    }
  }

  // OpenSees objects.
  const ids = archiveKeys(model, objectPaths(model, warnings));
  const byTag = new Map<string, DeclPath[]>();
  const byH5 = new Map<string, DeclPath>();
  for (const [obj, id] of ids) {
    const key = `${obj.family}:${obj.tag}`;
    (byTag.get(key) ?? byTag.set(key, []).get(key)!).push(id.path);
    byH5.set(obj.path, id.path);
  }
  const lookup: Lookup = {
    byTag: (family: OpsFamily, tag: number) => byTag.get(`${family}:${tag}`) ?? [],
    byH5: (path: string) => byH5.get(path) ?? null,
  };
  for (const [obj, id] of ids) {
    const computedOutline = obj.family === "section" ? model.opensees?.computedOutlines?.[obj.tag] : undefined;
    decls[id.path] = objectDecl(obj, id, lookup, computedOutline);
    if (id.nameSource === "/opensees/names") addName(names, id.name, id.path);
  }

  // Elements: the element_meta rows joined to each cell by fem_eids, and the
  // physical groups that contain it.
  const hasOpensees = model.opensees !== null;
  const metaByFem = new Map<number, { type: string; tag: number; h5: string; row: number; args: readonly Param[] }[]>();
  for (const meta of model.opensees?.elementMeta ?? []) {
    meta.femEids.forEach((fe, row) => {
      if (fe < 0) return;
      const hit = { type: meta.type, tag: meta.ids[row]!, h5: meta.path, row, args: meta.args[row] ?? [] };
      const list = metaByFem.get(fe);
      if (list) list.push(hit);
      else metaByFem.set(fe, [hit]);
    });
  }
  const groupsByFem = new Map<number, DeclPath[]>();
  for (const g of model.physicalGroups) {
    const path = groupPath(g, "physical_group");
    for (const e of g.elementIds) {
      const list = groupsByFem.get(e);
      if (list) list.push(path);
      else groupsByFem.set(e, [path]);
    }
  }
  model.blocks.forEach((b, block) => {
    const h5 = `/elements/${b.alias}`;
    for (let row = 0; row < b.ids.length; row++) {
      const femId = b.ids[row]!;
      const path = cellPath(femId);
      if (path in decls) throw new Error(`${h5}/ids[${row}]: FEM id ${femId} is declared twice`);
      // No node copy: the cell's tags are a range of State.blocks[block].connectivity (decision 15).
      const facts: ElementFacts = {
        femId,
        cell: { alias: b.alias, block, row },
        inlineNodes: NONE,
        groups: groupsByFem.get(femId) ?? NONE,
        metas: metaByFem.get(femId) ?? NONE,
      };
      decls[path] = elementDecl(path, h5, `element ${femId}`, facts, hasOpensees, lookup);
    }
  });
  model.opensees?.elementMeta.forEach((meta) => {
    meta.femEids.forEach((fe, row) => {
      if (fe >= 0) return;
      const path = opsRowPath(meta.type, row);
      const facts: ElementFacts = {
        femId: null,
        cell: null,
        inlineNodes: opsOnlyNodes(meta, row),
        groups: NONE,
        metas: [{ type: meta.type, tag: meta.ids[row]!, h5: meta.path, row, args: meta.args[row] ?? NONE }],
      };
      decls[path] = elementDecl(path, meta.path, `element ${meta.ids[row]}`, facts, hasOpensees, lookup);
    });
  });
  return { decls, names };
}

/** Shared frozen empties: an element decl carries no per-element copy of them. */
const NONE: readonly never[] = Object.freeze([]);
const NO_REFS: Readonly<Record<string, never>> = Object.freeze(Object.create(null) as Record<string, never>);

function elementDecl(path: DeclPath, h5: string, name: string, facts: ElementFacts, hasOpensees: boolean, lookup: Lookup): Decl {
  // Only the refs are kept per element; the chain selector re-derives the
  // link fields and the problems from the facts when the element is shown.
  const { refs } = elementLinks(facts, hasOpensees, lookup, true);
  const first = facts.metas[0];
  return {
    path,
    kind: "element",
    type: first?.type ?? (hasOpensees ? "(mesh only)" : "(no OpenSees type)"),
    name,
    nameSource: h5,
    h5,
    tag: null,
    params: first?.args ?? NONE,
    refs: Object.keys(refs).length ? refs : NO_REFS,
    links: NO_REFS,
    problems: NONE,
    fields: NONE,
    element: facts,
  };
}

/** The neutral-zone blocks with their connectivity as blobs. */
export function blocksOf(model: ModelFile, blobs: BlobStore): BlockInfo[] {
  return model.blocks.map((b) => ({
    alias: b.alias,
    code: b.code,
    npe: b.npe,
    connectivity: blobs.put(`model/elements/${b.alias}/connectivity`, b.connectivity, [b.ids.length, b.npe]),
  }));
}

/** The decl path a mesh ref (a drawn primitive's element) points at. */
function pathOfRef(model: ModelFile, r: ElementRef): DeclPath {
  if (r.kind === "fem") return cellPath(model.blocks[r.blockIndex]!.ids[r.row]!);
  return opsRowPath(model.opensees!.elementMeta[r.metaIndex]!.type, r.row);
}

/** The render blobs, the per-primitive element and legend indices, and the coloured legend. */
export function meshInfoOf(
  model: ModelFile,
  mesh: MeshBuffers,
  blobs: BlobStore,
  decls: Readonly<Record<DeclPath, Decl>> = emptyRecord(),
): MeshInfo {
  // Legend: build.ts's rows (most elements first). Groups that are neighbours
  // in the view (an element of each shares a node) get contrasting slots of
  // the office palette (R2, the #1330 ruling); the adjacency is kept in the
  // state so the assignment can be checked and never lives in a view.
  const { byElement, order } = colourGroups(model);
  const groups = mesh.legend.filter((e) => e.name !== NO_GROUP_ROW && e.name !== OPS_ONLY_ROW);
  const rowOf = new Map(groups.map((e, i) => [e.name, i]));
  const adjacency = groupAdjacency(model, byElement, order.length)
    .map(([a, b]): [number, number] | null => {
      const ra = rowOf.get(order[a]!), rb = rowOf.get(order[b]!);
      return ra === undefined || rb === undefined ? null : ra < rb ? [ra, rb] : [rb, ra];
    })
    .filter((p): p is [number, number] => p !== null)
    .sort((p, q) => p[0] - q[0] || p[1] - q[1]);
  const slots = assignSlots(groups.length, adjacency);
  const legend: LegendEntry[] = mesh.legend.map((e) => {
    const gi = rowOf.get(e.name);
    if (gi !== undefined) {
      const slot = slots[gi]!;
      const { color, ring } = slotColour(slot);
      return { decl: `mesh/physical_group/${e.name}`, name: e.name, color, elements: e.elements, cue: ring === 0 ? null : "stripe", slot };
    }
    return { decl: null, name: e.name, color: e.name === NO_GROUP_ROW ? NO_GROUP : OPS_ONLY, elements: e.elements, cue: null, slot: null };
  });
  const legendIndex = new Map(legend.map((e, i) => [e.name, i]));
  const noGroupRow = legendIndex.get(NO_GROUP_ROW) ?? -1;
  const opsOnlyRow = legendIndex.get(OPS_ONLY_ROW) ?? -1;

  const elements: DeclPath[] = [];
  const elementIndex = new Map<string, number>();
  const index = (refs: ElementRef[], what: string): { element: Int32Array; group: Int32Array } => {
    const element = new Int32Array(refs.length);
    const group = new Int32Array(refs.length);
    refs.forEach((r, i) => {
      const key = r.kind === "fem" ? `f${r.blockIndex}:${r.row}` : `o${r.metaIndex}:${r.row}`;
      let ei = elementIndex.get(key);
      if (ei === undefined) {
        ei = elements.length;
        elementIndex.set(key, ei);
        elements.push(pathOfRef(model, r));
      }
      element[i] = ei;
      let gi: number;
      if (r.kind === "ops") gi = opsOnlyRow;
      else {
        const og = byElement.get(model.blocks[r.blockIndex]!.ids[r.row]!);
        gi = og === undefined ? noGroupRow : (legendIndex.get(order[og]!) ?? -1);
      }
      if (gi < 0) throw new Error(`${what}[${i}]: no legend row for its colour group`);
      group[i] = gi;
    });
    return { element, group };
  };
  const lines = index(mesh.lineRefs, "lineRefs");
  const tris = index(mesh.triRefs, "triRefs");
  const lineElementIds = Int32Array.from(mesh.lineRefs, (r) => (r.kind === "fem" ? model.blocks[r.blockIndex]!.ids[r.row]! : -1));
  const ext = buildFrameExtrusion({
    linePositions: mesh.linePositions,
    lineNodes: mesh.lineNodes,
    lineElementIds,
    lineRefs: mesh.lineRefs,
    decls,
    definitions: model.opensees?.definitions ?? null,
    elementMeta: model.opensees?.elementMeta ?? null,
    ndm: model.meta.ndm === 2 ? 2 : model.meta.ndm === 3 ? 3 : null,
  });
  const frameTriElement = Int32Array.from(ext.frameTriSegments, (s) => lines.element[s]!);
  const frameTriGroup = Int32Array.from(ext.frameTriSegments, (s) => lines.group[s]!);
  const shells = shellThicknessOf(model, mesh.triRefs, decls);

  return {
    linePositions: blobs.put("model/mesh/linePositions", mesh.linePositions, [mesh.lineRefs.length, 6]),
    triPositions: blobs.put("model/mesh/triPositions", mesh.triPositions, [mesh.triRefs.length, 9]),
    edgePositions: blobs.put("model/mesh/edgePositions", mesh.edgePositions, [mesh.edgePositions.length / 6, 6]),
    lineElement: blobs.put("model/mesh/lineElement", lines.element),
    triElement: blobs.put("model/mesh/triElement", tris.element),
    lineGroup: blobs.put("model/mesh/lineGroup", lines.group),
    triGroup: blobs.put("model/mesh/triGroup", tris.group),
    // V4c1: the node tag of every drawn vertex (mesh/build.ts), what a contour colours through.
    vertexNodes: {
      line: blobs.put("model/mesh/lineNodes", mesh.lineNodes),
      tri: blobs.put("model/mesh/triNodes", mesh.triNodes),
      // V4d: the node tag of every outline-edge vertex, what the deformed shape moves the edges through.
      edge: blobs.put("model/mesh/edgeNodes", mesh.edgeNodes),
    },
    frameExtrusion: {
      triPositions: blobs.put("model/mesh/frameTriPositions", ext.frameTriPositions, [ext.frameTriSegments.length, 9]),
      triNodes: blobs.put("model/mesh/frameTriNodes", ext.frameTriNodes),
      triSegments: blobs.put("model/mesh/frameTriSegments", ext.frameTriSegments),
      triElementIds: blobs.put("model/mesh/frameTriElementIds", ext.frameTriElementIds),
      triElement: blobs.put("model/mesh/frameTriElement", frameTriElement),
      triGroup: blobs.put("model/mesh/frameTriGroup", frameTriGroup),
      edgePositions: blobs.put("model/mesh/frameEdgePositions", ext.frameEdgePositions, [ext.frameEdgeSegments.length, 6]),
      edgeNodes: blobs.put("model/mesh/frameEdgeNodes", ext.frameEdgeNodes),
      edgeSegments: blobs.put("model/mesh/frameEdgeSegments", ext.frameEdgeSegments),
      extrudedSegmentMask: blobs.put("model/mesh/extrudedSegmentMask", ext.extrudedSegmentMask),
      clearLinePositions: blobs.put("model/mesh/clearLinePositions", ext.clearLinePositions, [mesh.lineRefs.length, 6]),
      offsetLinePositions: blobs.put("model/mesh/offsetLinePositions", ext.offsetLinePositions, [ext.offsetLineSegments.length, 6]),
      offsetLineNodes: blobs.put("model/mesh/offsetLineNodes", ext.offsetLineNodes),
      offsetLineSegments: blobs.put("model/mesh/offsetLineSegments", ext.offsetLineSegments),
      offsetJointPositions: blobs.put("model/mesh/offsetJointPositions", ext.offsetJointPositions, [ext.offsetJointSegments.length, 3]),
      offsetJointNodes: blobs.put("model/mesh/offsetJointNodes", ext.offsetJointNodes),
      offsetJointSegments: blobs.put("model/mesh/offsetJointSegments", ext.offsetJointSegments),
      hasExtrudableFrames: ext.hasExtrudableFrames,
      hasJointOffsets: ext.hasJointOffsets,
      extrusionSkippedUnoriented: ext.skippedUnorientedCount,
    },
    ...(shells.count > 0 ? { shellThickness: { tri: blobs.put("model/mesh/shellTriThickness", shells.triThickness), count: shells.count } } : {}),
    elements,
    legend,
    adjacency,
    center: mesh.center,
    radius: mesh.radius,
    counts: mesh.counts,
    warnings: mesh.warnings,
  };
}

/**
 * Join /provenance records onto the declarations, by decl path. Unnamed
 * objects (`#k`) are never joined: the app's `#k` is the reader's listing
 * order and /provenance's is the declaration order, so the same key can name
 * two objects (selectors.sourceFor says so to the user). A record for a
 * family the app does not model (a fix, a pattern) joins nothing; that is
 * expected, not an error.
 */
export function joinProvenance(decls: Record<DeclPath, Decl>, zone: ProvenanceZone): number {
  let joined = 0;
  for (const [i, path] of zone.records.path.entries()) {
    if (path.includes("/#")) continue;
    const d = decls[path];
    if (!d) continue;
    const source = declSourceOf(zone, i);
    if (!source) continue;
    decls[path] = { ...d, provenance: source };
    joined++;
  }
  return joined;
}

/** Where go-to-source jumps for `records` row `i`: its site, else its script line; null when it has neither. */
function declSourceOf(zone: ProvenanceZone, i: number): DeclSource | null {
  const r = sourceOfRow(zone, i);
  if (!r.ok) return null;
  const at = r.site ?? r.script!;
  return {
    file: at.file,
    line: at.line,
    function: at.function,
    sha256: at.sha256,
    recorded: at.recorded,
    script: r.script && r.site ? { file: r.script.file, line: r.script.line } : null,
  };
}

/**
 * Every /provenance record as a listing entry, in capture order. Synthesised
 * records are kept (the listing shows them by default); a synthesised
 * object's source is the user's call of the verb that made it.
 */
export function provenanceEntries(zone: ProvenanceZone): ProvenanceEntry[] {
  const rows = zone.records.path.map((key, i): ProvenanceEntry => ({
    key,
    origin: zone.records.origin[i]!,
    seq: zone.records.seq[i]!,
    source: declSourceOf(zone, i),
  }));
  return rows.sort((a, b) => a.seq - b.seq);
}

/** The /sequence zone as the model artifact's zone status: `absent` is "not in this file", never an error. */
export function sequenceStatus(z: SequenceZone): ZoneStatus {
  switch (z.status) {
    case "absent":
      return { status: "absent" };
    case "ready":
      return { status: "ready", version: z.version };
    case "refused":
      return { status: "refused", version: z.version, accepted: z.accepted, newer: z.newer, reason: z.reason };
    default: {
      const unknown: never = z;
      throw new Error(`sequenceStatus: unknown /sequence state ${JSON.stringify(unknown)}`);
    }
  }
}

/**
 * Everything `fileLoaded` carries for a model artifact. `provenance` is the
 * file's /provenance zone when main read it (null: the file has none);
 * `provenanceRefused` is the zone's status when main could not read it (the
 * model loads all the same, without sources).
 */
export function loadModel(
  model: ModelFile,
  blobs: BlobStore,
  provenance: ProvenanceZone | null = null,
  provenanceRefused: ZoneStatus | null = null,
  /** V4b: the model's /meta/lineage and the tags of its /sequence element rows, as main read them */
  results: { lineage: Lineage | null; stageElements: StageElements; warnings?: string[] } = { lineage: null, stageElements: { status: "none" } },
): ModelLoad {
  const warnings: string[] = [...model.warnings, ...(results.warnings ?? [])];
  const mesh = buildMesh(model);
  const { decls, names } = declarationsOf(model, blobs, warnings);
  if (provenance) {
    warnings.push(...provenance.warnings);
    joinProvenance(decls, provenance);
  }
  // A malformed zone is loud (the banner), not an "older apeGmsh" refusal.
  if (provenanceRefused?.status === "malformed") {
    warnings.push(`/provenance is malformed and was not read (go-to-source is off): ${provenanceRefused.reason}`);
  }
  const sid = model.meta["session_id"];
  const info: ArtifactInfo = {
    path: model.path,
    status: "ready",
    error: null,
    stale: false,
    sizeBytes: model.sizeBytes,
    readMs: model.readMs,
    zones: {
      neutral: { status: "ready", version: model.neutralVersion },
      opensees: model.opensees ? { status: "ready", version: model.opensees.version } : { status: "absent" },
      provenance: provenanceRefused ?? (provenance ? { status: "ready", version: provenance.version } : { status: "absent" }),
      sequence: sequenceStatus(model.sequence),
    },
    sessionId: typeof sid === "string" ? sid : null,
    warnings: [...warnings, ...mesh.warnings],
    counts: {
      nodes: model.nodeIds.length,
      cells: model.blocks.reduce((a, b) => a + b.ids.length, 0),
      opsOnly: mesh.counts.opsOnly,
    },
  };
  return {
    info,
    decls,
    names,
    blocks: blocksOf(model, blobs),
    mesh: meshInfoOf(model, mesh, blobs, decls),
    provenance: provenance ? provenanceEntries(provenance) : [],
    provenanceOrigin: provenance?.originColumn ?? false,
    definitions: model.opensees ? model.opensees.definitions : null,
    ...(model.loads ? { neutralLoads: model.loads } : {}),
    sequence: model.sequence,
    building: buildingState(model.building),
    lineage: results.lineage,
    stageElements: results.stageElements,
    units: parseDeclaredUnits(model.meta["units"]),
  };
}
