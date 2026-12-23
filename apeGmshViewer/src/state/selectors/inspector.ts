// Split from state/selectors.ts (VR4-f): a pure move; the barrel re-exports every name.
import { type Chain, type ChainNode, type Field } from "../../chain/resolve.ts";
import { type Decl, type DeclPath, type LegendEntry, type Pick, type State } from "../types.ts";
import { type Lookup, elementFields, elementLinks } from "../decls.ts";
import { type OpsFamily } from "../../model/types.ts";
import { type SpotlightView, spotlightViewOf as spotlightViewWith } from "../spotlight.ts";
import { colourGroupOfElement, elementsOfDecl, ungroupedElementsOf } from "../search.ts";
import { roleColouring } from "../roles.ts";
import { fixedRangeFrom } from "./contour.ts";

function lookupOf(s: State): Lookup {
  // Tags are not keys of the state; an element's links are followed by the
  // same table the loader used, over the objects the state holds.
  let byTag: Map<string, DeclPath[]> | null = null;
  let byH5: Map<string, DeclPath> | null = null;
  const build = () => {
    byTag = new Map();
    byH5 = new Map();
    for (const d of Object.values(s.decls)) {
      if (d.tag === null) continue;
      const key = `${d.kind}:${d.tag}`;
      (byTag.get(key) ?? byTag.set(key, []).get(key)!).push(d.path);
      byH5.set(d.h5, d.path);
    }
  };
  return {
    byTag: (family: OpsFamily, tag: number) => {
      if (!byTag) build();
      return byTag!.get(`${family}:${tag}`) ?? [];
    },
    byH5: (path: string) => {
      if (!byH5) build();
      return byH5!.get(path) ?? null;
    },
  };
}

/** A declaration as a chain node, with the links that could be followed as children. */
function nodeOf(s: State, d: Decl, via: Field | null, problems: string[], seen: Set<DeclPath>, nodes: readonly number[] | null): ChainNode {
  let fields: readonly Field[] = d.fields, links = d.links, refs = d.refs;
  if (d.element) {
    const hasOpensees = s.artifacts.model?.zones["opensees"]?.status === "ready";
    const l = elementLinks(d.element, hasOpensees, lookupOf(s));
    const npe = d.element.cell ? (s.blocks[d.element.cell.block]?.npe ?? null) : null;
    fields = elementFields(d.element, d.element.groups.map((g) => s.decls[g]?.name ?? g), nodes, npe);
    links = l.links;
    refs = l.refs;
    problems.push(...l.problems);
  } else {
    problems.push(...d.problems);
  }
  const children: ChainNode[] = [];
  for (const [key, to] of Object.entries(refs)) {
    const child = s.decls[to];
    if (!child) throw new Error(`${d.path}: ref ${key} points at ${to}, which is not a declaration`);
    const link = links[key];
    if (!link) throw new Error(`${d.path}: ref ${key} has no link field`);
    if (seen.has(to)) {
      problems.push(`${d.path}: ${key} -> ${to} closes a cycle`);
      continue;
    }
    children.push(nodeOf(s, child, link, problems, new Set([...seen, to]), null));
  }
  if (d.kind === "physical_group" || d.kind === "label") throw new Error(`${d.path}: a ${d.kind} has no definition chain`);
  return {
    role: d.kind,
    name: d.name,
    nameSource: d.nameSource,
    type: d.type,
    path: d.h5,
    via,
    fields: [...fields],
    children,
  };
}

/**
 * What Spotlight (`Ctrl+K`) renders for `s` (state/spotlight.ts), handed the
 * range a pick of "fixed" starts from (`fixedRangeFrom`): the palette cannot
 * read the contour view itself, which this module holds (VF2-d, #2956).
 */
export function spotlightViewOf(s: State): SpotlightView {
  return spotlightViewWith(s, fixedRangeFrom);
}

/**
 * The definition chain of an element or an OpenSees object, or null when the
 * path is not declared or is a group (a group has members, not a chain).
 */
export function chainOf(s: State, path: DeclPath, nodes: readonly number[] | null = null): Chain | null {
  const d = s.decls[path];
  if (!d || d.kind === "physical_group" || d.kind === "label") return null;
  const problems: string[] = [];
  const root = nodeOf(s, d, null, problems, new Set([path]), nodes);
  return { root, problems };
}

/** The pick of a selected declaration, if it is selected (its node tags come from it). */
const pickOf = (s: State, decl: DeclPath): Pick | undefined => s.selection.picks.find((p) => p.decl === decl);

/** Maximum number of individual unpinned definition chains rendered before switching to a batch summary card. */
export const MAX_INSPECTED_CHAINS = 4;

/** What the inspector shows: the pinned declarations, then the selection (up to MAX_INSPECTED_CHAINS unpinned chains). */
export function inspected(s: State): { decl: DeclPath; pinned: boolean; chain: Chain }[] {
  const out: { decl: DeclPath; pinned: boolean; chain: Chain }[] = [];
  for (const p of s.inspector.pinned) {
    const chain = chainOf(s, p, pickOf(s, p)?.nodes ?? null);
    if (chain) out.push({ decl: p, pinned: true, chain });
  }
  const unpinned = s.selection.decls.filter(
    (p) => !s.inspector.pinned.includes(p) && s.decls[p] !== undefined && s.decls[p]!.kind !== "physical_group" && s.decls[p]!.kind !== "label",
  );
  if (unpinned.length <= MAX_INSPECTED_CHAINS) {
    for (const p of unpinned) {
      const chain = chainOf(s, p, pickOf(s, p)?.nodes ?? null);
      if (chain) out.push({ decl: p, pinned: false, chain });
    }
  }
  return out;
}

/** Summary card data for any pinned or selected physical_group or label declaration. */
export interface InspectedGroup {
  readonly decl: DeclPath;
  readonly pinned: boolean;
  readonly kind: "physical_group" | "label";
  readonly name: string;
  readonly h5: string;
  readonly dim: number;
  readonly tag: number;
  readonly count: number;
  readonly hidden: boolean;
}

export function inspectedGroupsOf(s: State): InspectedGroup[] {
  const out: InspectedGroup[] = [];
  const seen = new Set<DeclPath>();
  const add = (p: DeclPath, pinned: boolean) => {
    if (seen.has(p)) return;
    const d = s.decls[p];
    if (!d || (d.kind !== "physical_group" && d.kind !== "label") || !d.group) return;
    seen.add(p);
    out.push({
      decl: p,
      pinned,
      kind: d.kind,
      name: d.name,
      h5: d.h5,
      dim: d.group.dim,
      tag: d.group.tag,
      count: d.group.count,
      hidden: s.visibility.hidden.includes(p),
    });
  };
  for (const p of s.inspector.pinned) add(p, true);
  for (const p of s.selection.decls) add(p, false);
  return out;
}

/** Summary card data when a batch selection holds more than MAX_INSPECTED_CHAINS declarations. */
export interface InspectedBatch {
  readonly count: number;
  readonly elementCount: number;
  readonly kinds: readonly string[];
  readonly types: readonly string[];
  readonly groups: readonly string[];
  readonly decls: readonly DeclPath[];
}

export function inspectedBatchOf(s: State): InspectedBatch | null {
  const unpinned = s.selection.decls.filter(
    (p) => !s.inspector.pinned.includes(p) && s.decls[p] !== undefined && s.decls[p]!.kind !== "physical_group" && s.decls[p]!.kind !== "label",
  );
  if (unpinned.length <= MAX_INSPECTED_CHAINS) return null;
  const kinds = new Set<string>();
  const types = new Set<string>();
  const groups = new Set<string>();
  const elems = new Set<DeclPath>();
  for (const p of unpinned) {
    const d = s.decls[p];
    if (!d) continue;
    kinds.add(d.kind);
    types.add(d.type);
    for (const g of d.element?.groups ?? []) groups.add(s.decls[g]?.name ?? g);
    for (const e of elementsOfDecl(s, p)) elems.add(e);
  }
  return {
    count: unpinned.length,
    elementCount: elems.size,
    kinds: [...kinds],
    types: [...types].slice(0, 8),
    groups: [...groups].slice(0, 8),
    decls: unpinned,
  };
}

export const legendOf = (s: State): LegendEntry[] => s.mesh?.legend ?? [];

/** The colour-by-role legend: the roles the file records, the unassigned row, and whether it records any. */
export const roleLegendOf = (s: State): { legend: LegendEntry[]; fileHasRoles: boolean } | null => {
  const r = roleColouring(s);
  return r ? { legend: r.legend, fileHasRoles: r.fileHasRoles } : null;
};

/** The elements a legend row colours: its group's own, or those of the two rows with no group (with a cell, and OpenSees-only). */
const legendRowElements = (s: State, e: LegendEntry): DeclPath[] => {
  if (e.decl !== null) return elementsOfDecl(s, e.decl).filter((p) => colourGroupOfElement(s, s.decls[p]!) === e.decl);
  const opsOnly = e.name === "(OpenSees-only, no cell)";
  return ungroupedElementsOf(s).filter((p) => (s.decls[p]!.element!.femId === null) === opsOnly);
};

/** What a click on a legend row hides or shows. A group hides by its own path; showing it also shows its elements an isolate hid by name. */
export const legendRowDecls = (s: State, e: LegendEntry, hide: boolean): DeclPath[] =>
  e.decl === null ? legendRowElements(s, e) : hide ? [e.decl] : [e.decl, ...legendRowElements(s, e)];

/** Whether a legend row is off: its group is hidden, or, with no group, every element it stands for. */
export const legendRowHidden = (s: State, e: LegendEntry): boolean => {
  if (s.visibility.hidden.length === 0) return false;
  if (e.decl !== null) return s.visibility.hidden.includes(e.decl);
  const hidden = new Set(s.visibility.hidden);
  const own = legendRowElements(s, e);
  return own.length > 0 && own.every((p) => hidden.has(p));
};
