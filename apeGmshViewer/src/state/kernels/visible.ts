// Which drawn primitives the hidden set leaves visible: pure, so the
// viewport's rebuild decision is testable without a GPU.

import type { BlobStore } from "../blobs.ts";
import { activationNow, hiddenElementsOf, inactiveElements } from "../selectors.ts";
import type { ShownRule } from "../shownRule.ts";
import type { Decl, DeclPath, LegendEntry, MeshInfo, State } from "../types.ts";

/** The element ids and tags a step's `ON_ELEMENTS/ACTIVE` mask switches off, or null when it switches none off. */
function deactivatedOf(stepElementActive: { readonly ids: Float64Array; readonly active: Uint8Array } | null | undefined): Set<number> | null {
  if (!stepElementActive) return null;
  let out: Set<number> | null = null;
  const n = Math.min(stepElementActive.ids.length, stepElementActive.active.length);
  for (let k = 0; k < n; k++) {
    if (stepElementActive.active[k] === 0) {
      out ??= new Set<number>();
      out.add(stepElementActive.ids[k]!);
    }
  }
  return out;
}

/** Whether a step deactivates the element: by its fem id or by any of its OpenSees tags. */
const deactivates = (deactivated: ReadonlySet<number>, ef: NonNullable<Decl["element"]>): boolean =>
  (ef.femId !== null && deactivated.has(ef.femId)) || ef.metas.some((m) => deactivated.has(m.tag));

/** The stage-activation, per-step `ON_ELEMENTS/ACTIVE` mask, and hidden-declaration mask of the phase shown (V4b + Spotlight + ADR 0142 Slice 5), or null when nothing is masked. */
export function elementMaskOf(
  s: State,
  info: MeshInfo,
  blobs: BlobStore,
  stepElementActive?: { readonly ids: Float64Array; readonly active: Uint8Array } | null,
): ElementMask | null {
  const inactive = inactiveElements(s);
  const hiddenSet = hiddenElementsOf(s);
  const hasInactive = inactive !== null && inactive.hidden > 0;
  const legendDecls = new Set(info.legend.map((e) => e.decl).filter((d): d is DeclPath => d !== null));
  const hasNonLegendHidden =
    s.visibility.hidden.some((p) => !legendDecls.has(p) && s.decls[p]?.kind !== "physical_group") && hiddenSet.size > 0;
  const stepDeactivated = deactivatedOf(stepElementActive);
  if (!hasInactive && !hasNonLegendHidden && stepDeactivated === null) return null;
  let mask: Uint8Array;
  if (hasNonLegendHidden || stepDeactivated !== null) {
    mask = new Uint8Array(info.elements.length);
    for (let i = 0; i < info.elements.length; i++) {
      const declPath = info.elements[i]!;
      const inact = hasInactive ? inactive!.mask[i]! : 0;
      const hid = hasNonLegendHidden && hiddenSet.has(declPath) ? 1 : 0;
      let deact = 0;
      if (stepDeactivated !== null) {
        const ef = s.decls[declPath]?.element;
        if (ef && deactivates(stepDeactivated, ef)) deact = 1;
      }
      mask[i] = inact | hid | deact;
    }
  } else {
    mask = inactive!.mask;
  }
  return { mask, lineElement: blobs.i32(info.lineElement), triElement: blobs.i32(info.triElement) };
}

const sameSet = (a: ReadonlySet<unknown> | null, b: ReadonlySet<unknown> | null): boolean => a === b || (a !== null && b !== null && a.size === b.size && [...a].every((v) => b.has(v)));

class Shown implements ShownRule {
  private readonly decls: State["decls"];
  private readonly hidden: ReadonlySet<DeclPath>;
  private readonly inactiveTags: ReadonlySet<number> | null;
  private readonly deactivated: ReadonlySet<number> | null;

  constructor(decls: State["decls"], hidden: ReadonlySet<DeclPath>, inactiveTags: ReadonlySet<number> | null, deactivated: ReadonlySet<number> | null) {
    this.decls = decls;
    this.hidden = hidden;
    this.inactiveTags = inactiveTags;
    this.deactivated = deactivated;
    Object.freeze(this);
  }

  has(path: DeclPath): boolean {
    if (this.hidden.has(path)) return false;
    const ef = this.decls[path]?.element;
    if (this.inactiveTags && (ef?.metas ?? []).some((m) => this.inactiveTags!.has(m.tag))) return false;
    return !(this.deactivated && ef && deactivates(this.deactivated, ef));
  }

  sameAs(other: ShownRule): boolean {
    return other instanceof Shown && other.decls === this.decls && sameSet(this.hidden, other.hidden) && sameSet(this.inactiveTags, other.inactiveTags) && sameSet(this.deactivated, other.deactivated);
  }
}

/** The rule for `s` at a step whose `ON_ELEMENTS/ACTIVE` mask is `stepElementActive` (null: no mask). */
export function shownRuleOf(s: State, stepElementActive?: { readonly ids: Float64Array; readonly active: Uint8Array } | null): ShownRule {
  // By the activation's own tags, so an interior element (no drawn face, absent from `mesh.elements`) is judged too.
  const a = activationNow(s);
  return new Shown(s.decls, hiddenElementsOf(s), a && a.activation.state === "filtered" ? a.activation.inactiveTags : null, deactivatedOf(stepElementActive));
}

/** Original indices of the segments, triangles and outline edges to draw, in order. */
export interface Drawn {
  lineMap: Int32Array;
  triMap: Int32Array;
  /** null: every outline edge */
  edgeMask: Uint8Array | null;
}

/**
 * Elements hidden one by one (V4b stage activation, selectors.inactiveElements):
 * `mask[i]` is 1 for `mesh.elements[i]`, and `lineElement` / `triElement` map
 * each drawn primitive to its element.
 */
export interface ElementMask {
  mask: Uint8Array;
  lineElement: Int32Array;
  triElement: Int32Array;
}

/** The maps of the primitives whose legend row is not hidden and whose element is not masked. */
export function visibleMaps(
  legend: readonly LegendEntry[],
  hidden: readonly DeclPath[],
  lineGroup: Int32Array,
  triGroup: Int32Array,
  elements: ElementMask | null = null,
): { lineMap: Int32Array; triMap: Int32Array } {
  const set = new Set(hidden);
  const rowHidden = legend.map((e) => e.decl !== null && set.has(e.decl));
  const anyRow = rowHidden.some(Boolean);
  const keep = (group: Int32Array, element: Int32Array | null): Int32Array => {
    if (!anyRow && !element) return Int32Array.from(group.keys());
    const out: number[] = [];
    group.forEach((g, i) => {
      if (rowHidden[g]) return;
      if (element && elements!.mask[element[i]!]) return;
      out.push(i);
    });
    return Int32Array.from(out);
  };
  return { lineMap: keep(lineGroup, elements?.lineElement ?? null), triMap: keep(triGroup, elements?.triElement ?? null) };
}

/** Whether two draws show the same primitives (the contents, not the counts: two groups of equal size differ). */
export function sameDrawn(a: { lineMap: Int32Array; triMap: Int32Array }, b: { lineMap: Int32Array; triMap: Int32Array }): boolean {
  const same = (x: Int32Array, y: Int32Array) => x.length === y.length && x.every((v, i) => v === y[i]);
  return same(a.lineMap, b.lineMap) && same(a.triMap, b.triMap);
}

/**
 * Which outline edges to keep when faces are hidden: an outline edge is a
 * side of some polygon, and a polygon's sides are sides of its fan
 * triangles, so an edge stays iff it is a side of a visible triangle.
 * Vertices are matched by their float32 coordinates, which both buffers
 * share.
 */
export function edgeMask(triPositions: Float32Array, edgePositions: Float32Array, triMap: Int32Array): Uint8Array {
  const vid = new Map<string, number>();
  const id = (a: Float32Array, o: number) => {
    const k = `${a[o]},${a[o + 1]},${a[o + 2]}`;
    let v = vid.get(k);
    if (v === undefined) vid.set(k, (v = vid.size));
    return v;
  };
  const sides = new Set<number>();
  const key = (a: number, b: number) => (a < b ? a * 4294967296 + b : b * 4294967296 + a);
  for (const t of triMap) {
    const v0 = id(triPositions, 9 * t), v1 = id(triPositions, 9 * t + 3), v2 = id(triPositions, 9 * t + 6);
    sides.add(key(v0, v1)).add(key(v1, v2)).add(key(v2, v0));
  }
  const n = edgePositions.length / 6;
  const mask = new Uint8Array(n);
  for (let e = 0; e < n; e++) mask[e] = sides.has(key(id(edgePositions, 6 * e), id(edgePositions, 6 * e + 3))) ? 1 : 0;
  return mask;
}
