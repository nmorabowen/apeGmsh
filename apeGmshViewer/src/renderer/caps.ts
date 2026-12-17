// The cut face of a solid (V4e3, #1904; ADR 0083 S3): a cap on each section
// plane that cuts a volumetric mesh. Clipping discards fragments, so a plane
// through a solid opens onto an empty box; the cap fills it with the slice
// of the drawn solid cells (state/slice.ts), deformed as drawn and carrying
// the contour on screen.
//
// - Source: the volumetric cells (tet, hex, wedge, pyramid) of the model's
//   neutral blocks, minus the cells the legend hides or the stage has not
//   activated, over the full node table (`MeshInfo.nodes`: the cut meets
//   interior nodes no drawn face has). A shell, beam or 2-D mesh has none:
//   it gets no cap and the panel says so, never a fake fill.
// - Values: the contour's own, at each cell corner: a nodal field's node
//   value, an element field's cell value (`gauss_cell`, `element_mean`: the
//   cap is coloured per cell) or its carried corner value (the node-located
//   modes), through the same join and plan as the surfaces. The cap's clim,
//   colormap and no-data colour are the contour's. No data stays no data
//   (state/slice.ts), never 0. With no contour the cap is one flat fill.
//   VF-a (#2939): as the surfaces, a cap samples the colormap per fragment
//   from per-vertex ramp coordinates (renderer/colormapTexture.ts), so a
//   coarse cut shows only ramp colours, never an RGB blend between corners.
// - Trim and exemption: each cap is cut by the other active planes
//   geometrically (`sliceSolids`' trims) and is clip-exempt (the stamping in
//   renderer/clip.ts skips its subtree): it lies on its own plane, where the
//   GPU's keep-or-discard is a coin toss. It steps CAP_STEP of its own extent
//   into the discarded half, so it never speckles against a coplanar face or
//   the V4e2 gizmo quad (the Qt S3 measurement).
// - When: on drag-release and on a step change, never per drag tick; mid-drag
//   the caps are hidden. A change of clim or colormap alone recolours the
//   caps without slicing again.
// - ADR 0145 S5: everything a cap reads of the scene is the viewport's SceneInputs: the nodes where the mesh draws them
//   (`x.points.nodes`, the solid table moved by the displacement the positions were drawn with), the cells the mesh
//   shows (`x.drawn.shown`: the hidden set, stage activation and the step's own deactivation), the planes (`x.planes`),
//   the held step and columns, and the theme. A cap holds no key of its own: it is built from a list of the objects it
//   read (`capReads`), compared by identity, and re-sliced when one is replaced.
// - ADR 0143 S1b (D5, design brief §3.1.4): the flat fill is the active
//   theme's `capFill`, and each cap draws its cut outline (the slice's
//   boundary edges, 1 px `capEdge`), so the cut reads as a section in a
//   drawing: a fill bounded by ink.

import * as THREE from "three";
import type { BlobStore } from "../state/blobs.ts";
import { capHalfSpacesOf, halfSpacesOf, type HalfSpace } from "../state/clip.ts";
import { columnOf, elementCellValues, gaussCellValues, isNodeTopology, vertexValues } from "../state/contour.ts";
import { applyPlan, cornerVertexValues, planFor, vertexCorners } from "../state/extrapolation.ts";
import type { ShownRule } from "../state/shownRule.ts";
import { ALL_SOLIDS_HIDDEN, contourView, deformView, NO_NODE_TABLE, NO_SOLID_CELLS, type ContourView } from "../state/selectors.ts";
import { SOLID_CORNERS, SOLID_SHAPES, sliceSolids, sliceExtent, solidShapeOf, type Slice, type Solids } from "../state/slice.ts";
import type { ClipState, Decl, DeclPath, MeshInfo, State } from "../state/types.ts";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";
import { LineSegments2 } from "three/addons/lines/LineSegments2.js";
import { LineSegmentsGeometry } from "three/addons/lines/LineSegmentsGeometry.js";
import { hexToRgb, themeTokens, toHexNumber, type ThemeMode } from "../theme/tokens.ts";
import { colormapTexture, noDataRamp, primitiveRamp, rampUv, toLinear } from "./colormapTexture.ts";
import { elementJoinAt, userResultOnHand, type StepValues } from "./contour.ts";
import type { SceneDrawn, SceneInputs } from "./sceneInputs.ts";

/** How far a cap steps into the discarded half: a fraction of its own extent (the Qt S3 measurement: less speckles against the gizmo quad). */
export const CAP_STEP = 1e-3;

/** The cut outline's width (CSS px). */
const CAP_EDGE_PX = 1;

/** The flat fill of a cap with no contour (sRGB 0..1): the theme's `capFill` (its concrete tone), never the no-data grey. */
export const capFill = (mode: ThemeMode): readonly [number, number, number] => hexToRgb(themeTokens(mode).capFill);

const FILL_TEXTURES = new Map<ThemeMode, THREE.DataTexture>();

/** The flat fill as a one-texel texture (linear): a cap with no contour samples it as a contoured cap samples its colormap. One per theme. */
export function capFillTexture(mode: ThemeMode): THREE.DataTexture {
  let t = FILL_TEXTURES.get(mode);
  if (t) return t;
  t = new THREE.DataTexture(Float32Array.from([...capFill(mode).map(toLinear), 1]), 1, 1, THREE.RGBAFormat, THREE.FloatType);
  t.name = `cap fill (${mode})`;
  t.colorSpace = THREE.NoColorSpace;
  t.magFilter = THREE.NearestFilter;
  t.minFilter = THREE.NearestFilter;
  t.generateMipmaps = false;
  t.needsUpdate = true;
  FILL_TEXTURES.set(mode, t);
  return t;
}

/**
 * The boundary of a slice: the edges used by one triangle only (6 numbers per
 * edge). Two cells' polygons meet along a shared cut segment whose ends each
 * cell computed on its own, so the ends are matched to a grid of 1e-7 of the
 * slice's extent, never compared bit for bit; the fan's inner diagonals are
 * shared by two triangles of one cell. What is left is the outline of the cut
 * solid: its outer boundary, its holes, and the trims of the other planes.
 */
export function sliceOutline(positions: Float64Array, extent: number): Float32Array {
  const q = 1e-7 * (extent || 1);
  const key = (i: number) => `${Math.round(positions[3 * i]! / q)},${Math.round(positions[3 * i + 1]! / q)},${Math.round(positions[3 * i + 2]! / q)}`;
  const edges = new Map<string, { n: number; a: number; b: number }>();
  const nv = positions.length / 3;
  for (let t = 0; t + 2 < nv; t += 3) {
    for (const [a, b] of [[t, t + 1], [t + 1, t + 2], [t + 2, t]] as const) {
      const ka = key(a), kb = key(b);
      if (ka === kb) continue;
      const k = ka < kb ? `${ka}|${kb}` : `${kb}|${ka}`;
      const e = edges.get(k);
      if (e) e.n++;
      else edges.set(k, { n: 1, a, b });
    }
  }
  const out: number[] = [];
  for (const e of edges.values()) {
    if (e.n !== 1) continue;
    for (const i of [e.a, e.b]) out.push(positions[3 * i]!, positions[3 * i + 1]!, positions[3 * i + 2]!);
  }
  return Float32Array.from(out);
}


/** The volumetric cells of one mesh read, over the full node table. */
export interface SolidTable {
  solids: Solids;
  /** per cell, its FEM id and its declaration */
  fem: Float64Array;
  decl: DeclPath[];
  /** per corner, its node tag */
  cornerNodes: Float64Array;
  /** the node table: ids and reference coordinates (3 per node) */
  ids: Float64Array;
  xyz: Float64Array;
}

// ADR 0145 D2: the table and the drawn subset are memos keyed by the object they are built from (one build per key
// change, VR5-e2: test/contour/memoSlots.test.ts), never a module slot every viewport and every fresh run shares.

const sameKey = (a: readonly unknown[], b: readonly unknown[]): boolean => a.length === b.length && a.every((k, i) => k === b[i]);

/** The table of each mesh read, under the declarations and blocks it was built from. */
const tables = new WeakMap<MeshInfo, { key: readonly unknown[]; value: SolidTable | { none: string } }>();

/** The volumetric cells of the state's mesh (once per read), or why there are none. */
export function solidTable(s: Pick<State, "decls" | "blocks" | "mesh">, blobs: BlobStore): SolidTable | { none: string } {
  const mesh = s.mesh;
  if (!mesh) return { none: "no mesh is loaded" };
  const key = [s.decls, s.blocks];
  const held = tables.get(mesh);
  if (held && sameKey(held.key, key)) return held.value;
  const value = buildTable(s, blobs);
  tables.set(mesh, { key, value });
  return value;
}

function buildTable(s: Pick<State, "decls" | "blocks" | "mesh">, blobs: BlobStore): SolidTable | { none: string } {
  const mesh = s.mesh!;
  if (mesh.counts.solidCells === 0) return { none: NO_SOLID_CELLS };
  if (!mesh.nodes) return { none: NO_NODE_TABLE };
  const ids = blobs.get(mesh.nodes.ids), xyz = blobs.get(mesh.nodes.xyz);
  if (!(ids instanceof Float64Array) || !(xyz instanceof Float64Array)) throw new TypeError("caps: the node table is not f64");
  const row = new Map<number, number>();
  ids.forEach((id, i) => row.set(id, i));
  const conn = new Map<number, Float64Array>();
  const shape: number[] = [], start: number[] = [0], slot: number[] = [], fem: number[] = [], decl: DeclPath[] = [], corner: number[] = [];
  for (const d of Object.values(s.decls)) {
    const cell = d.element?.cell;
    if (!cell) continue;
    const b = s.blocks[cell.block];
    if (!b) throw new Error(`caps: ${d.path} names block ${cell.block}, which the state does not have`);
    const sh = solidShapeOf(b.code);
    if (sh === null) continue;
    let c = conn.get(cell.block);
    if (!c) {
      const x = blobs.get(b.connectivity);
      if (!(x instanceof Float64Array)) throw new TypeError(`blob ${b.connectivity.id} is not f64`);
      conn.set(cell.block, (c = x));
    }
    const nc = SOLID_CORNERS[sh];
    const rows: number[] = [];
    for (let k = 0; k < nc; k++) {
      const r = row.get(c[cell.row * b.npe + k]!);
      if (r === undefined) break; // a tag not in /nodes: mesh/build.ts warns and draws no face of it either
      rows.push(r);
    }
    if (rows.length !== nc) continue;
    shape.push(SOLID_SHAPES.indexOf(sh));
    for (const r of rows) {
      slot.push(r);
      corner.push(ids[r]!);
    }
    start.push(slot.length);
    fem.push(d.element!.femId ?? NaN);
    decl.push(d.path);
  }
  if (!shape.length) return { none: NO_SOLID_CELLS };
  return {
    solids: { shape: Uint8Array.from(shape), start: Int32Array.from(start), slot: Int32Array.from(slot) },
    fem: Float64Array.from(fem),
    decl,
    cornerNodes: Float64Array.from(corner),
    ids,
    xyz,
  };
}

/** Which cells are drawn (1) under the mesh's own rule `shown`; null when every cell is. */
export function shownCells(shown: ShownRule, t: SolidTable): Uint8Array | null {
  const out = new Uint8Array(t.decl.length);
  let off = false;
  t.decl.forEach((p, i) => {
    const on = shown.has(p);
    out[i] = on ? 1 : 0;
    if (!on) off = true;
  });
  return off ? out : null;
}

/** The cells of `t` that `mask` keeps (all when null), with their FEM ids and corner node tags. */
export function subsetOf(t: SolidTable, mask: Uint8Array | null): { solids: Solids; fem: Float64Array; cornerNodes: Float64Array; cornerCell: Int32Array } {
  const n = t.solids.shape.length;
  const cornerCellOf = (solids: Solids) => {
    const out = new Int32Array(solids.slot.length);
    for (let c = 0; c + 1 < solids.start.length; c++) out.fill(c, solids.start[c]!, solids.start[c + 1]!);
    return out;
  };
  if (!mask) return { solids: t.solids, fem: t.fem, cornerNodes: t.cornerNodes, cornerCell: cornerCellOf(t.solids) };
  const shape: number[] = [], start: number[] = [0], slot: number[] = [], fem: number[] = [], corner: number[] = [];
  for (let c = 0; c < n; c++) {
    if (!mask[c]) continue;
    shape.push(t.solids.shape[c]!);
    for (let k = t.solids.start[c]!; k < t.solids.start[c + 1]!; k++) {
      slot.push(t.solids.slot[k]!);
      corner.push(t.cornerNodes[k]!);
    }
    start.push(slot.length);
    fem.push(t.fem[c]!);
  }
  const solids = { shape: Uint8Array.from(shape), start: Int32Array.from(start), slot: Int32Array.from(slot) };
  return { solids, fem: Float64Array.from(fem), cornerNodes: Float64Array.from(corner), cornerCell: cornerCellOf(solids) };
}

/** The drawn cells of each table, under the drawn set they were taken for. */
const subsets = new WeakMap<SolidTable, { drawn: SceneDrawn; value: ReturnType<typeof subsetOf> }>();

/** The drawn cells of `t` (`shownCells`, `subsetOf`), once per table and drawn set: a scrub reuses them every step. */
function shownSubset(drawn: SceneDrawn, t: SolidTable): ReturnType<typeof subsetOf> {
  const held = subsets.get(t);
  if (held && held.drawn === drawn) return held.value;
  const value = subsetOf(t, shownCells(drawn.shown, t));
  subsets.set(t, { drawn, value });
  return value;
}

/**
 * What the caps were drawn from, as lists of the objects they read (ADR 0145 D2), each compared by identity: `cuts`
 * (what the planes cut), `slice` (everything the cut and its values are made of, `cuts` included) and `colour` (how values
 * become colours). A cap is sliced again when a `slice` term was replaced, recoloured when only a `colour` term was.
 */
interface CapReads {
  cuts: readonly unknown[];
  slice: readonly unknown[];
  colour: readonly unknown[];
}

/** Whether two reads lists hold the same objects (`Object.is`: a NaN range is the same range). */
const sameReads = (a: readonly unknown[] | undefined, b: readonly unknown[]): boolean => a !== undefined && a.length === b.length && a.every((v, i) => Object.is(v, b[i]));

/**
 * What the contour's values (and so the cap's slice) are made of, by the objects the pass reads. The step's data only
 * where a value comes from it: a flat fill, and the shape (which `x.points` names), do not follow the step. A column
 * contour (a combination, a difference, a user result) is named by its key, and `capInputs` waits until the column
 * on hand (`SceneInputs.held`) is the one the key names: while it waits nothing is kept as built, so each sync asks again.
 */
function valueReads(v: ContourView, x: SceneInputs): readonly unknown[] {
  switch (v.state) {
    case "off":
      return ["fill"];
    // VR5-j8: a failed step range is a slice term of its own, so the same key measured later is sliced again. The
    // step key names the file, stage, step, field, component and (an element field) the node-located mode; the join
    // of an element field's rows is named by those, the mesh and the read count.
    case "ready":
      return ["ready", x.held.step, v.reads, v.keys.step, v.stepFailed];
    case "element":
      return ["element", x.held.step, v.reads, v.keys.step, v.stepFailed];
    case "combination":
      return ["combination", v.key];
    case "difference":
      return ["difference", v.key];
    case "user":
      return ["user", v.key, v.read];
    default:
      return ["no-data", v.reason];
  }
}

/**
 * What a clip state cuts, as a value: the half-spaces (capped, then trimming) and whether the cut face is drawn. Two
 * states that cut alike are equal, so the gizmo, the grid, a notice or a refused event (which replace the state and
 * move no plane) never slice a cap again. Made at each read, as the planes' own list is: no memo, so no module state.
 */
function cutKeyOf(c: ClipState): string {
  return JSON.stringify([c.applyCuts, c.cutFace, capHalfSpacesOf(c)]);
}

/** What the caps show: the objects each rebuild is keyed on; null when no cap is wanted. */
export function capReads(s: State, x: SceneInputs): CapReads | null {
  // ADR 0143 Amendment 2: only the section planes are capped; a building cut's planes only trim the caps.
  const { capped } = capHalfSpacesOf(x.planes);
  if (!x.drawn || !x.points || !x.planes.cutFace || !capped.length || s.phase.at?.kind === "geometry" || s.visibility.opacity <= 0) return null;
  const v = contourView(s);
  const cuts = [cutKeyOf(x.planes)];
  const colour: readonly unknown[] =
    v.state === "off" ? ["fill"] : "clim" in v ? [v.clim.min, v.clim.max, v.cmap] : ["no-data"];
  return { cuts, colour, slice: [...cuts, s.mesh, s.decls, s.blocks, x.drawn, x.points, ...valueReads(v, x)] };
}

/** The positions, values and cuts of one cap pass, or `wait` while the step shown is not all here, or why there is no cap. */
export type CapInputs =
  | { solids: Solids; fem: Float64Array; xyz: Float64Array; values: Float64Array | null; cuts: HalfSpace[]; trims: HalfSpace[] }
  | { wait: true }
  | { none: string };

const stepIsShown = (s: State, step: StepValues | null): step is StepValues => {
  const at = s.phase.at;
  return at?.kind === "results" && step !== null && step.stage === at.stage && step.step === at.step;
};

function row(step: StepValues, name: string, what: string): Float64Array {
  const r = step.nodal[name];
  if (!(r instanceof Float64Array)) throw new Error(`${what}: the step data has no ${name}`);
  return r;
}

/**
 * The cap pass's inputs from the state, the blobs and the viewport's SceneInputs: the node table where the mesh draws
 * it, the cells it draws, the held step and the column contours' values on hand (a column contour waits until its
 * column is the read shown), and the planes.
 */
export function capInputs(s: State, blobs: BlobStore, x: SceneInputs): CapInputs {
  // Every column the contour may colour from, read up front: the registry keys the caps on each (layers/registry.ts).
  const { combination, difference, userResult, step } = x.held;
  const t = solidTable(s, blobs);
  if ("none" in t) return t;
  if (!x.drawn || !x.points || !x.positions) return { none: "no mesh is loaded" };
  // Wait, before any work, while the shape shown is not that of the step shown (the mesh holds the last one it drew until the displacement is made), and while the step's data and measured range are not all here.
  const d = deformView(s);
  const deformed = d.state === "loading" || d.state === "ready" || d.state === "partial";
  const v = contourView(s);
  if (v.state === "combination" && combination?.key !== v.key) return { wait: true };
  if (v.state === "difference" && difference?.key !== v.key) return { wait: true };
  if (v.state === "user" && userResultOnHand(v, userResult) === null) return { wait: true };
  if (deformed && x.positions.disp?.key !== d.keys.disp) return { wait: true };
  if ((v.state === "ready" || v.state === "element") && !stepIsShown(s, step)) return { wait: true };
  // VR5-j8: a step whose range could not be measured is never coloured, so the caps say why instead of waiting
  // (the planes panel's sentence: selectors `cutFaceNote`).
  if ((v.state === "ready" || v.state === "element") && v.stepFailed !== null) return { none: `No cap: the contour's step range could not be measured: ${v.stepFailed}` };
  if ((v.state === "ready" || v.state === "element") && !v.stepMeasured) return { wait: true };
  if (v.state === "element" && (step!.element !== v.component.key || !step!.gauss)) return { wait: true };
  const sub = shownSubset(x.drawn, t);
  if (!sub.solids.shape.length) return { none: ALL_SOLIDS_HIDDEN };
  // Positions: the node table where the mesh draws it (a node with no displacement stays put, as it is drawn).
  const xyz = x.points.nodes(t.ids, t.xyz);
  let values: Float64Array | null;
  switch (v.state) {
    case "off":
      values = null;
      break;
    case "ready": {
      if (!stepIsShown(s, step)) throw new Error("caps: a contour value pass without its step");
      const ids = blobs.get(v.nodeIds);
      if (!(ids instanceof Float64Array)) throw new TypeError(`contour: ${v.nodeIds.id} is not f64`);
      values = vertexValues(sub.cornerNodes, columnOf(ids), v.component.datasets.map((n) => row(step, n, "contour")), v.component.magnitude);
      break;
    }
    case "element": {
      if (!stepIsShown(s, step)) throw new Error("caps: a contour value pass without its step");
      const gauss = v.groups.map((g) => {
        const x = step.gauss![g.id];
        if (!(x instanceof Float64Array)) throw new Error(`element contour: the step data has no ${v.component.key} for group ${g.id}`);
        return x;
      });
      const at = elementJoinAt(s, v, blobs);
      if (isNodeTopology(v.topology)) {
        const plan = planFor({ ...v, topology: v.topology }, s, blobs);
        // Each corner a one-vertex primitive of its own cell: the cell's corner at that node (discrete) or the node's average.
        const corners = vertexCorners(plan, at, sub.fem, sub.cornerCell, sub.cornerNodes, 1);
        values = cornerVertexValues(plan, applyPlan(plan, gauss), corners);
      } else {
        const cell = elementCellValues(sub.fem, at, v.groups.map((g, i) => gaussCellValues(gauss[i]!, g.nElements, g.nGauss)));
        values = Float64Array.from(sub.cornerCell, (c) => cell[c]!);
      }
      break;
    }
    case "combination": {
      // Checked above: the column on hand is the read shown.
      const held = combination!.column;
      values = vertexValues(sub.cornerNodes, columnOf(held.ids), [held.values], false);
      break;
    }
    case "difference": {
      // Checked above: the column on hand is the read shown.
      const held = difference!;
      values = vertexValues(sub.cornerNodes, columnOf(held.ids), [held.values], false);
      break;
    }
    case "user": {
      // Checked above: the column on hand is the read shown.
      const held = userResultOnHand(v, userResult)!;
      values = vertexValues(sub.cornerNodes, columnOf(held.ids), [held.values], false);
      break;
    }
    default:
      values = new Float64Array(sub.solids.slot.length).fill(NaN);
  }
  const { capped, uncapped } = capHalfSpacesOf(x.planes);
  return { solids: sub.solids, fem: sub.fem, xyz, values, cuts: capped, trims: uncapped };
}

/**
 * How a cap is shaded (VF-a): per-vertex texture coordinates and the texture
 * they index. A contour's are its ramp coordinates (the contour's clim and
 * no-data rule) into its colormap; no contour is the flat fill.
 */
export function capShade(slice: Slice, view: ContourView, mode: ThemeMode = "dark"): { u: Float32Array; texture: THREE.DataTexture } {
  const n = slice.cell.length;
  switch (view.state) {
    case "off":
      return { u: new Float32Array(3 * n).fill(0.5), texture: capFillTexture(mode) };
    case "ready":
    case "element":
    case "combination":
    case "difference":
    case "user":
      return { u: primitiveRamp(slice.values!, Int32Array.from({ length: n }, (_, i) => i), 3, view.clim).u, texture: colormapTexture(view.cmap) };
    case "unavailable":
    case "refused":
    case "not-yet":
      // No data: the no-data texel, which every colormap's texture has.
      return { u: noDataRamp(3 * n), texture: colormapTexture("jet") };
    default: {
      const unknown: never = view;
      throw new Error(`caps: unknown contour view ${JSON.stringify(unknown)}`);
    }
  }
}

/** One cap drawn: its plane, its slice, its mesh and its outline. */
interface Cap {
  cut: HalfSpace;
  slice: Slice;
  mesh: THREE.Mesh;
  outline: LineSegments2;
}

/** The caps of the viewport: one mesh per cutting plane through a solid, under one clip-exempt group. */
export class CapLayer {
  readonly root = new THREE.Group();
  /** `sliceSolids` calls so far (F-SETTLED counts them; the capture reports them) */
  slices = 0;
  /** why there is no cap although one is wanted (a shell model, every cell hidden); null otherwise */
  note: string | null = null;
  private caps: Cap[] = [];
  /** What the caps on screen were drawn from (`capReads` at the last sync that drew them). */
  private built: CapReads | null = null;
  /** One material for every cap (a re-slice makes geometry only); its colour dims them with the model, its map is the shade's texture. */
  private readonly material = new THREE.MeshStandardMaterial({ map: capFillTexture("dark"), side: THREE.DoubleSide, roughness: 0.75, metalness: 0 });
  /** One material for every cap's outline: 1 px `capEdge`, in CSS px (resolution from the viewport's `setSize`). */
  private readonly edgeMaterial = new LineMaterial({ linewidth: CAP_EDGE_PX, worldUnits: false, color: toHexNumber(themeTokens("dark").capEdge) });
  private mode: ThemeMode = "dark";

  constructor() {
    this.root.name = "section caps";
    // renderer/clip.ts skips this subtree: no plane cuts a cap (it is trimmed by the others itself).
    this.root.userData["clipExempt"] = true;
    this.root.visible = false;
  }

  /** How many caps are drawn now. */
  get count(): number {
    return this.root.visible ? this.caps.length : 0;
  }

  /** The caps show what `s` and `x` ask for: none when they want none, else what they read is what the caps were drawn from (not waiting on a step, not held by a drag). */
  settledFor(s: State, x: SceneInputs): boolean {
    const k = capReads(s, x);
    if (!k) return this.caps.length === 0 && !this.root.visible;
    return sameReads(this.built?.slice, k.slice) && sameReads(this.built?.colour, k.colour) && this.material.opacity === s.visibility.opacity;
  }

  /** The caps as drawn (tests, capture). */
  get drawn(): readonly { cut: HalfSpace; slice: Slice; mesh: THREE.Mesh; outline: LineSegments2 }[] {
    return this.caps;
  }

  /** The theme's `capFill` and `capEdge` (ADR 0143 S1b; read from `SceneInputs.theme`): a flat cap repainted, every outline recoloured. True when it changed. */
  private applyTheme(mode: ThemeMode): boolean {
    if (mode === this.mode) return false;
    const was = this.mode;
    this.mode = mode;
    this.edgeMaterial.color.setHex(toHexNumber(themeTokens(mode).capEdge));
    // A flat cap samples the fill texture: the new theme's. A contoured one keeps its colormap.
    if (this.material.map === capFillTexture(was)) this.material.map = capFillTexture(mode);
    return this.caps.length > 0;
  }

  /** The outlines' resolution: the canvas in CSS px, so 1 px is one CSS px at any DPR. */
  setSize(width: number, height: number): void {
    this.edgeMaterial.resolution.set(width, height);
  }

  /**
   * Follow the scene: hidden while a plane is dragged, sliced again when what
   * is cut changed (planes, cells, positions, values), recoloured when only
   * the colour did, kept while the step shown is still on its way. True
   * when the drawing changed.
   */
  sync(s: State, blobs: BlobStore, x: SceneInputs, dragging: boolean): boolean {
    const themed = this.applyTheme(x.theme);
    const reads = capReads(s, x);
    if (!reads) {
      this.note = null;
      const had = this.caps.length > 0 || this.root.visible;
      this.clear();
      this.built = null;
      return had;
    }
    if (dragging) {
      if (!this.root.visible) return themed;
      this.root.visible = false;
      return true;
    }
    const opacityChanged = this.applyOpacity(s.visibility.opacity);
    if (sameReads(this.built?.slice, reads.slice)) {
      let changed = themed || (!this.root.visible && this.caps.length > 0) || (this.caps.length > 0 && opacityChanged);
      this.root.visible = this.caps.length > 0;
      if (!sameReads(this.built?.colour, reads.colour)) {
        const view = contourView(s);
        for (const c of this.caps) this.paint(c, view);
        this.built = reads;
        changed = true;
      }
      return changed;
    }
    const inputs = capInputs(s, blobs, x);
    if ("wait" in inputs) {
      // The step is on its way: keep the caps while they are still on the same planes, else hide them.
      const show = sameReads(this.built?.cuts, reads.cuts) && this.caps.length > 0;
      const changed = themed || show !== this.root.visible || (show && opacityChanged);
      this.root.visible = show;
      return changed;
    }
    this.clear();
    this.built = reads;
    if ("none" in inputs) {
      this.note = inputs.none;
      return true;
    }
    this.note = null;
    const view = contourView(s);
    inputs.cuts.forEach((cut, i) => {
      // Trimmed by every other cutting plane: the other section planes and a building view's (which get no cap of their own).
      const trims = [...inputs.cuts.filter((_, j) => j !== i), ...inputs.trims];
      this.slices++;
      const slice = sliceSolids(inputs.solids, inputs.xyz, inputs.values, cut, trims);
      if (!slice) return; // the plane cuts no drawn cell: no cap, never an empty one
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(Float32Array.from(slice.positions), 3));
      g.setAttribute("uv", new THREE.BufferAttribute(new Float32Array((2 * slice.positions.length) / 3), 2));
      // Flat: every vertex has the plane's normal (lit the same from either side: the material is double-sided).
      const normal = new Float32Array(slice.positions.length);
      for (let k = 0; k < normal.length; k += 3) normal.set(cut.normal, k);
      g.setAttribute("normal", new THREE.BufferAttribute(normal, 3));
      const mesh = new THREE.Mesh(g, this.material);
      mesh.name = "section cap";
      // CAP_STEP of its own extent into the discarded half: never coplanar with its plane's gizmo quad or a face on it.
      const step = CAP_STEP * sliceExtent(slice);
      mesh.position.set(-cut.normal[0] * step, -cut.normal[1] * step, -cut.normal[2] * step);
      mesh.raycast = () => {}; // the pick sees the model, not its caps (ADR 0083 open question 3)
      // ADR 0143 S1b: the cut outline, on the cap's own plane (its step included), drawn after it.
      const lg = new LineSegmentsGeometry();
      lg.setPositions(sliceOutline(slice.positions, sliceExtent(slice)));
      const outline = new LineSegments2(lg, this.edgeMaterial);
      outline.name = "section cap outline";
      outline.position.copy(mesh.position);
      outline.renderOrder = 1;
      outline.raycast = () => {};
      const cap = { cut, slice, mesh, outline };
      this.paint(cap, view);
      this.caps.push(cap);
      this.root.add(mesh, outline);
    });
    this.root.visible = this.caps.length > 0;
    return true;
  }

  /** Match the caps' opacity and depth-writing to the 2-D/3-D surface preset (`solid` 1, `ghost` 0.2). */
  private applyOpacity(opacity: number): boolean {
    const transparent = opacity < 1;
    const depthWrite = opacity >= 1;
    if (this.material.opacity === opacity && this.material.transparent === transparent && this.material.depthWrite === depthWrite) {
      return false;
    }
    this.material.transparent = transparent;
    this.material.opacity = opacity;
    this.material.depthWrite = depthWrite;
    this.material.needsUpdate = true;
    this.edgeMaterial.transparent = transparent;
    this.edgeMaterial.opacity = opacity;
    this.edgeMaterial.needsUpdate = true;
    return true;
  }

  /** Dim the caps with the unselected model (viewport `applyDim`). */
  setDim(k: number): void {
    this.material.color.setScalar(k);
  }

  private paint(c: Cap, view: ContourView): void {
    const shade = capShade(c.slice, view, this.mode);
    const a = c.mesh.geometry.getAttribute("uv") as THREE.BufferAttribute;
    (a.array as Float32Array).set(rampUv(shade.u));
    a.needsUpdate = true;
    this.material.map = shade.texture;
  }

  private clear(): void {
    for (const c of this.caps) {
      c.mesh.geometry.dispose();
      c.outline.geometry.dispose();
      this.root.remove(c.mesh, c.outline);
    }
    this.caps = [];
    this.root.visible = false;
  }

  dispose(): void {
    this.clear();
    this.material.dispose();
    this.edgeMaterial.dispose();
  }
}

/**
 * A listen target that runs `after` once the listeners it was given have
 * handled a pointer release (`pointerup`, `pointercancel`, `pointerleave`).
 * The gizmo interactor (renderer/gizmo.ts) ends its drag in those handlers
 * and dispatches nothing then (a release moves no plane), so the viewport
 * hands it its canvas through this wrapper to learn the drag is over: the
 * moment the caps are sliced again.
 */
export function releaseAware<T extends { addEventListener(type: string, l: (e: Event) => void, o?: AddEventListenerOptions | boolean): void; removeEventListener(type: string, l: (e: Event) => void, o?: EventListenerOptions | boolean): void }>(
  target: T,
  after: () => void,
): T {
  const RELEASE = new Set(["pointerup", "pointercancel", "pointerleave", "lostpointercapture"]);
  const wrapped = new Map<string, Map<(e: Event) => void, (e: Event) => void>>();
  return new Proxy(target, {
    get(t, prop) {
      if (prop === "addEventListener") {
        return (type: string, l: (e: Event) => void, o?: AddEventListenerOptions | boolean) => {
          if (!RELEASE.has(type)) return t.addEventListener(type, l, o);
          const w = (e: Event) => {
            try {
              l(e);
            } finally {
              after();
            }
          };
          let m = wrapped.get(type);
          if (!m) wrapped.set(type, (m = new Map()));
          m.set(l, w);
          t.addEventListener(type, w, o);
        };
      }
      if (prop === "removeEventListener") {
        return (type: string, l: (e: Event) => void, o?: EventListenerOptions | boolean) => t.removeEventListener(type, wrapped.get(type)?.get(l) ?? l, o);
      }
      const v = Reflect.get(t, prop, t) as unknown;
      return typeof v === "function" ? (v as (...a: unknown[]) => unknown).bind(t) : v;
    },
  });
}
