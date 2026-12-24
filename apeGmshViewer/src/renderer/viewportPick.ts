// The viewport's picking, hover and box/lasso group (VR4-g, #3252): what a
// click, a hover and a box or lasso drag take from what is drawn. It moved out
// of the `Viewport` class (renderer/viewport.ts) unchanged; the viewport keeps
// a thin delegate per method, so its surface and every importer stay as they
// were. The picker reads the viewport through `PickContext`, the few things
// it needs (what is drawn now, the camera, the store), never the whole class.
//
// `selectAt`, `pickAt`, `hitAt` and `pickOf` stay on the viewport: the tests
// run them on minimal receivers through `Viewport.prototype`
// (test/selection.test.ts, test/clip/callsites.test.ts, test/clip/gizmo.test.ts).

import * as THREE from "three";
import type { LineSegments2 } from "three/addons/lines/LineSegments2.js";
import type { BlobStore } from "../state/blobs.ts";
import type { State, Store } from "../state/store.ts";
import type { MeshInfo, Pick } from "../state/types.ts";
import { themeTokens, toHexNumber, type ThemeMode } from "../theme/tokens.ts";
import type { SelectMode } from "./bindings.ts";
import { drawnPositions, gatherInto, type FullPositions } from "./deform.ts";
import type { ViewCamera } from "./navigation.ts";
import { makeNodePoints, nodePositions, uniqueNodeVertices } from "./nodes.ts";
import { BoxPicker, boxOf, ClickPicker, type Box as PickBox, type PickSource } from "./picking.ts";
import { HALO_COLOUR, nearestNodeOf, nodeVertexPositions, type Hit } from "./selection.ts";
import type { Drawn } from "../state/kernels/visible.ts";
import { clearGroup } from "./vertexBuffers.ts";

/** The markers' size for the instant before the effects choose one. */
export const NODE_SIZE_FALLBACK = 5;

/**
 * A marked node's size (CSS px): the hover mark's and the selected node's alike, so a hover ring keeps its size on the
 * click that selects it (ADR 0138 D6). At least 14 px, and twice the node markers' size and more, so it reads among them.
 */
export const markedNodePx = (size: number | null | undefined): number => Math.max(14, 2 * (size ?? NODE_SIZE_FALLBACK) + 2);

/** ADR 0138 D7: what a box or lasso would take, as its label says while it is dragged. */
export function regionLabel(count: number, kind: "element" | "node", mode: SelectMode, crossing: boolean, through: boolean): string {
  const noun = kind === "node" ? (count === 1 ? "node" : "nodes") : count === 1 ? "element" : "elements";
  const sign = mode === "add" ? "+ " : mode === "remove" ? "− " : "";
  return `${sign}${count.toLocaleString()} ${noun}${kind === "element" ? (crossing ? " touching" : " inside") : ""}${through ? " · through" : ""}`;
}

/** What the picker reads from the viewport, each read when it is used (the viewport's `pickContext`). */
export interface PickContext {
  readonly store: Store;
  readonly blobs: BlobStore;
  readonly renderer: THREE.WebGLRenderer;
  readonly camera: ViewCamera;
  readonly theme: ThemeMode;
  /** what is drawn now: the drawn maps, positions and objects (renderer/viewport.ts) */
  readonly drawn: Drawn | null;
  readonly full: FullPositions | null;
  readonly lines: LineSegments2 | null;
  readonly drawnLineMap: Int32Array | null;
  readonly faces: THREE.Mesh | null;
  readonly frameFaces: THREE.Mesh | null;
  readonly frameTriMap: Int32Array | null;
  /** the section planes (renderer/clip.ts `SectionClip.planes`) */
  readonly planes: THREE.Plane[];
  /** the drawn primitives of one element (the viewport's mesh index) */
  primsOf(info: MeshInfo, element: number): { lines: number[]; tris: number[] } | undefined;
  hitAt(x: number, y: number): Hit | null;
  pickAt(x: number, y: number): Pick | null;
  /** segments `width` CSS px wide on the canvas (renderer/lines.ts) */
  thickLines(pos: Float32Array, width: number, colour: number): LineSegments2;
  requestRender(): void;
}

export class ViewportPicker {
  /** ADR 0138 D7: the press's ID image while a box is dragged, and the box drawn over the canvas */
  private boxPicker: BoxPicker | null = null;
  /** ADR 0138 D5: the element ID image clicks and the hover mark read, kept while the view and what is drawn hold */
  private clickPicker: ClickPicker | null = null;
  private boxEl: HTMLDivElement | null = null;
  /** ADR 0138 D7: in Lasso mode, the drag's path (canvas CSS pixels, x y pairs) and its outline over the canvas */
  private lassoPath: number[] = [];
  private lassoEl: SVGSVGElement | null = null;
  private lassoLabel: HTMLSpanElement | null = null;
  /** ADR 0138 D6: the hovered target's mark (in the viewport's scene), its key, its name by the cursor, and the pointer waiting for the next frame */
  readonly hoverGroup = new THREE.Group();
  private hoverKey: string | null = null;
  private hoverTag: HTMLDivElement | null = null;
  private hoverPending: { x: number; y: number } | null = null;
  private readonly ctx: PickContext;

  constructor(ctx: PickContext) {
    this.ctx = ctx;
  }

  /** Project a hover raycast at a client point when line diagrams are active and update `s.hover`. */
  hoverAt(x: number, y: number): void {
    const s = this.ctx.store.get();
    if (!s.lineDiagram.on) {
      if (s.hover !== null) this.ctx.store.dispatch({ type: "hover", at: null });
      return;
    }
    const pick = this.ctx.pickAt(x, y);
    const prev = s.hover;
    if (pick === null && prev === null) return;
    if (
      pick !== null &&
      prev !== null &&
      typeof prev !== "string" &&
      prev.decl === pick.decl &&
      prev.at?.[0] === pick.at?.[0] &&
      prev.at?.[1] === pick.at?.[1] &&
      prev.at?.[2] === pick.at?.[2]
    ) {
      return;
    }
    this.ctx.store.dispatch({ type: "hover", at: pick });
  }

  /**
   * What the pickers draw: the drawn faces, frame faces, lines and (with
   * `nodes`) nodes, at their drawn positions. Where two lines coincide the one
   * drawn last shows, so the OpenSees-only elements go last: they would be
   * unreachable behind a cell drawn on the same nodes (as `hitElement` chose).
   */
  pickSource(s: State, withNodes = s.selection.active === "node"): PickSource | null {
    const c = this.ctx;
    const info = s.mesh, drawn = c.drawn;
    if (!info || !drawn) return null;
    const triElement = c.blobs.i32(info.triElement), lineElement = c.blobs.i32(info.lineElement);
    const faces = c.faces && c.faces.visible
      ? { positions: c.faces.geometry.getAttribute("position") as THREE.BufferAttribute, element: Int32Array.from(drawn.triMap, (t) => triElement[t]!) }
      : null;
    const fe = info.frameExtrusion;
    const frameFaces = c.frameFaces && c.frameFaces.visible && c.frameTriMap && fe
      ? (() => {
          const fEl = c.blobs.i32(fe.triElement);
          return { positions: c.frameFaces!.geometry.getAttribute("position") as THREE.BufferAttribute, element: Int32Array.from(c.frameTriMap!, (t) => fEl[t]!) };
        })()
      : null;
    const pos = drawnPositions(c.full, info, c.blobs);
    const lineMap = c.drawnLineMap ?? drawn.lineMap;
    const linePos = s.visibility.showOffsets && pos.clearLine ? pos.clearLine : pos.line;
    let lines: PickSource["lines"] = null;
    if (c.lines && c.lines.visible && lineMap.length) {
      const opsOnly = (l: number) => info.elements[lineElement[l]!]!.startsWith("opensees/element/");
      const order = Int32Array.from([...lineMap.filter((l) => !opsOnly(l)), ...lineMap.filter(opsOnly)]);
      lines = { positions: gatherInto(linePos, order, 6), element: Int32Array.from(order, (l) => lineElement[l]!) };
    }
    let nodes: PickSource["nodes"] = null;
    if (withNodes) {
      const vn = { line: c.blobs.get(info.vertexNodes.line) as Float64Array, tri: c.blobs.get(info.vertexNodes.tri) as Float64Array };
      const nv = uniqueNodeVertices(vn.line, vn.tri, drawn.lineMap, drawn.triMap);
      const tags = new Float64Array(nv.line.length + nv.tri.length);
      nv.line.forEach((o, i) => (tags[i] = vn.line[o / 3]!));
      nv.tri.forEach((o, i) => (tags[nv.line.length + i] = vn.tri[o / 3]!));
      nodes = { positions: nodePositions(nv, pos.line, pos.tri), tags };
    }
    return { faces, frameFaces, lines, nodes, elements: info.elements.length, planes: c.planes };
  }

  /** ADR 0138 D7: the box from the press to the pointer, drawn over the canvas with the count it would take. */
  boxAt(ax: number, ay: number, bx: number, by: number, mode: SelectMode): number[] | null {
    const s = this.ctx.store.get();
    const rect = this.ctx.renderer.domElement.getBoundingClientRect();
    if (!this.boxPicker) {
      const src = this.pickSource(s);
      if (!src) return null;
      this.clearHoverTarget();
      this.boxPicker = new BoxPicker(this.ctx.renderer, this.ctx.camera, s.selection.active, src, rect.width, rect.height, s.selection.through);
    }
    if (s.selection.lasso) {
      const px = bx - rect.left, py = by - rect.top;
      if (this.lassoPath.length === 0) this.lassoPath.push(ax - rect.left, ay - rect.top);
      const n = this.lassoPath.length;
      if (Math.hypot(px - this.lassoPath[n - 2]!, py - this.lassoPath[n - 1]!) >= 2) this.lassoPath.push(px, py);
      const path = Float32Array.from(this.lassoPath);
      const { found, crossing } = this.boxPicker.queryLasso(path);
      this.showLasso(rect, path, regionLabel(found.length, s.selection.active, mode, crossing, s.selection.through), crossing);
      return found;
    }
    const box = boxOf(ax - rect.left, ay - rect.top, bx - rect.left, by - rect.top);
    const found = this.boxPicker.query(box);
    this.showBox(rect, box, regionLabel(found.length, s.selection.active, mode, box.crossing, s.selection.through));
    return found;
  }

  /** ADR 0138 D7: the box released: the active kind takes what it holds (replace, add or remove). */
  boxEnd(ax: number, ay: number, bx: number, by: number, mode: SelectMode): void {
    const found = this.boxAt(ax, ay, bx, by, mode);
    const s = this.ctx.store.get();
    this.boxCancel();
    if (found === null || !s.mesh) return;
    if (s.selection.active === "node") {
      this.ctx.store.dispatch({ type: "selectNodes", tags: found, mode });
      return;
    }
    const decls = found.map((e) => s.mesh!.elements[e]!);
    if (mode === "replace" && decls.length === 0) this.ctx.store.dispatch({ type: "clearSelection", kind: "element" });
    else if (mode === "remove") this.ctx.store.dispatch({ type: "selectDecls", decls, remove: true });
    else this.ctx.store.dispatch({ type: "selectDecls", decls, add: mode === "add" });
  }

  /** The box or lasso dropped: its overlay, its path and its ID image go. */
  boxCancel(): void {
    this.boxPicker?.dispose();
    this.boxPicker = null;
    this.boxEl?.remove();
    this.boxEl = null;
    this.lassoPath = [];
    this.lassoEl?.remove();
    this.lassoEl = null;
    this.lassoLabel?.remove();
    this.lassoLabel = null;
  }

  /** ADR 0138 D7: the lasso drawn so far, closed back to the press, with the count it would take by the press. */
  private showLasso(rect: DOMRect, path: Float32Array, label: string, crossing: boolean): void {
    if (!this.lassoEl) {
      const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
      svg.setAttribute("class", "lasso-select");
      svg.append(document.createElementNS("http://www.w3.org/2000/svg", "polygon"));
      document.body.append(svg);
      this.lassoEl = svg;
      this.lassoLabel = document.createElement("span");
      this.lassoLabel.className = "lasso-count";
      document.body.append(this.lassoLabel);
    }
    const svg = this.lassoEl;
    svg.dataset["crossing"] = String(crossing);
    svg.style.left = `${rect.left}px`;
    svg.style.top = `${rect.top}px`;
    svg.setAttribute("width", String(rect.width));
    svg.setAttribute("height", String(rect.height));
    const points: string[] = [];
    for (let i = 0; i < path.length; i += 2) points.push(`${path[i]},${path[i + 1]}`);
    svg.firstElementChild!.setAttribute("points", points.join(" "));
    const tag = this.lassoLabel!;
    tag.textContent = label;
    tag.style.left = `${rect.left + path[0]!}px`;
    tag.style.top = `${rect.top + path[1]! - 22}px`;
  }

  private showBox(rect: DOMRect, box: PickBox, label: string): void {
    if (!this.boxEl) {
      this.boxEl = document.createElement("div");
      this.boxEl.className = "box-select";
      this.boxEl.append(document.createElement("span"));
      document.body.append(this.boxEl);
    }
    const el = this.boxEl;
    el.dataset["crossing"] = String(box.crossing);
    el.style.left = `${rect.left + box.x0}px`;
    el.style.top = `${rect.top + box.y0}px`;
    el.style.width = `${box.x1 - box.x0}px`;
    el.style.height = `${box.y1 - box.y0}px`;
    (el.firstChild as HTMLElement).textContent = label;
  }

  /** ADR 0138 D6: the target under a client point is marked and named, at most once a frame. */
  scheduleHoverTarget(x: number, y: number): void {
    const first = this.hoverPending === null;
    this.hoverPending = { x, y };
    if (!first) return;
    requestAnimationFrame(() => {
      const p = this.hoverPending;
      this.hoverPending = null;
      if (p) this.hoverTarget(p.x, p.y);
    });
  }

  private hoverTarget(x: number, y: number): void {
    const c = this.ctx;
    const s = c.store.get();
    const info = s.mesh;
    if (!info || !c.drawn || this.boxPicker) return this.clearHoverTarget();
    let key: string | null = null, label = "";
    let mark: () => THREE.Object3D[] = () => [];
    const pos = drawnPositions(c.full, info, c.blobs);
    if (s.selection.active === "node") {
      const tag = this.nodeAt(x, y);
      if (tag !== null) {
        key = `n${tag}`;
        label = `node ${tag}`;
        mark = () => {
          const vn = { line: c.blobs.get(info.vertexNodes.line) as Float64Array, tri: c.blobs.get(info.vertexNodes.tri) as Float64Array };
          const p = nodeVertexPositions([tag], vn, c.drawn!, pos);
          const t = themeTokens(c.theme);
          return p.length ? [makeNodePoints(p, markedNodePx(s.nodes.size), toHexNumber(t.bg0), HALO_COLOUR)] : [];
        };
      }
    } else {
      const hit = c.hitAt(x, y);
      if (hit) {
        const decl = info.elements[hit.element]!;
        const d = s.decls[decl];
        key = `e${hit.element}`;
        label = d ? `${d.name}${d.type ? ` · ${d.type}` : ""}` : decl;
        mark = () => {
          const prims = c.primsOf(info, hit.element);
          if (!prims) return [];
          const out: THREE.Object3D[] = [];
          const linePos = s.visibility.showOffsets && pos.clearLine ? pos.clearLine : pos.line;
          if (prims.lines.length) {
            const segs = new Float32Array(6 * prims.lines.length);
            prims.lines.forEach((l, k) => segs.set(linePos.subarray(6 * l, 6 * l + 6), 6 * k));
            out.push(c.thickLines(segs, 5, HALO_COLOUR));
          }
          if (prims.tris.length) {
            const tri = new Float32Array(9 * prims.tris.length);
            prims.tris.forEach((t, k) => tri.set(pos.tri.subarray(9 * t, 9 * t + 9), 9 * k));
            const g = new THREE.BufferGeometry().setAttribute("position", new THREE.BufferAttribute(tri, 3));
            out.push(new THREE.Mesh(g, new THREE.MeshBasicMaterial({ color: HALO_COLOUR, transparent: true, opacity: 0.22, side: THREE.DoubleSide })));
          }
          return out;
        };
      }
    }
    this.showHoverTag(x, y, label);
    if (key === this.hoverKey) return;
    this.hoverKey = key;
    clearGroup(this.hoverGroup);
    for (const o of mark()) {
      o.renderOrder = 12;
      const m = (o as THREE.Mesh).material as THREE.Material | undefined;
      if (m) m.depthTest = false;
      this.hoverGroup.add(o);
    }
    c.requestRender();
  }

  private showHoverTag(x: number, y: number, label: string): void {
    if (!label) {
      this.hoverTag?.remove();
      this.hoverTag = null;
      return;
    }
    if (!this.hoverTag) {
      this.hoverTag = document.createElement("div");
      this.hoverTag.className = "hover-tag";
      document.body.append(this.hoverTag);
    }
    this.hoverTag.textContent = label;
    this.hoverTag.style.left = `${x + 14}px`;
    this.hoverTag.style.top = `${y + 14}px`;
  }

  /** No target under the pointer: the mark and its name go. */
  clearHoverTarget(): void {
    this.hoverPending = null;
    this.showHoverTag(0, 0, "");
    if (this.hoverKey === null) return;
    this.hoverKey = null;
    clearGroup(this.hoverGroup);
    this.ctx.requestRender();
  }

  /**
   * The element a click at a client point takes (ADR 0138 D5): read from the
   * element ID image of what is drawn, a line within CLICK_LINE_PX winning
   * over the face under the cursor; with the point moved to the centre of the
   * device pixel the image sampled. Null on nothing.
   */
  idAt(clientX: number, clientY: number): { element: number; x: number; y: number } | null {
    const c = this.ctx;
    const s = c.store.get(), info = s.mesh;
    if (!info || !c.drawn) return null;
    const rect = c.renderer.domElement.getBoundingClientRect();
    this.clickPicker ??= new ClickPicker(c.renderer);
    // What the image holds is rebuilt when any of these is replaced; deformation replaces `full`.
    const key = [info, c.drawn, c.full, c.drawnLineMap, s.visibility.showOffsets, c.faces, c.faces?.visible, c.frameFaces, c.frameFaces?.visible, c.lines, c.lines?.visible];
    const at = this.clickPicker.elementAt(c.camera, key, () => this.pickSource(s, false), clientX - rect.left, clientY - rect.top, rect.width);
    return at && { element: at.element, x: at.x + rect.left, y: at.y + rect.top };
  }

  /**
   * The node a click at a client-space point picks (ADR 0138 D2): the vertex
   * of the hit primitive nearest the hit, where it is drawn. A frame face
   * answers through its segment. Null on a miss.
   */
  nodeAt(clientX: number, clientY: number): number | null {
    const c = this.ctx;
    const info = c.store.get().mesh;
    const hit = c.hitAt(clientX, clientY);
    if (!info || !hit) return null;
    const prim =
      hit.prim.kind === "frame"
        ? { kind: "line" as const, index: c.blobs.i32(info.frameExtrusion!.triSegments)[hit.prim.index]! }
        : { kind: hit.prim.kind, index: hit.prim.index };
    const vertexNodes = { line: c.blobs.get(info.vertexNodes.line) as Float64Array, tri: c.blobs.get(info.vertexNodes.tri) as Float64Array };
    return nearestNodeOf(prim, [hit.point.x, hit.point.y, hit.point.z], vertexNodes, drawnPositions(c.full, info, c.blobs));
  }

  /** The box, the hover mark and the click's ID image go (the viewport's `dispose`). */
  dispose(): void {
    this.boxCancel();
    this.clearHoverTarget();
    this.clickPicker?.dispose();
    this.clickPicker = null;
  }
}
