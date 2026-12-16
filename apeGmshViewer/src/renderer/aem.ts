// The Contract 2 AEM rigid-block and interface-crack layer (ADR 0142 D5).
//
// Pre-allocates persistent GPU buffers once per stage (ADR 0137 D7) and updates
// triangle positions, per-block contour colours, block edges, undeformed reference
// ghost edges, and colormap-driven interface crack overlays in place on every step
// scrub or control change — zero per-frame GPU buffer reallocations.

import * as THREE from "three";
import {
  buildAemBlockLayout,
  computeAemBlockPositions,
  computeAemInterfaceOverlay,
  fillAemBlockColors,
  type AemBlockLayout,
  type AemInterfaceOverlayBuffers,
  type AemModelData,
  type AemStepData,
} from "../state/aem.ts";
import type { AemCrackField, ContourCmap } from "../state/types.ts";
import { themeTokens, toHexNumber, type ThemeMode } from "../theme/tokens.ts";

/** One AEM stage frame handed from `Effects` to `Viewport.showAem`. */
export interface AemFrame {
  /** Stage identity (`path|gen|stageId`): a new key disposes old GPU buffers and allocates once. */
  stageKey: string;
  ndm: 2 | 3;
  model: AemModelData;
  step: AemStepData | null;
  deformOn: boolean;
  deformScale: number;
  deformGhost: boolean;
  /** Per-block scalar values `(nb,)` for contouring, or null for plain concrete tint. */
  scalar: Float64Array | null;
  range: { min: number; max: number } | null;
  cmap: ContourCmap;
  showCracks: boolean;
  crackField?: AemCrackField;
  crackCmap: ContourCmap;
  minDamage: number;
  minOpening?: number;
  /** Minor-4 Springs-card ArrowLayer glyphs for rebars & active contacts. */
  showSprings?: boolean;
  springsScale?: number;
  springsHeadSize?: number;
  springsColorBy?: "mono" | "magnitude";
  springsThin?: boolean;
  opacity: number;
  showEdges: boolean;
  /** Fit the camera once when AEM is opened without a paired mesh/geometry. */
  fit: boolean;
}

/** Theme-derived colours for the AEM layer. */
interface AemLook {
  theme: ThemeMode;
  plain: number;
  edge: number;
  ghost: number;
}

/** Default theme look for the AEM layer (all colours sourced from src/theme/tokens.ts). */
export function aemLookFor(theme: ThemeMode): AemLook {
  const t = themeTokens(theme);
  return {
    theme,
    plain: toHexNumber(t.muted),
    edge: toHexNumber(t.edge),
    ghost: toHexNumber(t.muted),
  };
}

/** Persistent GPU layer for one AEM stage (blocks, edges, undeformed ghost, interface cracks). */
export class AemLayer {
  readonly root = new THREE.Group();
  private stageKey: string | null = null;
  private layout: AemBlockLayout | null = null;
  private clippingPlanes: THREE.Plane[] = [];

  private triBuf: Float32Array | null = null;
  private triColBuf: Float32Array | null = null;
  private edgeBuf: Float32Array | null = null;
  private overlayBufs: AemInterfaceOverlayBuffers | null = null;

  private blockMesh: THREE.Mesh | null = null;
  private blockEdges: THREE.LineSegments | null = null;
  private ghostEdges: THREE.LineSegments | null = null;
  private crackLines: THREE.LineSegments | null = null;
  private crackRibbons: THREE.Mesh | null = null;

  constructor() {
    this.root.name = "aem";
  }

  /** Bounding sphere of the current AEM stage's undeformed blocks, or null when empty. */
  bounds(): { center: [number, number, number]; radius: number } | null {
    if (!this.layout || this.layout.numBlocks === 0) return null;
    const c = this.layout.center;
    return { center: [c[0], c[1], c[2]], radius: this.layout.radius };
  }

  /** Number of rigid blocks currently drawn. */
  get blockCount(): number {
    return this.layout?.numBlocks ?? 0;
  }

  /** Apply section clipping planes to all active AEM materials. */
  setClippingPlanes(planes: THREE.Plane[]): void {
    this.clippingPlanes = planes;
    for (const mat of this.materials()) {
      mat.clippingPlanes = planes;
      mat.needsUpdate = true;
    }
  }

  /** Draw one AEM frame in place, or clear and dispose everything when `frame === null`. */
  show(frame: AemFrame | null, look: AemLook): void {
    if (frame === null) {
      this.disposeStage();
      return;
    }
    if (frame.stageKey !== this.stageKey || !this.layout) {
      this.allocateStage(frame.stageKey, frame.model, look);
    }
    const layout = this.layout!;
    const effectiveScale = frame.deformOn ? frame.deformScale : 0;

    // 1. Update block triangles and outline edges in place (scale applied before Rodrigues exp; inactive blocks collapsed).
    if (this.blockMesh && this.blockEdges && this.triBuf && this.triColBuf && this.edgeBuf) {
      computeAemBlockPositions(frame.model, frame.step?.displacement ?? null, effectiveScale, layout, this.triBuf, this.edgeBuf, frame.step?.active ?? null);
      const triGeo = this.blockMesh.geometry;
      (triGeo.getAttribute("position") as THREE.BufferAttribute).needsUpdate = true;

      const plain = new THREE.Color(look.plain);
      fillAemBlockColors(layout, frame.scalar, frame.range, frame.cmap, [plain.r, plain.g, plain.b], this.triColBuf);
      (triGeo.getAttribute("color") as THREE.BufferAttribute).needsUpdate = true;

      const bm = this.blockMesh.material as THREE.MeshStandardMaterial;
      const op = Math.max(0, Math.min(1, frame.opacity));
      const wantTrans = op < 1;
      this.blockMesh.visible = op > 0 && layout.numTriangles > 0;
      bm.opacity = op;
      bm.depthWrite = !wantTrans;
      if (bm.transparent !== wantTrans) {
        bm.transparent = wantTrans;
        bm.needsUpdate = true;
      }

      const edgeGeo = this.blockEdges.geometry;
      (edgeGeo.getAttribute("position") as THREE.BufferAttribute).needsUpdate = true;
      const em = this.blockEdges.material as THREE.LineBasicMaterial;
      em.color.setHex(look.edge);
      em.opacity = look.theme === "light" ? 0.72 : 0.48;
      this.blockEdges.visible = frame.showEdges && op > 0 && layout.numEdges > 0;
    }

    // 2. Undeformed reference ghost wireframe (visible only when deformed + ghost toggled on).
    if (this.ghostEdges) {
      const gm = this.ghostEdges.material as THREE.LineBasicMaterial;
      gm.color.setHex(look.ghost);
      gm.opacity = look.theme === "light" ? 0.36 : 0.28;
      this.ghostEdges.visible = frame.deformOn && frame.deformGhost && layout.numEdges > 0;
    }

    // 3. Unified Cracks overlay (colormap-ramped cracked/separated interfaces + minDamage filter).
    if (this.crackLines && this.crackRibbons && this.overlayBufs) {
      if (!frame.showCracks || !frame.model.interfaces || frame.model.interfaces.ids.length === 0) {
        this.crackLines.visible = false;
        this.crackRibbons.visible = false;
      } else {
        const overlay = computeAemInterfaceOverlay(
          frame.model,
          frame.step,
          effectiveScale,
          {
            cmap: frame.crackCmap,
            minDamage: frame.minDamage,
            minOpening: frame.minOpening ?? 0,
            field: frame.crackField ?? "damage",
            theme: look.theme,
          },
          this.overlayBufs,
        );
        const lg = this.crackLines.geometry;
        (lg.getAttribute("position") as THREE.BufferAttribute).needsUpdate = true;
        (lg.getAttribute("color") as THREE.BufferAttribute).needsUpdate = true;
        lg.setDrawRange(0, overlay.lineVertexCount);
        this.crackLines.visible = overlay.lineVertexCount > 0;

        const rg = this.crackRibbons.geometry;
        (rg.getAttribute("position") as THREE.BufferAttribute).needsUpdate = true;
        (rg.getAttribute("color") as THREE.BufferAttribute).needsUpdate = true;
        rg.setDrawRange(0, overlay.ribbonVertexCount);
        this.crackRibbons.visible = overlay.ribbonVertexCount > 0;
      }
    }
  }

  private allocateStage(stageKey: string, model: AemModelData, look: AemLook): void {
    this.disposeStage();
    const layout = buildAemBlockLayout(model);
    this.stageKey = stageKey;
    this.layout = layout;

    // Pre-allocate rigid block triangle & edge buffers once per stage.
    const triBuf = new Float32Array(layout.numTriangles * 9);
    const triColBuf = new Float32Array(layout.numTriangles * 9);
    const edgeBuf = new Float32Array(layout.numEdges * 6);
    const ghostBuf = new Float32Array(layout.numEdges * 6);
    this.triBuf = triBuf;
    this.triColBuf = triColBuf;
    this.edgeBuf = edgeBuf;

    // Populate undeformed reference ghost edges once (scale = 0).
    if (layout.numEdges > 0) {
      computeAemBlockPositions(model, null, 0, layout, triBuf, ghostBuf);
    }

    const triGeo = new THREE.BufferGeometry();
    triGeo.setAttribute("position", new THREE.BufferAttribute(triBuf, 3));
    triGeo.setAttribute("color", new THREE.BufferAttribute(triColBuf, 3));
    const triMat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      flatShading: true,
      roughness: 0.72,
      metalness: 0.0,
      side: THREE.DoubleSide,
      polygonOffset: true,
      polygonOffsetFactor: 1,
      polygonOffsetUnits: 1,
      clippingPlanes: this.clippingPlanes,
    });
    triMat.color.setRGB(1, 1, 1);
    const blockMesh = new THREE.Mesh(triGeo, triMat);
    blockMesh.name = "aem blocks";
    blockMesh.frustumCulled = false;
    blockMesh.raycast = () => {};
    this.blockMesh = blockMesh;
    this.root.add(blockMesh);

    const edgeGeo = new THREE.BufferGeometry();
    edgeGeo.setAttribute("position", new THREE.BufferAttribute(edgeBuf, 3));
    const edgeMat = new THREE.LineBasicMaterial({
      color: look.edge,
      transparent: true,
      opacity: look.theme === "light" ? 0.72 : 0.48,
      clippingPlanes: this.clippingPlanes,
    });
    const blockEdges = new THREE.LineSegments(edgeGeo, edgeMat);
    blockEdges.name = "aem block edges";
    blockEdges.frustumCulled = false;
    blockEdges.raycast = () => {};
    this.blockEdges = blockEdges;
    this.root.add(blockEdges);

    const ghostGeo = new THREE.BufferGeometry();
    ghostGeo.setAttribute("position", new THREE.BufferAttribute(ghostBuf, 3));
    const ghostMat = new THREE.LineBasicMaterial({
      color: look.ghost,
      transparent: true,
      opacity: look.theme === "light" ? 0.36 : 0.28,
      clippingPlanes: this.clippingPlanes,
    });
    const ghostEdges = new THREE.LineSegments(ghostGeo, ghostMat);
    ghostEdges.name = "aem reference ghost";
    ghostEdges.visible = false;
    ghostEdges.frustumCulled = false;
    ghostEdges.raycast = () => {};
    this.ghostEdges = ghostEdges;
    this.root.add(ghostEdges);

    // Pre-allocate interface crack line & ribbon buffers at worst-case capacity for ni interfaces.
    const ni = model.interfaces?.ids.length ?? 0;
    const maxLineSegs = model.ndm === 3 ? ni * 8 : ni * 4;
    const maxRibbonTris = ni * 4;
    const overlayBufs: AemInterfaceOverlayBuffers = {
      linePositions: new Float32Array(maxLineSegs * 6),
      lineColors: new Float32Array(maxLineSegs * 6),
      ribbonPositions: new Float32Array(maxRibbonTris * 9),
      ribbonColors: new Float32Array(maxRibbonTris * 9),
    };
    this.overlayBufs = overlayBufs;

    const lineGeo = new THREE.BufferGeometry();
    lineGeo.setAttribute("position", new THREE.BufferAttribute(overlayBufs.linePositions, 3));
    lineGeo.setAttribute("color", new THREE.BufferAttribute(overlayBufs.lineColors, 3));
    lineGeo.setDrawRange(0, 0);
    const lineMat = new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.95,
      clippingPlanes: this.clippingPlanes,
    });
    const crackLines = new THREE.LineSegments(lineGeo, lineMat);
    crackLines.name = "aem interface cracks";
    crackLines.visible = false;
    crackLines.frustumCulled = false;
    crackLines.raycast = () => {};
    this.crackLines = crackLines;
    this.root.add(crackLines);

    const ribbonGeo = new THREE.BufferGeometry();
    ribbonGeo.setAttribute("position", new THREE.BufferAttribute(overlayBufs.ribbonPositions, 3));
    ribbonGeo.setAttribute("color", new THREE.BufferAttribute(overlayBufs.ribbonColors, 3));
    ribbonGeo.setDrawRange(0, 0);
    const ribbonMat = new THREE.MeshBasicMaterial({
      vertexColors: true,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.65,
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: -1,
      polygonOffsetUnits: -1,
      clippingPlanes: this.clippingPlanes,
    });
    const crackRibbons = new THREE.Mesh(ribbonGeo, ribbonMat);
    crackRibbons.name = "aem interface ribbons";
    crackRibbons.visible = false;
    crackRibbons.frustumCulled = false;
    crackRibbons.raycast = () => {};
    this.crackRibbons = crackRibbons;
    this.root.add(crackRibbons);
  }

  private materials(): THREE.Material[] {
    const out: THREE.Material[] = [];
    for (const o of [this.blockMesh, this.blockEdges, this.ghostEdges, this.crackLines, this.crackRibbons]) {
      if (o) out.push(o.material as THREE.Material);
    }
    return out;
  }

  private disposeStage(): void {
    for (const o of [this.blockMesh, this.blockEdges, this.ghostEdges, this.crackLines, this.crackRibbons]) {
      if (!o) continue;
      this.root.remove(o);
      o.geometry.dispose();
      (o.material as THREE.Material).dispose();
    }
    this.blockMesh = null;
    this.blockEdges = null;
    this.ghostEdges = null;
    this.crackLines = null;
    this.crackRibbons = null;
    this.stageKey = null;
    this.layout = null;
    this.triBuf = null;
    this.triColBuf = null;
    this.edgeBuf = null;
    this.overlayBufs = null;
  }

  dispose(): void {
    this.disposeStage();
  }
}
