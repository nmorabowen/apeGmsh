// 3-D line diagram layer (axial N, shear Vy/Vz, torsion T, moment My/Mz):
// builds ribbon, profile curve, and riser segments from `buildLineDiagram3D`
// (`state/lineDiagram.ts`) and renders them in a single `THREE.Group` with
// sign-based or continuous colormaps, selection dimming, deformed baseline
// support, and section-clip plane forwarding.
//
// ADR 0145 S4: everything it reads of the scene is the viewport's SceneInputs: the beams drawn (`x.drawn.lineMap`,
// after the hidden set, isolation and the step's element activity), where they are (`x.positions`), the step data
// (`x.held.lineDiagram`) and the theme. It derives none of them, and it rebuilds when one of those objects is
// replaced (or a state field it reads changes), not on a key of its own. The camera is its own input (the screen
// plane extrudes along the view, a frame-driven writer, ADR 0145 D4).

import * as THREE from "three";
import type { BlobStore } from "../state/blobs.ts";
import {
  buildLineDiagram3D,
  colorForValue,
  effectiveFlipSign,
  joinLadrunoElements,
  lineDiagramClimOf,
  lineDiagramKeysOf,
  projectHoverNeedle,
  type BeamDiagramSpan3D,
} from "../state/lineDiagram.ts";
import { deformView, resultsPairing } from "../state/selectors.ts";
import type { LineDiagramCmap, State } from "../state/types.ts";
import type { ThemeMode } from "../theme/tokens.ts";
import { toLinear } from "./contour.ts";
import { SELECTION_COLOUR } from "./selection.ts";
import type { SceneInputs } from "./sceneInputs.ts";

/** Unselected beam dimming multiplier in linear space (matches viewport.ts). */
const DIM = 0.07;

function buildTriLinearColors(
  srgbTriColors: Float32Array,
  triBeamIndex: Int32Array,
  beams: readonly BeamDiagramSpan3D[],
  selectedDecls: readonly string[],
): Float32Array {
  const out = new Float32Array(srgbTriColors.length);
  const selectedSet = selectedDecls.length > 0 ? new Set(selectedDecls) : null;
  const nTri = triBeamIndex.length;
  for (let t = 0; t < nTri; t++) {
    const bIdx = triBeamIndex[t]!;
    const decl = beams[bIdx]?.decl;
    const dim = selectedSet !== null && (decl === undefined || !selectedSet.has(decl)) ? DIM : 1;
    const base = 9 * t;
    for (let j = 0; j < 9; j++) {
      out[base + j] = toLinear(srgbTriColors[base + j]!) * dim;
    }
  }
  return out;
}

function buildSegmentLinearColors(
  segValues: Float32Array,
  segBeamIndex: Int32Array,
  beams: readonly BeamDiagramSpan3D[],
  selectedDecls: readonly string[],
  cmap: LineDiagramCmap,
  clim: readonly [number, number],
  theme: ThemeMode = "dark",
): Float32Array {
  const nSeg = segBeamIndex.length;
  const out = new Float32Array(nSeg * 6);
  const selectedSet = selectedDecls.length > 0 ? new Set(selectedDecls) : null;
  for (let s = 0; s < nSeg; s++) {
    const bIdx = segBeamIndex[s]!;
    const decl = beams[bIdx]?.decl;
    const dim = selectedSet !== null && (decl === undefined || !selectedSet.has(decl)) ? DIM : 1;
    const v0 = segValues[2 * s]!;
    const v1 = segValues[2 * s + 1]!;
    const c0 = colorForValue(v0, cmap, clim[0], clim[1], 0, theme);
    const c1 = colorForValue(v1, cmap, clim[0], clim[1], 0, theme);
    const base = 6 * s;
    out[base] = toLinear(c0[0]) * dim;
    out[base + 1] = toLinear(c0[1]) * dim;
    out[base + 2] = toLinear(c0[2]) * dim;
    out[base + 3] = toLinear(c1[0]) * dim;
    out[base + 4] = toLinear(c1[1]) * dim;
    out[base + 5] = toLinear(c1[2]) * dim;
  }
  return out;
}

export class LineDiagramLayer {
  readonly root = new THREE.Group();
  get group(): THREE.Group {
    return this.root;
  }
  readonly mesh: THREE.Mesh;
  readonly profileLines: THREE.LineSegments;
  readonly riserLines: THREE.LineSegments;
  readonly hoverNeedle: THREE.LineSegments;

  private readonly meshMaterial: THREE.MeshBasicMaterial;
  private readonly profileMaterial: THREE.LineBasicMaterial;
  private readonly riserMaterial: THREE.LineBasicMaterial;
  private readonly hoverMaterial: THREE.LineBasicMaterial;
  private camera: THREE.Camera | null;

  /** The state and SceneInputs of the last sync (the camera flush rebuilds from them). */
  private lastState: State | null = null;
  private lastBlobs: BlobStore | null = null;
  private lastX: SceneInputs | null = null;
  private lastBeams: readonly BeamDiagramSpan3D[] = [];
  private lastEffectiveScale = 0;
  private lastStepKey: string | null = null;
  private lastClim: readonly [number, number] | null = null;
  private lastViewDirKey = "";
  /** What the geometry on screen was built from: the SceneInputs objects and the state it reads, each compared by `===`. */
  private built: readonly unknown[] | null = null;
  private appliedHoverKey: string | null = null;
  private cameraDirty = false;
  private cameraRafId: ReturnType<typeof setTimeout> | number | null = null;

  constructor(camera: THREE.Camera | null = null) {
    this.camera = camera;
    this.meshMaterial = new THREE.MeshBasicMaterial({
      vertexColors: true,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.55,
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: -1,
      polygonOffsetUnits: -1,
    });
    this.profileMaterial = new THREE.LineBasicMaterial({
      vertexColors: true,
    });
    this.riserMaterial = new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.65,
    });
    this.hoverMaterial = new THREE.LineBasicMaterial({
      color: SELECTION_COLOUR,
      depthTest: false,
    });

    this.mesh = new THREE.Mesh(new THREE.BufferGeometry(), this.meshMaterial);
    this.profileLines = new THREE.LineSegments(new THREE.BufferGeometry(), this.profileMaterial);
    this.riserLines = new THREE.LineSegments(new THREE.BufferGeometry(), this.riserMaterial);
    this.hoverNeedle = new THREE.LineSegments(new THREE.BufferGeometry(), this.hoverMaterial);
    this.hoverNeedle.renderOrder = 2;
    this.hoverNeedle.visible = false;

    this.root.add(this.mesh, this.profileLines, this.riserLines, this.hoverNeedle);
    this.root.visible = false;
  }

  setCamera(camera: THREE.Camera | null): void {
    this.camera = camera;
  }

  private cancelPendingCameraFrame(): void {
    if (this.cameraRafId === null) return;
    if (typeof globalThis.cancelAnimationFrame === "function" && typeof this.cameraRafId === "number") {
      globalThis.cancelAnimationFrame(this.cameraRafId);
    } else {
      clearTimeout(this.cameraRafId as ReturnType<typeof setTimeout>);
    }
    this.cameraRafId = null;
  }

  private getViewDir(): [number, number, number] {
    if (!this.camera) return [0, 0, -1];
    const d = this.camera.getWorldDirection(new THREE.Vector3());
    return [d.x, d.y, d.z];
  }

  private hoverKeyOf(s: State): string {
    const h = s.lineDiagram.hover;
    const roPart = h ? `ro:${h.decl}|${h.elementId}|${h.xRel}|${h.value}|${h.pBase.join(",")}|${h.pTop.join(",")}` : "ro:none";
    const pickPart =
      s.hover && typeof s.hover !== "string" && s.hover.at
        ? `pick:${s.hover.decl}|${s.hover.at[0]},${s.hover.at[1]},${s.hover.at[2]}`
        : "pick:none";
    return `${roPart}|${pickPart}`;
  }

  private syncHoverNeedle(s: State, beams: readonly BeamDiagramSpan3D[], effectiveScale: number): void {
    let pBase: readonly [number, number, number] | null = null;
    let pTop: readonly [number, number, number] | null = null;

    if (s.lineDiagram.hover) {
      const h = s.lineDiagram.hover;
      const beam =
        beams.find((b) => b.decl === h.decl && b.elementId === h.elementId) ??
        beams.find((b) => b.decl === h.decl);
      if (beam) {
        const xRel = Math.max(0, Math.min(1, h.xRel));
        const p0: [number, number, number] = [
          beam.pStart[0] + xRel * (beam.pEnd[0] - beam.pStart[0]),
          beam.pStart[1] + xRel * (beam.pEnd[1] - beam.pStart[1]),
          beam.pStart[2] + xRel * (beam.pEnd[2] - beam.pStart[2]),
        ];
        const signMult = effectiveFlipSign(s.lineDiagram) ? -1 : 1;
        const offset = signMult * h.value * effectiveScale;
        pBase = p0;
        pTop = [
          p0[0] + offset * beam.extrudeDir[0],
          p0[1] + offset * beam.extrudeDir[1],
          p0[2] + offset * beam.extrudeDir[2],
        ];
      } else {
        pBase = h.pBase;
        pTop = h.pTop;
      }
    } else if (s.hover && typeof s.hover !== "string" && s.hover.at) {
      const hoverDecl = s.hover.decl;
      const hitPoint = s.hover.at;
      const candidates = beams.filter((b) => b.decl === hoverDecl);
      if (candidates.length > 0) {
        let beam = candidates[0]!;
        if (candidates.length > 1) {
          let bestDist = Infinity;
          for (const c of candidates) {
            const dx = c.pEnd[0] - c.pStart[0];
            const dy = c.pEnd[1] - c.pStart[1];
            const dz = c.pEnd[2] - c.pStart[2];
            const lenSq = dx * dx + dy * dy + dz * dz;
            const t =
              lenSq > 1e-24
                ? Math.max(0, Math.min(1, ((hitPoint[0] - c.pStart[0]) * dx + (hitPoint[1] - c.pStart[1]) * dy + (hitPoint[2] - c.pStart[2]) * dz) / lenSq))
                : 0;
            const qx = c.pStart[0] + t * dx - hitPoint[0];
            const qy = c.pStart[1] + t * dy - hitPoint[1];
            const qz = c.pStart[2] + t * dz - hitPoint[2];
            const d = qx * qx + qy * qy + qz * qz;
            if (d < bestDist) {
              bestDist = d;
              beam = c;
            }
          }
        }
        const needle = projectHoverNeedle(beam, hitPoint, effectiveScale, effectiveFlipSign(s.lineDiagram));
        pBase = needle.pBase;
        pTop = needle.pTop;
      }
    }

    const needleGeom = new THREE.BufferGeometry();
    if (pBase && pTop) {
      const pos = new Float32Array([
        pBase[0],
        pBase[1],
        pBase[2],
        pTop[0],
        pTop[1],
        pTop[2],
      ]);
      needleGeom.setAttribute("position", new THREE.BufferAttribute(pos, 3));
      needleGeom.computeBoundingSphere();
      this.hoverNeedle.geometry.dispose();
      this.hoverNeedle.geometry = needleGeom;
      this.hoverNeedle.visible = true;
    } else {
      needleGeom.setAttribute("position", new THREE.BufferAttribute(new Float32Array(0), 3));
      this.hoverNeedle.geometry.dispose();
      this.hoverNeedle.geometry = needleGeom;
      this.hoverNeedle.visible = false;
    }
  }

  /** Hide the diagram and forget what was built; true when it was showing. */
  private hide(): boolean {
    const wasVisible = this.root.visible;
    this.root.visible = false;
    this.hoverNeedle.visible = false;
    this.lastBeams = [];
    this.lastEffectiveScale = 0;
    this.lastStepKey = null;
    this.lastClim = null;
    this.built = null;
    this.appliedHoverKey = null;
    return wasVisible;
  }

  /** True when the scene changed. `forceCamera` rebuilds even when nothing it reads has changed (the screen plane follows the view). */
  sync(s: State, blobs: BlobStore, x: SceneInputs, forceCamera = false): boolean {
    this.cancelPendingCameraFrame();
    this.cameraDirty = false;
    this.lastState = s;
    this.lastBlobs = blobs;
    this.lastX = x;

    const step = x.held.lineDiagram;
    const ldKeys = lineDiagramKeysOf(s);
    if (
      !s.lineDiagram.on ||
      !s.mesh ||
      s.phase.at?.kind !== "results" ||
      !s.results ||
      resultsPairing(s).state !== "paired" ||
      !step ||
      !ldKeys ||
      step.key !== ldKeys.step ||
      !x.drawn ||
      !x.positions
    ) {
      return this.hide();
    }

    const join = joinLadrunoElements(s.decls, resultsPairing(s), s.results.elementIndexSpace);
    if (!join.ok) return this.hide();

    // Where the beams are: SceneInputs.positions. While the deformed shape shows, the diagram waits for the
    // displacement of the step it draws (the positions it holds while one is on its way are another step's).
    const pos = x.positions;
    const deformed = pos.key !== "base";
    if (s.deform.on) {
      const dv = deformView(s);
      const live = dv.state === "ready" || dv.state === "partial" || dv.state === "loading";
      if (!live || !deformed || pos.disp?.key !== dv.keys.disp) return this.hide();
    }

    const lineElementArr = blobs.i32(s.mesh.lineElement);
    const visibleIndices = x.drawn.lineMap;

    const viewDir = this.getViewDir();
    const viewDirStr = `${viewDir[0].toFixed(5)},${viewDir[1].toFixed(5)},${viewDir[2].toFixed(5)}`;
    const viewKey = s.lineDiagram.plane === "screen" ? viewDirStr : s.lineDiagram.plane;
    const clim = lineDiagramClimOf(s);
    const climTuple: readonly [number, number] | null =
      clim.mode !== "step" && clim.min !== null && clim.max !== null ? [clim.min, clim.max] : null;
    const theme = x.theme;

    // Everything the build below reads, each by identity: a rebuild is due iff one of these is not what the last build
    // was made from (the step's data carries its key, stage and step: a new one is a new object).
    const reads: readonly unknown[] = [
      step.step, s.mesh, s.decls, s.definitions, s.sequence, s.results,
      x.drawn, pos, theme, s.selection.decls,
      viewKey, s.lineDiagram.scale, s.lineDiagram.cmap, s.lineDiagram.fill, s.lineDiagram.flipSign,
      clim.mode, climTuple?.[0] ?? null, climTuple?.[1] ?? null,
    ];
    const hoverKey = this.hoverKeyOf(s);

    if (!forceCamera && this.root.visible && this.built && this.built.length === reads.length && this.built.every((v, i) => v === reads[i])) {
      if (this.appliedHoverKey === hoverKey) {
        return false;
      }
      this.syncHoverNeedle(s, this.lastBeams, this.lastEffectiveScale);
      this.appliedHoverKey = hoverKey;
      return true;
    }

    const geom = buildLineDiagram3D({
      decls: s.decls,
      definitions: s.definitions,
      sequence: s.sequence,
      resultsStage: s.results.stages[s.phase.at.stage] ?? null,
      stageIndex: s.phase.at.stage,
      stepTime: step.step.time,
      meshElements: s.mesh.elements,
      lineElement: lineElementArr,
      drawnLinePositions: pos.line,
      lineNodes: blobs.get(s.mesh.vertexNodes.line) as Float64Array,
      visibleLineMap: visibleIndices,
      stepData: step.step,
      join,
      ndm: s.ndm.ndm,
      charLength: 0.8 * s.mesh.radius,
      deformed,
      scale: s.lineDiagram.scale,
      flipSign: s.lineDiagram.flipSign,
      cmap: s.lineDiagram.cmap,
      plane: s.lineDiagram.plane,
      cameraViewDir: viewDir,
      clim: climTuple,
      theme,
    });

    if (geom.beams.length === 0) return this.hide();
    this.lastBeams = geom.beams;
    this.lastEffectiveScale = geom.effectiveScale;
    this.lastStepKey = step.key;
    this.lastClim = geom.clim;
    this.lastViewDirKey = viewDirStr;

    const ribbonColors = buildTriLinearColors(
      geom.triColors,
      geom.triBeamIndex,
      geom.beams,
      s.selection.decls,
    );
    const profileColors = buildSegmentLinearColors(
      geom.profileValues,
      geom.profileBeamIndex,
      geom.beams,
      s.selection.decls,
      s.lineDiagram.cmap,
      geom.clim,
      theme,
    );
    const riserColors = buildSegmentLinearColors(
      geom.riserValues,
      geom.riserBeamIndex,
      geom.beams,
      s.selection.decls,
      s.lineDiagram.cmap,
      geom.clim,
      theme,
    );

    const meshGeom = new THREE.BufferGeometry();
    meshGeom.setAttribute("position", new THREE.BufferAttribute(geom.triPositions, 3));
    meshGeom.setAttribute("color", new THREE.BufferAttribute(ribbonColors, 3));
    if (geom.triPositions.length > 0) meshGeom.computeBoundingSphere();
    this.mesh.geometry.dispose();
    this.mesh.geometry = meshGeom;
    this.mesh.visible = s.lineDiagram.fill;

    const profGeom = new THREE.BufferGeometry();
    profGeom.setAttribute("position", new THREE.BufferAttribute(geom.profilePositions, 3));
    profGeom.setAttribute("color", new THREE.BufferAttribute(profileColors, 3));
    if (geom.profilePositions.length > 0) profGeom.computeBoundingSphere();
    this.profileLines.geometry.dispose();
    this.profileLines.geometry = profGeom;

    const riserGeom = new THREE.BufferGeometry();
    riserGeom.setAttribute("position", new THREE.BufferAttribute(geom.riserPositions, 3));
    riserGeom.setAttribute("color", new THREE.BufferAttribute(riserColors, 3));
    if (geom.riserPositions.length > 0) riserGeom.computeBoundingSphere();
    this.riserLines.geometry.dispose();
    this.riserLines.geometry = riserGeom;

    this.syncHoverNeedle(s, geom.beams, geom.effectiveScale);
    this.root.visible = true;
    this.built = reads;
    this.appliedHoverKey = hoverKey;
    return true;
  }

  setClippingPlanes(planes: THREE.Plane[]): void {
    for (const mat of [this.meshMaterial, this.profileMaterial, this.riserMaterial, this.hoverMaterial]) {
      mat.clippingPlanes = planes;
      mat.needsUpdate = true;
    }
  }

  /**
   * Mark the screen-plane extrusion dirty on camera orbit and schedule at most
   * one geometry rebuild per animation frame (`flushCameraChange`).
   */
  onCameraChange(): boolean {
    if (!this.root.visible || !this.lastState || !this.lastBlobs || !this.lastX) return false;
    if (this.lastState.lineDiagram.plane !== "screen") return false;
    const viewDir = this.getViewDir();
    const viewDirStr = `${viewDir[0].toFixed(5)},${viewDir[1].toFixed(5)},${viewDir[2].toFixed(5)}`;
    if (viewDirStr === this.lastViewDirKey) {
      this.cancelPendingCameraFrame();
      this.cameraDirty = false;
      return false;
    }
    this.cameraDirty = true;
    if (this.cameraRafId === null) {
      if (typeof globalThis.requestAnimationFrame === "function") {
        this.cameraRafId = globalThis.requestAnimationFrame(() => {
          this.cameraRafId = null;
          this.flushCameraChange();
        });
      } else {
        this.cameraRafId = setTimeout(() => {
          this.cameraRafId = null;
          this.flushCameraChange();
        }, 16);
      }
    }
    return true;
  }

  /**
   * Flush a pending screen-plane camera rebuild immediately (called once per
   * animation frame by `Viewport.renderNow` or the scheduled frame callback).
   */
  flushCameraChange(): boolean {
    this.cancelPendingCameraFrame();
    if (!this.cameraDirty) return false;
    this.cameraDirty = false;
    if (!this.root.visible || !this.lastState || !this.lastBlobs || !this.lastX) return false;
    if (this.lastState.lineDiagram.plane !== "screen") return false;
    return this.sync(this.lastState, this.lastBlobs, this.lastX);
  }

  dispose(): void {
    this.cancelPendingCameraFrame();
    this.cameraDirty = false;
    this.mesh.geometry.dispose();
    this.profileLines.geometry.dispose();
    this.riserLines.geometry.dispose();
    this.hoverNeedle.geometry.dispose();
    this.meshMaterial.dispose();
    this.profileMaterial.dispose();
    this.riserMaterial.dispose();
    this.hoverMaterial.dispose();
  }
}
