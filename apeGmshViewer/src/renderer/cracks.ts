// The Cracks card's discs (`s.cracks`, state/cracks.ts): at each Gauss point of
// the stage's crack pattern, a disc in each crack plane, coloured by the opening,
// following the deformed shape as the Gauss markers and the principal arrows do.
// One unlit, double-sided mesh of non-indexed triangles with vertex colours: a
// disc has no front, and its colour is the opening, never a shade.
//
// Layered shells (state/shellCracks.ts): a tick per crack on each face shown,
// red toward the positive global axis, blue the other, one line-segment batch
// with vertex colours. The ticks sit at their layer's face, +-t/2 along e3: on the
// slab's faces when the shells are drawn extruded (`visibility.extrudeFrames`,
// renderer/shellSlab.ts), and off the drawn mid-surface when they are not.

import * as THREE from "three";
import type { BlobStore } from "../state/blobs.ts";
import { buildCracks3D, crackHalfSize, crackVectors } from "../state/cracks.ts";
import { columnOf } from "../state/contour.ts";
import { gaussBasePositions } from "../state/gaussPoints.ts";
import { principalPointsOf, type PrincipalPoints } from "../state/principal.ts";
import { crackFieldOf, shellCrackFieldOf } from "../state/selectors.ts";
import { buildCrackLines, buildRibbons, crackPanelsOf, type CrackLines, type CrackPanels } from "../state/crackLines.ts";
import { elementCornersOf, lineVertexLayoutOf, shellCrackPointsOf, shellPitchOf, type ShellCrackPoints } from "../state/shellCrackPoints.ts";
import { buildShellTicks, crackedPoints, shellFramesOf, type ShellFrames, type ShellTickGroup } from "../state/shellCracks.ts";
import type { State } from "../state/types.ts";
import { toLinearAll } from "./colormapTexture.ts";
import type { StepValues } from "./contour.ts";
import type { SceneInputs, ScenePoints } from "./sceneInputs.ts";
import { writeVertices } from "./vertexBuffers.ts";

export class CracksLayer {
  readonly root = new THREE.Group();
  private readonly geometry = new THREE.BufferGeometry();
  private readonly material = new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide });
  private readonly mesh = new THREE.Mesh(this.geometry, this.material);
  private appliedKey: string | null = null;
  private drawnStep: StepValues | null = null;
  private drawnStage: number | null = null;
  /** the points (SceneInputs.points: its identity is its version) the last disc build placed the discs on */
  private placedOn: ScenePoints | null = null;
  /** The field's points, placed once per stage, field and drawn set (SceneInputs.drawn), and half a disc's width from their spacing. */
  private points: { deps: unknown[]; gen: number; points: PrincipalPoints | null; base: Float32Array | null; half: number } | null = null;
  /** what the last build drew: discs, the points with one, and the largest opening (the colour range's top) */
  drawn = { discs: 0, points: 0, maxOpening: 0 };
  private readonly tickGeometry = new THREE.BufferGeometry();
  private readonly tickMaterial = new THREE.LineBasicMaterial({ vertexColors: true });
  private readonly ticks = new THREE.LineSegments(this.tickGeometry, this.tickMaterial);
  private tickKey: string | null = null;
  private tickStep: StepValues | null = null;
  private tickStage: number | null = null;
  /** the points the last shell build (ticks or lines) placed its vertices on */
  private tickPlacedOn: ScenePoints | null = null;
  /**
   * The shells' points and what is read of their elements, once per stage, field and drawn set; what one style alone
   * reads is made when it first draws. `column`: each node's row in the node table.
   */
  private tickPoints: {
    deps: unknown[];
    gen: number;
    points: ShellCrackPoints | null;
    base: Float32Array | null;
    half: number;
    column: ReadonlyMap<number, number>;
    ticks: { frames: ShellFrames; unframed: number } | null;
    panels: CrackPanels | null;
  } | null = null;
  /** what the last shell build drew: ticks, the points with one, the points never drawn for want of a frame, and the largest opening */
  drawnShell = { ticks: 0, points: 0, unframed: 0, maxOpening: 0 };
  private readonly ribbonGeometry = new THREE.BufferGeometry();
  private readonly ribbonMaterial = new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide });
  private readonly ribbons = new THREE.Mesh(this.ribbonGeometry, this.ribbonMaterial);
  // The ribbons' centre as screen lines (state/crackLines.ts `buildRibbons` `core`): a pixel at least, at any zoom.
  private readonly coreGeometry = new THREE.BufferGeometry();
  private readonly coreMaterial = new THREE.LineBasicMaterial({ vertexColors: true });
  private readonly core = new THREE.LineSegments(this.coreGeometry, this.coreMaterial);
  /** The traced lines of the step on screen, kept while only the deformation changes (no re-trace for a scale). */
  private traced: { key: unknown[]; lines: CrackLines; layout: ReturnType<typeof lineVertexLayoutOf>; base: Float32Array } | null = null;
  /** what the last line build drew: lines, ribbon segments, panels, and the largest opening on a line */
  drawnLines = { lines: 0, segments: 0, panels: 0, maxOpening: 0 };

  /** why the last sync drew no shell cracks: what their build threw; null when it drew them, or had none to draw */
  notice: string | null = null;

  constructor() {
    this.mesh.frustumCulled = false;
    this.ticks.frustumCulled = false;
    this.ribbons.frustumCulled = false;
    this.core.frustumCulled = false;
    this.mesh.visible = false;
    this.ticks.visible = false;
    this.ribbons.visible = false;
    this.core.visible = false;
    this.ribbons.add(this.core);
    this.root.add(this.mesh, this.ticks, this.ribbons);
    this.root.visible = false;
  }

  private hide(): void {
    this.mesh.visible = false;
    this.drawn = { discs: 0, points: 0, maxOpening: 0 };
  }

  private hideTicks(): void {
    this.ticks.visible = false;
    this.ribbons.visible = false;
    this.traced = null;
    this.drawnLines = { lines: 0, segments: 0, panels: 0, maxOpening: 0 };
    this.tickKey = null;
    this.tickStep = null;
    this.tickStage = null;
    this.drawnShell = { ticks: 0, points: 0, unframed: 0, maxOpening: 0 };
  }

  /**
   * Rebuild when the state, the drawn set, the deformed points or the step's crack vectors change.
   * Everything placed comes from `x`: the step is `x.held.step`, the elements `x.drawn` shows, the points `x.points`.
   */
  sync(s: State, blobs: BlobStore, x: SceneInputs): void {
    this.syncDiscs(s, blobs, x);
    this.notice = null;
    try {
      this.syncTicks(s, blobs, x);
    } catch (err) {
      // What is drawn is another step's: hidden, and built again at the next sync.
      this.hideTicks();
      this.notice = `this step's shell cracks (${err instanceof Error ? err.message : String(err)})`;
    }
    this.root.visible = this.mesh.visible || this.ticks.visible || this.ribbons.visible;
  }

  /** The layered shells' ticks (state/shellCracks.ts). */
  private syncTicks(s: State, blobs: BlobStore, x: SceneInputs): void {
    const at = s.phase.at;
    const field = s.cracks.on ? shellCrackFieldOf(s) : null;
    if (!field || field.groups.length === 0 || !s.mesh?.nodes || at?.kind !== "results") {
      this.tickPoints = null;
      this.hideTicks();
      return;
    }
    const { drawn, points: scene } = x;
    if (!drawn || !scene) throw new Error("CracksLayer.sync: a mesh with no SceneInputs.drawn or points");
    const step = x.held.step;
    const layers = step?.layers;
    const here = step && step.stage === at.stage && step.step === at.step && layers && field.groups.every((g) => layers[g.id]) ? step : null;
    if (!here) {
      // As the discs: a scrub within the stage keeps the last ticks until the step arrives.
      const failed = s.resultStep?.stage === at.stage && s.resultStep.step === at.step && s.resultStep.status === "failed";
      if (this.tickStage !== at.stage || failed) this.hideTicks();
      return;
    }
    const st = s.results!.stages[at.stage]!;
    const deps = [s.results, at.stage, s.mesh, s.decls, drawn, field.groups.map((g) => g.id).join(",")];
    if (!this.tickPoints || this.tickPoints.deps.some((d, i) => d !== deps[i])) {
      const points = shellCrackPointsOf(s, blobs, field, drawn.shown);
      const nodes = s.mesh.nodes;
      const column = columnOf(blobs.get(nodes.ids) as Float64Array);
      const base = points ? gaussBasePositions(points.layout, blobs.get(nodes.ids) as Float64Array, blobs.get(nodes.xyz) as Float64Array, column) : null;
      // The Gauss pitch from the shells' size (state/shellCrackPoints.ts `shellPitchOf`), else from the points' spread.
      const ids = field.groups.map((fg) => blobs.get(st.layers!.find((x) => x.id === fg.id)!.elementIds!) as Float64Array);
      const pitch = base ? (shellPitchOf(ids, elementCornersOf(s, blobs)) ?? crackHalfSize(base) / 0.4) : 1 / 0.35;
      // A tick is 0.35 x the element across (CRACK_PLOTS_SPEC.md §3.2): 0.7 x the Gauss pitch, half of it each way.
      this.tickPoints = { deps, gen: (this.tickPoints?.gen ?? 0) + 1, points, base, half: 0.35 * pitch, column, ticks: null, panels: null };
    }
    const { points, base, half } = this.tickPoints;
    const c = s.cracks;
    const nextKey = [this.tickPoints.gen, c.minOpening, c.scale, c.face, c.style].join("|");
    if (this.tickKey === nextKey && here === this.tickStep && this.tickPlacedOn === scene) return;
    this.tickKey = nextKey;
    this.tickPlacedOn = scene;
    this.tickStep = here;
    this.tickStage = at.stage;
    if (!points || !base) {
      this.ticks.visible = false;
      this.ribbons.visible = false;
      return;
    }
    const groups: ShellTickGroup[] = field.groups.map((fg) => {
      const g = st.layers!.find((x) => x.id === fg.id)!;
      const v = layers![fg.id]!;
      return {
        values: v.values,
        layers: v.layers,
        nLayers: g.nLayers,
        nGauss: g.nGauss,
        quaternions: blobs.get(g.quaternions!) as Float64Array,
        recorded: blobs.get(g.recorded!) as Uint8Array,
        thickness: g.thickness ? (blobs.get(g.thickness) as Float64Array) : null,
      };
    });
    const pitch = half / 0.35;
    if (c.style === "lines") {
      this.ticks.visible = false;
      this.drawnShell = { ticks: 0, points: 0, unframed: 0, maxOpening: 0 };
      // Trace once per step, face and threshold, in the reference geometry; a deformation only moves the vertices.
      const traceKey = [this.tickPoints.gen, here, c.minOpening, c.face];
      if (!this.traced || this.traced.key.some((k, i) => k !== traceKey[i])) {
        const elementIds = field.groups.map((fg) => blobs.get(st.layers!.find((x) => x.id === fg.id)!.elementIds!) as Float64Array);
        const input = { base, points, groups, elementIds };
        this.tickPoints.panels ??= crackPanelsOf({ ...input, corners: elementCornersOf(s, blobs) }, pitch);
        const lines = buildCrackLines(input, { face: c.face, minOpening: c.minOpening, pitch, eps: 0.02 * half }, this.tickPoints.panels);
        const layout = lineVertexLayoutOf(s, blobs, lines.elementId, lines.xi);
        const nodes = s.mesh.nodes;
        const vbase = gaussBasePositions(layout.layout, blobs.get(nodes.ids) as Float64Array, blobs.get(nodes.xyz) as Float64Array, this.tickPoints.column);
        this.traced = { key: traceKey, lines, layout, base: vbase };
      }
      const { lines, layout, base: vbase } = this.traced;
      const placedAt = scene.place(layout.layout, vbase);
      const atV = new Float32Array(3 * lines.elementId.length).fill(NaN);
      layout.placed.forEach((k, v) => {
        if (k >= 0) for (let c = 0; c < 3; c++) atV[3 * v + c] = placedAt[3 * k + c]!;
      });
      const rb = buildRibbons(lines, atV, 0.008 * pitch * c.scale, 0.05 * pitch * c.scale, c.minOpening);
      this.drawnLines = { lines: lines.face.length, segments: rb.segments, panels: lines.panels, maxOpening: lines.maxOpening };
      writeVertices(this.ribbonGeometry, { position: rb.positions, color: toLinearAll(rb.colours) });
      writeVertices(this.coreGeometry, { position: rb.core, color: toLinearAll(rb.coreColours) });
      this.core.visible = rb.segments > 0;
      this.ribbons.visible = rb.segments > 0;
      return;
    }
    this.ribbons.visible = false;
    this.traced = null;
    this.drawnLines = { lines: 0, segments: 0, panels: 0, maxOpening: 0 };
    const { frames, unframed } = (this.tickPoints.ticks ??= {
      frames: shellFramesOf(groups),
      unframed: points.group.reduce((n, g, i) => n + (Number.isFinite(base[3 * i]!) && !groups[g]!.recorded[points.element[i]!] ? 1 : 0), 0),
    });
    // Only the cracked points are placed: most of a building is not.
    const cracked = crackedPoints(points, groups);
    const at3 = new Float32Array(3 * cracked.length);
    scene.placeInto(points.layout, base, at3, cracked);
    const r = buildShellTicks(at3, points, groups, { face: c.face, minOpening: c.minOpening, halfLength: half * c.scale, eps: 0.02 * half }, frames, cracked);
    this.drawnShell = { ticks: r.ticks, points: r.points, unframed, maxOpening: r.maxOpening };
    writeVertices(this.tickGeometry, { position: r.positions, color: toLinearAll(r.colours) });
    this.ticks.visible = r.ticks > 0;
  }

  /** The solids' discs (state/cracks.ts). */
  private syncDiscs(s: State, blobs: BlobStore, x: SceneInputs): void {
    const at = s.phase.at;
    const field = s.cracks.on ? crackFieldOf(s) : null;
    if (!field || field.groups.length === 0 || !s.mesh?.nodes || at?.kind !== "results") {
      this.appliedKey = null;
      this.drawnStep = null;
      this.drawnStage = null;
      this.hide();
      return;
    }
    const { drawn, points: scene } = x;
    if (!drawn || !scene) throw new Error("CracksLayer.sync: a mesh with no SceneInputs.drawn or points");
    const step = x.held.step;
    const tensor = step?.tensor;
    const here = step && step.stage === at.stage && step.step === at.step && tensor && field.components.every((c) => tensor[c]) ? step : null;
    if (!here) {
      // A scrub within the stage keeps the last discs until the step arrives; another stage's, or a failed read, do not.
      const failed = s.resultStep?.stage === at.stage && s.resultStep.step === at.step && s.resultStep.status === "failed";
      if (this.drawnStage !== at.stage || failed) {
        this.appliedKey = null;
        this.drawnStep = null;
        this.drawnStage = null;
        this.hide();
        return;
      }
      return;
    }
    const deps = [s.results, at.stage, s.mesh, s.decls, drawn, field.components.join(",")];
    if (!this.points || this.points.deps.some((d, i) => d !== deps[i])) {
      const points = principalPointsOf(s, blobs, field, drawn.shown);
      const nodes = s.mesh.nodes;
      const base = points ? gaussBasePositions(points.layout, blobs.get(nodes.ids) as Float64Array, blobs.get(nodes.xyz) as Float64Array) : null;
      this.points = { deps, gen: (this.points?.gen ?? 0) + 1, points, base, half: base ? crackHalfSize(base) : 1 };
    }
    const { points, base, half } = this.points;
    const c = s.cracks;
    const nextKey = [this.points.gen, c.minOpening, c.cmap, c.scale].join("|");
    if (this.appliedKey === nextKey && here === this.drawnStep && this.placedOn === scene) return;
    this.placedOn = scene;
    this.drawnStep = here;
    this.drawnStage = at.stage;
    this.appliedKey = nextKey;
    if (!points || !base) {
      this.hide();
      return;
    }
    const at3 = scene.place(points.layout, base);
    const r = buildCracks3D(at3, crackVectors(points, field, here.tensor!), { minOpening: c.minOpening, cmap: c.cmap, halfSize: half * c.scale });
    this.drawn = { discs: r.discs, points: r.points, maxOpening: r.maxOpening };
    writeVertices(this.geometry, { position: r.positions, color: toLinearAll(r.colours) });
    this.mesh.visible = r.discs > 0;
  }

  dispose(): void {
    this.geometry.dispose();
    this.material.dispose();
    this.tickGeometry.dispose();
    this.tickMaterial.dispose();
    this.ribbonGeometry.dispose();
    this.ribbonMaterial.dispose();
    this.coreGeometry.dispose();
    this.coreMaterial.dispose();
  }
}
