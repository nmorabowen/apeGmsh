// The 3-D viewport: renders the mesh from the state and the BlobStore, and
// turns a click into a `select` event. Its three.js objects are a
// derivation of the state keyed by the mesh's BlobRef ids and the
// visibility and selection records; it holds no model fact the store does
// not.
//
// Selection (R1 on #1283, and its follow-up on #1308): the selected element
// is drawn as a thick outline in the selection colour over everything (no
// depth test), its faces filled in that colour (the `highlight` layer,
// renderer/highlight.ts), a screen-space halo of fixed pixel width around all
// of it (selection.ts, frame-driven here), and the rest of the model is
// dimmed (each drawing its own, meshColours.ts). That reads at full-model
// zoom for a beam and for a shell alike; `F` frames the selection.
//
// ADR 0145 S8c: the faces, their slab and their outline edges are the
// `surfaces` and `edges` layers (renderer/surfaces.ts); the lines, the
// extruded frames and the offsets are still drawn here, in `content`.

import * as THREE from "three";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";
import { LineSegments2 } from "three/addons/lines/LineSegments2.js";
import { LineSegmentsGeometry } from "three/addons/lines/LineSegmentsGeometry.js";
import type { BlobStore } from "../state/blobs.ts";
import type { DisplacementData } from "../effects.ts";
import type { LadrunoLineStationStep } from "../reader/ladruno.ts";
import { geometryPairing, selectedElementsOf } from "../state/selectors.ts";
import { colormapTexture, NO_DATA_U, rampUv, setLineRamp } from "./colormapTexture.ts";
import type { StepValues } from "./contour.ts";
import { releaseAware } from "./caps.ts";
import { SectionClip, sliderBox } from "./clip.ts";
import { BuildingMarks } from "./buildingMarks.ts";
import { BuildingCamera } from "./buildingCamera.ts";
import { chromeRects, freeRectOf, GizmoInteractor, PlaneGizmos, type GizmoView } from "./gizmo.ts";
import { drawnMaps, drawnPositions, edgesShown, frameFocus, gatherInto, writePositions, type FullPositions } from "./deform.ts";
import { colours, colourSource, DIM, DIM_EDGE_OPACITY, edgeColour, edgeOpacity, selectionDims } from "./meshColours.ts";
import { setRamp } from "./surfaces.ts";
import { LAYER_SPECS, LayerSet, type LayerContext, type Layers } from "./layers/registry.ts";
import { AemArrowsLayer } from "./springs.ts";
import { AemLayer, aemLookFor, type AemFrame } from "./aem.ts";
import { particleBounds, ParticleLayer, particleUnder, type ParticleFrame, type ParticleLook } from "./particles.ts";
import type { StationPoints } from "../state/gaussPoints.ts";
import type { State, Store } from "../state/store.ts";
import { roleColouring } from "../state/roles.ts";
import type { Box } from "../state/clip.ts";
import type { CameraPose, CameraRequest, DeclPath, GeometryInfo, MeshInfo, Pick } from "../state/types.ts";
import { DARK, themeTokens, toHexNumber, type ThemeMode } from "../theme/tokens.ts";
import {
  DEFAULT_FOV_DEG,
  depthOf,
  Navigator,
  nearestHit,
  poseOf,
  syncOrthoFrustum,
  VIEW_HEADINGS,
  type Heading,
  type ProjectionMode,
  type ViewCamera,
} from "./navigation.ts";
import type { SelectMode } from "./bindings.ts";
import { fitDistance, type Focus, type Hit, hitElement } from "./selection.ts";
import { pageHost, type Halo, type ViewportHost } from "./viewportHost.ts";
import { ViewportPicker, type PickContext } from "./viewportPick.ts";
import { ViewportCamera, type CameraContext } from "./viewportCamera.ts";
import { nextSceneInputs, noHeldSources, type ColumnSources, type SceneDrawn, type SceneInputs, type SceneShades } from "./sceneInputs.ts";
import { FrameScheduler, SceneDigest } from "./sceneDigest.ts";
import { setOpacity } from "./vertexBuffers.ts";

export { regionLabel } from "./viewportPick.ts";

/** The right rail's width plus its margins (style.css #rail: the inspector above the sources). */
const INSPECTOR_PX = 470 + 28;

/** ADR 0134 D5: the particles are framed in a sphere this much larger than their own, so an open banner leaves them in view. */
const PARTICLE_FIT_MARGIN = 1.3;

/**
 * The sphere the camera fits for a particle frame: the cloud's own bounds (owner D7 on
 * #2992: centred on the cloud, whether the grid's box is drawn or not), PARTICLE_FIT_MARGIN
 * larger so an open banner leaves the particles in view; null with no particle.
 */
export function particleFitSphere(f: { positions: ParticleFrame["positions"]; ndm: ParticleFrame["ndm"] }): { center: [number, number, number]; radius: number } | null {
  const b = particleBounds(f.positions, f.ndm);
  return b ? { center: b.center, radius: b.radius * PARTICLE_FIT_MARGIN } : null;
}

/**
 * The width kept clear for the right rail, the model framed left of it: none while the
 * rail is collapsed or the window is narrow. ADR 0134 D5 (owner D7 on #2992): none for
 * particles drawn alone (no mesh, no geometry) either. The rail's panels (inspector,
 * section planes, sources) and its chrome (app.ts `mountCollapsibleChrome`) are a
 * model's, so it shows nothing then, and the cloud is framed in the middle of the window.
 */
export function railKeptPx(width: number, railCollapsed: boolean, particlesAlone: boolean): number {
  if (railCollapsed || particlesAlone) return 0;
  return width > 1000 ? INSPECTOR_PX : 0;
}

export { SELECTION_COLOUR } from "./selection.ts";

/** The drawn primitives of one element. */
interface Prims {
  lines: number[];
  tris: number[];
}

/** Per-mesh indices the viewport derives once: element -> primitives, decl path -> element. */
interface MeshIndex {
  info: MeshInfo;
  byPath: Map<DeclPath, number>;
  prims: Map<number, Prims>;
}

/** VA1: `s` differs from `prev` in the camera alone (every other top-level slice is the same object). */
function onlyCameraChanged(s: State, prev: State | null): boolean {
  if (!prev || s.camera === prev.camera) return false;
  for (const k of Object.keys(s) as (keyof State)[]) if (k !== "camera" && s[k] !== prev[k]) return false;
  return true;
}

/**
 * ADR 0145 D3: the viewport's layers are the registry's (layers/registry.ts), each under its registry name
 * (`viewport.hinges`, `viewport.caps`): made, added, synced and disposed by `layers`, never declared here one by one.
 * The constructor assigns them from `layers.layers`.
 */
export interface Viewport extends Layers {}

export class Viewport {
  readonly renderer: THREE.WebGLRenderer;
  readonly perspCamera: THREE.PerspectiveCamera;
  readonly orthoCamera: THREE.OrthographicCamera;
  readonly nav: Navigator;
  private activeProjection: ProjectionMode = "perspective";
  private activeTheme: ThemeMode = "dark";
  private readonly hemiLight: THREE.HemisphereLight;
  private readonly keyLight: THREE.DirectionalLight;
  private readonly viewListeners = new Set<() => void>();
  private readonly scene = new THREE.Scene();
  private readonly raycaster = new THREE.Raycaster();
  private readonly host: HTMLElement;
  private readonly store: Store;
  private readonly blobs: BlobStore;
  /** the lines, the extruded frames and the offsets (ADR 0145 S8c-2 moves them to layers) */
  private readonly content = new THREE.Group();
  /** V2f: the /geometry sibling (curves, faint surfaces, points), drawn on the geometry phase or alone. */
  private readonly geometryLayer = new THREE.Group();
  private geometryInfo: GeometryInfo | null = null;
  private lines: LineSegments2 | null = null;
  private drawnLineMap: Int32Array | null = null;
  private frameFaces: THREE.Mesh | null = null;
  private frameEdges: THREE.LineSegments | null = null;
  private frameTriMap: Int32Array | null = null;
  private frameEdgeMap: Int32Array | null = null;
  private offsetLines: LineSegments2 | null = null;
  private offsetLineMap: Int32Array | null = null;
  private offsetJoints: THREE.Points | null = null;
  private offsetJointMap: Int32Array | null = null;
  private lineMaterials: LineMaterial[] = [];
  private index: MeshIndex | null = null;
  /** what the content group was built for: SceneInputs.drawn at the last rebuild */
  private drawn: SceneDrawn | null = null;
  private readonly page: ViewportHost;
  private readonly halo: Halo;
  private pending = false;
  /** ADR 0145 D4: a pass of state-driven writes asks for a frame iff it changed the scene's digest (sceneDigest.ts). */
  private readonly digests = new SceneDigest();
  private readonly frames = new FrameScheduler(
    () => this.digests.of(this.scene, [this.activeTheme, this.clip.planes, this.gizmos.root.visible, this.gizmos.version, this.marks.version]),
    () => this.pending || this.continuous,
    () => this.requestRender(),
  );
  private readonly stopResize: () => void;
  private readonly unsubscribe: () => void;
  /** CPU time of the last renderer.render call (ms). */
  lastRenderMs = 0;
  continuous = false;
  /** ADR 0145 D1: where SceneInputs.held comes from (the effects' step, displacement, line diagram and stations, the column feeds); app.ts wires each. */
  private readonly sources = noHeldSources();
  /** ADR 0145 D1: what this viewport draws from (sceneInputs.ts), derived once per state change; nothing here derives its fields again. */
  private x!: SceneInputs;
  /** the contour's colours the lines and the extruded frames were last written with; null while not coloured by the contour */
  private shadesApplied: SceneShades | null = null;
  /**
   * V4c1: what the contour colours show now on every drawing of the mesh (the step, range and colormap key, or
   * `no-data`); null when not colouring by contour, and while the surfaces and the lines show different ones.
   */
  get contourApplied(): string | null {
    const k = this.shadesApplied?.key ?? null;
    return this.surfaces.contourShown === k ? k : null;
  }
  /** ADR 0145 D3: every layer synced from the store (layers/registry.ts), each keyed on what its spec declares it reads. */
  readonly layers = new LayerSet(LAYER_SPECS);
  /** ADR 0134 D5: the MPM particles (renderer/particles.ts), filled per output by the effects (`showParticles`). */
  readonly particles = new ParticleLayer();
  /** the last particle frame shown, so a theme change can recolour it; null with none */
  private particleFrame: ParticleFrame | null = null;
  /** ADR 0142 D5: the Contract 2 AEM rigid-block and interface-crack layer (renderer/aem.ts). */
  readonly aem = new AemLayer();
  /** ADR 0142 Slice 5: minor-4 AEM rebar and active-contact ArrowLayer glyphs (renderer/springs.ts). */
  readonly aemArrows = new AemArrowsLayer();
  /** the last AEM frame shown, so a theme change can recolour it; null with none */
  private aemFrame: AemFrame | null = null;
  /** V4d: the positions written into the drawn buffers (SceneInputs.positions at the last rebuild or move). */
  private full: FullPositions | null = null;
  /** V4e1: the section planes, on every drawn material before every render (renderer/clip.ts). */
  private readonly clip = new SectionClip();
  /** V4e2: the plane gizmos (clip-exempt, unpickable) and their pointer gestures, ahead of the navigator. */
  readonly gizmos = new PlaneGizmos();
  readonly gizmoInput: GizmoInteractor;
  /** ADR 0143 S3: the building cut's level traces and off-axis mark (renderer/buildingMarks.ts). */
  readonly marks = new BuildingMarks();
  /** ADR 0143 S3: the building view's camera (renderer/buildingCamera.ts); `instant` in the harness and agent renders (§4.3). */
  readonly buildingCamera: BuildingCamera;
  /** V4e3: a panel offset slider is held: the caps wait for its release, as for a gizmo drag. */
  private sliding = false;
  private railCollapsed = false;
  /** V4d: what the drawn positions show now: `base`, or the displacement key and scale; null with no mesh. */
  get deformApplied(): string | null {
    return this.full?.key ?? null;
  }

  /** The active camera (perspective by default, or orthographic). */
  get camera(): ViewCamera {
    return this.activeProjection === "orthographic" ? this.orthoCamera : this.perspCamera;
  }

  /** Current camera projection mode. */
  get projection(): ProjectionMode {
    return this.activeProjection;
  }

  /** `page`: the renderer, halo, keys, frames and resizes (viewportHost.ts); a test passes its own to run in Node. */
  constructor(host: HTMLElement, store: Store, blobs: BlobStore, page: ViewportHost = pageHost()) {
    this.page = page;
    this.host = host;
    this.store = store;
    this.blobs = blobs;
    this.renderer = page.renderer();
    host.appendChild(this.renderer.domElement);
    this.picker = new ViewportPicker(this.pickContext());
    this.cameraRequests = new ViewportCamera(this.cameraContext());

    this.perspCamera = new THREE.PerspectiveCamera(DEFAULT_FOV_DEG, 1, 0.01, 1000);
    this.orthoCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, -1000, 1000);
    // Z up, always: the navigator's heading has no roll, so Z stays vertical on screen.
    this.perspCamera.up.set(0, 0, 1);
    this.orthoCamera.up.set(0, 0, 1);
    this.scene.add(this.perspCamera, this.orthoCamera);
    this.hemiLight = new THREE.HemisphereLight(toHexNumber(DARK.skyLight), toHexNumber(DARK.groundLight), 1.6);
    this.scene.add(this.hemiLight);
    this.keyLight = new THREE.DirectionalLight(toHexNumber(DARK.keyLight), 1.4);
    this.keyLight.position.set(0.5, 0.8, 1);
    this.perspCamera.add(this.keyLight);
    Object.assign(this, this.layers.layers);
    // The line diagram's screen plane follows the camera (a frame-driven writer, ADR 0145 D4).
    this.lineDiagram.setCamera(this.camera);
    this.scene.add(this.content, this.geometryLayer, ...this.layers.roots());
    // ADR 0134 D5: after the registry's roots (the node markers among them), as the card asks.
    this.scene.add(this.particles.root);
    // ADR 0142 D5: Contract 2 AEM rigid-block and interface-crack layer.
    this.scene.add(this.aem.root, this.aemArrows.root);
    this.scene.add(this.picker.hoverGroup);
    // V4e2: the gizmos (renderer/gizmo.ts): skipped by the clip stamping, never a raycast target.
    this.scene.add(this.gizmos.root);
    // ADR 0143 S3: the building cut's traces, skipped by the clip stamping; its off-axis mark in an SVG layer over the canvas.
    this.scene.add(this.marks.root);
    if (this.marks.layer) host.appendChild(this.marks.layer);
    this.buildingCamera = new BuildingCamera({
      pose: () => this.currentPose(),
      place: (pose) => this.nav.place(pose),
      projection: () => this.activeProjection,
      setProjection: (m) => this.setProjection(m),
      box: () => this.sliderBox(),
      requestFrame: (fn) => this.page.frame(fn),
      // S3 review F2: an orthographic shot fits the canvas the chrome leaves, as the gizmo's handles do.
      frame: () => ({ fovDeg: this.perspCamera.fov, width: (this.host.clientWidth || 1) - this.panelWidth(), height: this.host.clientHeight || 1, ...(typeof document === "undefined" ? {} : { free: freeRectOf(this.gizmoView().width, this.gizmoView().height, chromeRects(document, this.gizmoView())) }) }),
    });

    this.raycaster.params.Line2 = { threshold: 7 };
    this.halo = page.halo(this.renderer);
    const input = this.wireInput();
    this.gizmoInput = input.gizmo;
    this.nav = input.nav;
    this.stopResize = page.observeSize(host, () => this.resize());
    this.resize();
    this.unsubscribe = store.subscribe((s, prev) => this.onState(s, prev));
    this.onState(store.get(), null);
  }

  /** Subscribe to camera heading, projection, theme, or model visibility changes (for the ViewCube). */
  onViewChange(fn: () => void): () => void {
    this.viewListeners.add(fn);
    return () => this.viewListeners.delete(fn);
  }

  private notifyView(): void {
    for (const fn of this.viewListeners) fn();
  }

  /** Switch between perspective and orthographic projection, preserving target scale and pose. */
  setProjection(mode: ProjectionMode): void {
    if (mode === this.activeProjection) return;
    const m = this.store.get().mesh ?? this.geometryInfo ?? this.aem?.bounds() ?? null;
    const r = m?.radius ?? 1;
    if (mode === "orthographic") {
      this.nav.orthoDistance = Math.max(depthOf(this.perspCamera, this.nav.target), 1e-3 * r);
      this.orthoCamera.position.copy(this.perspCamera.position);
      this.orthoCamera.quaternion.copy(this.perspCamera.quaternion);
      this.orthoCamera.updateMatrixWorld();
    } else {
      this.perspCamera.position.copy(this.orthoCamera.position);
      this.perspCamera.quaternion.copy(this.orthoCamera.quaternion);
      const back = new THREE.Vector3(0, 0, 1).applyQuaternion(this.perspCamera.quaternion);
      const curDepth = depthOf(this.perspCamera, this.nav.target);
      this.perspCamera.position.addScaledVector(back, this.nav.orthoDistance - curDepth);
      this.perspCamera.updateMatrixWorld();
    }
    this.activeProjection = mode;
    this.camera.add(this.keyLight);
    this.lineDiagram.setCamera(this.camera);
    this.syncCameraFrustum();
    this.nav.updated();
  }

  /** Show the dark or light (report-ready white paper) viewport theme: the store's `theme` (VA1; `onState` calls it). */
  private showTheme(mode: ThemeMode): void {
    if (mode === this.activeTheme) return;
    this.activeTheme = mode;
    const t = themeTokens(mode);
    this.renderer.setClearColor(toHexNumber(t.bg0), 0);
    this.hemiLight.color.setHex(toHexNumber(t.skyLight));
    this.hemiLight.groundColor.setHex(toHexNumber(t.groundLight));
    this.hemiLight.intensity = mode === "light" ? 1.05 : 1.6;
    this.keyLight.color.setHex(toHexNumber(t.keyLight));
    this.keyLight.intensity = mode === "light" ? 0.95 : 1.4;
    this.halo.setTheme(mode);
    // ADR 0143 S1b: the traces, handles and caps take the theme's tokens.
    // The registered layers read the theme from SceneInputs when onScene syncs them, right after this.
    this.gizmos.setTheme(mode);
    this.marks.setTheme(mode);
    this.aemArrows.setTheme(mode);
    if (this.particleFrame) this.particles.show({ ...this.particleFrame, fit: false }, this.particleLook());
    if (this.aemFrame) {
      this.aem.show({ ...this.aemFrame, fit: false }, aemLookFor(mode));
      this.aemArrows.showFrame({ ...this.aemFrame, fit: false }, this.aem.bounds()?.radius ?? 1);
    }
    const s = this.store.get();
    if (this.geometryInfo) {
      this.setGeometry(this.geometryInfo);
      const onGeometry = s.phase.at?.kind === "geometry";
      this.geometryLayer.visible = geometryPairing(s).draw && (onGeometry || !s.mesh);
    }
    if (s.mesh) this.rebuild(s, s.mesh);
    this.notifyView();
  }

  /** VA1: apply a `setCamera` request (ADR 0128 D1; viewportCamera.ts). */
  private applyCamera(s: State, to: CameraRequest): void {
    // ADR 0143 S3: an asked-for camera wins over a building view's move in flight.
    this.buildingCamera.stop();
    this.cameraRequests.applyCamera(s, to);
  }

  /** What the camera requests read from the viewport, each read when it is used (viewportCamera.ts `CameraContext`). */
  private cameraContext(): CameraContext {
    const self = this;
    return {
      store: this.store,
      blobs: this.blobs,
      get nav() { return self.nav; },
      get geometryInfo() { return self.geometryInfo; },
      get full() { return self.full; },
      get drawn() { return self.drawn; },
      frame: (info, heading, focus) => this.frame(info, heading, focus),
      frameGeometry: (g, heading) => this.frameGeometry(g, heading),
      fitParticles: (heading) => this.fitParticles(heading),
      fitAem: (heading) => this.fitAem(heading),
      frameTo: (focus) => this.frameTo(focus),
      currentPose: () => this.currentPose(),
      animationFrame: (fn) => this.page.frame(fn),
    };
  }

  /**
   * ADR 0128 D4: the camera shown now, as the write-back above records it,
   * read at once. The render mode records a still's camera from the frame it
   * took; a hidden window's animation frames come about once a second, so it
   * does not wait for the write-back.
   */
  currentPose(): CameraPose {
    const m = this.store.get().mesh ?? this.geometryInfo ?? this.aem?.bounds() ?? null;
    // The target lies on the view axis at the pivot's depth, never closer than 1e-3 of the scene radius.
    return poseOf(this.camera, this.nav.target, 1e-3 * (m?.radius ?? 1), this.activeProjection, this.nav.orthoDistance);
  }

  /**
   * V4e2: the canvas's pointer listeners, the gizmo's first: listeners on one
   * target run in the order they were added, so a press the gizmo claims
   * (`stopImmediatePropagation`) never reaches the navigator, and a miss
   * reaches it untouched. A click on a gizmo goes to the same pick as a click
   * anywhere else (`selectAt`).
   */
  private hoverCleanup: (() => void) | null = null;
  /** ADR 0138 D5-D7: the click's ID image, the box or lasso and the hover mark (renderer/viewportPick.ts). */
  private readonly picker: ViewportPicker;
  /** VA1: the `setCamera` requests and the camera write-back (renderer/viewportCamera.ts). */
  private readonly cameraRequests: ViewportCamera;

  private wireInput(): { gizmo: GizmoInteractor; nav: Navigator } {
    const element = this.renderer.domElement;
    const self = this;
    const gizmo = new GizmoInteractor({
      // V4e3: a release ends the drag in the gizmo's own handler, and moves no plane; the caps are sliced right after it.
      element: releaseAware(element, () => this.frames.pass(() => this.syncLayers())),
      rayAt: (x, y) => {
        this.aim(x, y);
        const r = this.raycaster.ray;
        return { origin: r.origin.toArray(), direction: r.direction.toArray() };
      },
      hit: (x, y) => (this.gizmos.root.visible ? this.gizmos.hitAt(x, y, this.gizmoView()) : null),
      // ADR 0143 S1b: the hover shows a plane's handles (renderer/gizmo.ts pointerAt); a change asks for a frame.
      hover: (x, y) => {
        if (!this.gizmos.root.visible) return null;
        const h = this.gizmos.pointerAt(x, y, this.gizmoView());
        if (h.changed) this.requestRender();
        return h.hit;
      },
      leave: () => {
        this.gizmos.pointerLeave();
        this.requestRender();
      },
      dragging: (d) => {
        this.gizmos.setDrag(d);
        this.requestRender();
      },
      plane: (id) => this.store.get().clip.planes.find((p) => p.id === id),
      dispatch: (e) => this.store.dispatch(e),
      // HTML chrome over the canvas (the legend, a panel) wins the press.
      chromeAt: (x, y) => {
        const top = typeof document === "undefined" ? element : document.elementFromPoint(x, y);
        return top !== null && top !== element;
      },
      select: (x, y, mode) => this.selectAt(x, y, mode),
    });
    const nav = new Navigator({
      get camera(): ViewCamera {
        return self.camera;
      },
      element: this.renderer.domElement,
      keys: this.page.keys,
      bounds: () => {
        const m = this.store.get().mesh ?? this.geometryInfo ?? this.aem?.bounds() ?? null;
        return m ? { center: new THREE.Vector3(...m.center), radius: m.radius } : null;
      },
      hitAt: (x, y) => this.pointAt(x, y),
      rayAt: (x, y) => {
        this.aim(x, y);
        return this.raycaster.ray.clone();
      },
      select: (x, y, mode) => this.selectAt(x, y, mode),
      box: (ax, ay, bx, by, mode) => void this.boxAt(ax, ay, bx, by, mode),
      boxEnd: (ax, ay, bx, by, mode) => this.boxEnd(ax, ay, bx, by, mode),
      boxCancel: () => this.boxCancel(),
      setKind: (kind) => this.store.dispatch({ type: "setWorkspaceKind", kind: kind === "node" ? "nodes" : "elements" }),
      undoSelection: () => this.store.dispatch({ type: "undoSelection" }),
      redoSelection: () => this.store.dispatch({ type: "redoSelection" }),
      fit: () => {
        const s = this.store.get();
        // On the geometry phase (or with no mesh), F fits the geometry or standalone AEM/particles;
        // else the frame effect frames the selection, or the whole model.
        if (this.geometryInfo && (s.phase.at?.kind === "geometry" || !s.mesh)) this.frameGeometry(this.geometryInfo, nav.heading);
        else if (!s.mesh && this.aemFrame) this.fitAem(nav.heading);
        else if (!s.mesh && this.particleFrame) this.fitParticles(nav.heading);
        else this.store.dispatch({ type: "frameSelection" });
      },
      clearSelection: () => this.store.dispatch({ type: "clearSelection" }),
      toggleEdges: () => {
        const s = this.store.get();
        const hasSurfaces = Boolean(
          (s.mesh && (s.mesh.counts.faceCells > 0 || s.mesh.counts.solidCells > 0)) ||
            (s.aem?.status === "ready" && s.aem.stages.length > 0),
        );
        if (hasSurfaces && s.visibility.opacity > 0) {
          this.store.dispatch({ type: "setEdges", on: !s.visibility.edges });
        }
      },
      changed: () => {
        this.cameraRequests.moved();
        this.syncCameraFrustum();
        this.notifyView();
        this.lineDiagram.onCameraChange();
        this.requestRender();
      },
    });
    const onPointerMove = (ev: PointerEvent) => {
      if (ev.buttons !== 0 || this.gizmoInput?.dragging || this.sliding) {
        this.clearHoverTarget();
        return;
      }
      const top = typeof document === "undefined" ? element : document.elementFromPoint(ev.clientX, ev.clientY);
      if (top !== null && top !== element) {
        if (this.store.get().hover !== null) this.store.dispatch({ type: "hover", at: null });
        this.clearHoverTarget();
        return;
      }
      this.hoverAt(ev.clientX, ev.clientY);
      this.scheduleHoverTarget(ev.clientX, ev.clientY);
    };
    const onPointerLeave = () => {
      if (this.store.get().hover !== null) this.store.dispatch({ type: "hover", at: null });
      this.clearHoverTarget();
    };
    element.addEventListener("pointermove", onPointerMove);
    element.addEventListener("pointerleave", onPointerLeave);
    this.hoverCleanup = () => {
      element.removeEventListener("pointermove", onPointerMove);
      element.removeEventListener("pointerleave", onPointerLeave);
    };
    return { gizmo, nav };
  }

  /** Project a hover raycast at a client point when line diagrams are active and update `s.hover` (viewportPick.ts). */
  hoverAt(x: number, y: number): void {
    this.picker.hoverAt(x, y);
  }

  /**
   * A click at a client point (ADR 0138 D6), on the active kind: replace selects what it picks, add adds it, remove takes it out; a plain click on empty space clears that kind.
   * ADR 0134 Amendment 5: a click on a drawn particle picks it (Shift adds, Ctrl takes out); on empty space with no mesh it clears the picks.
   */
  private selectAt(x: number, y: number, mode: SelectMode = "replace"): void {
    const s = this.store.get();
    const particle = this.particleFrame ? particleUnder(this.particleFrame, this.camera, this.renderer.domElement, x, y) : null;
    if (particle !== null) return this.store.dispatch({ type: "pickParticles", ids: [particle], mode });
    if (!s.mesh && this.particleFrame) { if (mode === "replace" && s.particles?.status === "ready" && s.particles.picked.length > 0) this.store.dispatch({ type: "pickParticles", ids: [], mode: "replace" }); return; }
    if (s.selection.active === "node") {
      const tag = this.nodeAt(x, y);
      if (tag !== null) this.store.dispatch({ type: "selectNodes", tags: [tag], mode });
      else if (mode === "replace") this.store.dispatch({ type: "clearSelection", kind: "node" });
      return;
    }
    const pick = this.pickAt(x, y);
    if (!pick) {
      if (mode === "replace") this.store.dispatch({ type: "clearSelection", kind: "element" });
      return;
    }
    if (mode === "replace") return this.store.dispatch({ type: "select", pick });
    const on = selectedElementsOf(s).includes(pick.decl);
    if (mode === "add" && !on) this.store.dispatch({ type: "selectAdd", pick });
    else if (mode === "remove" && on) this.store.dispatch({ type: "selectDecls", decls: [pick.decl], remove: true });
  }

  /** ADR 0138 D7: the box from the press to the pointer, drawn over the canvas with the count it would take (viewportPick.ts). */
  boxAt(ax: number, ay: number, bx: number, by: number, mode: SelectMode): number[] | null {
    return this.picker.boxAt(ax, ay, bx, by, mode);
  }

  /** ADR 0138 D7: the box released: the active kind takes what it holds (viewportPick.ts). */
  boxEnd(ax: number, ay: number, bx: number, by: number, mode: SelectMode): void {
    this.picker.boxEnd(ax, ay, bx, by, mode);
  }

  /** The box or lasso dropped: its overlay, its path and its ID image go (viewportPick.ts). */
  boxCancel(): void {
    this.picker.boxCancel();
  }

  /** ADR 0138 D6: the target under a client point is marked and named, at most once a frame (viewportPick.ts). */
  private scheduleHoverTarget(x: number, y: number): void {
    this.picker.scheduleHoverTarget(x, y);
  }

  /** No target under the pointer: the mark and its name go (viewportPick.ts). */
  private clearHoverTarget(): void {
    this.picker.clearHoverTarget();
  }

  /** What the picker reads from the viewport, each read when it is used (viewportPick.ts `PickContext`). */
  private pickContext(): PickContext {
    const self = this;
    return {
      store: this.store,
      blobs: this.blobs,
      renderer: this.renderer,
      get camera() { return self.camera; },
      get theme() { return self.activeTheme; },
      get drawn() { return self.drawn; },
      get full() { return self.full; },
      get lines() { return self.lines; },
      get drawnLineMap() { return self.drawnLineMap; },
      get faces() { return self.surfaces.faces; },
      get frameFaces() { return self.frameFaces; },
      get frameTriMap() { return self.frameTriMap; },
      get planes() { return self.clip.planes; },
      primsOf: (info, element) => this.indexOf(info).prims.get(element),
      hitAt: (x, y) => this.hitAt(x, y),
      pickAt: (x, y) => this.pickAt(x, y),
      makeLines: (pos, col, width, colour) => this.makeLines(pos, col, width, colour),
      clear: (group) => this.clear(group),
      requestRender: () => this.requestRender(),
    };
  }

  /** Release the listeners, the observer, the subscription and the GPU objects. */
  dispose(): void {
    this.unsubscribe();
    this.stopResize();
    this.hoverCleanup?.();
    this.hoverCleanup = null;
    this.picker.dispose();
    this.nav.dispose();
    this.gizmoInput.dispose();
    this.gizmos.dispose();
    this.layers.dispose();
    this.buildingCamera.stop();
    this.marks.dispose();
    this.particles.dispose();
    this.aem.dispose();
    this.aemArrows.dispose();
    this.halo.dispose();
    this.clear(this.content);
    this.clear(this.geometryLayer);
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }

  /** ADR 0145 D1: SceneInputs for `s`, its unchanged fields kept (sceneInputs.ts). */
  private derive(s: State = this.store.get()): SceneInputs {
    return (this.x = nextSceneInputs(this.x ?? null, s, this.blobs, this.sources));
  }

  private onState(s: State, prev: State | null): void {
    this.derive(s);
    // The camera write-back (once a frame while the view moves) changes nothing the scene is built from: no pass.
    const scene = !onlyCameraChanged(s, prev);
    if (scene || s.theme !== this.activeTheme) {
      this.frames.pass(() => {
        // VA1: the theme first, so a mesh built below takes its colours.
        if (s.theme !== this.activeTheme) this.showTheme(s.theme);
        if (!scene) return;
        this.onScene(s, prev);
        // ADR 0143 S3: the cut's marks (an SVG, outside the digest), then its camera, after the scene it frames is built.
        this.marks.sync(s.clip.view, s.building, s.mesh ? this.sliderBox() : null);
        this.buildingCamera.sync(s, prev);
      });
    }
    // VA1: each new setCamera request once, after the scene it frames is built.
    const req = s.camera.request;
    if (req && req.seq !== prev?.camera.request?.seq) this.applyCamera(s, req.to);
  }

  private onScene(s: State, prev: State | null): void {
    // V4e1: the planes move in place (in the digest); `clip.beforeRender` puts them on every material before each frame.
    if (!prev || s.clip !== prev.clip) this.clip.sync(s.clip);
    this.syncGizmos(s, prev);
    this.onGeometry(s, prev);
    if (!prev || s.mesh !== prev.mesh) {
      // ADR 0134 D5 / ADR 0142 D5: a mesh beside standalone particles/AEM (or its close) changes the rail's width.
      if (this.particleFrame || this.aemFrame) this.syncCameraFrustum();
      this.setMesh(s.mesh);
      this.applyVisibility(s);
      this.applyDim(s);
      this.syncLayers(s);
      this.syncHalo(s, prev);
      return;
    }
    if (
      (s.visibility.colourBy !== prev.visibility.colourBy ||
        s.visibility.extrudeFrames !== prev.visibility.extrudeFrames ||
        s.visibility.showOffsets !== prev.visibility.showOffsets) &&
      s.mesh
    ) {
      this.rebuild(s, s.mesh);
    } else if (s.visibility !== prev.visibility || s.phase !== prev.phase || s.lineDiagram.on !== prev.lineDiagram.on || s.resultStep !== prev.resultStep) {
      this.applyVisibility(s);
    }
    if (s.visibility.colourBy === "contour") this.recolour();
    this.redeform(s);
    this.applyDim(s);
    this.syncLayers(s);
    this.syncHalo(s, prev);
  }

  /**
   * The halo rings what the highlight layer draws (frame-driven, ADR 0145 D4): it pulses when the selection changed
   * and something is highlighted, and lets its mask go when nothing is.
   */
  private syncHalo(s: State, prev: State | null): void {
    if (!this.highlight.shows) this.halo.release();
    else if (!prev || s.mesh !== prev.mesh || s.selection.decls !== prev.selection.decls || s.selection.nodes !== prev.selection.nodes) this.halo.pulse();
  }

  /** Where the beam stations for the Gauss markers come from (app.ts wires the effects). */
  setStationsSource(source: () => (StationPoints & { key: string }) | null): void {
    this.sources.stations = source;
    this.derive();
  }

  /** ADR 0134 D5: the particle layer's colours from the theme (the node markers' plain colour and rim). */
  private particleLook(): ParticleLook {
    const t = themeTokens(this.activeTheme);
    return { plain: toHexNumber(t.accent), rim: toHexNumber(t.bg0), grid: toHexNumber(t.muted), pick: toHexNumber(t.text) };
  }

  /**
   * ADR 0134 D5: the effects' particle frame (effects.ts, through `FrameTarget`), or
   * null to draw none. The first frame of a set with no mesh and no geometry frames
   * the camera on the particles.
   */
  showParticles(frame: ParticleFrame | null): void {
    this.frames.pass(() => {
      this.particleFrame = frame;
      this.particles.show(frame, this.particleLook());
      // Particles alone keep no width for the right rail (`panelWidth`): drawn or cleared, the frustum follows.
      this.syncCameraFrustum();
      if (frame?.fit) this.fitParticles(null);
    });
  }

  /**
   * Fit the camera to the particles drawn (the scene has nothing else to frame: `home`,
   * `fit`, a set's first frame); false when none is drawn. `fit` reads plan or
   * isometric from the z extent of `pos`: a 2-D stage lies at z = 0.
   */
  private fitParticles(heading: Heading | null): boolean {
    const f = this.particleFrame;
    if (!f) return false;
    const b = particleFitSphere(f);
    if (!b) return false;
    const z = f.ndm === 2 ? [0, 0] : [b.center[2] - b.radius, b.center[2] + b.radius];
    this.fit(b.center, b.radius, [new Float32Array([0, 0, z[0]!, 0, 0, z[1]!])], heading);
    return true;
  }

  /**
   * ADR 0142 D5: draw one AEM rigid-block / interface frame (effects.ts, through `FrameTarget`),
   * or null to clear. The first frame of a standalone AEM file fits the camera once.
   */
  showAem(frame: AemFrame | null): void {
    this.frames.pass(() => {
      this.aemFrame = frame;
      this.aem.show(frame, aemLookFor(this.activeTheme));
      this.aemArrows.showFrame(frame, this.aem.bounds()?.radius ?? 1);
      this.syncCameraFrustum();
      if (frame?.fit) this.fitAem(null);
    });
  }

  /** Fit the camera to the drawn AEM rigid blocks (plan view for 2-D, isometric for 3-D). */
  private fitAem(heading: Heading | null): boolean {
    const f = this.aemFrame;
    if (!f) return false;
    const b = this.aem.bounds();
    if (!b) return false;
    const z = f.ndm === 2 ? [0, 0] : [b.center[2] - b.radius, b.center[2] + b.radius];
    this.fit(b.center, b.radius * PARTICLE_FIT_MARGIN, [new Float32Array([0, 0, z[0]!, 0, 0, z[1]!])], heading);
    return true;
  }

  /** Where the 3-D line diagram's step data comes from (app.ts wires the effects). */
  setLineDiagramSource(source: () => { key: string; step: LadrunoLineStationStep } | null): void {
    this.sources.lineDiagram = source;
    this.resync(false);
  }

  /** A source the effects set changed: derive SceneInputs again and sync what reads them, as one pass. */
  private resync(recolour: boolean): void {
    this.frames.pass(() => {
      this.derive();
      if (recolour) this.recolour();
      this.syncLayers();
    });
  }

  /**
   * ADR 0145 D3: every registered layer follows the state and this viewport's SceneInputs (layers/registry.ts), each
   * only when something it declares it reads was replaced. A count a layer measured for its card is dispatched once
   * the pass is over. Its caller's pass asks for the frame (ADR 0145 D4).
   */
  private syncLayers(s: State = this.store.get()): void {
    const c: LayerContext = {
      blobs: this.blobs,
      dragging: this.gizmoInput.dragging || this.sliding,
      report: (e, due) => queueMicrotask(() => (!due || due(this.store.get())) && this.store.dispatch(e)),
    };
    this.layers.sync(s, this.x, c);
  }

  /**
   * V4e2: the gizmos follow the planes, the eyes and the footer toggle, over
   * the reference (undeformed) box the slider maps; hidden with no mesh and on
   * the geometry phase.
   */
  private syncGizmos(s: State, prev: State | null): void {
    const show = s.mesh !== null && s.phase.at?.kind !== "geometry";
    this.gizmos.root.visible = show;
    if (!prev || s.clip !== prev.clip || s.mesh !== prev.mesh) this.gizmos.sync(s.clip, this.sliderBox());
    // ADR 0143 S1b: a held panel slider fills the plane it moves, as a drag does.
    if (this.sliding && prev && s.clip !== prev.clip) {
      const moved = s.clip.planes.find((p) => prev.clip.planes.find((q) => q.id === p.id)?.offset !== p.offset);
      if (moved) this.gizmos.setSlide(moved.id);
    }
  }

  /** V4e3: a panel offset slider is held (true) or released (app.ts wires the planes panel). */
  setSliding(on: boolean): void {
    if (this.sliding === on) return;
    this.sliding = on;
    // V4e3: the caps hide while a plane is held and are sliced again once it is released; the handles' fill goes with it.
    this.frames.pass(() => {
      if (!on) this.gizmos.setSlide(null);
      this.syncLayers();
    });
  }

  /** V4d: where the deformed shape's displacement comes from (app.ts wires the effects). */
  setDisplacementSource(source: () => DisplacementData | null): void {
    this.sources.displacement = source;
    this.frames.pass(() => {
      const s = this.store.get();
      this.derive(s);
      this.redeform(s);
      this.syncLayers(s);
    });
  }

  /**
   * Move the drawn vertices when what the deformed shape shows changed (a
   * step, a scale, a re-read, the toggle): every primitive's positions are
   * recomputed once, then written in place into the drawn lines, frames and
   * offsets (no rebuild). The faces, their edges, the selection highlight,
   * the reference ghost and the missing-displacement markers are layers that
   * read the positions (renderer/surfaces.ts, highlight.ts, ghost.ts).
   */
  private redeform(s: State): void {
    const info = s.mesh;
    if (!info || !this.drawn) return;
    const next = this.x.positions!;
    if (next !== this.full) {
      this.full = next;
      const lineSrc = s.visibility.showOffsets && next.clearLine ? next.clearLine : next.line;
      const drawnLines = { lineMap: this.drawnLineMap ?? this.drawn.lineMap, triMap: this.drawn.triMap };
      writePositions(null, this.lines, { line: lineSrc, tri: next.tri, edge: next.edge }, drawnLines);
      if (this.frameFaces && this.frameTriMap && next.frameTri) {
        const a = this.frameFaces.geometry.getAttribute("position") as THREE.BufferAttribute;
        gatherInto(next.frameTri, this.frameTriMap, 9, a.array as Float32Array);
        a.needsUpdate = true;
        this.frameFaces.geometry.computeVertexNormals();
        this.frameFaces.geometry.computeBoundingBox();
        this.frameFaces.geometry.computeBoundingSphere();
      }
      if (this.frameEdges && this.frameEdgeMap && next.frameEdge) {
        const a = this.frameEdges.geometry.getAttribute("position") as THREE.BufferAttribute;
        gatherInto(next.frameEdge, this.frameEdgeMap, 6, a.array as Float32Array);
        a.needsUpdate = true;
        this.frameEdges.geometry.computeBoundingSphere();
      }
      if (this.offsetLines && this.offsetLineMap && next.offsetLine) {
        const a = this.offsetLines.geometry.getAttribute("instanceStart") as THREE.InterleavedBufferAttribute;
        gatherInto(next.offsetLine, this.offsetLineMap, 6, a.data.array as Float32Array);
        a.data.needsUpdate = true;
        this.offsetLines.geometry.computeBoundingBox();
        this.offsetLines.geometry.computeBoundingSphere();
      }
      if (this.offsetJoints && this.offsetJointMap && next.offsetJoint) {
        const a = this.offsetJoints.geometry.getAttribute("position") as THREE.BufferAttribute;
        gatherInto(next.offsetJoint, this.offsetJointMap, 3, a.array as Float32Array);
        a.needsUpdate = true;
        this.offsetJoints.geometry.computeBoundingSphere();
      }
    }
  }

  /** V4c1: where the contour's step data comes from (app.ts wires the effects). */
  setStepSource(source: () => StepValues | null): void {
    this.sources.step = source;
    this.resync(true);
  }

  /** VU7b-2, VU16, VU10: where the column contours' values come from (app.ts wires the feeds). */
  setColumnSources(sources: ColumnSources): void {
    Object.assign(this.sources, sources);
    this.resync(true);
  }

  /**
   * Map per-segment start/end contour ramp coordinates (`lineU` on `drawnLineMap`, 2 per segment) onto the
   * extruded prism triangles (`frameTriMap`, 3 per triangle): the fill samples the colormap per fragment (VF-a).
   */
  private frameTriContourU(info: MeshInfo, drawnLineMap: Int32Array, lineU: Float32Array, frameTriMap: Int32Array): Float32Array {
    const fe = info.frameExtrusion!;
    const nSegs = info.linePositions.shape[0]!;
    const segToDrawn = new Int32Array(nSegs).fill(-1);
    drawnLineMap.forEach((seg, d) => {
      segToDrawn[seg] = d;
    });
    const lineNodes = this.blobs.get(info.vertexNodes.line) as Float64Array;
    const triSegs = this.blobs.i32(fe.triSegments);
    const triNodes = this.blobs.get(fe.triNodes) as Float64Array;
    // A triangle of a segment that is not drawn stays no data (frameTriMap holds only drawn segments' triangles).
    const out = new Float32Array(frameTriMap.length * 3).fill(NO_DATA_U);
    for (let dTri = 0; dTri < frameTriMap.length; dTri++) {
      const t = frameTriMap[dTri]!;
      const seg = triSegs[t]!;
      const d = segToDrawn[seg]!;
      if (d < 0) continue;
      const nodeI = lineNodes[2 * seg]!;
      for (let v = 0; v < 3; v++) out[3 * dTri + v] = lineU[2 * d + (triNodes[3 * t + v] === nodeI ? 0 : 1)]!;
    }
    return out;
  }

  /** The drawn segments' (start, end) ramp coordinates (`lineU`) on the plain lines only (`subLineMap`: no extruded ones). */
  private subsetLineU(info: MeshInfo, drawnLineMap: Int32Array, subLineMap: Int32Array, lineU: Float32Array): Float32Array {
    if (subLineMap.length === drawnLineMap.length) return lineU;
    const nSegs = info.linePositions.shape[0]!;
    const segToDrawn = new Int32Array(nSegs).fill(-1);
    drawnLineMap.forEach((seg, d) => {
      segToDrawn[seg] = d;
    });
    const out = new Float32Array(subLineMap.length * 2).fill(NO_DATA_U);
    for (let i = 0; i < subLineMap.length; i++) {
      const d = segToDrawn[subLineMap[i]!]!;
      if (d >= 0) out.set(lineU.subarray(2 * d, 2 * d + 2), 2 * i);
    }
    return out;
  }

  /**
   * The contour's colours (SceneInputs.shades) on the lines and the extruded frames, in place, when they were replaced
   * (a scrub: no rebuild). The faces and their slab take theirs in the surfaces layer.
   */
  private recolour(): void {
    const info = this.store.get().mesh, shades = this.x.shades;
    if (!info || !this.drawn || !shades || shades === this.shadesApplied || shades.drawn !== this.drawn) return;
    const c = shades.colours;
    if (this.frameFaces && this.frameTriMap) setRamp(this.frameFaces, this.frameTriContourU(info, this.drawn.lineMap, c.lineU, this.frameTriMap), c);
    // #3195: the plain lines too, from (start, end) ramp coordinates per segment.
    if (this.lines) setLineRamp(this.lines, this.subsetLineU(info, this.drawn.lineMap, this.drawnLineMap ?? this.drawn.lineMap, c.lineU), c.cmap);
    this.shadesApplied = shades;
  }

  /**
   * The geometry layer (V2f): rebuilt when the geometry changes; shown when
   * it may be drawn (it pairs with the model, or there is no model) and the
   * phase is geometry or there is no mesh. The mesh and its selection are
   * hidden on the geometry phase.
   */
  private onGeometry(s: State, prev: State | null): void {
    if (!prev || s.geometry !== prev.geometry) this.setGeometry(s.geometry);
    const onGeometry = s.phase.at?.kind === "geometry";
    const show = this.geometryInfo !== null && geometryPairing(s).draw && (onGeometry || !s.mesh);
    const wasShown = this.geometryLayer.visible && this.geometryLayer.children.length > 0;
    this.geometryLayer.visible = show;
    this.content.visible = !onGeometry;
    // A geometry opened alone is framed when it first shows.
    if (show && !wasShown && !s.mesh && this.geometryInfo) this.frameGeometry(this.geometryInfo);
    if (!prev || s.geometry !== prev.geometry || s.phase !== prev.phase || s.artifacts !== prev.artifacts) this.notifyView();
  }

  private setGeometry(g: GeometryInfo | null): void {
    this.clear(this.geometryLayer);
    this.geometryLayer.visible = false;
    this.geometryInfo = g;
    // ADR 0134 D5 / ADR 0142 D5: a geometry beside standalone particles/AEM (or its close) changes the rail's width.
    if (this.particleFrame || this.aemFrame) this.syncCameraFrustum();
    if (!g) return;
    const t = themeTokens(this.activeTheme);
    const curves = this.blobs.f32(g.curvePositions);
    if (curves.length) {
      const cg = new THREE.BufferGeometry();
      cg.setAttribute("position", new THREE.BufferAttribute(curves, 3));
      this.geometryLayer.add(new THREE.LineSegments(cg, new THREE.LineBasicMaterial({ color: toHexNumber(t.geometryCurve) })));
    }
    const tris = this.blobs.f32(g.surfacePositions);
    if (tris.length) {
      const sg = new THREE.BufferGeometry();
      sg.setAttribute("position", new THREE.BufferAttribute(tris, 3));
      sg.computeVertexNormals();
      const m = new THREE.MeshStandardMaterial({
        color: toHexNumber(t.geometrySurface), side: THREE.DoubleSide, flatShading: true, transparent: true, opacity: 0.35, depthWrite: false,
        polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1,
      });
      this.geometryLayer.add(new THREE.Mesh(sg, m));
    }
    const pts = this.blobs.f32(g.pointPositions);
    if (pts.length) {
      const pg = new THREE.BufferGeometry();
      pg.setAttribute("position", new THREE.BufferAttribute(pts, 3));
      this.geometryLayer.add(new THREE.Points(pg, new THREE.PointsMaterial({ color: toHexNumber(t.geometryPoint), size: 5, sizeAttenuation: false })));
    }
  }

  /** Collapse or expand the right rail, updating the camera frustum offset immediately. */
  setRailCollapsed(collapsed: boolean): void {
    if (this.railCollapsed === collapsed) return;
    this.railCollapsed = collapsed;
    this.syncCameraFrustum();
    this.requestRender();
  }

  /** Width kept clear for the right rail (inspector, sources): the model is framed left of it. */
  private panelWidth(): number {
    const alone = (this.particleFrame !== null || this.aemFrame !== null) && !this.store.get().mesh && !this.geometryInfo;
    return railKeptPx(this.host.clientWidth || 1, this.railCollapsed, alone);
  }

  private syncCameraFrustum(): void {
    const w = this.host.clientWidth || 1, h = this.host.clientHeight || 1;
    // A virtual frame P px wider, viewed from x = P: its centre lands at (w - P) / 2.
    const p = this.panelWidth();
    this.perspCamera.aspect = (w + p) / h;
    this.perspCamera.setViewOffset(w + p, h, p, 0, w, h);
    this.perspCamera.updateProjectionMatrix();
    if (this.nav) syncOrthoFrustum(this.orthoCamera, this.nav.orthoDistance, w + p, h, p, w, h, this.perspCamera.fov);
  }

  private resize(): void {
    const w = this.host.clientWidth || 1, h = this.host.clientHeight || 1;
    this.renderer.setSize(w, h);
    this.syncCameraFrustum();
    for (const m of this.lineMaterials) m.resolution.set(w, h);
    this.caps.setSize(w, h);
    this.highlight.setSize(w, h);
    this.halo.resize(w, h, this.renderer.getPixelRatio());
    this.requestRender();
  }

  private makeLines(pos: Float32Array, col: Float32Array | null, width: number, colour?: number): LineSegments2 {
    const g = new LineSegmentsGeometry();
    g.setPositions(pos);
    if (col) g.setColors(col);
    const m = new LineMaterial({
      linewidth: width,
      vertexColors: col !== null,
      color: colour ?? toHexNumber(themeTokens(this.activeTheme).keyLight),
      worldUnits: false,
    });
    m.resolution.set(this.host.clientWidth || 1, this.host.clientHeight || 1);
    this.lineMaterials.push(m);
    return new LineSegments2(g, m);
  }

  private clear(group: THREE.Group): void {
    group.traverse((o) => {
      const any = o as THREE.Mesh;
      any.geometry?.dispose();
      const mat = any.material as THREE.Material | THREE.Material[] | undefined;
      if (Array.isArray(mat)) mat.forEach((m) => m.dispose());
      else mat?.dispose();
    });
    group.clear();
  }

  /** The viewport's own index of a mesh, built once per MeshInfo. */
  private indexOf(info: MeshInfo): MeshIndex {
    if (this.index && this.index.info === info) return this.index;
    const byPath = new Map<DeclPath, number>();
    info.elements.forEach((p, i) => byPath.set(p, i));
    const prims = new Map<number, Prims>();
    const at = (e: number): Prims => prims.get(e) ?? prims.set(e, { lines: [], tris: [] }).get(e)!;
    this.blobs.i32(info.lineElement).forEach((e, i) => at(e).lines.push(i));
    this.blobs.i32(info.triElement).forEach((e, i) => at(e).tris.push(i));
    this.index = { info, byPath, prims };
    return this.index;
  }

  private setMesh(info: MeshInfo | null): void {
    this.clearHoverTarget();
    this.clear(this.content);
    this.lineMaterials = [];
    this.lines = null;
    this.drawnLineMap = null;
    this.frameFaces = null;
    this.frameEdges = null;
    this.frameTriMap = null;
    this.frameEdgeMap = null;
    this.offsetLines = null;
    this.offsetLineMap = null;
    this.offsetJoints = null;
    this.offsetJointMap = null;
    this.drawn = null;
    this.index = null;
    this.full = null;
    this.shadesApplied = null;
    this.notifyView();
    if (!info) return;
    this.indexOf(info);
    const s = this.store.get();
    this.rebuild(s, info);
    // VA1: a new model opens framed; a re-read keeps the camera the store holds (and the view with it).
    if (s.camera.pose === null) this.frame(info);
    else this.nav.updated();
  }

  /** (Re)build the content group (the lines, the extruded frames, the offsets) for the current drawn set. */
  private rebuild(s: State, info: MeshInfo): void {
    this.clear(this.content);
    this.lineMaterials = [];
    this.lines = null;
    this.drawnLineMap = null;
    this.frameFaces = null;
    this.frameEdges = null;
    this.frameTriMap = null;
    this.frameEdgeMap = null;
    this.offsetLines = null;
    this.offsetLineMap = null;
    this.offsetJoints = null;
    this.offsetJointMap = null;
    const drawn = this.x.drawn!;
    this.drawn = drawn;
    // V4c1: a contour colours from the step on screen (no data until its data is here: SceneInputs.shades). VF-a: the
    // frames sample the colormap per fragment from per-vertex ramp coordinates (a `uv` attribute and the colormap
    // texture as `map`); the group and role colours stay vertex colours.
    const shades = s.visibility.colourBy === "contour" ? this.x.shades : null;
    this.shadesApplied = shades;
    const cc = shades?.colours ?? null;
    const source = cc ? { legend: [], line: new Int32Array(0), tri: new Int32Array(0) } : colourSource(s, info, this.blobs);
    const edge = edgeColour(s.visibility.colourBy, this.activeTheme);
    // V4d: the positions drawn are the deformed ones when the deformed shape
    // shows (copied out: writePositions later moves them in place, so they
    // never alias a mesh blob). The maps are the reference ghost's too (deform.ts `drawnMaps`).
    const full = this.x.positions!;
    this.full = full;
    const maps = drawnMaps(info, this.blobs, drawn, s.visibility.extrudeFrames);

    const fe = info.frameExtrusion;
    const visibleSegSet = new Set<number>(drawn.lineMap);
    const drawnLineMap = maps.lineMap;
    this.drawnLineMap = drawnLineMap;

    if (fe && maps.frameTriMap && full.frameTri && full.frameEdge) {
      const frameTriMap = maps.frameTriMap;
      this.frameTriMap = frameTriMap;
      const fTri = gatherInto(full.frameTri, frameTriMap, 9);
      if (fTri.length) {
        const fg = new THREE.BufferGeometry();
        fg.setAttribute("position", new THREE.BufferAttribute(fTri, 3));
        if (cc) {
          fg.setAttribute("uv", new THREE.BufferAttribute(rampUv(this.frameTriContourU(info, drawn.lineMap, cc.lineU, frameTriMap)), 2));
        } else if (s.visibility.colourBy === "role") {
          const r = roleColouring(s)!;
          const roleTri = Int32Array.from(this.blobs.i32(fe.triElement), (e) => r.byElement[e]!);
          fg.setAttribute("color", new THREE.BufferAttribute(colours(r.legend, roleTri, frameTriMap, 3, this.activeTheme), 3));
        } else {
          fg.setAttribute("color", new THREE.BufferAttribute(colours(source.legend, this.blobs.i32(fe.triGroup), frameTriMap, 3, this.activeTheme), 3));
        }
        fg.computeVertexNormals();
        const fm = new THREE.MeshStandardMaterial({
          vertexColors: !cc,
          map: cc ? colormapTexture(cc.cmap) : null,
          side: THREE.DoubleSide,
          flatShading: true,
          roughness: 0.72,
          metalness: 0.05,
          polygonOffset: true,
          polygonOffsetFactor: 1,
          polygonOffsetUnits: 1,
        });
        this.frameFaces = new THREE.Mesh(fg, fm);
        this.content.add(this.frameFaces);

        const frameEdgeMap = maps.frameEdgeMap!;
        this.frameEdgeMap = frameEdgeMap;
        const fEdge = gatherInto(full.frameEdge, frameEdgeMap, 6);
        if (fEdge.length) {
          const feg = new THREE.BufferGeometry();
          feg.setAttribute("position", new THREE.BufferAttribute(fEdge, 3));
          const fem = new THREE.LineBasicMaterial({ color: edge, transparent: true, opacity: edgeOpacity(this.activeTheme) });
          this.frameEdges = new THREE.LineSegments(feg, fem);
          this.content.add(this.frameEdges);
        }
      }
    }

    const lineSrc = s.visibility.showOffsets && full.clearLine ? full.clearLine : full.line;
    const line = gatherInto(lineSrc, drawnLineMap, 6);
    if (line.length) {
      this.lines = this.makeLines(line, cc ? null : colours(source.legend, source.line, drawnLineMap, 2, this.activeTheme), 3);
      if (cc) setLineRamp(this.lines, this.subsetLineU(info, drawn.lineMap, drawnLineMap, cc.lineU), cc.cmap);
      this.content.add(this.lines);
    }

    if (fe && s.visibility.showOffsets) {
      const offsetColour = toHexNumber(themeTokens(this.activeTheme).warn);
      if (full.offsetLine) {
        const offLineSegs = this.blobs.i32(fe.offsetLineSegments);
        const offLineIdx: number[] = [];
        for (let i = 0; i < offLineSegs.length; i++) {
          if (visibleSegSet.has(offLineSegs[i]!)) offLineIdx.push(i);
        }
        const offsetLineMap = Int32Array.from(offLineIdx);
        this.offsetLineMap = offsetLineMap;
        const oLine = gatherInto(full.offsetLine, offsetLineMap, 6);
        if (oLine.length) {
          this.offsetLines = this.makeLines(oLine, null, 4, offsetColour);
          this.content.add(this.offsetLines);
        }
      }
      if (full.offsetJoint) {
        const offJointSegs = this.blobs.i32(fe.offsetJointSegments);
        const offJointIdx: number[] = [];
        for (let i = 0; i < offJointSegs.length; i++) {
          if (visibleSegSet.has(offJointSegs[i]!)) offJointIdx.push(i);
        }
        const offsetJointMap = Int32Array.from(offJointIdx);
        this.offsetJointMap = offsetJointMap;
        const oJoint = gatherInto(full.offsetJoint, offsetJointMap, 3);
        if (oJoint.length) {
          const jg = new THREE.BufferGeometry();
          jg.setAttribute("position", new THREE.BufferAttribute(oJoint, 3));
          const jm = new THREE.PointsMaterial({ color: offsetColour, size: 6, sizeAttenuation: false });
          this.offsetJoints = new THREE.Points(jg, jm);
          this.content.add(this.offsetJoints);
        }
      }
    }

    this.applyVisibility(s, false);
    this.applyDim(s);
  }

  /** Edges on or off, opacity, and the hidden set (a rebuild when it changed). */
  private applyVisibility(s: State, rebuild = true): void {
    const info = s.mesh;
    if (!info || !this.drawn) return;
    if (rebuild) {
      // SceneInputs.drawn is kept (the same object) while the drawn primitives are the same ones, element by element.
      if (this.x.drawn !== this.drawn) {
        this.rebuild(s, info);
        return;
      }
    }
    if (this.frameEdges) this.frameEdges.visible = edgesShown(s.visibility.edges, this.full, s.visibility.opacity);
    if (this.frameFaces) {
      const baseOpacity = s.visibility.opacity;
      const effOpacity = s.lineDiagram?.on ? Math.min(baseOpacity, 0.25) : baseOpacity;
      this.frameFaces.visible = effOpacity > 0;
      setOpacity(this.frameFaces.material as THREE.MeshStandardMaterial, effOpacity);
    }
  }

  /** Dim or restore the lines, the extruded frames and the offsets with the selection (meshColours.ts `selectionDims`). */
  private applyDim(s: State): void {
    const on = selectionDims(s), k = on ? DIM : 1;
    if (this.frameFaces) (this.frameFaces.material as THREE.MeshStandardMaterial).color.setScalar(k);
    if (this.lines) (this.lines.material as LineMaterial).color.setScalar(k);
    if (this.offsetLines) (this.offsetLines.material as LineMaterial).color.setScalar(k);
    if (this.offsetJoints) (this.offsetJoints.material as THREE.PointsMaterial).color.setScalar(k);
    if (this.frameEdges) (this.frameEdges.material as THREE.LineBasicMaterial).opacity = on ? DIM_EDGE_OPACITY : edgeOpacity(this.activeTheme);
  }

  /**
   * Fit the camera to the model, or to `focus` (the selection's bounds) when
   * given. With no heading (on load): plan view for a planar model, else
   * isometric. `F` passes the current heading, so only the distance and the
   * target change.
   */
  frame(info: MeshInfo, heading: Heading | null = null, focus: Focus | null = null): void {
    const tri = this.blobs.f32(info.triPositions);
    this.fit((focus ?? info).center, (focus ?? info).radius, [tri, this.blobs.f32(info.linePositions)], heading);
  }

  /** Fit the camera to the geometry sibling, the same way (V2f). */
  frameGeometry(g: GeometryInfo, heading: Heading | null = null): void {
    const tri = this.blobs.f32(g.surfacePositions);
    this.fit(g.center, g.radius, [tri.length ? tri : this.blobs.f32(g.curvePositions)], heading);
  }

  /** Fit a bounding sphere; with no heading, plan view when `pos` is planar, else isometric. */
  private fit(center: readonly [number, number, number], r: number, pos: readonly Float32Array[], heading: Heading | null): void {
    const c = new THREE.Vector3(...center);
    if (!heading) {
      let z0 = Infinity, z1 = -Infinity;
      for (const p of pos) {
        for (let i = 2; i < p.length; i += 3) {
          z0 = Math.min(z0, p[i]!);
          z1 = Math.max(z1, p[i]!);
        }
      }
      const planar = z1 - z0 <= 1e-6 * r;
      // Plan: looking down -Z with +Y up the screen. Isometric: from (1, -1.3, 0.9), the `iso` named view.
      heading = planar ? { yaw: 0, tilt: 0 } : VIEW_HEADINGS.iso;
    }
    this.nav.setHeading(heading);
    // Fit the bounding sphere in the free area, vertically and horizontally.
    const dist = fitDistance(r, this.perspCamera.fov, (this.host.clientWidth || 1) - this.panelWidth(), this.host.clientHeight || 1);
    this.nav.orthoDistance = dist;
    const back = new THREE.Vector3(0, 0, 1).applyQuaternion(this.camera.quaternion);
    this.camera.position.copy(c).addScaledVector(back, dist);
    this.nav.target.copy(c);
    this.nav.updated();
  }

  /** Aim the raycaster through a client-space point. */
  private aim(clientX: number, clientY: number): void {
    const rect = this.renderer.domElement.getBoundingClientRect();
    const ndc = new THREE.Vector2(
      ((clientX - rect.left) / rect.width) * 2 - 1,
      -((clientY - rect.top) / rect.height) * 2 + 1,
    );
    this.raycaster.setFromCamera(ndc, this.camera);
  }

  /** The nearest drawn mesh point under a client-space point, or null on a miss. */
  pointAt(clientX: number, clientY: number): THREE.Vector3 | null {
    const targets: THREE.Object3D[] = [];
    if (this.lines && this.lines.visible) targets.push(this.lines);
    const faces = this.surfaces.faces;
    if (faces && faces.visible) targets.push(faces);
    if (this.frameFaces && this.frameFaces.visible) targets.push(this.frameFaces);
    if (!targets.length) return null;
    this.aim(clientX, clientY);
    return nearestHit(this.raycaster, targets);
  }

  /** The frame effect's target: frame `focus` (the selection's bounds), or the whole model, keeping the heading. */
  frameTo(focus: Focus | null): void {
    const s = this.store.get();
    const info = s.mesh;
    if (!info) return;
    // V4d: frame what is drawn: the selection where it is drawn, or the whole (deformed) model (renderer/deform.ts `frameFocus`).
    const idx = this.indexOf(info);
    const selected = selectedElementsOf(s).flatMap((d) => {
      const e = idx.byPath.get(d);
      const p = e === undefined ? undefined : idx.prims.get(e);
      return p ? [p] : [];
    });
    this.frame(info, this.nav.heading, frameFocus(this.full, info, this.blobs, this.drawn, selected, focus));
  }

  /** The element under a client-space point, or null. Lines win over faces. */
  pickAt(clientX: number, clientY: number): Pick | null {
    const hit = this.hitAt(clientX, clientY);
    if (!hit) return null;
    const decl = this.store.get().mesh!.elements[hit.element];
    if (decl === undefined) throw new Error(`viewport: element index ${hit.element} is not in the mesh`);
    return this.pickOf(decl, [hit.point.x, hit.point.y, hit.point.z]);
  }

  /** ADR 0138 D5: the element a click at a client point takes, from the ID image (viewportPick.ts). */
  private idAt(clientX: number, clientY: number): { element: number; x: number; y: number } | null {
    return this.picker.idAt(clientX, clientY);
  }

  /** The drawn primitive under a client-space point: the element from the ID image (`idAt`), where the ray meets it (`hitElement`); or null. */
  private hitAt(clientX: number, clientY: number): Hit | null {
    const info = this.store.get().mesh;
    const drawn = this.drawn;
    if (!info || !drawn) return null;
    const at = this.idAt(clientX, clientY);
    if (!at) return null;
    const lineElement = this.blobs.i32(info.lineElement), triElement = this.blobs.i32(info.triElement);
    const drawnForPick = { lineMap: this.drawnLineMap ?? drawn.lineMap, triMap: drawn.triMap };
    const frameTriElement = info.frameExtrusion ? this.blobs.i32(info.frameExtrusion.triElement) : null;
    this.aim(at.x, at.y);
    // The objects hold the drawn positions (deformed when the deformed shape shows, V4d).
    // V4e1: a hit the section planes cut away is a miss (C-PICK).
    return hitElement(
      this.raycaster,
      this.lines,
      this.surfaces.faces,
      drawnForPick,
      info.elements,
      lineElement,
      triElement,
      info.radius,
      (p) => this.clip.clipped(p, 1e-6 * info.radius),
      this.frameFaces,
      this.frameTriMap,
      frameTriElement,
      at.element,
    );
  }

  /** ADR 0138 D2: the node a click at a client-space point picks (viewportPick.ts). */
  nodeAt(clientX: number, clientY: number): number | null {
    return this.picker.nodeAt(clientX, clientY);
  }

  /**
   * The pick of a declaration: the hit point and, for a cell, its node tags
   * read from the block's connectivity blob (the state holds the range, not
   * a copy per element).
   */
  pickOf(decl: DeclPath, at: readonly [number, number, number] | null): Pick {
    const s = this.store.get();
    const cell = s.decls[decl]?.element?.cell;
    if (!cell) return { decl, at, nodes: null };
    const block = s.blocks[cell.block];
    if (!block) throw new Error(`viewport: ${decl} names block ${cell.block}, which the state does not hold`);
    const conn = this.blobs.get(block.connectivity);
    return { decl, at, nodes: Array.from(conn.subarray(cell.row * block.npe, (cell.row + 1) * block.npe)) };
  }

  /** Client-space point at the middle of a declaration's first drawn primitive. */
  screenPointOf(decl: DeclPath): { x: number; y: number } | null {
    const s = this.store.get();
    const info = s.mesh;
    if (!info) return null;
    const idx = this.indexOf(info);
    const e = idx.byPath.get(decl);
    const prims = e === undefined ? undefined : idx.prims.get(e);
    if (!prims) return null;
    const p = new THREE.Vector3();
    const pos = drawnPositions(this.full, info, this.blobs);
    const linePos = s.visibility.showOffsets && pos.clearLine ? pos.clearLine : pos.line;
    if (prims.lines.length) {
      const a = linePos, li = prims.lines[0]!;
      p.set((a[6 * li]! + a[6 * li + 3]!) / 2, (a[6 * li + 1]! + a[6 * li + 4]!) / 2, (a[6 * li + 2]! + a[6 * li + 5]!) / 2);
    } else if (prims.tris.length) {
      const a = pos.tri, ti = prims.tris[0]!;
      p.set(
        (a[9 * ti]! + a[9 * ti + 3]! + a[9 * ti + 6]!) / 3,
        (a[9 * ti + 1]! + a[9 * ti + 4]! + a[9 * ti + 7]!) / 3,
        (a[9 * ti + 2]! + a[9 * ti + 5]! + a[9 * ti + 8]!) / 3,
      );
    } else return null;
    p.project(this.camera);
    const rect = this.renderer.domElement.getBoundingClientRect();
    return { x: rect.left + ((p.x + 1) / 2) * rect.width, y: rect.top + ((1 - p.y) / 2) * rect.height };
  }

  requestRender(): void {
    this.frames.external(); // D4, defensive (no viewport test): a frame not the scheduler's own drew an undigested scene
    if (this.pending || this.continuous) return;
    this.pending = true;
    this.page.frame(() => {
      this.pending = false;
      this.renderNow();
    });
  }

  renderNow(): void {
    const t = performance.now();
    this.lineDiagram?.flushCameraChange();
    this.clip.beforeRender(this.scene);
    // ADR 0143 S1b: the traces sized and the handles laid out for this camera, then drawn over the frame.
    const view = this.gizmoView();
    const fading = this.gizmos.frame(view, typeof document === "undefined" ? null : freeRectOf(view.width, view.height, chromeRects(document, view)));
    this.renderer.render(this.scene, this.camera);
    this.frames.drawn();
    if (this.highlight.shows) this.halo.render(this.scene, this.camera);
    this.gizmos.renderHud(this.renderer);
    // ADR 0143 S3: the building cut's mark for this camera (hidden while the view is looked at along its axis).
    this.marks.frame(this.camera, view.width, view.height);
    this.lastRenderMs = performance.now() - t;
    if (this.halo.pulsing || fading) this.requestRender();
  }

  /** ADR 0143 S1b: the camera and the canvas (CSS px, client offset) the handles are laid out for. */
  gizmoView(): GizmoView {
    const r = this.renderer.domElement.getBoundingClientRect();
    return { camera: this.camera, width: r.width, height: r.height, left: r.left, top: r.top };
  }

  /** V4e1: the box the offset slider maps, the reference (undeformed) mesh (renderer/clip.ts sliderBox); null with no mesh. */
  sliderBox(): Box | null {
    const info = this.store.get().mesh;
    return info ? sliderBox(this.full, info, this.blobs) : null;
  }

  /** V4e1: the unit direction the camera looks along (a plane with this normal keeps what lies beyond it). */
  viewNormal(): [number, number, number] {
    const d = this.camera.getWorldDirection(new THREE.Vector3());
    return [d.x, d.y, d.z];
  }

  /** V4e3: how many cut-face caps are drawn (and shown). */
  get capCount(): number {
    return this.caps.count;
  }

  /** V4e3: the caps show what the state asks for now (measure and capture wait on it). */
  capsSettled(): boolean {
    return this.caps.settledFor(this.store.get(), this.x);
  }

  /** V4e2: how many plane gizmos are drawn (and shown). */
  get gizmoCount(): number {
    return this.gizmos.root.visible ? this.gizmos.count : 0;
  }

  /** V4e1: how many section planes cut now. */
  get clipCount(): number {
    return this.clip.count;
  }
}
