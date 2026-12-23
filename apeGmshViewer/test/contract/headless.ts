// A real `Viewport` in Node (ADR 0145 S1): the test host of the `ViewportHost`
// seam (src/renderer/viewportHost.ts), and the app's wiring of a viewport to
// the effects (src/renderer/app.ts), over the harness store of
// test/contour/harness.ts.
//
// - The renderer records its renders and never touches WebGL: a call to
//   anything else it does not have throws, naming the call, so a viewport path
//   that needs more of a renderer fails here instead of passing vacuously.
// - The selection halo draws nothing and never pulses.
// - Animation frames queue until the test flushes them (`frames.flush()`), so
//   a test sees whether a frame is pending after a change.
// - No DOM: the host element and the canvas are plain objects (the canvas an
//   `EventTarget`, so the navigator and the gizmo can listen on it).

import { Worker } from "node:worker_threads";
import * as THREE from "three";
import type { Halo, ViewportHost } from "../../src/renderer/viewportHost.ts";
import { Viewport } from "../../src/renderer/viewport.ts";
import { deformView } from "../../src/state/selectors.ts";
import type { Event, State } from "../../src/state/types.ts";
import { opened, tick, until, withThemeTarget } from "../contour/harness.ts";
import { snapshot, type SceneSnapshot } from "./sceneSnapshot.ts";

const WIDTH = 800, HEIGHT = 600;

/** The canvas the navigator and the gizmo listen on. */
class FakeCanvas extends EventTarget {
  readonly clientWidth = WIDTH;
  readonly clientHeight = HEIGHT;
  readonly width = WIDTH;
  readonly height = HEIGHT;
  readonly style: Record<string, string> = {};
  getBoundingClientRect() {
    return { left: 0, top: 0, right: WIDTH, bottom: HEIGHT, width: WIDTH, height: HEIGHT, x: 0, y: 0 };
  }
  setPointerCapture(): void {}
  hasPointerCapture(): boolean {
    return false;
  }
  releasePointerCapture(): void {}
  remove(): void {}
}

/** The renderer calls the viewport makes on a sync and a frame; `onRender` runs on every render (the main scene's and the gizmo HUD's). */
class RecordingRenderer {
  readonly domElement = new FakeCanvas();
  autoClear = true;
  localClippingEnabled = true;
  renders = 0;
  onRender: ((scene: THREE.Object3D) => void) | null = null;
  render(scene: THREE.Object3D): void {
    this.renders++;
    this.onRender?.(scene);
  }
  setClearColor(): void {}
  setSize(): void {}
  getPixelRatio(): number {
    return 1;
  }
  clearDepth(): void {}
  dispose(): void {}
}

/** A renderer that throws on any call `RecordingRenderer` does not have, naming it. */
function strict(r: RecordingRenderer): THREE.WebGLRenderer {
  return new Proxy(r, {
    get(t, prop, recv) {
      if (typeof prop === "string" && !(prop in t)) throw new Error(`headless renderer: the viewport called renderer.${prop}, which the test host does not have`);
      return Reflect.get(t, prop, recv);
    },
  }) as unknown as THREE.WebGLRenderer;
}

const quietHalo: Halo = {
  setTheme() {},
  resize() {},
  render() {},
  release() {},
  pulse() {},
  pulsing: false,
  dispose() {},
};

/** The frames the viewport asked for, run when the test flushes them. */
export class FrameQueue {
  private queued: (() => void)[] = [];
  get pending(): boolean {
    return this.queued.length > 0;
  }
  push(fn: () => void): void {
    this.queued.push(fn);
  }
  /** Run the frames asked for (and those they ask for, at most 10 rounds). */
  flush(): void {
    for (let round = 0; round < 10 && this.queued.length; round++) {
      const now = this.queued;
      this.queued = [];
      for (const fn of now) fn();
    }
  }
}

export interface Headless {
  host: ViewportHost;
  renderer: RecordingRenderer;
  frames: FrameQueue;
  element: HTMLElement;
}

export function headlessHost(): Headless {
  const renderer = new RecordingRenderer();
  const frames = new FrameQueue();
  const host: ViewportHost = {
    renderer: () => strict(renderer),
    halo: () => quietHalo,
    keys: new EventTarget(),
    frame: (fn) => frames.push(fn),
    observeSize: () => () => {},
    // A layer that throws fails the test: it reaches whoever dispatched.
    layerFailed: (_, err) => {
      throw err;
    },
  };
  const element = { clientWidth: WIDTH, clientHeight: HEIGHT, appendChild() {} } as unknown as HTMLElement;
  return { host, renderer, frames, element };
}

export type Opened = Awaited<ReturnType<typeof opened>>;

/** A viewport over the harness, wired to the effects as app.ts wires it. */
export function viewportOver(h: Opened): Headless & { viewport: Viewport; dispose(): void } {
  const hl = headlessHost();
  const viewport = new Viewport(hl.element, h.store, h.blobs, hl.host);
  h.effects.setFrameTarget(viewport);
  viewport.setStepSource(() => h.effects.currentStep());
  viewport.setDisplacementSource(() => h.effects.currentDisplacement());
  viewport.setLineDiagramSource(() => h.effects.currentLineDiagram());
  viewport.setStationsSource(() => h.effects.stationsOfStep());
  return {
    ...hl,
    viewport,
    dispose: () => {
      h.effects.setFrameTarget(null);
      viewport.dispose();
    },
  };
}

/** The viewport's scene (private to the class: the oracles read it whole). */
export function sceneOf(v: Viewport): THREE.Scene {
  return (v as unknown as { scene: THREE.Scene }).scene;
}

/** The viewport's fields that hold a scene object (`ghost`, `edges`) or a layer's root (`hinges.root`), by the object: readable labels. */
export function fieldNames(v: Viewport): Map<object, string> {
  const out = new Map<object, string>();
  for (const [k, x] of Object.entries(v)) {
    if (x instanceof THREE.Object3D) out.set(x, k);
    else if (x && typeof x === "object" && "root" in x && x.root instanceof THREE.Object3D) out.set(x.root, `${k}.root`);
  }
  return out;
}

/** What the viewport draws now (sceneSnapshot.ts), its objects labelled by the viewport fields that hold them. */
export function drawnBy(v: Viewport): SceneSnapshot {
  return snapshot(sceneOf(v), fieldNames(v));
}

/** A slice of the state with `status: "loading"` (a read in flight), by its path; null with none. */
function loadingAt(s: State): string | null {
  const walk = (o: unknown, path: string, depth: number): string | null => {
    if (o === null || typeof o !== "object" || depth > 3 || ArrayBuffer.isView(o)) return null;
    if ((o as { status?: unknown }).status === "loading") return path;
    for (const [k, v] of Object.entries(o)) {
      const at = walk(v, `${path}.${k}`, depth + 1);
      if (at) return at;
    }
    return null;
  };
  return walk(s, "s", 0);
}

/**
 * ADR 0145 D7 "settled": no read in flight anywhere in the state, the step
 * shown read (and, while the deformed shape shows, its displacement
 * computed) or its read failed, and no drag.
 */
export function settled(h: Opened, v: Viewport): boolean {
  const s = h.store.get();
  if (loadingAt(s) !== null) return false;
  if (v.gizmoInput.dragging) return false;
  const at = s.phase.at;
  if (at?.kind !== "results") return true;
  // A failed read of the step shown is settled too (ADR 0145 D7: ready or failed).
  const r = s.resultStep;
  if (r?.status === "failed" && r.stage === at.stage && r.step === at.step) return true;
  const d = h.effects.currentStep();
  if (!d || d.stage !== at.stage || d.step !== at.step) return false;
  const dv = deformView(s);
  if (dv.state === "loading") return false;
  if ((dv.state === "ready" || dv.state === "partial") && h.effects.currentDisplacement()?.key !== dv.keys.disp) return false;
  return true;
}

/**
 * Wait until the viewport is settled; `poll` runs on every look (O2 checks between dispatches). Judged once the effects
 * have answered what was dispatched: a job reports its request past the store listener (src/effects/job.ts), so the
 * state right after a dispatch shows no job loading for the work it started (an element contour pick's join, then the
 * step read again with the component: #3426). Those reports are microtasks; one macrotask later they have all landed.
 */
export async function settle(h: Opened, v: Viewport, what: string, poll: () => void = () => {}): Promise<void> {
  poll();
  await tick();
  await until(() => {
    poll();
    return settled(h, v);
  }, `${what} to settle (${loadingAt(h.store.get()) ?? "the step or its displacement"})`);
  poll();
}

/**
 * The state the scene is built from, as far as the moves change it: two runs
 * that reach the same one must draw the same scene. The node marker size
 * counts only while the markers show (turning them on chooses it), and the
 * effects' count of the displaced nodes only while it is the deformed shape's
 * (it is kept, keyed, when the shape is turned off or the phase has none: a
 * walk through the mesh phase keeps the results step's count, a fresh run in
 * the mesh phase never made one).
 */
export function movedState(s: State): unknown {
  const v = deformView(s);
  const deform = v.state === "ready" || v.state === "partial" ? s.deform : { ...s.deform, measured: null };
  return { at: s.phase.at, deform, visibility: s.visibility, nodes: s.nodes.on ? s.nodes : { on: false } };
}

export interface Fresh {
  scene: SceneSnapshot;
  state: unknown;
  /** what `reach` read of the settled state (o1.ts: the slices its gestures move beside movedState's) */
  reached?: unknown;
}

/**
 * What a fresh run in this process (a new store, new effects and a new
 * viewport; the module-level memos shared) replaying `events` draws once
 * settled. `freshScene` runs the same in a worker, with its own modules.
 */
export async function freshHere(model: string, results: string, events: readonly Event[], reach: (s: State) => unknown = () => undefined): Promise<Fresh> {
  const h = withThemeTarget(await opened(model, results));
  const v = viewportOver(h);
  try {
    for (const e of events) h.store.dispatch(e);
    await settle(h, v.viewport, "the fresh run");
    v.frames.flush();
    return { scene: drawnBy(v.viewport), state: movedState(h.store.get()), reached: reach(h.store.get()) };
  } finally {
    v.dispose();
    h.effects.dispose();
    h.host.close();
  }
}

/** What a fresh run in a worker (new store, new effects and new module instances) replaying `events` draws once settled. */
export function freshScene(model: string, results: string, events: readonly Event[]): Promise<Fresh> {
  return new Promise((resolve, reject) => {
    const w = new Worker(new URL("./freshScene.ts", import.meta.url), { workerData: { model, results, events } });
    w.once("message", resolve);
    w.once("error", reject);
    w.once("exit", (code) => code !== 0 && reject(new Error(`the fresh run exited ${code}`)));
  });
}
