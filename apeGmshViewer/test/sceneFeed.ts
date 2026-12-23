// The SceneInputs a layer test hands a layer, the way the viewport derives them (src/renderer/sceneInputs.ts), for the
// tests that drive one layer by hand over a state, a step and, where the test names one, positions of its own.
// `feed()` keeps the previous inputs, so a second call over the same state returns the same fields (a layer that
// keys on their identity sees "nothing changed", as it does in the viewport); `synced(layer)` is `layer.sync` over it.

import type * as THREE from "three";
import type { Effects } from "../src/effects.ts";
import type { CapLayer } from "../src/renderer/caps.ts";
import type { StepValues } from "../src/renderer/contour.ts";
import type { FullPositions } from "../src/renderer/deform.ts";
import { SceneDigest } from "../src/renderer/sceneDigest.ts";
import { nextSceneInputs, noHeldSources, scenePointsOf, type SceneInputs, type ScenePoints } from "../src/renderer/sceneInputs.ts";
import type { BlobStore } from "../src/state/blobs.ts";
import type { State } from "../src/state/types.ts";

const digest = new SceneDigest();

/**
 * Whether `run` changed what `root` draws: the scene digest (src/renderer/sceneDigest.ts) before and after. A sync no
 * longer says whether it drew (ADR 0145 D4: the scheduler asks for the frame); the digest is the measure a test uses.
 */
export function drew(root: THREE.Object3D, run: () => void): boolean {
  const before = digest.of(root);
  run();
  return digest.of(root) !== before;
}

/**
 * Whether `layer` rebuilt what it draws during `run`: an arrow layer called `upload`, or what it holds of its build
 * (`drawn`, `built`, `appliedKey`: each a new object per build) was replaced. An equal rewrite bumps no buffer version
 * (ADR 0145 S7a), so the digest cannot tell a rebuild from a skipped sync: this is the oracle for "did not rebuild".
 */
export function rebuilt(layer: object, run: () => void): boolean {
  const l = layer as Record<string, unknown> & { upload?: (...a: unknown[]) => unknown };
  const held = () => [l["drawn"], l["built"], l["appliedKey"]];
  const before = held();
  const had = Object.prototype.hasOwnProperty.call(l, "upload");
  const orig = l.upload;
  let uploads = 0;
  if (typeof orig === "function") {
    l.upload = function (this: unknown, ...a: unknown[]) {
      uploads++;
      return orig.apply(this, a);
    };
  }
  try {
    run();
  } finally {
    if (typeof orig === "function") {
      if (had) l.upload = orig;
      else delete l.upload;
    }
  }
  return uploads > 0 || held().some((v, i) => v !== before[i]);
}

/** The sync did something: it drew (the digest of the layer's root changed) or rebuilt (`rebuilt`). */
export function touched(layer: { readonly root: THREE.Object3D }, run: () => void): boolean {
  let did = false;
  const drewIt = drew(layer.root, () => {
    did = rebuilt(layer, run);
  });
  return drewIt || did;
}

export type Feed = (s: State, blobs: BlobStore, full?: FullPositions | null, step?: StepValues | null) => SceneInputs;

/** `full`: the positions to draw on (null: the undeformed mesh); `step`: the held step data (null: none). */
export function feed(): Feed {
  let prev: SceneInputs | null = null;
  let out: { from: SceneInputs; full: FullPositions; x: SceneInputs } | null = null;
  const points = new WeakMap<FullPositions, ScenePoints>();
  return (s, blobs, full = null, step = null) => {
    prev = nextSceneInputs(prev, s, blobs, { ...noHeldSources(), step: () => step });
    if (!full || !prev.positions) return prev;
    if (out && out.from === prev && out.full === full) return out.x;
    let p = points.get(full);
    if (!p) points.set(full, (p = scenePointsOf(full)));
    const x = Object.freeze({ ...prev, positions: full, points: p });
    out = { from: prev, full, x };
    return x;
  };
}

/** `layer.sync` over a `feed()`: called as `sync(s, blobs, full, step)`. */
export function synced(layer: { readonly root: THREE.Object3D; sync(s: State, blobs: BlobStore, x: SceneInputs): void }): (s: State, blobs: BlobStore, full?: FullPositions | null, step?: StepValues | null) => boolean {
  const f = feed();
  return (s, blobs, full, step) => touched(layer, () => layer.sync(s, blobs, f(s, blobs, full, step)));
}

/**
 * SceneInputs over the effects' held data (the step, its displacement, the line diagram's step and the beam stations),
 * derived incrementally from the store's state as app.ts wires the viewport: the call after the effects settled a step
 * hands a layer the line diagram, the displacement-deformed positions and the drawn set of that step.
 */
export function over(effects: Pick<Effects, "currentStep" | "currentDisplacement" | "currentLineDiagram" | "stationsOfStep">): (s: State, blobs: BlobStore) => SceneInputs {
  let prev: SceneInputs | null = null;
  return (s, blobs) =>
    (prev = nextSceneInputs(prev, s, blobs, {
      ...noHeldSources(),
      step: () => effects.currentStep() as unknown as StepValues | null,
      displacement: () => effects.currentDisplacement(),
      lineDiagram: () => effects.currentLineDiagram(),
      stations: () => effects.stationsOfStep(),
    }));
}

const capFeeds = new WeakMap<object, ReturnType<typeof makeCapsOver>>();

/**
 * The caps' view of a harness: the SceneInputs over its effects' held data, and `sync(caps)` the viewport's cap pass
 * (`Viewport.settleCaps`) over them. One per harness, whoever asks: it keeps the previous inputs, as the viewport does,
 * so a second call over the same state sees the same objects.
 */
export function capsOver(h: CapsHarness): { x(): SceneInputs; sync(caps: CapLayer, dragging?: boolean): boolean } {
  let c = capFeeds.get(h);
  if (!c) capFeeds.set(h, (c = makeCapsOver(h)));
  return c;
}

type CapsHarness = { store: { get(): State }; blobs: BlobStore; effects: Parameters<typeof over>[0] };

function makeCapsOver(h: CapsHarness): { x(): SceneInputs; sync(caps: CapLayer, dragging?: boolean): boolean } {
  const feedOf = over(h.effects);
  const x = () => feedOf(h.store.get(), h.blobs);
  return { x, sync: (caps, dragging = false) => drew(caps.root, () => caps.sync(h.store.get(), h.blobs, x(), dragging)) };
}
