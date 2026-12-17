// The reference ghost toggles draw a frame (the stale-ghost bug, 2026-12-16).
//
// Viewport.onScene ran onGeometry before redeform. onGeometry used to set the
// ghost's visibility without asking for a render, so redeform found the flag
// already right and drew nothing: the canvas kept the last frame, and the ghost
// stayed on screen after "reference ghost" was switched off until an orbit or a
// scrub drew again. ADR 0145 S7a: the frame comes from the digest scheduler,
// whoever wrote the flag. ADR 0145 S8a: the ghost is a registry layer
// (renderer/ghost.ts), the one writer of its visibility, synced when a read its
// spec declares (`deform.ghost`) is replaced. The viewport-level case, the ghost
// the only writer of a frame, is test/contract/missedFrame.test.ts's.
import assert from "node:assert/strict";
import { test } from "node:test";
import * as THREE from "three";
import { LAYER_SPECS, LayerSet, type LayerContext } from "../../src/renderer/layers/registry.ts";
import { FrameScheduler, SceneDigest } from "../../src/renderer/sceneDigest.ts";
import { nextSceneInputs, noHeldSources, type SceneInputs } from "../../src/renderer/sceneInputs.ts";
import { deformView } from "../../src/state/selectors.ts";
import type { State } from "../../src/state/types.ts";
import { opened, until } from "../contour/harness.ts";

test("switching the reference ghost on or off draws a frame, through the ghost layer's declared read", async () => {
  const h = await opened();
  try {
    h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: 0, step: 1 } });
    h.store.dispatch({ type: "setDeform", on: true });
    await until(() => {
      const s = h.store.get();
      const v = deformView(s);
      return v.state === "ready" && h.effects.currentDisplacement()?.key === v.keys.disp;
    }, "the deformed shape is ready");
    const s0 = h.store.get();

    const set = new LayerSet({ ghost: LAYER_SPECS.ghost });
    const ghost = set.layers.ghost.root;
    const scene = new THREE.Scene();
    scene.add(...set.roots());
    const digests = new SceneDigest();
    let pending = false;
    let renders = 0;
    const frames = new FrameScheduler(() => digests.of(scene), () => pending, () => void (renders++, (pending = true)));
    const sources = { ...noHeldSources(), displacement: () => h.effects.currentDisplacement() };
    const c: LayerContext = { blobs: h.blobs, dragging: false, report: () => {} };
    let x: SceneInputs | null = null;
    // The state the button makes: only deform.ghost differs.
    const at = (on: boolean): State => ({ ...s0, deform: { ...s0.deform, ghost: on } });
    const toggle = (to: boolean) => {
      frames.pass(() => {
        const s = at(to);
        x = nextSceneInputs(x, s, h.blobs, sources);
        set.sync(s, x, c);
      });
      // The frame is drawn.
      pending = false;
      frames.drawn();
    };
    toggle(false);
    assert.equal(ghost.visible, false);
    renders = 0;
    toggle(true);
    assert.equal(ghost.visible, true);
    assert.ok(ghost.children.length > 0, "the ghost draws the undeformed mesh");
    assert.equal(renders, 1, "ghost on: one frame");
    toggle(false);
    assert.equal(ghost.visible, false);
    assert.equal(renders, 2, "ghost off: one frame");
    toggle(false);
    assert.equal(renders, 2, "no change, no frame");
    set.dispose();
  } finally {
    h.effects.dispose();
    h.host.close();
  }
});
