// The reference ghost toggles draw a frame (the stale-ghost bug, 2026-12-16).
//
// Viewport.onScene runs onGeometry before redeform. onGeometry used to set the
// ghost's visibility without asking for a render, so redeform found the flag
// already right and drew nothing: the canvas kept the last frame, and the ghost
// stayed on screen after "reference ghost" was switched off until an orbit or a
// scrub drew again. redeform alone owns the ghost's visibility now, and (ADR
// 0145 S7a) the frame comes from the digest scheduler: the toggle's pass changed
// the scene's digest, so a frame is asked for, whoever wrote the flag.
import assert from "node:assert/strict";
import { test } from "node:test";
import * as THREE from "three";
import { FrameScheduler, SceneDigest } from "../../src/renderer/sceneDigest.ts";
import { noHeldSources, type SceneInputs } from "../../src/renderer/sceneInputs.ts";
import { Viewport } from "../../src/renderer/viewport.ts";
import { deformView } from "../../src/state/selectors.ts";
import type { State } from "../../src/state/types.ts";
import { opened, until } from "../contour/harness.ts";

test("switching the reference ghost on or off draws a frame, in onScene's order", async () => {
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

    let renders = 0;
    const v = Object.create(Viewport.prototype) as Record<string, unknown> & {
      onGeometry(s: State, prev: State | null): void;
      redeform(s: State): void;
      derive(s: State): SceneInputs;
    };
    const ghost = new THREE.Group();
    // The ghost draws something, so its visibility is a change of the scene drawn.
    ghost.add(new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial()));
    const scene = new THREE.Scene();
    scene.add(ghost);
    const digests = new SceneDigest();
    let pending = false;
    const frames = new FrameScheduler(() => digests.of(scene), () => pending, () => void (renders++, (pending = true)));
    Object.assign(v, {
      store: h.store,
      blobs: h.blobs,
      geometryInfo: null,
      geometryLayer: new THREE.Group(),
      content: new THREE.Group(),
      highlight: new THREE.Group(),
      markers: new THREE.Group(),
      ghost,
      drawn: {},
      sources: { ...noHeldSources(), displacement: () => h.effects.currentDisplacement() },
      requestRender: () => void renders++,
      frames,
    });
    // SceneInputs as onState derives it; the deformed positions it holds are the ones drawn.
    const full = v.derive(s0).positions;
    assert.ok(full && full.key !== "base", "a deformed shape is drawn");
    v["full"] = full;
    // The state the button makes: only deform.ghost differs.
    const at = (on: boolean): State => ({ ...s0, deform: { ...s0.deform, ghost: on } });
    const toggle = (from: boolean, to: boolean) => {
      frames.pass(() => {
        v.derive(at(to));
        v.onGeometry(at(to), at(from));
        v.redeform(at(to));
      });
      // The frame is drawn.
      pending = false;
      frames.drawn();
    };
    ghost.visible = false;
    toggle(false, false);
    renders = 0;
    toggle(false, true);
    assert.equal(ghost.visible, true);
    assert.equal(renders, 1, "ghost on: one frame");
    toggle(true, false);
    assert.equal(ghost.visible, false);
    assert.equal(renders, 2, "ghost off: one frame");
    toggle(false, false);
    assert.equal(renders, 2, "no change, no frame");
  } finally {
    h.effects.dispose();
    h.host.close();
  }
});
