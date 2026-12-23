// VR4-g (#3252): the picking, hover and box/lasso group (renderer/viewportPick.ts)
// and the camera requests and write-back (renderer/viewportCamera.ts) left the
// `Viewport` class; the viewport keeps a thin delegate per method and hands each
// helper a context of getters. A WebGL renderer cannot run in Node, so, as in
// test/clip/callsites.test.ts, the real `Viewport.prototype` methods run on
// minimal receivers. Three things are pinned here:
// - every delegate forwards its arguments and its answer to the helper;
// - each context reads the viewport's field when it is used, not when it was built;
// - the moved bodies read the context as the methods read the viewport.

import assert from "node:assert/strict";
import { test } from "node:test";
import * as THREE from "three";
import { Viewport } from "../src/renderer/viewport.ts";
import { ViewportCamera, type CameraContext } from "../src/renderer/viewportCamera.ts";
import { ViewportPicker, type PickContext } from "../src/renderer/viewportPick.ts";
import type { FullPositions } from "../src/renderer/deform.ts";
import type { Hit } from "../src/renderer/selection.ts";
import { BlobStore } from "../src/state/blobs.ts";
import { initialState, reduce } from "../src/state/reduce.ts";
import type { Event, MeshInfo, Pick, State } from "../src/state/types.ts";

type Fn = (this: unknown, ...a: unknown[]) => unknown;
const proto = Viewport.prototype as unknown as Record<string, Fn>;

/** A stand-in that records each call by name and answers with `answers[name]`. */
function recorder(answers: Record<string, unknown> = {}): { calls: [string, unknown[]][]; obj: Record<string, unknown> } {
  const calls: [string, unknown[]][] = [];
  const obj = new Proxy({}, { get: (_t, name: string) => (...a: unknown[]) => (calls.push([name, a]), answers[name]) });
  return { calls, obj: obj as Record<string, unknown> };
}

/** A store whose events reduce for real, each one logged. */
function storeOf(s0: State) {
  let state = s0;
  const log: Event[] = [];
  return { log, get: () => state, dispatch: (e: Event) => (log.push(e), (state = reduce(state, e))) };
}

test("VR4-g: every pick delegate on Viewport forwards its arguments and its answer to the picker", () => {
  const pick: Pick = { decl: "mesh/element/1", at: null, nodes: null };
  const answers = { boxAt: [3, 4], idAt: { element: 2, x: 5, y: 6 }, nodeAt: 17 };
  const cases: [string, unknown[], unknown][] = [
    ["hoverAt", [1, 2], undefined],
    ["boxAt", [1, 2, 3, 4, "add"], answers.boxAt],
    ["boxEnd", [1, 2, 3, 4, "remove"], undefined],
    ["boxCancel", [], undefined],
    ["scheduleHoverTarget", [7, 8], undefined],
    ["clearHoverTarget", [], undefined],
    ["idAt", [9, 10], answers.idAt],
    ["nodeAt", [11, 12], answers.nodeAt],
  ];
  for (const [name, args, answer] of cases) {
    const r = recorder(answers);
    const v = Object.assign(Object.create(Viewport.prototype), { picker: r.obj, pick });
    assert.equal(typeof proto[name], "function", `Viewport.${name} is still on the prototype`);
    assert.deepEqual(proto[name]!.call(v, ...args), answer, `${name} answers what the picker answers`);
    assert.deepEqual(r.calls, [[name, args]], `${name} calls the picker's ${name} once, with its own arguments`);
  }
});

/** A stand-in for any object: every property is another one, and every call is logged by its path. */
function anything(log: string[], path: string): unknown {
  return new Proxy(function () {}, {
    get: (_t, k) => (typeof k === "symbol" ? undefined : anything(log, `${path}.${k}`)),
    apply: (_t, _self, _args) => (log.push(path), anything(log, `${path}()`)),
  });
}

test("VR4-g: Viewport.dispose releases the picker after the pointer listeners and before the navigator", () => {
  const log: string[] = [];
  const target = Object.create(Viewport.prototype) as object;
  const v = new Proxy(target, { get: (t, k, r) => (k in t ? Reflect.get(t, k, r) : anything(log, String(k))) });
  proto["dispose"]!.call(v);
  const at = (name: string) => log.indexOf(name);
  assert.equal(log.filter((n) => n === "picker.dispose").length, 1, "the picker is released once");
  assert.ok(at("hoverCleanup") < at("picker.dispose") && at("picker.dispose") < at("nav.dispose"), log.join(", "));
});

test("VR4-g ViewportPicker.dispose: the box, the hover mark and the click's ID image go", () => {
  const { picker } = pickerOn(initialState, { requestRender: () => assert.fail("no mark to clear") });
  const log: string[] = [];
  const p = picker as unknown as { boxPicker: unknown; clickPicker: unknown; lassoPath: number[] };
  p.boxPicker = { dispose: () => log.push("box") };
  p.clickPicker = { dispose: () => log.push("click") };
  p.lassoPath = [1, 2];
  picker.dispose();
  assert.deepEqual(log, ["box", "click"]);
  assert.equal(p.boxPicker, null);
  assert.equal(p.clickPicker, null);
  assert.deepEqual(p.lassoPath, []);
});

test("VR4-g: applyCamera on Viewport forwards to the camera requests", () => {
  const r = recorder();
  // ADR 0143 S3: an asked-for camera first stops a building view's move in flight.
  let stopped = 0;
  const v = Object.assign(Object.create(Viewport.prototype), { cameraRequests: r.obj, buildingCamera: { stop: () => stopped++ } });
  const s = initialState;
  proto["applyCamera"]!.call(v, s, "fit");
  assert.deepEqual(r.calls, [["applyCamera", [s, "fit"]]]);
  assert.equal(stopped, 1, "the building camera's tween is stopped before the request moves the camera");
});

test("VR4-g: a navigator move counts once on the camera requests (wireInput's `changed`)", () => {
  const g = globalThis as unknown as { window?: unknown };
  const prevWin = g.window;
  g.window = new EventTarget();
  const r = recorder();
  const log: string[] = [];
  const canvas = Object.assign(new EventTarget(), { clientHeight: 600, style: { cursor: "" } });
  const receiver = {
    renderer: { domElement: canvas },
    // The viewport's host (renderer/viewportHost.ts): the navigator's key target.
    page: { keys: g.window },
    camera: new THREE.PerspectiveCamera(),
    gizmos: { root: { visible: false } },
    store: storeOf(initialState),
    geometryInfo: null,
    cameraRequests: r.obj,
    syncCameraFrustum: () => log.push("frustum"),
    notifyView: () => log.push("view"),
    lineDiagram: { onCameraChange: () => log.push("lineDiagram") },
    requestRender: () => log.push("render"),
  };
  const { nav, gizmo } = proto["wireInput"]!.call(receiver) as { nav: { updated(): void; dispose(): void }; gizmo: { dispose(): void } };
  try {
    nav.updated();
    assert.deepEqual(r.calls, [["moved", []]], "one move, counted on the camera requests");
    assert.deepEqual(log, ["frustum", "view", "lineDiagram", "render"], "then the rest of `changed`, in its order");
  } finally {
    nav.dispose();
    gizmo.dispose();
    g.window = prevWin;
  }
});

test("VR4-g: the pick context reads the viewport's fields when it is used, and forwards its calls", () => {
  const store = storeOf(initialState), blobs = new BlobStore(), renderer = {};
  const info = {} as MeshInfo;
  const prims = { lines: [1], tris: [] };
  const r = recorder({ hitAt: "hit", pickAt: "pick" });
  const v = Object.assign(Object.create(Viewport.prototype), {
    store, blobs, renderer,
    activeProjection: "perspective", perspCamera: "persp", orthoCamera: "ortho",
    activeTheme: "dark", drawn: null, full: null,
    lines: { lines: null, map: null }, surfaces: { faces: null }, extrudedFrames: { faces: null, triMap: null },
    host: { clientWidth: 640, clientHeight: 480 },
    clip: { planes: [] },
    indexOf: (i: MeshInfo) => (i === info ? { prims: new Map([[4, prims]]) } : assert.fail("indexOf of another mesh")),
    hitAt: (...a: unknown[]) => (r.obj["hitAt"] as Fn)(...a),
    pickAt: (...a: unknown[]) => (r.obj["pickAt"] as Fn)(...a),
    requestRender: () => (r.obj["requestRender"] as Fn)(),
  });
  const ctx = proto["pickContext"]!.call(v) as PickContext;
  assert.equal(ctx.store, store);
  assert.equal(ctx.blobs, blobs);
  assert.equal(ctx.renderer, renderer);
  // Each field changed after the context was built: the context sees the new value.
  const later: Record<string, [string, unknown]> = {
    theme: ["activeTheme", "light"], drawn: ["drawn", { d: 1 }], full: ["full", { f: 1 }],
  };
  for (const [key, [field, value]] of Object.entries(later)) {
    v[field] = value;
    assert.equal((ctx as unknown as Record<string, unknown>)[key], value, `ctx.${key} reads viewport.${field} now`);
  }
  // ADR 0145 S8c: the faces, the lines and the frame faces are their layers', read through them when used.
  const fa = { fa: 1 }, ff = { ff: 1 }, l = { l: 1 }, lineMap = new Int32Array(1), triMap = new Int32Array(2);
  Object.assign(v, { surfaces: { faces: fa }, extrudedFrames: { faces: ff, triMap }, lines: { lines: l, map: lineMap } });
  assert.equal(ctx.faces, fa, "ctx.faces reads the surfaces layer's faces now");
  assert.equal(ctx.frameFaces, ff, "ctx.frameFaces reads the extruded frames layer's faces now");
  assert.equal(ctx.frameTriMap, triMap, "ctx.frameTriMap reads the extruded frames layer's map now");
  assert.equal(ctx.lines, l, "ctx.lines reads the lines layer's lines now");
  assert.equal(ctx.drawnLineMap, lineMap, "ctx.drawnLineMap reads the lines layer's map now");
  assert.equal(ctx.camera, "persp");
  v.activeProjection = "orthographic";
  assert.equal(ctx.camera, "ortho", "ctx.camera is the active camera now");
  const planes = [new THREE.Plane()];
  v.clip = { planes };
  assert.equal(ctx.planes, planes, "ctx.planes is the section planes now");
  assert.equal(ctx.primsOf(info, 4), prims);
  assert.equal(ctx.primsOf(info, 5), undefined);
  assert.equal(ctx.hitAt(1, 2), "hit");
  assert.equal(ctx.pickAt(3, 4), "pick");
  ctx.requestRender();
  assert.deepEqual(r.calls, [["hitAt", [1, 2]], ["pickAt", [3, 4]], ["requestRender", []]], "each forwards its arguments in order");
  // The hover mark's lines: on the canvas as it is now, in the asked width and colour.
  const mark = ctx.thickLines(Float32Array.from([1, 2, 3, 4, 5, 6]), 5, 0x3366ff);
  assert.deepEqual(Array.from((mark.geometry.getAttribute("instanceStart") as THREE.InterleavedBufferAttribute).data.array), [1, 2, 3, 4, 5, 6]);
  assert.deepEqual([mark.material.linewidth, mark.material.color.getHex(), mark.material.vertexColors], [5, 0x3366ff, false]);
  assert.deepEqual(mark.material.resolution.toArray(), [640, 480]);
});

test("VR4-g: the camera context reads the viewport's fields when it is used, and forwards its calls", () => {
  const store = storeOf(initialState), blobs = new BlobStore();
  const r = recorder({ fitParticles: true, currentPose: "pose" });
  const v = Object.assign(Object.create(Viewport.prototype), {
    store, blobs, nav: null, geometryInfo: null, full: null, drawn: null,
    frame: (...a: unknown[]) => (r.obj["frame"] as Fn)(...a),
    frameGeometry: (...a: unknown[]) => (r.obj["frameGeometry"] as Fn)(...a),
    fitParticles: (...a: unknown[]) => (r.obj["fitParticles"] as Fn)(...a),
    frameTo: (...a: unknown[]) => (r.obj["frameTo"] as Fn)(...a),
    currentPose: () => (r.obj["currentPose"] as Fn)(),
  });
  const ctx = proto["cameraContext"]!.call(v) as CameraContext;
  assert.equal(ctx.store, store);
  assert.equal(ctx.blobs, blobs);
  for (const field of ["nav", "geometryInfo", "full", "drawn"]) {
    const value = { field };
    v[field] = value;
    assert.equal((ctx as unknown as Record<string, unknown>)[field], value, `ctx.${field} reads viewport.${field} now`);
  }
  // Non-null heading and focus, distinct per call, so a dropped or swapped argument shows.
  const info = {} as MeshInfo, geom = {} as never, h = { yaw: 1, tilt: 2 }, h2 = { yaw: 3, tilt: 4 }, h3 = { yaw: 5, tilt: 6 };
  const focus = { center: [1, 2, 3], radius: 4 } as never, focus2 = { center: [5, 6, 7], radius: 8 } as never;
  ctx.frame(info, h, focus);
  ctx.frameGeometry(geom, h2);
  assert.equal(ctx.fitParticles(h3), true);
  ctx.frameTo(focus2);
  assert.equal(ctx.currentPose(), "pose");
  assert.equal(r.calls.length, 5);
  for (const [i, name, args] of [[0, "frame", [info, h, focus]], [1, "frameGeometry", [geom, h2]], [2, "fitParticles", [h3]], [3, "frameTo", [focus2]], [4, "currentPose", []]] as const) {
    assert.equal(r.calls[i]![0], name);
    assert.equal(r.calls[i]![1].length, args.length, `${name} forwards ${args.length} arguments`);
    args.forEach((a, k) => assert.equal(r.calls[i]![1][k], a, `${name} argument ${k} is the one passed`));
  }
});

/** A picker over `s`, with what is drawn given by `drawn`. */
function pickerOn(s: State, over: Partial<PickContext> = {}) {
  const store = storeOf(s);
  const ctx = { store, blobs: new BlobStore(), drawn: null, full: null, lines: null, drawnLineMap: null, faces: null, frameFaces: null, frameTriMap: null, planes: [], ...over } as unknown as PickContext;
  return { store, ctx, picker: new ViewportPicker(ctx) };
}

test("VR4-g hoverAt: off the line diagram it clears the hover; on it, it dispatches a changed pick once", () => {
  const pick: Pick = { decl: "mesh/element/1", at: [1, 2, 3], nodes: null };
  const hovered: State = { ...initialState, hover: pick };
  const off = pickerOn(hovered, { pickAt: () => assert.fail("no pick off the line diagram") });
  off.picker.hoverAt(1, 1);
  assert.deepEqual(off.store.log, [{ type: "hover", at: null }]);
  const on = { ...initialState, lineDiagram: { ...initialState.lineDiagram, on: true } };
  let next: Pick | null = pick;
  const p = pickerOn(on, { pickAt: () => next });
  p.picker.hoverAt(1, 1);
  p.picker.hoverAt(1, 1);
  assert.deepEqual(p.store.log, [{ type: "hover", at: pick }], "the same pick again dispatches nothing");
  next = null;
  p.picker.hoverAt(1, 1);
  assert.deepEqual(p.store.log.at(-1), { type: "hover", at: null });
});

test("VR4-g boxEnd: what the box holds goes to the active kind (replace, add, remove; nodes by tag)", () => {
  const mesh = { elements: ["mesh/element/1", "mesh/element/2", "mesh/element/3"] } as unknown as MeshInfo;
  const run = (kind: "element" | "node", mode: "replace" | "add" | "remove", found: number[]) => {
    const s = { ...initialState, mesh, selection: { ...initialState.selection, active: kind } } as State;
    const p = pickerOn(s);
    // The events are logged, not reduced: this model has no declarations.
    p.store.dispatch = (e: Event) => (p.store.log.push(e), s);
    (p.picker as unknown as { boxAt: () => number[] }).boxAt = () => found;
    p.picker.boxEnd(0, 0, 1, 1, mode);
    return p.store.log;
  };
  assert.deepEqual(run("element", "replace", [0, 2]), [{ type: "selectDecls", decls: ["mesh/element/1", "mesh/element/3"], add: false }]);
  assert.deepEqual(run("element", "add", [1]), [{ type: "selectDecls", decls: ["mesh/element/2"], add: true }]);
  assert.deepEqual(run("element", "remove", [1]), [{ type: "selectDecls", decls: ["mesh/element/2"], remove: true }]);
  assert.deepEqual(run("element", "replace", []), [{ type: "clearSelection", kind: "element" }]);
  assert.deepEqual(run("node", "add", [5, 6]), [{ type: "selectNodes", tags: [5, 6], mode: "add" }]);
});

test("VR4-g pickSource: the drawn lines go to the pickers with the OpenSees-only elements last", () => {
  const blobs = new BlobStore();
  const mesh = {
    elements: ["mesh/element/1", "opensees/element/9", "mesh/element/2"],
    lineElement: blobs.put("lineElement", Int32Array.from([0, 1, 2])),
    triElement: blobs.put("triElement", new Int32Array(0)),
  } as unknown as MeshInfo;
  const line = Float32Array.from({ length: 18 }, (_, i) => i);
  const full: FullPositions = { line, tri: new Float32Array(0), edge: new Float32Array(0), key: "base", disp: null };
  const drawn = { lineMap: Int32Array.from([0, 1, 2]), triMap: new Int32Array(0), edgeMask: null };
  const planes = [new THREE.Plane()];
  const s = { ...initialState, mesh } as State;
  const { picker } = pickerOn(s, { blobs, full, drawn, planes, lines: { visible: true } as never } as Partial<PickContext>);
  const src = picker.pickSource(s, false)!;
  assert.deepEqual(Array.from(src.lines!.element), [0, 2, 1], "the OpenSees-only element is drawn last");
  assert.deepEqual(Array.from(src.lines!.positions.subarray(6, 12)), [12, 13, 14, 15, 16, 17], "its segment follows it");
  assert.equal(src.faces, null);
  assert.equal(src.nodes, null);
  assert.equal(src.elements, 3);
  assert.equal(src.planes, planes);
  assert.equal(pickerOn({ ...initialState, mesh } as State).picker.pickSource(s, false), null, "nothing drawn: no source");
});

test("VR4-g nodeAt: the hit primitive's vertex nearest the hit, through the context's hitAt", () => {
  const blobs = new BlobStore();
  const mesh = {
    vertexNodes: { line: blobs.put("vnLine", Float64Array.from([10, 20])), tri: blobs.put("vnTri", new Float64Array(0)) },
  } as unknown as MeshInfo;
  const full: FullPositions = { line: Float32Array.from([0, 0, 0, 1, 0, 0]), tri: new Float32Array(0), edge: new Float32Array(0), key: "base", disp: null };
  let hit: Hit | null = { element: 0, point: new THREE.Vector3(0.8, 0, 0), prim: { kind: "line", index: 0 } };
  const { picker } = pickerOn({ ...initialState, mesh } as State, { blobs, full, hitAt: () => hit });
  assert.equal(picker.nodeAt(0, 0), 20);
  hit = null;
  assert.equal(picker.nodeAt(0, 0), null, "a miss picks no node");
});

test("VR4-g scheduleHoverTarget: one mark a frame; with nothing drawn it clears without a render", () => {
  const g = globalThis as unknown as { requestAnimationFrame?: unknown };
  const prev = g.requestAnimationFrame;
  const frames: (() => void)[] = [];
  g.requestAnimationFrame = (f: () => void) => frames.push(f);
  try {
    const { picker } = pickerOn(initialState, { requestRender: () => assert.fail("nothing marked, nothing to render") });
    picker.scheduleHoverTarget(1, 1);
    picker.scheduleHoverTarget(2, 2);
    assert.equal(frames.length, 1, "two moves in one frame ask for one frame");
    frames[0]!();
    picker.scheduleHoverTarget(3, 3);
    assert.equal(frames.length, 2, "after the frame ran, the next move asks again");
  } finally {
    g.requestAnimationFrame = prev;
  }
});

/** The camera requests over `s`, recording what the context is asked to do. */
function cameraOn(s: State, over: Partial<CameraContext> = {}) {
  const r = recorder({ fitParticles: false, currentPose: { eye: [1, 1, 1], target: [0, 0, 0], up: [0, 0, 1] } });
  const nav = { heading: { yaw: 0.5, tilt: 0.25 }, place: (...a: unknown[]) => r.calls.push(["place", a]), snapTo: (...a: unknown[]) => r.calls.push(["snapTo", a]) };
  const calls = Object.fromEntries(["frame", "frameGeometry", "fitParticles", "frameTo", "currentPose"].map((k) => [k, r.obj[k]]));
  // The animation frame is the host's (renderer/viewportHost.ts `frame`): the page's requestAnimationFrame, looked up when asked.
  const animationFrame = (fn: () => void) => void requestAnimationFrame(fn);
  const ctx = { store: storeOf(s), blobs: new BlobStore(), nav, geometryInfo: null, full: null, drawn: null, animationFrame, ...calls, ...over } as unknown as CameraContext;
  return { r, ctx, cam: new ViewportCamera(ctx) };
}

test("VR4-g applyCamera: home, fit, a named view, a pose and a heading reach the viewport's framing", () => {
  const geom = { g: 1 } as never;
  const onGeometry = cameraOn(initialState, { geometryInfo: geom });
  onGeometry.cam.applyCamera(initialState, "home");
  assert.deepEqual(onGeometry.r.calls.map(([n, a]) => [n, a]), [["frameGeometry", [geom, null]]], "no mesh: home fits the geometry");
  const empty = cameraOn(initialState);
  empty.cam.applyCamera(initialState, "fit");
  assert.deepEqual(empty.r.calls.map(([n, a]) => [n, a]), [["fitParticles", [{ yaw: 0.5, tilt: 0.25 }]]], "nothing else: fit fits the particles at the heading");
  const named = cameraOn(initialState);
  named.cam.applyCamera(initialState, "top");
  assert.equal(named.r.calls[0]![0], "fitParticles");
  const pose = { eye: [1, 2, 3], target: [0, 0, 0], up: [0, 0, 1] } as const;
  const placed = cameraOn(initialState);
  placed.cam.applyCamera(initialState, pose as never);
  placed.cam.applyCamera(initialState, { yaw: 1, tilt: 2 } as never);
  assert.deepEqual(placed.r.calls, [["place", [pose]], ["snapTo", [{ yaw: 1, tilt: 2 }]]]);
});

test("VR4-g moved: the camera is written back once it has held still for a whole frame", () => {
  const g = globalThis as unknown as { requestAnimationFrame?: unknown };
  const prev = g.requestAnimationFrame;
  const frames: (() => void)[] = [];
  g.requestAnimationFrame = (f: () => void) => frames.push(f);
  try {
    const { ctx, cam } = cameraOn(initialState);
    const store = ctx.store as unknown as ReturnType<typeof storeOf>;
    cam.moved();
    cam.moved();
    assert.equal(frames.length, 1, "one write-back pending");
    frames.shift()!();
    assert.equal(store.log.length, 0, "first look: moved since, look again");
    cam.moved();
    frames.shift()!();
    assert.equal(store.log.length, 0, "moved during the frame: look again");
    frames.shift()!();
    assert.deepEqual(store.log.map((e) => e.type), ["cameraMoved"], "held still a whole frame: written once");
    assert.equal(frames.length, 0);
    cam.moved();
    assert.equal(frames.length, 1, "the next move schedules again");
  } finally {
    g.requestAnimationFrame = prev;
  }
});
