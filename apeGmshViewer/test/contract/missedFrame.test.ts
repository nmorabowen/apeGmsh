// ADR 0145 D4 (S7a), O2 unmasked: no silent change where one writer alone changes the scene. O2's walk
// (scene.test.ts) turns every card, the ghost and a section plane on, and its fixtures draw faces, so a change the
// scene digest missed, or a writer that wrote in place without bumping its buffer's version, is masked there by
// another writer's change in the same pass. Here one writer at a time changes the scene:
// - the deformed lines of a line-only model (no card on): a deform-scale drag and a step, written in place through
//   the wide lines' interleaved buffer (deform.ts `writePositions`);
// - the hinge markers alone (deform off), a step: their positions and colours written in place (hinges.ts);
// - the line diagram alone (deform off), a scale drag: its mesh written in place (`writeVertices`);
// - the cracks alone (deform off), a step: their ribbons and ticks written in place (`writeVertices`).
// - ADR 0145 S8a, the reference ghost alone (a line-only model, no card): switched on, off and on, the stale-ghost bug's
//   gesture (6bf6933a2); then, with the ghost on, a scrub and a deform-scale drag (the deformed lines move beside it).
// - ADR 0145 S8a, the missing-displacement markers alone (contour_nodata's stage erect, surfaces off and edges off, so
//   the mesh draws nothing): Top hidden and shown again, then stage base and erect again (its nodes leave the drawing,
//   and the markers with them).
// - ADR 0145 S8b, the node markers alone (contour_nodata, surfaces and edges off) and the Gauss points alone (ladruno_quad2d,
//   the same): a deform-scale drag, a step, a size and the switch.
// - ADR 0145 S8c, the faces, their edges, the highlight, the lines, the extruded frames, the offsets and the shell slab.
// Each look while the gesture settles asks: the drawn scene (its snapshot, and the section planes, which the snapshot
// leaves out) differs from the last one rendered ⇒ a frame is on its way. A gesture list that never changed the
// scene is refused (vacuous). Each render asks too: a drawn buffer whose values changed since the last render has a
// higher version (three uploads a buffer only then), so a writer that wrote in place without `needsUpdate` is a
// stale upload even when another writer's change asked for the frame.
//
// The section planes the viewport digests as extras have their own oracle at the end: standalone particles (no mesh, so
// the gizmos draw nothing), and, since S7b took the gizmo frame `syncGizmos` asked for on every clip change away, with a
// mesh open too. The handles' own state (the gizmo `version`) is the next extra: a handle switched on or off draws a frame
// (the mesh case below). The gizmo root's visibility and the building marks' `version` are extras too, but no Viewport
// case isolates them (a phase change or a building cut also moves the scene or the planes): they are defensive, and the
// marks' version is unit-tested only (test/building/camera.test.ts).

import assert from "node:assert/strict";
import { after, test } from "node:test";
import { fileURLToPath } from "node:url";
import * as THREE from "three";
import { Viewport } from "../../src/renderer/viewport.ts";
import { BlobStore } from "../../src/state/blobs.ts";
import { fieldsOf } from "../../src/state/contour.ts";
import { Store } from "../../src/state/store.ts";
import type { Event } from "../../src/state/types.ts";
import { opened, tick, withThemeTarget } from "../contour/harness.ts";
import { drawnBy, headlessHost, sceneOf, settle, viewportOver } from "./headless.ts";
import { differences, digest } from "./sceneSnapshot.ts";
import { thick } from "./shellThickness.ts";

const fixture = (n: string) => fileURLToPath(new URL(`../../fixtures/${n}`, import.meta.url));
const closers: (() => void)[] = [];
after(() => closers.forEach((close) => close()));

const RESULTS: Event = { type: "setPhase", at: { kind: "results", stage: 0, step: 0 } };

/** A hash of a buffer's bytes (FNV-1a over its 32-bit words). */
function bytes(a: ArrayLike<number> & { buffer: ArrayBufferLike; byteOffset: number; byteLength: number }): number {
  const u = new Uint32Array(a.buffer, a.byteOffset, a.byteLength >> 2);
  let h = 0x811c9dc5;
  for (let i = 0; i < u.length; i++) h = Math.imul(h ^ u[i]!, 0x01000193) >>> 0;
  return h;
}

/**
 * The stale uploads of a render: every buffer a drawn object draws from whose bytes changed since the last render
 * while its version did not (three would draw its old upload).
 */
function staleUploads(scene: THREE.Object3D, seen: WeakMap<object, { version: number; bytes: number }>): string[] {
  const stale: string[] = [];
  const check = (name: string, owner: object, version: number, array: Parameters<typeof bytes>[0]) => {
    const now = { version, bytes: bytes(array) };
    const was = seen.get(owner);
    if (was && was.version === now.version && was.bytes !== now.bytes) stale.push(`${name}: values changed, version ${version} unchanged`);
    seen.set(owner, now);
  };
  const attribute = (name: string, a: THREE.BufferAttribute | THREE.InterleavedBufferAttribute) => {
    const ia = a as THREE.InterleavedBufferAttribute;
    if (ia.isInterleavedBufferAttribute) check(name, ia.data, ia.data.version, ia.data.array as Float32Array);
    else check(name, a, (a as THREE.BufferAttribute).version, (a as THREE.BufferAttribute).array as Float32Array);
  };
  const walk = (o: THREE.Object3D, path: string) => {
    if (!o.visible) return;
    const at = `${path}/${o.name || o.type}`;
    const g = (o as THREE.Mesh).geometry as THREE.BufferGeometry | undefined;
    if (g?.isBufferGeometry) for (const [n, a] of Object.entries(g.attributes)) attribute(`${at}.${n}`, a);
    const im = o as THREE.InstancedMesh;
    if (im.isInstancedMesh) {
      attribute(`${at}.instanceMatrix`, im.instanceMatrix);
      if (im.instanceColor) attribute(`${at}.instanceColor`, im.instanceColor);
    }
    for (const c of o.children) walk(c, at);
  };
  walk(scene, "");
  return stale;
}

/** A viewport over `model` set up by `setup`; `gesture` dispatches an event and reports its silent changes. */
async function rig(model: string, results: string, setup: readonly Event[]) {
  const h = withThemeTarget(await opened(fixture(model), fixture(results)));
  const v = viewportOver(h);
  closers.push(() => {
    v.dispose();
    h.effects.dispose();
    h.host.close();
  });
  const planes = () => (v.viewport as unknown as { clip: { planes: { normal: { x: number; y: number; z: number }; constant: number }[] } }).clip.planes.map((p) => `${p.normal.x},${p.normal.y},${p.normal.z},${p.constant}`).join(";");
  const now = () => `${digest(drawnBy(v.viewport))}|${planes()}`;
  let drawn = "";
  const uploads = new WeakMap<object, { version: number; bytes: number }>();
  const stale: string[] = [];
  v.renderer.onRender = (s) => {
    if (s !== sceneOf(v.viewport)) return;
    drawn = now();
    stale.push(...staleUploads(s, uploads));
  };
  for (const e of setup) h.store.dispatch(e);
  await settle(h, v.viewport, "the setup", () => v.frames.flush());
  await tick();
  v.frames.flush();
  stale.length = 0;
  let changed = 0;
  /** Dispatch `e` and settle it, looking after every store event and poll: the silent changes, by when they were seen. */
  const gesture = async (e: Event): Promise<string[]> => {
    const silent: string[] = [];
    const look = (when: string) => {
      const scene = now();
      if (scene !== drawn) {
        changed++;
        if (!v.frames.pending) silent.push(`${JSON.stringify(e)}: the scene changed at ${when} with no frame on its way`);
      }
      v.frames.flush();
    };
    const off = h.store.subscribe(() => look("a store event"));
    h.store.dispatch(e);
    await settle(h, v.viewport, e.type, () => look("a settle poll"));
    for (let i = 0; i < 3; i++) {
      await tick();
      look("a tick");
    }
    off();
    return silent;
  };
  /** Run `events`; every silent change, and a refusal when none of them changed the scene. */
  const run = async (events: readonly Event[]): Promise<string[]> => {
    changed = 0;
    const silent: string[] = [];
    for (const e of events) silent.push(...(await gesture(e)));
    if (!changed) silent.push("vacuous: the scene never changed");
    silent.push(...stale.splice(0).map((x) => `stale upload: ${x}`));
    return silent;
  };
  /** What changed in the drawn scene over `events`, by where: an only-writer case names one layer's root in every entry. */
  const changedBy = async (events: readonly Event[]): Promise<{ silent: string[]; where: string[] }> => {
    const before = drawnBy(v.viewport);
    const silent = await run(events);
    return { silent, where: differences(before, drawnBy(v.viewport), 50).map((d) => d.at) };
  };
  return { h, v, run, changedBy };
}

/** Steps 1.. of the first stage (up to 7), as scrub events. */
const steps = (h: Awaited<ReturnType<typeof rig>>["h"]): Event[] =>
  Array.from({ length: Math.min(h.store.get().results!.stages[0]!.time.length, 8) - 1 }, (_, k): Event => ({ type: "setResultStep", step: k + 1 }));

for (const [model, results] of [
  ["ladruno_hinges2d.h5", "ladruno_hinges2d.ladruno"],
  ["line_oracle_cantilever3d.h5", "line_oracle_cantilever3d.ladruno"],
] as const) {
  test(`O2 unmasked, ${results} (line-only, no card): a deform-scale drag and a step, each the only writer, draw their frames`, async () => {
    const { h, run } = await rig(model, results, [{ type: "setDeform", on: true }, RESULTS]);
    const scale = h.store.get().deform.scale;
    const silent: string[] = [];
    // Each gesture on its own: each must change the scene (not vacuous) and draw it.
    for (const e of [{ type: "setDeformScale", scale: scale * 1.5 }, { type: "setResultStep", step: 1 }] as Event[]) silent.push(...(await run([e])));
    assert.deepEqual(silent, [], silent.join("\n"));
  });
}

for (const [model, results] of [
  ["ladruno_hinges2d.h5", "ladruno_hinges2d.ladruno"],
  ["ladruno_hinges3d.h5", "ladruno_hinges3d.ladruno"],
] as const) {
  test(`O2 unmasked, ${results}: the hinge markers alone (deform off), a scrub, draw every step's change`, async () => {
    const { h, run } = await rig(model, results, [{ type: "setHinges", on: true }, RESULTS]);
    const silent = await run(steps(h));
    assert.deepEqual(silent, [], silent.join("\n"));
  });
}

test("O2 unmasked, ladruno_hinges2d: the hinge markers on the deformed shape, a deform-scale drag, upload what moved", async () => {
  // The deformed lines move with the markers and ask for the frame; the stale-upload check sees a marker buffer
  // written without its version bump (hinges.ts) all the same.
  const { h, run } = await rig("ladruno_hinges2d.h5", "ladruno_hinges2d.ladruno", [{ type: "setHinges", on: true }, { type: "setDeform", on: true }, RESULTS]);
  const scale = h.store.get().deform.scale;
  const silent = await run([1.5, 2, 1.25].map((k): Event => ({ type: "setDeformScale", scale: scale * k })));
  assert.deepEqual(silent, [], silent.join("\n"));
});

test("O2 unmasked, line_oracle_cantilever3d: the line diagram alone (deform off), a scale drag, draws every change", async () => {
  const { run } = await rig("line_oracle_cantilever3d.h5", "line_oracle_cantilever3d.ladruno", [{ type: "setLineDiagram", on: true }, RESULTS]);
  const silent = await run([1.25, 1.5, 2, 1.75, 1].map((scale): Event => ({ type: "setLineDiagramScale", scale })));
  assert.deepEqual(silent, [], silent.join("\n"));
});

test("O2 unmasked, ladruno_cracks3d: the cracks alone (deform off), a scrub, draw every step's change", async () => {
  const { h, run } = await rig("ladruno_cracks3d.h5", "ladruno_cracks3d.ladruno", [{ type: "setCracks", on: true }, RESULTS]);
  const silent = await run(steps(h));
  assert.deepEqual(silent, [], silent.join("\n"));
});

/** Each gesture of `events` run on its own: no silent change, and every change of the drawn scene under `root` (the only writer). */
async function onlyWriter(r: Awaited<ReturnType<typeof rig>>, root: string, events: readonly Event[]): Promise<string[]> {
  const failures: string[] = [];
  for (const e of events) {
    const { silent, where } = await r.changedBy([e]);
    failures.push(...silent, ...where.filter((at) => !at.includes(`/${root}#`)).map((at) => `${JSON.stringify(e)}: ${at} changed too, so ${root} is not the only writer`));
  }
  return failures;
}

test("O2 unmasked, ladruno_hinges2d: the reference ghost alone (line-only, no card), switched on, off and on, draws each frame", async () => {
  // The stale-ghost bug's gesture (6bf6933a2): each switch must change the scene (the ghost's lines shown or hidden) and draw it.
  const r = await rig("ladruno_hinges2d.h5", "ladruno_hinges2d.ladruno", [{ type: "setDeform", on: true }, RESULTS]);
  const failures = await onlyWriter(r, "ghost.root", [true, false, true].map((on): Event => ({ type: "setReferenceGhost", on })));
  assert.deepEqual(failures, [], failures.join("\n"));
});

test("O2 unmasked, ladruno_hinges2d: with the reference ghost on, a scrub and a deform-scale drag draw every change", async () => {
  // The deformed lines move beside the ghost: it catches the ghost writing the moved positions into its own lines on an
  // update with no upload (a stale upload), not the ghost's declared reads or a frame-driven root (they leave it green).
  const { h, run } = await rig("ladruno_hinges2d.h5", "ladruno_hinges2d.ladruno", [{ type: "setDeform", on: true }, { type: "setReferenceGhost", on: true }, RESULTS]);
  const scale = h.store.get().deform.scale;
  const silent = [...(await run(steps(h).slice(0, 4))), ...(await run([1.5, 2, 1].map((k): Event => ({ type: "setDeformScale", scale: scale * k }))))];
  assert.deepEqual(silent, [], silent.join("\n"));
});

test("O2 unmasked, contour_nodata: the missing-displacement markers alone (the mesh drawn as nothing), a group hidden and shown, a stage left and shown and three elements isolated in turn, draw and upload each frame", async () => {
  // Stage erect draws Top, whose own nodes have no displacement; with the surfaces and edges off the mesh draws nothing.
  // The group and the stage bring back the same markers; each isolated element draws other ones into the buffer the
  // markers hold, so the in-place write must upload them (a dropped `needsUpdate` there reads as a stale upload).
  const erect: Event = { type: "setPhase", at: { kind: "results", stage: 1, step: 0 } };
  const r = await rig("contour_nodata.h5", "contour_nodata.results.h5", [{ type: "setDeform", on: true }, { type: "setOpacity", value: 0 }, { type: "setEdges", on: false }, erect]);
  const top = Object.keys(r.h.store.get().decls).find((p) => p.endsWith("/physical_group/Top"))!;
  const failures = await onlyWriter(r, "missingMarkers.root", [
    { type: "setHidden", hidden: true, decls: [top] },
    { type: "setHidden", hidden: false, decls: [top] },
    { type: "setPhase", at: { kind: "results", stage: 0, step: 0 } },
    erect,
    ...["638", "640", "700"].map((id): Event => ({ type: "isolate", decls: [`mesh/element/${id}`] })),
  ]);
  assert.deepEqual(failures, [], failures.join("\n"));
});

test("O2 unmasked, contour_nodata: the node markers alone (the mesh drawn as nothing), a scrub, a deform-scale drag, a size and the switch, draw and upload each frame", async () => {
  // ADR 0145 S8b. With the surfaces and edges off the mesh draws nothing, and the markers draw the nodes at the drawn
  // positions: a step and a scale drag move them through the in-place write (nodeLayer.ts: a dropped `needsUpdate`
  // reads as a stale upload), the size changes a uniform and the point size, the switch shows and hides the root.
  const r = await rig("contour_nodata.h5", "contour_nodata.results.h5", [{ type: "setDeform", on: true }, { type: "setOpacity", value: 0 }, { type: "setEdges", on: false }, { type: "setNodes", on: true }, { type: "setNodeSize", size: 6 }, RESULTS]);
  const scale = r.h.store.get().deform.scale;
  const failures = await onlyWriter(r, "nodes.root", [
    ...[1.5, 2, 1].map((k): Event => ({ type: "setDeformScale", scale: scale * k })),
    ...steps(r.h).slice(0, 3),
    { type: "setNodeSize", size: 11 },
    { type: "setNodeSize", size: 4 },
    { type: "setNodes", on: false },
    { type: "setNodes", on: true },
  ]);
  assert.deepEqual(failures, [], failures.join("\n"));
});

test("O2 unmasked, ladruno_quad2d: the Gauss points alone (the mesh drawn as nothing), a scrub, a deform-scale drag, a size and the switch, draw and upload each frame", async () => {
  // ADR 0145 S8b. As the node markers above: the Gauss points' in-place write on a step or a scale drag (gauss.ts
  // `scene.place` into the buffer it has), then their size and their switch.
  const r = await rig("ladruno_quad2d.h5", "ladruno_quad2d.ladruno", [{ type: "setDeform", on: true }, { type: "setOpacity", value: 0 }, { type: "setEdges", on: false }, { type: "setGaussPoints", on: true }, { type: "setGaussSize", size: 6 }, RESULTS]);
  const scale = r.h.store.get().deform.scale;
  const failures = await onlyWriter(r, "gauss.root", [
    ...[1.5, 2, 1].map((k): Event => ({ type: "setDeformScale", scale: scale * k })),
    ...steps(r.h).slice(0, 3),
    { type: "setGaussSize", size: 11 },
    { type: "setGaussSize", size: 4 },
    { type: "setGaussPoints", on: false },
    { type: "setGaussPoints", on: true },
  ]);
  assert.deepEqual(failures, [], failures.join("\n"));
});

// ADR 0145 S8c: the faces, their edges and the selection highlight write their moved positions (and the faces their
// contour's uv) into the buffers they have; each write must upload (a dropped `needsUpdate` reads as a stale upload) and
// ask for its frame (a change with no frame on its way reads as silent).

test("O2 unmasked, ladruno_quad2d: the faces alone (edges off), a deform-scale drag and a scrub, draw and upload each frame", async () => {
  const r = await rig("ladruno_quad2d.h5", "ladruno_quad2d.ladruno", [{ type: "setDeform", on: true }, { type: "setEdges", on: false }, RESULTS]);
  const scale = r.h.store.get().deform.scale;
  const failures = await onlyWriter(r, "surfaces.root", [...[1.5, 2, 1].map((k): Event => ({ type: "setDeformScale", scale: scale * k })), ...steps(r.h).slice(0, 3)]);
  assert.deepEqual(failures, [], failures.join("\n"));
});

test("O2 unmasked, contour_staged: the faces' contour alone (undeformed, edges off), a scrub, draws and uploads each step's colours", async () => {
  // Undeformed, a step moves nothing: the contour's uv (surfaces.ts `setRamp`, written in place) is the only change.
  const r = await rig("contour_staged.h5", "contour_staged.results.h5", [{ type: "setEdges", on: false }, RESULTS]);
  const field = fieldsOf(r.h.store.get().results!.stages[0]!)[0]!;
  const setup = await r.run([{ type: "setContourField", field: field.name, component: field.components[0]!.key }, { type: "setColourBy", by: "contour" }]);
  assert.deepEqual(setup, [], setup.join("\n"));
  const failures = await onlyWriter(r, "surfaces.root", steps(r.h).slice(0, 3));
  assert.deepEqual(failures, [], failures.join("\n"));
});

test("O2 unmasked, ladruno_quad2d: the faces' edges, a deform-scale drag and a scrub, draw and upload each frame", async () => {
  // The faces move with the edges (the edges show only over drawn faces); the stale-upload check sees an edge buffer
  // written without its upload all the same.
  const r = await rig("ladruno_quad2d.h5", "ladruno_quad2d.ladruno", [{ type: "setDeform", on: true }, RESULTS]);
  const scale = r.h.store.get().deform.scale;
  const silent = [...(await r.run([1.5, 2, 1].map((k): Event => ({ type: "setDeformScale", scale: scale * k })))), ...(await r.run(steps(r.h).slice(0, 3)))];
  assert.deepEqual(silent, [], silent.join("\n"));
});

test("O2 unmasked, ladruno_quad2d: the selection highlight alone (the mesh drawn as nothing), a deform-scale drag and a scrub, draw and upload each frame", async () => {
  // Two elements and two nodes selected over faces drawn at opacity 0 with the edges off: the highlight's fill, outline
  // and node points move through its in-place writes (highlight.ts), the only thing drawn that moves.
  const r = await rig("ladruno_quad2d.h5", "ladruno_quad2d.ladruno", [{ type: "setDeform", on: true }, { type: "setOpacity", value: 0 }, { type: "setEdges", on: false }, RESULTS]);
  const elements = r.h.store.get().mesh!.elements.filter((p) => p in r.h.store.get().decls).slice(0, 2);
  const setup = await r.run([{ type: "selectNodes", tags: [1, 2], mode: "replace" }, { type: "selectDecls", decls: elements }]);
  assert.deepEqual(setup, [], setup.join("\n"));
  const scale = r.h.store.get().deform.scale;
  const failures = await onlyWriter(r, "highlight.root", [...[1.5, 2, 1].map((k): Event => ({ type: "setDeformScale", scale: scale * k })), ...steps(r.h).slice(0, 3)]);
  assert.deepEqual(failures, [], failures.join("\n"));
});

// ADR 0145 S8c (part 2): the lines, the extruded frames and the offsets, by the same rule.

const EXTRUDED: Event = { type: "toggleExtrudeFrames", on: true };
const drag = (r: Awaited<ReturnType<typeof rig>>): Event[] => [1.5, 2, 1].map((k): Event => ({ type: "setDeformScale", scale: k * r.h.store.get().deform.scale }));
/** The names of what is drawn under `root`: a case that draws nothing of its object proves nothing. */
const drawnUnder = (r: Awaited<ReturnType<typeof rig>>, root: string): string[] =>
  Object.keys(drawnBy(r.v.viewport)).flatMap((k) => (k.includes(`/${root}#0/`) ? [k.split("/").at(-1)!.split("#")[0]!] : []));

for (const [what, model, setup, root, draws] of [
  ["the lines", "ladruno_hinges2d", [], "lines.root", ["lines"]],
  ["the extruded frames and their edges", "ladruno_hinges2d", [EXTRUDED], "extrudedFrames.root", ["frameFaces", "frameEdges"]],
] as [string, string, Event[], string, string[]][]) {
  test(`O2 unmasked, ${model}: ${what} alone, a deform-scale drag and a scrub, draw and upload each frame`, async () => {
    const r = await rig(`${model}.h5`, `${model}.ladruno`, [{ type: "setDeform", on: true }, ...setup, RESULTS]);
    assert.deepEqual(drawnUnder(r, root), draws);
    const failures = await onlyWriter(r, root, [...drag(r), ...steps(r.h).slice(0, 3)]);
    assert.deepEqual(failures, [], failures.join("\n"));
  });

  test(`O2 unmasked, ${model}: the contour of ${what} alone (undeformed), a scrub, draws and uploads each step's colours`, async () => {
    // Undeformed, a step moves nothing: the ramp coordinates written in place (`setLineRamp`, `setRamp`) are the only change.
    const r = await rig(`${model}.h5`, `${model}.ladruno`, [...setup, RESULTS]);
    const field = fieldsOf(r.h.store.get().results!.stages[0]!)[0]!;
    const on = await r.run([{ type: "setContourField", field: field.name, component: field.components[0]!.key }, { type: "setColourBy", by: "contour" }]);
    assert.deepEqual(on, [], on.join("\n"));
    const failures = await onlyWriter(r, root, steps(r.h).slice(0, 3));
    assert.deepEqual(failures, [], failures.join("\n"));
  });
}

test("O2 unmasked, ladruno_hinges3d: the offsets and their joints, a deform-scale drag and a scrub, draw and upload each frame", async () => {
  // The lines move with the offsets (they start where the offsets end); the stale-upload check sees an offset buffer
  // written without its upload all the same.
  const r = await rig("ladruno_hinges3d.h5", "ladruno_hinges3d.ladruno", [{ type: "setDeform", on: true }, { type: "toggleShowOffsets", on: true }, RESULTS]);
  assert.deepEqual(drawnUnder(r, "offsets.root"), ["offsetLines", "offsetJoints"]);
  const silent = [...(await r.run(drag(r))), ...(await r.run(steps(r.h).slice(0, 3)))];
  assert.deepEqual(silent, [], silent.join("\n"));
});

test("O2 unmasked, ladruno_shells3d with a shell thickness: the slab and its rims beside the faces, a deform-scale drag, a scrub and the contour's scrub, draw and upload each frame", async () => {
  const shim = thick(200);
  try {
    const r = await rig("ladruno_shells3d.h5", "ladruno_shells3d.ladruno", [{ type: "setDeform", on: true }, EXTRUDED, RESULTS]);
    assert.deepEqual(drawnUnder(r, "surfaces.root"), ["faces", "shellSlab", "shellSlabEdges"]);
    const silent = [...(await r.run(drag(r))), ...(await r.run(steps(r.h).slice(0, 3)))];
    const field = fieldsOf(r.h.store.get().results!.stages[0]!)[0]!;
    silent.push(...(await r.run([{ type: "setContourField", field: field.name, component: field.components[0]!.key }, { type: "setColourBy", by: "contour" }])), ...(await r.run([RESULTS, ...steps(r.h).slice(0, 2)])));
    assert.deepEqual(silent, [], silent.join("\n"));
  } finally {
    shim.off();
  }
});

test("the section planes are in the digest: a plane moved over standalone particles (no mesh, no gizmo frame) is drawn", () => {
  // With no mesh the gizmos lay out nothing (no slider box), so syncGizmos asks for no frame: the planes the viewport
  // digests as extras are the moved cut's only record (review of #3431, M8).
  const store = new Store();
  const hl = headlessHost();
  const v = new Viewport(hl.element, store, new BlobStore(), hl.host);
  try {
    v.showParticles({
      stageKey: "s0",
      ndm: 3,
      positions: new Float64Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 1]),
      ids: new Float64Array([1, 2, 3, 4]),
      scalar: null,
      rgb: null,
      picked: [],
      range: null,
      cmap: "viridis" as never,
      grid: null,
      fit: false,
    });
    hl.frames.flush();
    store.dispatch({ type: "addClipPlane", normal: [1, 0, 0] });
    hl.frames.flush();
    const planes = (v as unknown as { clip: { planes: { constant: number }[] } }).clip.planes;
    assert.equal(planes.length, 1, "the plane cuts");
    const before = planes[0]!.constant;
    const renders = hl.renderer.renders;
    store.dispatch({ type: "setClipOffset", id: "plane-1", offset: 0.5 });
    assert.notEqual(planes[0]!.constant, before, "the cut moved");
    assert.ok(hl.frames.pending, "a frame is on its way for the moved cut");
    hl.frames.flush();
    assert.ok(hl.renderer.renders > renders, "the moved cut was drawn");
  } finally {
    v.dispose();
  }
});

test("with a mesh open: a section plane added, moved and its traces switched draw a frame each, with no gizmo guard (ADR 0145 S7b)", async () => {
  const h = withThemeTarget(await opened(fixture("ladruno_hinges2d.h5"), fixture("ladruno_hinges2d.ladruno")));
  const v = viewportOver(h);
  closers.push(() => {
    v.dispose();
    h.effects.dispose();
    h.host.close();
  });
  try {
    h.store.dispatch(RESULTS);
    await settle(h, v.viewport, "the setup", () => v.frames.flush());
    v.frames.flush();
    const planes = (v.viewport as unknown as { clip: { planes: { constant: number }[] } }).clip.planes;
    /** Dispatch `e` and drain the microtasks it queued: a frame must be on its way (and is then drawn). */
    const drawsFrame = async (e: Event, what: string) => {
      const renders = v.renderer.renders;
      h.store.dispatch(e);
      await tick();
      assert.ok(v.frames.pending, `${what}: a frame is on its way`);
      v.frames.flush();
      assert.ok(v.renderer.renders > renders, `${what}: it was drawn`);
    };
    await drawsFrame({ type: "addClipPlane", normal: [1, 0, 0] }, "a plane added");
    assert.equal(planes.length, 1, "the plane cuts");
    const before = planes[0]!.constant;
    await drawsFrame({ type: "setClipOffset", id: "plane-1", offset: before + 0.1 }, "the plane moved");
    assert.notEqual(planes[0]!.constant, before, "the cut moved");
    // The handles are a frame-driven subtree the walk leaves out: their own state is a digest extra.
    await drawsFrame({ type: "setClipGizmo", id: "plane-1", visible: false }, "the plane's handles switched off");
    await drawsFrame({ type: "setShowGizmos", on: false }, "the traces hidden");
    await drawsFrame({ type: "setShowGizmos", on: true }, "the traces shown");
  } finally {
    v.dispose();
  }
});

test("a held panel slider fills the plane it moves, and its release draws the fill's removal even after an external frame (ADR 0145 S7b)", async () => {
  const h = withThemeTarget(await opened(fixture("ladruno_hinges2d.h5"), fixture("ladruno_hinges2d.ladruno")));
  const v = viewportOver(h);
  closers.push(() => {
    v.dispose();
    h.effects.dispose();
    h.host.close();
  });
  try {
    h.store.dispatch(RESULTS);
    await settle(h, v.viewport, "the setup", () => v.frames.flush());
    v.frames.flush();
    const fillTo = () => (v.viewport.gizmos as unknown as { drawn: Map<string, { fillFade: { to: number } }> }).drawn.get("plane-1")!.fillFade.to;
    h.store.dispatch({ type: "addClipPlane", normal: [1, 0, 0] });
    await tick();
    v.frames.flush();
    assert.equal(fillTo(), 0, "no fill before a slide");
    v.viewport.setSliding(true);
    await tick();
    v.frames.flush();
    h.store.dispatch({ type: "setClipOffset", id: "plane-1", offset: 0.3 });
    await tick();
    assert.ok(fillTo() > 0, "the held slider fills the plane it moves");
    v.frames.flush();
    // A frame asked for outside a pass (a hover, an orbit): the scheduler no longer knows the digest drawn.
    v.viewport.requestRender();
    v.frames.flush();
    const renders = v.renderer.renders;
    v.viewport.setSliding(false);
    await tick();
    assert.equal(fillTo(), 0, "the release clears the fill");
    assert.ok(v.frames.pending, "the release asks for the frame that removes it");
    v.frames.flush();
    assert.ok(v.renderer.renders > renders, "and it is drawn");
  } finally {
    v.dispose();
  }
});
