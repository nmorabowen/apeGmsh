// ADR 0145 S8c (part 2): the lines, the extruded frames and the offsets are registry layers (renderer/lines.ts,
// renderer/extrudedFrames.ts). viewport.ts drew them inline, in one `content` group rebuilt whole; what it gave them is
// held here:
// - O1 (path independence) on a real `Viewport` in Node (./o1.ts): each gesture that changes what the mesh's drawings
//   show, from A to B and back, on fixtures that draw each object (`drawsAtA` refuses one that does not);
// - what O1 cannot see, as both its runs share it: the widths, sizes, materials, draw order and depth test, the colours,
//   and the rules of what shows, fades and dims, each against what it must be (what draws over what: drawOrder.test.ts);
// - that a rebuild, closing the model and disposing the viewport dispose what they drew;
// - the picking through the lines and the frame faces.
// The geometry phase is geometryPhase.test.ts's, the missed frames and uploads missedFrame.test.ts's, the reads O4
// (layerReads.test.ts) and the cost O7 (incremental.test.ts).

import assert from "node:assert/strict";
import { after, test } from "node:test";
import * as THREE from "three";
import type { LineSegments2 } from "three/addons/lines/LineSegments2.js";
import { colours, DIM, DIM_EDGE_OPACITY } from "../../src/renderer/meshColours.ts";
import { clearGroup } from "../../src/renderer/vertexBuffers.ts";
import { roleColouring } from "../../src/state/roles.ts";
import type { Event, State } from "../../src/state/types.ts";
import { hexToRgb, LIGHT, LIGHT_MAIN, LIGHT_MAIN_RING2, LIGHT_ROLE, oklabDistance, simulateCvd, themeTokens, toHexNumber } from "../../src/theme/tokens.ts";
import { CpuClickPicker, elementsOf, groupsOf, results0, stepOf, surfaceGestures, viewportOn } from "./meshDrawings.ts";
import { o1 } from "./o1.ts";


const closers: (() => void)[] = [];
after(() => closers.forEach((close) => close()));

const EXTRUDED: Event = { type: "toggleExtrudeFrames", on: true };
const OFFSETS: Event = { type: "toggleShowOffsets", on: true };

// ladruno_hinges3d is the one fixture with rigid offsets (shown as it opens); deform_2d extrudes some of its segments and
// not others.
for (const [model, results, setup, draws] of [
  ["ladruno_hinges3d.h5", "ladruno_hinges3d.ladruno", [], ["lines.root#0/lines", "offsets.root#0/offsetLines", "offsets.root#0/offsetJoints"]],
  ["ladruno_hinges3d.h5", "ladruno_hinges3d.ladruno", [EXTRUDED], ["extrudedFrames.root#0/frameFaces", "extrudedFrames.root#0/frameEdges", "offsets.root#0/offsetLines", "offsets.root#0/offsetJoints"]],
  ["ladruno_frame3d.h5", "ladruno_frame3d.ladruno", [EXTRUDED], ["extrudedFrames.root#0/frameFaces", "surfaces.root#0/faces"]],
  ["deform_2d.h5", "deform_2d.ladruno", [EXTRUDED], ["lines.root#0/lines", "extrudedFrames.root#0/frameFaces", "surfaces.root#0/faces"]],
] as const) {
  test(`O1, ${results}${setup.length ? ", frames extruded" : ""}: the lines, the frames and the offsets, A -> B -> A and B fresh`, async () => {
    const failures = await o1(closers, model, results, [{ type: "setDeform", on: true }, ...setup, results0], (s) => surfaceGestures(s, stepOf), draws);
    assert.deepEqual(failures, [], failures.join("\n"));
  });
}

/** What each layer draws, by name (null when it draws none), of the viewport `r`. */
function drawings(r: Awaited<ReturnType<typeof viewportOn>>) {
  const of = <T extends THREE.Object3D>(layer: "lines" | "extrudedFrames" | "offsets", name: string): T | null => (r.v.viewport[layer].root.children.find((o) => o.name === name) as T | undefined) ?? null;
  return {
    lines: of<LineSegments2>("lines", "lines"),
    faces: of<THREE.Mesh<THREE.BufferGeometry, THREE.MeshStandardMaterial>>("extrudedFrames", "frameFaces"),
    edges: of<THREE.LineSegments<THREE.BufferGeometry, THREE.LineBasicMaterial>>("extrudedFrames", "frameEdges"),
    offsets: of<LineSegments2>("offsets", "offsetLines"),
    joints: of<THREE.Points<THREE.BufferGeometry, THREE.PointsMaterial>>("offsets", "offsetJoints"),
  };
}
/** A thick line's segments (6 floats each), or an interleaved colour buffer of it. */
const segments = (l: LineSegments2, name = "instanceStart") => Float32Array.from((l.geometry.getAttribute(name) as THREE.InterleavedBufferAttribute).data.array);
const gather = (src: Float32Array, map: ArrayLike<number>, stride: number) => Float32Array.from(Array.from(map).flatMap((i) => Array.from(src.subarray(stride * i, stride * (i + 1)))));
const order = (o: THREE.Object3D) => ({ order: o.renderOrder, depthTest: ((o as THREE.Mesh).material as THREE.Material).depthTest, depthWrite: ((o as THREE.Mesh).material as THREE.Material).depthWrite });
const PLAIN = { order: 0, depthTest: true, depthWrite: true };

test("how each is drawn: the lines 3 px and the offsets 4 px wide with 6 px joints, the frames' material, their draw order and depth test, on the canvas", async () => {
  const r = await viewportOn(closers, "ladruno_hinges3d.h5", "ladruno_hinges3d.ladruno");
  const { lines, offsets, joints } = drawings(r);
  for (const [what, l, width] of [["lines", lines, 3], ["offsets", offsets, 4]] as const) {
    assert.ok(l, `the ${what} are drawn`);
    const m = l.material;
    assert.deepEqual({ width: m.linewidth, worldUnits: m.worldUnits, canvas: m.resolution.toArray(), transparent: m.transparent }, { width, worldUnits: false, canvas: [800, 600], transparent: false }, what);
    assert.deepEqual(order(l), PLAIN, `the ${what} are depth-tested, in the scene's order`);
  }
  assert.ok(joints, "the offset joints are drawn");
  assert.deepEqual({ size: joints.material.size, attenuated: joints.material.sizeAttenuation }, { size: 6, attenuated: false });
  assert.deepEqual(order(joints), PLAIN, "the joints are depth-tested, in the scene's order");
  assert.equal(offsets!.material.color.getHex(), 0xffffff, "the offset lines are white at rest");
  assert.equal(joints.material.color.getHex(), 0xffffff, "the offset joints are white at rest");
  await r.go([EXTRUDED]);
  const { faces, edges } = drawings(r);
  assert.ok(faces && edges, "the extruded frames and their edges are drawn");
  const m = faces.material;
  assert.deepEqual(
    { rough: m.roughness, metal: m.metalness, side: m.side, flat: m.flatShading, offset: [m.polygonOffset, m.polygonOffsetFactor, m.polygonOffsetUnits], vertexColors: m.vertexColors, transparent: m.transparent },
    { rough: 0.72, metal: 0.05, side: THREE.DoubleSide, flat: true, offset: [true, 1, 1], vertexColors: true, transparent: false },
    "the frame faces' material",
  );
  assert.deepEqual(order(faces), PLAIN, "the frame faces are depth-tested, in the scene's order");
  assert.deepEqual({ order: edges.renderOrder, depthTest: edges.material.depthTest, transparent: edges.material.transparent }, { order: 0, depthTest: true, transparent: true }, "the frame edges blend, depth-tested, in the scene's order");
});

test("the offsets and their joints: white on the dark theme, the warning ink on the light one, each dimmed with the selection and not replaced by it", async () => {
  const r = await viewportOn(closers, "ladruno_hinges3d.h5", "ladruno_hinges3d.ladruno");
  const white = new THREE.Color(1, 1, 1), ink = new THREE.Color(LIGHT.interpText);
  const are = (want: THREE.Color, what: string) => {
    const { offsets, joints } = drawings(r);
    assert.deepEqual([offsets!.material.color.toArray(), joints!.material.color.toArray()], [want.toArray(), want.toArray()], what);
  };
  const theme = (t: State["theme"]): Event => ({ type: "setTheme", theme: t });
  const select: Event = { type: "selectNodes", tags: [1], mode: "replace" }, clear: Event = { type: "clearSelection", kind: "node" };
  const dimmed = (c: THREE.Color) => c.clone().multiplyScalar(DIM);
  are(white, "dark");
  for (const [e, want, what] of [
    [select, dimmed(white), "dark, a node selected"],
    [theme("light"), dimmed(ink), "light, still selected"],
    [clear, ink, "light, deselected"],
    [select, dimmed(ink), "light, selected"],
    [clear, ink, "light, deselected again"],
    [theme("dark"), white, "back to dark"],
  ] as const) {
    await r.go([e]);
    are(want, what);
  }
});

test("the light theme's offset colour shows on its paper (WCAG 3:1) and is told from every line colour, as a protanope and a deuteranope see them too", () => {
  const linear = (hex: string) => new THREE.Color(hex);
  const luminance = (hex: string) => 0.2126 * linear(hex).r + 0.7152 * linear(hex).g + 0.0722 * linear(hex).b;
  for (const paper of [LIGHT.bg0, LIGHT.bg1]) {
    const ratio = (luminance(paper) + 0.05) / (luminance(LIGHT.interpText) + 0.05);
    assert.ok(ratio >= 3, `${ratio.toFixed(2)}:1 on ${paper}`);
  }
  // 0.05 OKLab: the least distance between two group colours (theme/tokens.ts, DARK_L1).
  for (const [seen, by] of [["as it is", (c) => c], ["protanopia", (c) => simulateCvd("protanopia", c)], ["deuteranopia", (c) => simulateCvd("deuteranopia", c)]] as [string, (c: ReturnType<typeof hexToRgb>) => ReturnType<typeof hexToRgb>][]) {
    for (const line of [...LIGHT_MAIN, ...LIGHT_MAIN_RING2, ...Object.values(LIGHT_ROLE), LIGHT.noGroup, LIGHT.opsOnly, LIGHT.unassigned]) {
      const d = oklabDistance(by(hexToRgb(LIGHT.interpText)), by(hexToRgb(line)));
      assert.ok(d >= 0.05, `${seen}: ${d.toFixed(3)} from ${line}`);
    }
  }
});

test("a resized canvas re-measures the lines, the offsets, the selection highlight and the hover mark", async () => {
  const r = await viewportOn(closers, "ladruno_hinges3d.h5", "ladruno_hinges3d.ladruno");
  await r.go([{ type: "selectDecls", decls: elementsOf(r.h.store.get()).slice(0, 1) }]);
  const vp = r.v.viewport as unknown as { host: { clientWidth: number; clientHeight: number }; resize(): void; picker: { hoverGroup: THREE.Group; ctx: { thickLines(p: Float32Array, w: number, c: number): LineSegments2 } } };
  const hover = vp.picker.ctx.thickLines(new Float32Array(6), 5, 0xffffff);
  vp.picker.hoverGroup.add(hover);
  const { lines, offsets } = drawings(r);
  const highlight = r.highlight.children.find((o) => "isLineSegments2" in o) as LineSegments2;
  const sizes = () => [lines!, offsets!, highlight, hover].map((l) => l.material.resolution.toArray());
  assert.deepEqual(sizes(), Array(4).fill([800, 600]));
  Object.assign(vp.host, { clientWidth: 1024, clientHeight: 700 });
  vp.resize();
  assert.deepEqual(sizes(), Array(4).fill([1024, 700]), "in place, with no rebuild");
  // A line built after the resize is on the canvas as it is now.
  await r.go([{ type: "setColourBy", by: "role" }]);
  assert.deepEqual(drawings(r).lines!.material.resolution.toArray(), [1024, 700]);
  // The hover mark outlives a rebuild of the mesh, and still follows the canvas.
  Object.assign(vp.host, { clientWidth: 640, clientHeight: 480 });
  vp.resize();
  assert.deepEqual([drawings(r).lines!, hover].map((l) => l.material.resolution.toArray()), Array(2).fill([640, 480]), "after a rebuild");
});

test("the colours: the lines and the frame faces take their group's or their role's row, the frame edges the theme's edge colour, at rest white over them", async () => {
  const r = await viewportOn(closers, "deform_2d.h5", "deform_2d.ladruno");
  await r.go([EXTRUDED]);
  const s0 = r.h.store.get(), info = s0.mesh!, fe = info.frameExtrusion!, i32 = (b: Parameters<typeof r.h.blobs.i32>[0]) => r.h.blobs.i32(b);
  const check = (s: State, legend: Parameters<typeof colours>[0], line: Int32Array, tri: Int32Array, edge: number, what: string) => {
    const { lines, faces, edges } = drawings(r);
    const { map } = r.v.viewport.lines, { triMap } = r.v.viewport.extrudedFrames;
    assert.ok(lines && faces && edges && map!.length && triMap!.length, `${what}: lines and frames are drawn`);
    assert.deepEqual(segments(lines, "instanceColorStart"), colours(legend, line, map!, 2, s.theme), `${what}: the lines`);
    assert.deepEqual(Float32Array.from(faces.geometry.getAttribute("color").array), colours(legend, tri, triMap!, 3, s.theme), `${what}: the frame faces`);
    assert.equal(edges.material.color.getHex(), edge, `${what}: the frame edges`);
    assert.equal(edges.material.opacity, s.theme === "light" ? 0.72 : 0.45, `${what}: the frame edges' opacity`);
    assert.deepEqual([lines.material.color.getHex(), faces.material.color.getHex()], [0xffffff, 0xffffff], `${what}: undimmed`);
  };
  assert.ok(new Set(i32(info.lineGroup)).size > 1, "the segments are of more than one group: a wrong row shows");
  // The theme and the colouring change one at a time: each alone recolours what is drawn.
  for (const e of [{ type: "setTheme", theme: "dark" }, { type: "setColourBy", by: "role" }, { type: "setTheme", theme: "light" }, { type: "setColourBy", by: "group" }, { type: "setTheme", theme: "dark" }] as const) {
    await r.go([e]);
    const s = r.h.store.get(), { edge, edgeRole } = themeTokens(s.theme);
    if (s.visibility.colourBy === "group") check(s, info.legend, i32(info.lineGroup), i32(fe.triGroup), toHexNumber(edge), `${s.theme}, by group`);
    else {
      const role = roleColouring(s)!, rows = (el: Int32Array) => Int32Array.from(el, (e) => role.byElement[e]!);
      check(s, role.legend, rows(i32(info.lineElement)), rows(i32(fe.triElement)), toHexNumber(edgeRole), `${s.theme}, by role`);
    }
  }
});

test("where each is drawn: the plain lines and the frame faces share the segments out, the lines run between their clear ends while the offsets are shown, and the offsets follow the drawn set and the deformed shape", async () => {
  const mixed = await viewportOn(closers, "deform_2d.h5", "deform_2d.ladruno");
  const at = (r: typeof mixed) => (r.v.viewport as unknown as { x: { positions: Record<"line" | "clearLine" | "frameTri" | "frameEdge" | "offsetLine" | "offsetJoint", Float32Array> } }).x.positions;
  const mask = mixed.h.blobs.get(mixed.h.store.get().mesh!.frameExtrusion!.extrudedSegmentMask) as Uint8Array;
  assert.equal(mixed.v.viewport.lines.map!.length, mask.length, "not extruded: every segment is a plain line");
  assert.equal(drawings(mixed).faces, null, "not extruded: no frame faces");
  /** The segments whose element is not hidden (the mesh's own numbers: not what the layers were handed). */
  const shownOf = (r: typeof mixed): number[] => {
    const { mesh, visibility } = r.h.store.get(), of = r.h.blobs.i32(mesh!.lineElement);
    return Array.from(of.keys()).filter((i) => !visibility.hidden.includes(mesh!.elements[of[i]!]!));
  };
  await mixed.go([EXTRUDED]);
  assert.deepEqual(Array.from(mixed.v.viewport.lines.map!), Array.from(mask.keys()).filter((i) => !mask[i]), "extruded: the plain lines are the segments with no section");
  assert.deepEqual(new Set(Array.from(mixed.v.viewport.extrudedFrames.triMap!, (t) => mixed.h.blobs.i32(mixed.h.store.get().mesh!.frameExtrusion!.triSegments)[t]!)), new Set(Array.from(mask.keys()).filter((i) => mask[i])), "extruded: the frame faces are the others'");

  // One element of each kind hidden, and shown again: each drawing follows.
  const triSegments = mixed.h.blobs.i32(mixed.h.store.get().mesh!.frameExtrusion!.triSegments);
  const element = (extruded: boolean) => mixed.h.store.get().mesh!.elements[mixed.h.blobs.i32(mixed.h.store.get().mesh!.lineElement)[Array.from(mask.keys()).find((i) => !!mask[i] === extruded)!]!]!;
  for (const [what, e] of [["a plain element hidden", { type: "setHidden", hidden: true, decls: [element(false)] }], ["an extruded one too", { type: "setHidden", hidden: true, decls: [element(true)] }], ["all shown", { type: "showAll" }]] as [string, Event][]) {
    await mixed.go([e]);
    const shown = shownOf(mixed);
    assert.equal(shown.length < mask.length, what !== "all shown", what);
    assert.deepEqual(Array.from(mixed.v.viewport.lines.map!), shown.filter((i) => !mask[i]), `${what}: the lines`);
    assert.deepEqual([...new Set(Array.from(mixed.v.viewport.extrudedFrames.triMap!, (t) => triSegments[t]!))].sort((a, b) => a - b), shown.filter((i) => mask[i]), `${what}: the frames`);
  }

  const r = await viewportOn(closers, "ladruno_hinges3d.h5", "ladruno_hinges3d.ladruno");
  const info = r.h.store.get().mesh!, fe = info.frameExtrusion!;
  await r.go([{ type: "toggleShowOffsets", on: false }]);
  assert.deepEqual(segments(drawings(r).lines!), gather(at(r).line, r.v.viewport.lines.map!, 6), "offsets off: the lines run node to node");
  assert.equal(drawings(r).offsets, null, "offsets off: none drawn");
  await r.go([OFFSETS]);
  assert.notDeepEqual(at(r).clearLine, at(r).line, "this fixture's clear ends are not its nodes");
  assert.deepEqual(segments(drawings(r).lines!), gather(at(r).clearLine, r.v.viewport.lines.map!, 6), "offsets shown: the lines run between their clear ends");
  /** Every offset and joint of the drawn segments, at the positions shown. */
  const offsetsAre = (what: string) => {
    const shown = new Set(shownOf(r));
    const of = (segs: Int32Array) => Array.from(segs.keys()).filter((i) => shown.has(segs[i]!));
    const lines = of(r.h.blobs.i32(fe.offsetLineSegments)), joints = of(r.h.blobs.i32(fe.offsetJointSegments));
    const d = drawings(r);
    assert.deepEqual(d.offsets && segments(d.offsets), lines.length ? gather(at(r).offsetLine, lines, 6) : null, `${what}: the offset lines`);
    assert.deepEqual(d.joints && Float32Array.from(d.joints.geometry.getAttribute("position").array), joints.length ? gather(at(r).offsetJoint, joints, 3) : null, `${what}: the joints`);
    return lines.length;
  };
  const all = offsetsAre("a step");
  assert.equal(all, 2, "both offsets of the fixture");
  const was = segments(drawings(r).offsets!), object = drawings(r).offsets;
  await r.go([{ type: "setDeformScale", scale: 40 * r.h.store.get().deform.scale }, stepOf(2)]);
  assert.equal(drawings(r).offsets, object, "moved in place");
  assert.notDeepEqual(segments(drawings(r).offsets!), was, "the deformed shape moves the offsets");
  offsetsAre("deformed");
  // Each element hidden in turn takes its own offsets with it.
  const counts: number[] = [];
  for (const e of elementsOf(r.h.store.get())) {
    await r.go([{ type: "setHidden", hidden: true, decls: [e] }]);
    counts.push(offsetsAre(`${e} hidden`));
    await r.go([{ type: "setHidden", hidden: false, decls: [e] }]);
  }
  assert.ok(counts.some((n) => n < all) && counts.some((n) => n === all), `an element with an offset hides it, one without hides none (${counts})`);
});

test("the visibility rules: the opacity and the edges switch over the frames and never the lines, the line diagram fades the frames to 0.25 at most, the selection dims each", async () => {
  const r = await viewportOn(closers, "deform_2d.h5", "deform_2d.ladruno");
  await r.go([EXTRUDED]);
  const now = () => {
    const { lines, faces, edges } = drawings(r);
    return { lines: lines!.visible, faces: faces!.visible && faces!.material.opacity, blended: faces!.material.transparent, writesDepth: faces!.material.depthWrite, edges: edges!.visible };
  };
  const solid = { lines: true, faces: 1, blended: false, writesDepth: true, edges: true };
  assert.deepEqual(now(), solid, "at rest");
  await r.go([{ type: "setOpacity", value: 0.4 }]);
  assert.deepEqual(now(), { ...solid, faces: 0.4, blended: true, writesDepth: false }, "opacity 0.4");
  await r.go([{ type: "setLineDiagram", on: true }]);
  assert.deepEqual(now(), { ...solid, faces: 0.25, blended: true, writesDepth: false }, "opacity 0.4 under the line diagram: 0.25");
  await r.go([{ type: "setOpacity", value: 0.1 }]);
  assert.deepEqual(now(), { ...solid, faces: 0.1, blended: true, writesDepth: false }, "opacity 0.1 under the line diagram: 0.1");
  await r.go([{ type: "setOpacity", value: 1 }]);
  assert.deepEqual(now(), { ...solid, faces: 0.25, blended: true, writesDepth: false }, "opacity 1 under the line diagram: 0.25");
  await r.go([{ type: "setOpacity", value: 0 }]);
  assert.deepEqual({ lines: now().lines, faces: now().faces, edges: now().edges }, { lines: true, faces: false, edges: false }, "opacity 0: the frames and their edges hidden, the lines drawn");
  await r.go([{ type: "setLineDiagram", on: false }, { type: "setOpacity", value: 1 }, { type: "setEdges", on: false }]);
  assert.deepEqual(now(), { ...solid, edges: false }, "edges off: the frames only");
  await r.go([{ type: "setEdges", on: true }]);

  const h = await viewportOn(closers, "ladruno_hinges3d.h5", "ladruno_hinges3d.ladruno");
  const dims = () => {
    const f = drawings(r), o = drawings(h);
    return { lines: f.lines!.material.color.r, frames: f.faces!.material.color.r, frameEdges: f.edges!.material.opacity, offsets: o.offsets!.material.color.r, joints: o.joints!.material.color.r };
  };
  /** The drawings that blend: dimmed or not, only the frame edges do (a blended line draws after every opaque face). */
  const blended = () => {
    const f = drawings(r), o = drawings(h);
    return Object.entries({ lines: f.lines, frames: f.faces, frameEdges: f.edges, offsets: o.offsets, joints: o.joints }).filter(([, d]) => (d!.material as THREE.Material).transparent).map(([name]) => name);
  };
  const lit = { lines: 1, frames: 1, frameEdges: 0.45, offsets: 1, joints: 1 }, dimmed = { lines: DIM, frames: DIM, frameEdges: DIM_EDGE_OPACITY, offsets: DIM, joints: DIM };
  assert.deepEqual([DIM, DIM_EDGE_OPACITY], [0.07, 0.2]);
  assert.deepEqual(dims(), lit, "nothing selected");
  for (const [what, select, clear] of [
    ["an element", (s: State): Event => ({ type: "selectDecls", decls: elementsOf(s).slice(0, 1) }), { type: "clearSelection", kind: "element" }],
    ["a node", (): Event => ({ type: "selectNodes", tags: [1], mode: "replace" }), { type: "clearSelection", kind: "node" }],
  ] as [string, (s: State) => Event, Event][]) {
    for (const x of [r, h]) await x.go([select(x.h.store.get())]);
    assert.deepEqual(dims(), dimmed, `${what} selected`);
    assert.deepEqual(blended(), ["frameEdges"], `${what} selected: the dim is in the colour, not a blend`);
    for (const x of [r, h]) await x.go([clear]);
    assert.deepEqual(dims(), lit, `${what} deselected`);
  }
  // A rebuild under a selection keeps the dim.
  await r.go([{ type: "selectNodes", tags: [1], mode: "replace" }, { type: "setHidden", hidden: true, decls: [groupsOf(r.h.store.get())[0]!] }]);
  assert.deepEqual([r.v.viewport.lines, r.v.viewport.extrudedFrames].flatMap((l) => l.root.children.filter((o) => o.name !== "frameEdges").map((o) => ((o as THREE.Mesh).material as THREE.MeshStandardMaterial).color.r)), [DIM, DIM].slice(0, r.v.viewport.lines.root.children.length + (drawings(r).faces ? 1 : 0)), "a group hidden under a node selection: still dimmed");
});

test("the offsets switch on a model with no offsets asks for no frame, and rebuilds only what reads it", async () => {
  const r = await viewportOn(closers, "ladruno_frame3d.h5", "ladruno_frame3d.ladruno");
  await r.go([EXTRUDED]);
  const faces = drawings(r).faces, vp = r.v.viewport;
  assert.ok(faces, "the frames are drawn");
  r.h.store.dispatch(OFFSETS);
  assert.equal(r.v.frames.pending, false, "nothing drawn changed: no frame");
  assert.equal(drawings(r).faces, faces, "the frames are kept");
  assert.equal(vp.offsets.root.visible, false, "the empty offsets are not shown");
});

test("contourApplied: the step's key once every drawing of the mesh shows it, null while one shows another", async () => {
  const r = await viewportOn(closers, "deform_2d.h5", "deform_2d.ladruno");
  await r.go([EXTRUDED, { type: "setColourBy", by: "contour" }]);
  const vp = r.v.viewport;
  const key = vp.contourApplied;
  assert.ok(key, "the contour is drawn");
  for (const layer of ["surfaces", "lines", "extrudedFrames"] as const) {
    assert.equal(vp[layer].contourShown, key, `${layer} shows it`);
    Object.defineProperty(vp[layer], "contourShown", { configurable: true, value: "another step" });
    assert.equal(vp.contourApplied, null, `${layer} shows another: not applied`);
    delete (vp[layer] as { contourShown?: unknown }).contourShown;
  }
  assert.equal(vp.contourApplied, key);
  await r.go([stepOf(2)]);
  assert.ok(vp.contourApplied && vp.contourApplied !== key, "the next step's key");
  await r.go([{ type: "setColourBy", by: "group" }]);
  assert.equal(vp.contourApplied, null, "not coloured by the contour");
});

test("picking: a click picks the element and one of its nodes through the lines and the extruded frames, before and after they move, a rebuild, the offsets and the opacity", async () => {
  for (const [what, setup, layer] of [["lines", [], "lines"], ["extruded frames", [EXTRUDED], "extrudedFrames"]] as [string, Event[], "lines" | "extrudedFrames"][]) {
    const r = await viewportOn(closers, "ladruno_hinges3d.h5", "ladruno_hinges3d.ladruno");
    const vp = r.v.viewport;
    const cpu = new CpuClickPicker();
    (vp as unknown as { picker: { clickPicker: unknown } }).picker.clickPicker = cpu;
    const go = async (events: readonly Event[]) => {
      await r.go(events);
      // A render places the camera and the scene (the headless renderer draws nothing).
      vp.camera.updateMatrixWorld();
    };
    await go([...setup, stepOf(1)]);
    assert.ok(vp[layer].root.children.length > 0, `the ${what} are drawn`);
    const elements = elementsOf(r.h.store.get());
    const picksAll = (where: string, but: string | null = null) => {
      for (const decl of elements.filter((e) => e !== but)) {
        const p = vp.screenPointOf(decl)!;
        assert.ok(vp.pointAt(p.x, p.y), `${what}, ${where}: the orbit pivot finds ${decl}`);
        assert.equal(vp.pickAt(p.x, p.y)?.decl, decl, `${what}, ${where}: the click on ${decl} picks it`);
        const node = vp.nodeAt(p.x, p.y), nodes = vp.pickOf(decl, null).nodes ?? [];
        assert.ok(node !== null && nodes.includes(node), `${what}, ${where}: the click on ${decl} picks one of its nodes (${node} of ${nodes.join(", ")})`);
      }
    };
    picksAll("deformed");
    const sources = cpu.sources;
    await go([{ type: "setDeformScale", scale: 20 * r.h.store.get().deform.scale }]);
    picksAll("scale x20");
    assert.ok(cpu.sources > sources, `the moved ${what} drew the ID image again`);
    const at = vp.screenPointOf(elements[0]!)!;
    await go([{ type: "setHidden", hidden: true, decls: [elements[0]!] }]);
    assert.notEqual(vp.pickAt(at.x, at.y)?.decl, elements[0], `${what}: a hidden element is not picked`);
    picksAll("an element hidden", elements[0]);
    await go([{ type: "showAll" }, { type: "toggleShowOffsets", on: false }]);
    picksAll("offsets not shown");
    await go([{ type: "setOpacity", value: 0 }]);
    if (layer === "lines") picksAll("surfaces off");
    else assert.equal(vp.pickAt(at.x, at.y), null, "the extruded frames at opacity 0 are not picked");
  }
});

/** Every geometry and material under `roots` the test saw, until it is disposed. */
function tracked(roots: () => THREE.Object3D[]) {
  const live = new Map<object, string>();
  const under = () => {
    const out = new Set<THREE.BufferGeometry | THREE.Material>();
    for (const root of roots()) root.traverse((o) => ("geometry" in o ? [(o as THREE.Mesh).geometry, (o as THREE.Mesh).material as THREE.Material].forEach((x) => out.add(x)) : undefined));
    return out;
  };
  return {
    /** Follow what is drawn now; returns how many geometries and materials that is. */
    see: () => {
      const now = under();
      for (const x of now) if (!live.has(x)) {
        live.set(x, x.type);
        (x as THREE.Material).addEventListener("dispose", () => live.delete(x));
      }
      return now.size;
    },
    /** Seen, not drawn any more and never disposed. */
    leaked: () => {
      const now = under();
      return [...live].filter(([x]) => !now.has(x as THREE.Material)).map(([, type]) => type);
    },
  };
}

for (const [model, setup, drawn] of [
  // Two geometries and materials of the extruded frames, two of the offsets; then one of the lines beside the frames'.
  ["ladruno_hinges3d", [EXTRUDED], 8],
  ["deform_2d", [EXTRUDED], 6],
] as [string, Event[], number][]) {
  test(`${model}: a rebuild and closing the model dispose the lines, the frames and the offsets drawn before, and leave none drawn`, async () => {
    const own: (() => void)[] = [];
    const r = await viewportOn(own, `${model}.h5`, `${model}.ladruno`);
    const vp = r.v.viewport, layers = [vp.lines, vp.extrudedFrames, vp.offsets];
    const t = tracked(() => layers.map((l) => l.root));
    await r.go(setup);
    assert.equal(t.see(), drawn, "what is drawn");
    for (const e of [{ type: "setTheme", theme: "light" }, { type: "setColourBy", by: "role" }, { type: "toggleExtrudeFrames", on: false }, { type: "toggleExtrudeFrames", on: true }, { type: "toggleShowOffsets", on: false }, { type: "toggleShowOffsets", on: true }] as Event[]) {
      await r.go([e]);
      assert.deepEqual(t.leaked(), [], `${JSON.stringify(e)}: what it replaced is disposed`);
      t.see();
    }
    for (const artifact of ["results", "model"] as const) r.h.store.dispatch({ type: "fileClosed", artifact });
    assert.equal(r.h.store.get().mesh, null, "the model is closed");
    assert.deepEqual(layers.map((l) => [l.root.children.length, l.root.visible]), [[0, false], [0, false], [0, false]], "closed: none is drawn");
    assert.deepEqual([vp.lines.lines, vp.lines.map, vp.extrudedFrames.faces, vp.extrudedFrames.triMap, vp.contourApplied], [null, null, null, null, null], "closed: nothing to pick");
    assert.deepEqual(t.leaked(), [], "closed: all disposed");
    own.forEach((close) => close());
  });

  test(`${model}: disposing the viewport disposes the lines, the frames and the offsets`, async () => {
    const own: (() => void)[] = [];
    const r = await viewportOn(own, `${model}.h5`, `${model}.ladruno`);
    const layers = [r.v.viewport.lines, r.v.viewport.extrudedFrames, r.v.viewport.offsets];
    const t = tracked(() => layers.map((l) => l.root));
    await r.go(setup);
    assert.equal(t.see(), drawn);
    own.forEach((close) => close());
    assert.deepEqual([layers.map((l) => l.root.children.length), t.leaked()], [[0, 0, 0], []]);
  });
}

test("clearGroup empties a group and disposes every geometry and material under it, a list of materials too", () => {
  const root = new THREE.Group(), inner = new THREE.Group(), gone: string[] = [];
  const watch = <T extends THREE.BufferGeometry | THREE.Material>(x: T, name: string): T => {
    (x as THREE.Material).addEventListener("dispose", () => gone.push(name));
    return x;
  };
  const material = (name: string) => watch(new THREE.MeshBasicMaterial(), name);
  root.add(new THREE.Mesh(watch(new THREE.BufferGeometry(), "g1"), material("m1")), inner.add(new THREE.Mesh(watch(new THREE.BufferGeometry(), "g2"), [material("m2"), material("m3")])));
  clearGroup(root);
  assert.deepEqual(gone.sort(), ["g1", "g2", "m1", "m2", "m3"]);
  assert.equal(root.children.length, 0);
});
