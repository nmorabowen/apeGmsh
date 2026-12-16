// ADR 0143 S3: the building view's camera (renderer/buildingCamera.ts, design
// brief §4.2, §4.3) and its marks (renderer/buildingMarks.ts, §3.2, §3.3).
// Oracles: the plan looks straight down with e1 right; an elevation looks
// along its line's normal with p0 on the left (criterion 4, 5: an S2 member's
// projected length is its true length x the pixel scale); the ortho fit is
// halfH = max(H/2, W/2 / aspect) x 1.08; ✕ puts back the pose and projection
// (criterion 8); the tween is instant when asked (criterion 13); the mark's
// sizes are the §3.3 table's, in px.

import assert from "node:assert/strict";
import { test } from "node:test";
import * as THREE from "three";
import { BuildingCamera, buildingShot, CameraTween, easeOut, FRAME_MARGIN, lineFrame, orthoFitDistance, PLAN_GRID_REACH, PLAN_LABEL_ROOM, posesBetween, TWEEN_MS, type ShotFrame } from "../../src/renderer/buildingCamera.ts";
import { chromeRects, freeRectOf } from "../../src/renderer/gizmo.ts";
import { angleDeg, BuildingMarks, markGeometry, markShapes, MARK, OFF_AXIS_DEG, storyTraces, viewAxis } from "../../src/renderer/buildingMarks.ts";
import { placePose, type ProjectionMode } from "../../src/renderer/navigation.ts";
import { buildingState } from "../../src/state/building.ts";
import { clipForBuilding, reduceBuildingView } from "../../src/state/buildingView.ts";
import { initialClip, type Box } from "../../src/state/clip.ts";
import { initialState } from "../../src/state/reduce.ts";
import type { BuildingPart, BuildingState, BuildingView, CameraPose, MeshInfo, State } from "../../src/state/types.ts";

const C30 = Math.cos(Math.PI / 6), S30 = Math.sin(Math.PI / 6);
const B = buildingState({
  status: "ready",
  version: "1",
  registration: {
    up: "+z",
    tol: 1e-3,
    levels: [{ name: "Base", elevation: 0 }, { name: "L1", elevation: 4 }, { name: "L2", elevation: 7 }],
    grids: [
      { name: "A", family: "X", p0: [0, 0], p1: [10, 0] },
      { name: "B", family: "X", p0: [0, 6], p1: [10, 6] },
      { name: "S2", family: "S", p0: [1, 1], p1: [1 + 10 * C30, 1 + 10 * S30] },
    ],
  },
}) as Extract<BuildingState, { status: "ready" }>;
const BOX: Box = { lo: [0, 0, 0], hi: [10, 6, 7] };
const FRAME: ShotFrame = { fovDeg: 30, width: 1000, height: 800 };
const POSE: CameraPose = { eye: [20, -20, 15], target: [5, 3, 3.5], up: [0, 0, 1] };
const view = (p: Partial<BuildingView>): BuildingView => ({ story: null, plan: null, grid: null, depth: null, offset: 0, otherSide: false, ...p });
const vec = (v: readonly number[]) => new THREE.Vector3(v[0], v[1], v[2]);

/** An orthographic camera at `pose`, `halfH` tall, on a w x h canvas, and its world -> px map. */
function screenOf(pose: CameraPose, w = FRAME.width, h = FRAME.height) {
  const halfH = vec(pose.eye).distanceTo(vec(pose.target)) * Math.tan(THREE.MathUtils.degToRad(FRAME.fovDeg / 2));
  const cam = new THREE.OrthographicCamera((-halfH * w) / h, (halfH * w) / h, halfH, -halfH, -1e4, 1e4);
  placePose(cam, pose);
  cam.updateMatrixWorld();
  cam.updateProjectionMatrix();
  const px = (p: readonly number[]): [number, number] => {
    const v = vec(p).project(cam);
    return [((v.x + 1) / 2) * w, ((1 - v.y) / 2) * h];
  };
  return { cam, px, perPx: (2 * halfH) / h };
}

test("plan: orthographic, looking down with e1 right and e2 up, the slab's box fitted with the 8 % margin and 40 px of room for the bubbles", () => {
  const shot = buildingShot(view({ plan: "L1", depth: 0.75, offset: 0.5 }), B, BOX, FRAME, POSE);
  assert.equal(shot.projection, "orthographic");
  assert.deepEqual(shot.pose.target, [5, 3, 4.5]);
  assert.deepEqual(shot.pose.up, [0, 1, 0]);
  const d = orthoFitDistance(10, 6, FRAME, PLAN_LABEL_ROOM);
  // S4 (review of #3396): 40 px kept on every side (overshoot 10 + Ø 22 + 8 clear). 10 / (1000 - 80) > 6 / (800 - 80):
  // the width rules; world per px 1.08 · 10 / 920, halfH that times 400.
  assert.equal(PLAN_LABEL_ROOM, 40);
  assert.ok(Math.abs(d - (((FRAME_MARGIN * 10) / 920) * 400) / Math.tan(THREE.MathUtils.degToRad(15))) < 1e-9);
  assert.deepEqual(shot.pose.eye, [5, 3, 4.5 + d]);
  // Criterion 6: grid A runs left to right on the canvas, as in the card's diagram.
  const { px } = screenOf(shot.pose);
  const a0 = px([0, 0, 4]), a1 = px([10, 0, 4]), b0 = px([0, 6, 4]);
  assert.ok(a1[0] > a0[0] && Math.abs(a1[1] - a0[1]) < 1e-6, "A is horizontal, p0 left");
  assert.ok(b0[1] < a0[1], "B (y = 6) is above A on screen: e2 up");
});

/** A registration with one level L1 at 4 m and these grid lines. */
const withGrids = (grids: { name: string; family: string; p0: [number, number]; p1: [number, number] }[]) =>
  buildingState({ status: "ready", version: "1", registration: { up: "+z", tol: 1e-3, levels: [{ name: "L1", elevation: 4 }], grids } }) as Extract<BuildingState, { status: "ready" }>;
/** The box's plan diagonal times PLAN_GRID_REACH: how far past the box the plan follows a line. */
const REACH = PLAN_GRID_REACH * Math.hypot(10, 6);

test("plan (S4, review of #3396): grid lines that run past the model are fitted too, with 40 px of room past their ends for the bubbles", () => {
  // Lines 0.5 m past the box on every side (inside the reach, 0.08 · 11.66 = 0.93 m): the plan fits x -0.5 … 10.5,
  // y -0.5 … 6.5, centred there, with the room and the margin.
  assert.ok(0.5 < REACH);
  const wide = withGrids([{ name: "A", family: "X", p0: [-0.5, 0], p1: [10.5, 0] }, { name: "1", family: "Y", p0: [2, -0.5], p1: [2, 6.5] }]);
  const shot = buildingShot(view({ plan: "L1", depth: 0.5 }), wide, BOX, FRAME, POSE);
  assert.deepEqual(shot.pose.target, [5, 3, 4]);
  assert.ok(Math.abs(vec(shot.pose.eye).distanceTo(vec(shot.pose.target)) - orthoFitDistance(11, 7, FRAME, PLAN_LABEL_ROOM)) < 1e-9);
  const { px } = screenOf(shot.pose);
  for (const p of [[-0.5, 0, 4], [10.5, 0, 4], [2, -0.5, 4], [2, 6.5, 4]]) {
    const [x, y] = px(p);
    assert.ok(x >= 40 - 1e-6 && x <= FRAME.width - 40 + 1e-6 && y >= 40 - 1e-6 && y <= FRAME.height - 40 + 1e-6, `line end ${p} at ${x.toFixed(1)}, ${y.toFixed(1)}: 40 px of room`);
  }
});

test("plan (S4, ruling on #3396): a line's run is followed only as far as the box grown by 8 % of its plan diagonal; a far line leaves the model big and centred", () => {
  const S3 = orthoFitDistance(10, 6, FRAME, 0); // S3's plan: the slab's box alone, no room.
  const scale = (shot: ReturnType<typeof buildingShot>) => S3 / vec(shot.pose.eye).distanceTo(vec(shot.pose.target));
  assert.equal(PLAN_GRID_REACH, 0.08);
  // A 510 m line through the model: clipped to x -0.93 … 10.93, so the fit is 11.87 x 6, centred on the box.
  // Unbounded, it fitted 510 m and the model drew at 0.018 of S3's scale.
  const long = buildingShot(view({ plan: "L1", depth: 0.5 }), withGrids([{ name: "A", family: "X", p0: [-250, 3], p1: [260, 3] }]), BOX, FRAME, POSE);
  assert.ok(Math.abs(long.pose.target[0] - 5) < 1e-9 && Math.abs(long.pose.target[1] - 3) < 1e-9, `centred: ${long.pose.target}`);
  assert.ok(Math.abs(vec(long.pose.eye).distanceTo(vec(long.pose.target)) - orthoFitDistance(10 + 2 * REACH, 6, FRAME, PLAN_LABEL_ROOM)) < 1e-9);
  // 0.92 (the 40 px of room, 920 / 1000) x 10 / 11.87 = 0.775 of S3 (ruling on #3396: at least 0.75).
  assert.ok(scale(long) >= 0.75, `510 m line: ${scale(long)} of S3's scale`);
  assert.ok(Math.abs(scale(long) - (0.92 * 10) / (10 + 2 * REACH)) < 1e-9);
  // A line 200 m away: no part of its run is within reach, so the plan is the box's own, centred, at 0.92 of S3.
  const far = buildingShot(view({ plan: "L1", depth: 0.5 }), withGrids([{ name: "1", family: "Y", p0: [210, 0], p1: [210, 6] }]), BOX, FRAME, POSE);
  assert.deepEqual(far.pose.target, [5, 3, 4]);
  assert.ok(Math.abs(vec(far.pose.eye).distanceTo(vec(far.pose.target)) - orthoFitDistance(10, 6, FRAME, PLAN_LABEL_ROOM)) < 1e-9);
  assert.ok(Math.abs(scale(far) - 0.92) < 1e-9, `200 m away: ${scale(far)} of S3's scale`);
  // A skew line, y = x - 9 from (0, -9) to (20, 11), is clipped where it crosses the grown box, (9 - r, -r) to
  // (10 + r, 1 + r): the fit is x 0 … 10 + r, y -r … 6. Clamping its ends' coordinates instead would reach y = 6 + r.
  const skew = buildingShot(view({ plan: "L1", depth: 0.5 }), withGrids([{ name: "S", family: "S", p0: [0, -9], p1: [20, 11] }]), BOX, FRAME, POSE);
  assert.ok(Math.abs(skew.pose.target[0] - (10 + REACH) / 2) < 1e-9 && Math.abs(skew.pose.target[1] - (6 - REACH) / 2) < 1e-9, `skew: ${skew.pose.target}`);
  assert.ok(Math.abs(vec(skew.pose.eye).distanceTo(vec(skew.pose.target)) - orthoFitDistance(10 + REACH, 6 + REACH, FRAME, PLAN_LABEL_ROOM)) < 1e-9);
  // A skew line that misses the grown box, (30, 0) to (60, 40): no part of its run is within reach, so the plan is
  // the box's own, centred, at 0.92 of S3 (its parameters cross, t0 > t1: nothing is clipped in).
  const miss = buildingShot(view({ plan: "L1", depth: 0.5 }), withGrids([{ name: "M", family: "S", p0: [30, 0], p1: [60, 40] }]), BOX, FRAME, POSE);
  assert.deepEqual(miss.pose.target, [5, 3, 4]);
  assert.ok(Math.abs(scale(miss) - 0.92) < 1e-9, `a skew line missing the reach: ${scale(miss)} of S3's scale`);
});

test("plan (S4, ruling on #3396): building_grid's lines, 4 m past its 60 x 40 slab (a 72.1 m diagonal), are inside the reach and fitted whole", () => {
  const box: Box = { lo: [0, 0, 0], hi: [60, 40, 41.5] };
  assert.ok(4 < PLAN_GRID_REACH * Math.hypot(60, 40), `4 m against ${PLAN_GRID_REACH * Math.hypot(60, 40)} m of reach`);
  const grid = withGrids([{ name: "A", family: "X", p0: [-4, 0], p1: [64, 0] }, { name: "1", family: "Y", p0: [0, -4], p1: [0, 44] }]);
  const shot = buildingShot(view({ plan: "L1", depth: 0.5 }), grid, box, FRAME, POSE);
  assert.deepEqual(shot.pose.target, [30, 20, 4]);
  assert.ok(Math.abs(vec(shot.pose.eye).distanceTo(vec(shot.pose.target)) - orthoFitDistance(68, 48, FRAME, PLAN_LABEL_ROOM)) < 1e-9);
});

test("elevation: the camera on the line's -n side looks along n (p0 left); Other side mirrors it; a skew member keeps its true length (criterion 5)", () => {
  const shot = buildingShot(view({ grid: "S2", depth: 1 }), B, BOX, FRAME, POSE);
  assert.equal(shot.projection, "orthographic");
  const { n, d } = lineFrame(B, "S2");
  const look = vec(shot.pose.target).sub(vec(shot.pose.eye)).normalize();
  assert.ok(look.distanceTo(n) < 1e-12, "normal to S2");
  assert.ok(Math.abs(n.dot(new THREE.Vector3(C30, S30, 0))) < 1e-12);
  const { px, perPx } = screenOf(shot.pose);
  const p0 = [1, 1, 2], p1 = [1 + 10 * C30, 1 + 10 * S30, 2];
  assert.ok(px(p1)[0] > px(p0)[0], "p0 on the left");
  const len = Math.hypot(px(p1)[0] - px(p0)[0], px(p1)[1] - px(p0)[1]) * perPx;
  assert.ok(Math.abs(len - 10) / 10 < 1e-9, `projected ${len} vs true 10`);
  // A column (vertical) stays vertical on screen.
  const c0 = px([4, 3, 0]), c1 = px([4, 3, 7]);
  assert.ok(Math.abs(c0[0] - c1[0]) < 1e-6 && c1[1] < c0[1]);
  const other = buildingShot(view({ grid: "S2", depth: 1, otherSide: true }), B, BOX, FRAME, POSE);
  const back = vec(other.pose.target).sub(vec(other.pose.eye)).normalize();
  assert.ok(back.distanceTo(n.clone().negate()) < 1e-12);
  const o = screenOf(other.pose);
  assert.ok(o.px(p1)[0] < o.px(p0)[0], "Other side: p1 on the left");
  assert.ok(d.length() > 0.999);
});

test("story keeps the heading and projection and fits the band's box; a box looks as its elevation, framed to the band", () => {
  const s = buildingShot(view({ story: 2 }), B, BOX, FRAME, POSE);
  assert.equal(s.projection, null);
  const was = vec(POSE.target).sub(vec(POSE.eye)).normalize(), now = vec(s.pose.target).sub(vec(s.pose.eye)).normalize();
  assert.ok(was.distanceTo(now) < 1e-12, "the heading is kept");
  assert.deepEqual(s.pose.target, [5, 3, 5.5], "the band 4..7 over the plan box");
  const box = buildingShot(view({ story: 2, grid: "A", depth: 1.5 }), B, BOX, FRAME, POSE);
  assert.equal(box.projection, "orthographic");
  assert.equal(box.pose.target[2], 5.5);
  assert.ok(Math.abs(vec(box.pose.eye).distanceTo(vec(box.pose.target)) - orthoFitDistance(10, 3, FRAME, 0)) < 1e-9);
});

test("the tween: 220 ms of cubic ease-out from the pose shown; instant when asked; a move by anyone else stops it", () => {
  assert.equal(TWEEN_MS, 220);
  assert.equal(easeOut(0), 0);
  assert.equal(easeOut(1), 1);
  assert.ok(Math.abs(easeOut(0.5) - 0.875) < 1e-12);
  const to: CameraPose = { eye: [5, 3, 40], target: [5, 3, 4], up: [0, 1, 0] };
  const mid = posesBetween(POSE, to, 0);
  assert.ok(vec(mid.eye).distanceTo(vec(POSE.eye)) < 1e-9);
  assert.ok(vec(posesBetween(POSE, to, 1).eye).distanceTo(vec(to.eye)) < 1e-9);
  let shown = POSE, now = 0;
  const frames: (() => void)[] = [];
  const host = { pose: () => shown, place: (p: CameraPose) => (shown = p), radius: () => 10, instant: () => false, now: () => now, frame: (f: () => void) => void frames.push(f) };
  // Instant (the harness): one placement, no frame asked for.
  new CameraTween({ ...host, instant: () => true }).to(to);
  assert.equal(shown, to);
  assert.equal(frames.length, 0);
  shown = POSE;
  new CameraTween(host).to(to);
  assert.notEqual(shown, to, "the first frame is the start");
  now = 110;
  frames.shift()!();
  assert.ok(vec(shown.target).distanceTo(vec(POSE.target).lerp(vec(to.target), easeOut(0.5))) < 1e-9, "half-way in time is the eased fraction");
  now = 220;
  frames.shift()!();
  assert.equal(shown, to);
  assert.equal(frames.length, 0, "done at 220 ms");
  // A drag mid-tween: the tween sees a pose it did not set and stops.
  shown = POSE;
  now = 0;
  new CameraTween(host).to(to);
  shown = { ...POSE, eye: [0, 0, 99] };
  now = 50;
  frames.shift()!();
  assert.deepEqual(shown.eye, [0, 0, 99]);
  assert.equal(frames.length, 0);
});

test("criterion 8: a view entered from the full model, then ✕, puts back the pose and the projection; a nudge keeps the camera", () => {
  let pose = POSE, projection: ProjectionMode = "perspective";
  const placed: CameraPose[] = [];
  const cam = new BuildingCamera({
    pose: () => pose,
    place: (p) => (placed.push(p), (pose = p)),
    projection: () => projection,
    setProjection: (m) => (projection = m),
    box: () => BOX,
    frame: () => FRAME,
  });
  cam.instant = true;
  let s: State = { ...initialState, mesh: { radius: 6 } as unknown as MeshInfo, building: B, clip: clipForBuilding(initialClip, B, false) };
  const step = (e: Parameters<typeof reduceBuildingView>[1]) => {
    const prev = s;
    s = { ...s, clip: reduceBuildingView(s.clip, e, B, 20) };
    cam.sync(s, prev);
  };
  const part = (p: BuildingPart) => step({ type: "chooseBuildingView", part: p });
  part({ kind: "story", index: 2 });
  assert.equal(projection, "perspective");
  part({ kind: "grid", name: "A" });
  assert.equal(projection, "orthographic", "a box looks in orthographic");
  const atBox = pose;
  step({ type: "setBuildingOffset", offset: 0.5 });
  assert.equal(pose, atBox, "a nudge keeps the camera");
  part({ kind: "plan", level: "L1" });
  step({ type: "clearBuildingView" });
  assert.deepEqual(pose, POSE);
  assert.equal(projection, "perspective");
  assert.equal(cam.saved, null);
  // A load (a new mesh) never moves the camera; a cleared view after it has nothing to return to.
  part({ kind: "story", index: 1 });
  const prev = s;
  s = { ...s, mesh: { radius: 7 } as unknown as MeshInfo, clip: clipForBuilding(s.clip, B, false) };
  const before = placed.length;
  cam.sync(s, prev);
  assert.equal(placed.length, before);
  assert.equal(cam.saved, null);
});

test("F2: a plan and an elevation fit and centre in the canvas the chrome leaves (freeRectOf), not under the cards", () => {
  const free = { left: 330, top: 110, right: 900, bottom: 760 };
  const framed: ShotFrame = { ...FRAME, free };
  for (const v of [view({ plan: "L1", depth: 0.75 }), view({ grid: "A", depth: 1 }), view({ grid: "S2", depth: 1, otherSide: true })]) {
    const shot = buildingShot(v, B, BOX, framed, POSE);
    const { px } = screenOf(shot.pose);
    const pts = [0, 1, 2, 3, 4, 5, 6, 7].map((i) => px([i & 1 ? BOX.hi[0] : BOX.lo[0], i & 2 ? BOX.hi[1] : BOX.lo[1], i & 4 ? BOX.hi[2] : BOX.lo[2]]));
    // A plan sees the box's x-y rectangle; an elevation the extent along its line by the full height.
    const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
    const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
    const tag = JSON.stringify(v);
    assert.ok(x0 >= free.left - 1e-6 && x1 <= free.right + 1e-6 && y0 >= free.top - 1e-6 && y1 <= free.bottom + 1e-6, `${tag}: inside the free canvas: ${[x0, x1, y0, y1].map((n) => n.toFixed(1))}`);
    assert.ok(Math.abs((x0 + x1) / 2 - (free.left + free.right) / 2) < 1e-6 && Math.abs((y0 + y1) / 2 - (free.top + free.bottom) / 2) < 1e-6, `${tag}: centred in it`);
    // A plan keeps PLAN_LABEL_ROOM px on every side for the bubbles (S4, review of #3396); an elevation none.
    const room = v.plan !== null ? PLAN_LABEL_ROOM : 0;
    const fill = Math.max((x1 - x0) / (free.right - free.left - 2 * room), (y1 - y0) / (free.bottom - free.top - 2 * room));
    assert.ok(Math.abs(fill - 1 / FRAME_MARGIN) < 1e-6, `${tag}: the binding side fills the free canvas less the room and the 8 % margin (${fill})`);
    if (room) assert.ok(x0 - free.left >= room - 1e-6 && free.right - x1 >= room - 1e-6 && y0 - free.top >= room - 1e-6 && free.bottom - y1 >= room - 1e-6, `${tag}: 40 px of room on every side`);
  }
});

/** A document laid out as the 1584 x 993 capture: the cards, the ViewCube, the header, and (when asked) the two bottom bars. */
function chromeDoc(bars: { selection: "shown" | "hidden" | "absent"; windows: "shown" | "hidden" | "absent" }) {
  type R = [number, number, number, number];
  const node = (r: R, hidden = false, children: object[] = []) => ({ hidden, children, getBoundingClientRect: () => ({ left: r[0], top: r[1], right: r[2], bottom: r[3], width: r[2] - r[0], height: r[3] - r[1] }) });
  const ids: Record<string, object> = {
    "left-rail": node([0, 0, 0, 0], false, [node([16, 102, 307, 136]), node([16, 145, 307, 179]), node([16, 942, 307, 976])]),
    rail: node([1094, 0, 1584, 993], false, [node([1094, 14, 1563, 980])]),
    viewcube: node([918, 14, 1081, 206]),
    header: node([16, 14, 884, 51]),
    // #windows: the column of open windows, fixed top to bottom; empty, it is no obstacle.
    windows: node([146, 100, 586, 929]),
  };
  if (bars.selection !== "absent") ids["selection-bar"] = node([553, 905, 1029, 935], bars.selection === "hidden");
  if (bars.windows !== "absent") ids["windows-menu"] = node([517, 945, 1067, 977], bars.windows === "hidden");
  return { getElementById: (id: string) => (ids[id] ?? null) as HTMLElement | null };
}

test("F6: with the selection bar and the Windows menu shown, no corner of a plan's fit sits inside either bar; a hidden or absent bar is no obstacle", () => {
  const SEL = { left: 553, top: 905, right: 1029, bottom: 935 }, WIN = { left: 517, top: 945, right: 1067, bottom: 977 };
  const W = 1584, H = 993;
  const rects = chromeRects(chromeDoc({ selection: "shown", windows: "shown" }), { left: 0, top: 0 });
  assert.ok(rects.some((r) => r.top === 905) && rects.some((r) => r.top === 945), "both bars are obstacles");
  assert.ok(!rects.some((r) => r.left === 146 && r.top === 100), "an empty windows column is not");
  // A plan of a model as square-ish as building_grid's (the fit is height-bound, so it reaches the bottom).
  const box: Box = { lo: [0, 0, 0], hi: [10, 8, 7] };
  const frame: ShotFrame = { fovDeg: 30, width: W - 490, height: H, free: freeRectOf(W, H, rects) };
  const shot = buildingShot(view({ plan: "L1", depth: 0.75 }), B, box, frame, POSE);
  const { px } = screenOf(shot.pose, frame.width, H);
  const inside = (p: [number, number], r: typeof SEL) => p[0] > r.left && p[0] < r.right && p[1] > r.top && p[1] < r.bottom;
  for (const c of [[0, 0], [10, 0], [0, 8], [10, 8]] as const) {
    const p = px([c[0], c[1], 4]);
    assert.ok(!inside(p, SEL) && !inside(p, WIN), `corner ${c} at ${p.map((n) => n.toFixed(0))} is under a bar`);
  }
  // Read as they stand: a hidden bar and an absent one are skipped.
  for (const st of ["hidden", "absent"] as const) {
    const r = chromeRects(chromeDoc({ selection: st, windows: st }), { left: 0, top: 0 });
    assert.ok(!r.some((x) => x.top === 905 || x.top === 945), `${st} bars are no obstacle`);
  }
});

/** A BuildingCamera that tweens (instant off) on a hand-driven clock, and the store events it follows. */
function tweenRig() {
  let pose = POSE, projection: ProjectionMode = "perspective", now = 0;
  const frames: (() => void)[] = [];
  const cam = new BuildingCamera({
    pose: () => pose,
    place: (p) => (pose = p),
    projection: () => projection,
    setProjection: (m) => (projection = m),
    box: () => BOX,
    frame: () => FRAME,
    now: () => now,
    requestFrame: (f) => void frames.push(f),
  });
  let s: State = { ...initialState, mesh: { radius: 6 } as unknown as MeshInfo, building: B, clip: clipForBuilding(initialClip, B, false) };
  const step = (e: Parameters<typeof reduceBuildingView>[1]) => {
    const prev = s;
    s = { ...s, clip: reduceBuildingView(s.clip, e, B, 20) };
    cam.sync(s, prev);
  };
  return {
    cam,
    choose: (p: BuildingPart) => step({ type: "chooseBuildingView", part: p }),
    clear: () => step({ type: "clearBuildingView" }),
    /** run the clock `ms` on, playing the frames asked for */
    run(ms: number) {
      now += ms;
      while (frames.length) frames.shift()!();
    },
    pose: () => pose,
    setPose: (p: CameraPose) => (pose = p),
    projection: () => projection,
    /** another model opens: a new mesh, and its clip with no view */
    load() {
      const prev = s;
      s = { ...s, mesh: { radius: 7 } as unknown as MeshInfo, clip: clipForBuilding(s.clip, B, false) };
      cam.sync(s, prev);
    },
  };
}

const gap = (a: CameraPose, b: CameraPose) => Math.max(vec(a.eye).distanceTo(vec(b.eye)), vec(a.target).distanceTo(vec(b.target)));

test("F1: a view chosen while ✕'s return tween is in flight still returns to the pose the first view was entered from", () => {
  const r = tweenRig();
  r.choose({ kind: "plan", level: "L1" });
  r.run(300);
  assert.equal(r.projection(), "orthographic");
  r.clear();
  r.choose({ kind: "story", index: 1 }); // at 0 ms of the return: the pose shown is the plan's
  r.run(300);
  r.clear();
  r.run(300);
  assert.ok(gap(r.pose(), POSE) < 1e-9, `✕ lands on the pre-view pose (off by ${gap(r.pose(), POSE)})`);
  assert.equal(r.projection(), "perspective");
});

test("F1: Back (clear, then choose, in one tick) keeps the pre-view pose to return to, not the old view's camera", () => {
  const r = tweenRig();
  r.choose({ kind: "plan", level: "L1" });
  r.run(300);
  r.choose({ kind: "story", index: 2 });
  r.run(300);
  // Back to the plan: restoreView dispatches clearBuildingView then the view's choose events, then the memo's camera.
  r.clear();
  r.choose({ kind: "plan", level: "L1" });
  r.cam.stop();
  r.setPose({ eye: [5, 3, 30], target: [5, 3, 2], up: [0, 1, 0] });
  r.run(300);
  r.clear();
  r.run(300);
  assert.ok(gap(r.pose(), POSE) < 1e-9, `✕ after Back lands on the pre-view pose (off by ${gap(r.pose(), POSE)})`);
  assert.equal(r.projection(), "perspective");
});

test("F5: another model opened from a plan or an elevation puts back the projection, and leaves the pose to the load", () => {
  for (const part of [{ kind: "plan", level: "L1" }, { kind: "grid", name: "S2" }] as BuildingPart[]) {
    const r = tweenRig();
    r.choose(part);
    r.run(300);
    assert.equal(r.projection(), "orthographic");
    const shown = r.pose();
    r.load();
    r.run(300);
    assert.equal(r.projection(), "perspective", `${part.kind}: the projection the view was entered from`);
    assert.equal(r.pose(), shown, "the camera is the load's to frame");
    assert.equal(r.cam.saved, null);
  }
});

test("marks: the story band's two level traces; a plan's and an elevation's axis and the 2° rule", () => {
  const traces = storyTraces(view({ story: 2 }), B, BOX);
  assert.equal(traces.length, 2);
  assert.deepEqual(traces.map((t) => t.length), [4, 4], "two rectangles");
  for (const [t, z] of [[traces[0]!, 4], [traces[1]!, 7]] as const) assert.ok(t.every((p) => Math.abs(p[2] - z) < 1e-12), `at z = ${z}`);
  assert.deepEqual(storyTraces(view({ grid: "A", depth: 1 }), B, BOX), []);
  assert.deepEqual(viewAxis(view({ plan: "L1", depth: 1 }), B), [0, 0, -1]);
  assert.deepEqual(viewAxis(view({ grid: "A", depth: 1 }), B), [-0, 1, 0]);
  assert.deepEqual(viewAxis(view({ grid: "A", depth: 1, otherSide: true }), B), [0, -1, 0]);
  assert.equal(viewAxis(view({ story: 1 }), B), null);
  assert.equal(OFF_AXIS_DEG, 2);
  const tilt = (deg: number): [number, number, number] => [0, Math.cos((deg * Math.PI) / 180), -Math.sin((deg * Math.PI) / 180)];
  assert.ok(angleDeg(tilt(1.9), [0, 1, 0]) < OFF_AXIS_DEG && angleDeg(tilt(2.1), [0, 1, 0]) > OFF_AXIS_DEG);
  // A renderer-free BuildingMarks counts its traces and shows no mark on its own axis.
  const m = new BuildingMarks();
  m.sync(view({ story: 2 }), B, BOX);
  assert.equal(m.traceCount, 8, "two closed rectangles, four segments each");
  m.sync(view({ grid: "A", depth: 1 }), B, BOX);
  assert.equal(m.traceCount, 0);
  const on = buildingShot(view({ grid: "A", depth: 1 }), B, BOX, FRAME, POSE);
  m.frame(screenOf(on.pose).cam, FRAME.width, FRAME.height);
  assert.equal(m.shown, false, "on its own camera an elevation draws nothing");
  const off = new THREE.PerspectiveCamera();
  placePose(off, POSE);
  m.frame(off, FRAME.width, FRAME.height);
  assert.equal(m.shown, true, "orbited away, the section mark shows");
});

test("§3.3: the mark's px sizes: 12 px past each end, 14 px stubs toward the look, 8 x 7 triangles, slab bounds at ±t", () => {
  const v = view({ grid: "A", depth: 1, offset: 0 });
  const g = markGeometry(v, B, BOX)!;
  assert.equal(g.kind, "elevation");
  // A plan projection, 10 px per metre, y down: A runs along +x at y = 0; the look (+y world) is up the screen.
  const project = (p: readonly number[]): [number, number] => [100 + 10 * p[0]!, 500 - 10 * p[1]!];
  const s = markShapes(g, project);
  const [a, b] = s.mark[0]!;
  assert.deepEqual(a, [100 - MARK.extend, 500]);
  assert.deepEqual(b, [200 + MARK.extend, 500]);
  for (const t of s.ticks) {
    assert.equal(t.stub[1][1] - t.stub[0][1], -MARK.stub, "a 14 px stub up the screen, toward the look");
    const [l, r, tip] = t.tri;
    assert.ok(Math.abs(Math.hypot(l[0] - r[0], l[1] - r[1]) - MARK.triWide) < 1e-9);
    assert.ok(Math.abs(t.stub[1][1] - tip[1] - MARK.triLong) < 1e-9);
  }
  assert.deepEqual(s.bounds.map(([p]) => p[1]), [510, 490], "the slab at ±1 m: 10 px either side");
  assert.deepEqual(s.bubbles.map((x) => x.name), ["A", "A"]);
  // Other side: the ticks point the other way.
  const flipped = markShapes(markGeometry({ ...v, otherSide: true }, B, BOX)!, project);
  assert.equal(flipped.ticks[0]!.stub[1][1] - flipped.ticks[0]!.stub[0][1], MARK.stub);
  // A box's mark sits on its floor; a plan's is its level trace with two downward ticks.
  const box = markGeometry(view({ story: 2, grid: "A", depth: 1 }), B, BOX)!;
  assert.ok(box.kind === "elevation" && box.a[2] === 4);
  const plan = markGeometry(view({ plan: "L1", depth: 1 }), B, BOX)!;
  assert.ok(plan.kind === "plan" && plan.trace.length === 4 && plan.trace.every((p) => Math.abs(p[2] - 4) < 1e-12));
  const side = (p: readonly number[]): [number, number] => [100 + 10 * p[0]!, 500 - 10 * p[2]!];
  const ps = markShapes(plan, side);
  assert.equal(ps.ticks.length, 2);
  for (const t of ps.ticks) assert.equal(t.stub[1][1] - t.stub[0][1], MARK.stub, "down the screen");
});
