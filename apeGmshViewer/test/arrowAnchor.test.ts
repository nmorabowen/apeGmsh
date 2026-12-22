// The arrow record's anchor (state/loads.ts `ARROW.anchor`, `ANCHOR`; renderer/loads.ts
// `ARROW_VERTEX`): a record's point is its arrow's tip (a load or a reaction, pointing at
// its node) or its tail (a nodal vector, starting at it). Every builder on main writes
// the tip; the shader and the CPU twin `expandArrows` move a tail-anchored tip by the
// drawn shaft length. No results file: the model is fixtures/loads3d.h5, with a results
// stage set in the state for the reaction records.

import assert from "node:assert/strict";
import { shownRuleOf } from "../src/state/kernels/visible.ts";
import { dirname, join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import type * as THREE from "three";
import { withNodes } from "../src/effects.ts";
import { openModel } from "../src/reader/node.ts";
import { ArrowLayer, ReactionsLayer, SIZING_EXPR } from "../src/renderer/loads.ts";
import { compiledShader } from "./compiledShader.ts";
import { BlobStore } from "../src/state/blobs.ts";
import { loadModel } from "../src/state/load.ts";
import { ANCHOR, ARROW, ARROW_STRIDE, BAR, buildLoads3D, buildReactions3D, buildSupports3D, COMB_STRIDE, expandArrows, THIN_LEVELS } from "../src/state/loads.ts";
import { initialState, reduce, type State } from "../src/state/store.ts";
import { drew } from "./sceneFeed.ts";

const fixtures = join(dirname(fileURLToPath(import.meta.url)), "..", "fixtures");
const model = await openModel(join(fixtures, "loads3d.h5"));
const blobs = new BlobStore();
const loaded: State = reduce(initialState, { type: "fileLoaded", artifact: "model", load: withNodes(loadModel(model, blobs), model, blobs) });
const ids = blobs.get(loaded.mesh!.nodes!.ids) as Float64Array;
const RF = ["reaction_force_x", "reaction_force_y", "reaction_force_z"];
const near = (a: ArrayLike<number>, b: readonly number[], tol = 1e-6) => a.length === b.length && b.every((x, i) => Math.abs(a[i]! - x) <= tol);

/** One record at `at` along +x, `len` long, anchored as given. */
function record(at: readonly number[], len: number, anchor: number): Float32Array {
  const r = new Float32Array(ARROW_STRIDE);
  r.set(at, ARROW.tip);
  r.set([1, 0, 0], ARROW.dir);
  r[ARROW.len] = len;
  r.set([1, 1, 1], ARROW.rgb);
  r[ARROW.heads] = 1;
  r[ARROW.anchor] = anchor;
  return r;
}

test("the record ends with its anchor; tip is 0 and tail is 1", () => {
  assert.equal(ARROW_STRIDE, 15);
  assert.equal(ARROW.anchor, ARROW_STRIDE - 1);
  assert.deepEqual(ANCHOR, { tip: 0, tail: 1 });
});

test("every builder writes tip-anchored records: the loads and the reactions point at their nodes", () => {
  const loads = buildLoads3D(reduce(loaded, { type: "setLoads", on: true }), blobs, { shown: shownRuleOf(reduce(loaded, { type: "setLoads", on: true })) });
  assert.ok(loads.arrows.length > 0, "the fixture has load arrows");
  const nodeIds = blobs.put("test/anchor/ids", ids);
  const stage = { id: "s0", name: "", kind: "static", time: [0], nodal: RF, refusedNodal: [], nodeIds, gauss: [], unread: [] };
  const s: State = {
    ...loaded,
    results: { path: "r.ladruno", version: "test", sourceType: null, lineage: null, partial: null, stages: [stage] } as never,
    phase: { ...loaded.phase, at: { kind: "results", stage: 0, step: 0 } },
    reactions: { ...loaded.reactions, on: true, allNodes: true },
  };
  const rows = Object.fromEntries(RF.map((n, c) => [n, new Float64Array(ids.length).fill(c + 1)]));
  const reactions = buildReactions3D(s, blobs, rows, ids);
  assert.ok(reactions.arrows.length > 0);
  for (const a of [loads.arrows, reactions.arrows]) {
    for (let o = 0; o < a.length; o += ARROW_STRIDE) assert.equal(a[o + ARROW.anchor], ANCHOR.tip);
  }
  // The layer hands the field to the shader.
  const layer = new ReactionsLayer();
  layer.sync(s, blobs, null, { stage: 0, step: 0, nodal: rows });
  const g = layer.lines.geometry as THREE.InstancedBufferGeometry;
  assert.equal(g.getAttribute("aAnchor").count, reactions.count);
  assert.equal(g.getAttribute("aAnchor").getX(0), ANCHOR.tip);
  layer.dispose();
});

test("the support glyphs' per-node thinning records follow the record layout", () => {
  // buildSupports3D thins one record per supported node; a literal one stride short would shift every
  // record after the first. Each glyph takes its node's level, so a level outside 0..THIN_LEVELS means a shifted read.
  const s = reduce(loaded, { type: "setSupports", on: true });
  const g = buildSupports3D(s, blobs);
  assert.equal((g.arrows.length + g.arcs.length) % ARROW_STRIDE, 0, "whole records");
  assert.ok(g.arrows.length + g.arcs.length > 0, "the fixture has supports");
  for (const a of [g.arrows, g.arcs]) {
    for (let o = 0; o < a.length; o += ARROW_STRIDE) {
      assert.ok(a[o + ARROW.level]! >= 0 && a[o + ARROW.level]! <= THIN_LEVELS, `level ${a[o + ARROW.level]}`);
      assert.equal(a[o + ARROW.anchor], ANCHOR.tip);
    }
  }
});

test("the CPU twin: a tip-anchored arrow ends at its point, a tail-anchored one starts there", () => {
  const none = new Float32Array(0);
  const tip = expandArrows({ arrows: record([5, 0, 0], 2, ANCHOR.tip), combs: none }, 0.5);
  assert.ok(near(tip.conePositions.subarray(0, 3), [5, 0, 0]), "the head's tip is the point");
  assert.ok(near(tip.linePositions.subarray(0, 3), [3, 0, 0]), "the shaft starts len behind it");
  const tail = expandArrows({ arrows: record([5, 0, 0], 2, ANCHOR.tail), combs: none }, 0.5);
  assert.ok(near(tail.linePositions.subarray(0, 3), [5, 0, 0]), "the shaft starts at the point");
  assert.ok(near(tail.conePositions.subarray(0, 3), [7, 0, 0]), "the head's tip is len ahead of it");
});

test("the CPU twin is the instance shader at nominal size: the layer's own template vertices, placed by the compiled shader's formula", () => {
  class Probe extends ArrowLayer {
    draw(a: Float32Array, c: Float32Array) {
      return drew(this.root, () => this.upload(a, c, 1));
    }
  }
  const layer = new Probe();
  // What the GPU computes, as the compiled shaders state it: the tip moved by the anchor, each template vertex placed
  // from it along the arrow by (x L + y H) and across it by z H, and the parts a record does not ask for hidden.
  const glsl = compiledShader(layer.lines).vertexShader;
  for (const line of [
    "vec4 mvTip = vec4( mvAt.xyz + dV * ( aAnchor * L ), 1.0 );",
    "vec4 mvPosition = vec4( mvTip.xyz - dV * ( aShape.x * L + aShape.y * H ) + across * ( aShape.z * H ), 1.0 );",
    "bool hidden = ( aPart == 1.0 && aBar != 1.0 ) || ( aPart == 3.0 && aBar != 2.0 ) || ( aPart == 2.0 && aHeads < 1.5 ) || ( uThin > 0.5 && aLevel < need );",
  ]) {
    assert.equal(glsl.split(line).length, 2, `the compiled arrow shader holds, once: ${line}`);
  }
  const combGlsl = compiledShader(layer.combs).vertexShader;
  for (const line of ["vec3 dV = length( dir ) > 0.5 ? normalize( mat3( modelViewMatrix ) * dir ) : vec3( 0.0 );", "vec4 mvPosition = vec4( mvTip.xyz - dV * L, 1.0 );"]) {
    assert.equal(combGlsl.split(line).length, 2, `the compiled comb shader holds, once: ${line}`);
  }

  // That formula in JS at nominal size (L = len, H = min(headLen, len)), over the template the layer uploads. The
  // shader turns `across` toward the camera; the twin fixes it in a plane, so the same unit normal is used here.
  const headLen = 0.5;
  const placed = (o: { geometry: THREE.BufferGeometry }, r: Float32Array, perPrimitive: number): number[] => {
    const shape = o.geometry.getAttribute("aShape"), part = o.geometry.getAttribute("aPart");
    const dir = [r[ARROW.dir]!, r[ARROW.dir + 1]!, r[ARROW.dir + 2]!];
    const L = r[ARROW.len]!, H = Math.min(headLen, L);
    const tip = [0, 1, 2].map((c) => r[ARROW.tip + c]! + dir[c]! * (r[ARROW.anchor]! * L));
    const side = Math.abs(dir[2]!) < 0.9 ? [-dir[1]!, dir[0]!, 0] : [0, -dir[2]!, dir[1]!];
    const n = Math.hypot(...side);
    assert.ok(Math.abs(side[0]! * dir[0]! + side[1]! * dir[1]! + side[2]! * dir[2]!) < 1e-6, "across is perpendicular to the arrow");
    const out: number[] = [];
    for (let v = 0; v < shape.count; v += perPrimitive) {
      const p = part.getX(v);
      const hidden = (p === 1 && r[ARROW.bar] !== 1) || (p === 3 && r[ARROW.bar] !== 2) || (p === 2 && r[ARROW.heads]! < 1.5);
      if (hidden) continue;
      const prim: number[] = [];
      for (let k = v; k < v + perPrimitive; k++) {
        assert.equal(part.getX(k), p, "a primitive's vertices share its part");
        for (let c = 0; c < 3; c++) prim.push(tip[c]! - dir[c]! * (shape.getX(k) * L + shape.getY(k) * H) + (side[c]! / n) * (shape.getZ(k) * H));
      }
      // A shaft no longer than its head has no length left to draw: the twin leaves that segment out.
      if (perPrimitive === 2 && Math.hypot(prim[3]! - prim[0]!, prim[4]! - prim[1]!, prim[5]! - prim[2]!) < 1e-9) continue;
      out.push(...prim);
    }
    return out;
  };
  const none = new Float32Array(0);
  const cases: { what: string; at: number[]; dir: number[]; len: number; heads: number; bar: number; anchor: number }[] = [
    { what: "a load", at: [5, 0, 0], dir: [1, 0, 0], len: 2, heads: 1, bar: BAR.none, anchor: ANCHOR.tip },
    { what: "a moment's double head with an SP bar, along z", at: [1, 2, 3], dir: [0, 0, -1], len: 3, heads: 2, bar: BAR.sp, anchor: ANCHOR.tip },
    { what: "a reaction with its tick", at: [0, -1, 4], dir: [0.6, 0.8, 0], len: 2.5, heads: 1, bar: BAR.tick, anchor: ANCHOR.tip },
    { what: "a tail-anchored vector", at: [2, 2, 2], dir: [0, 0.6, 0.8], len: 1.5, heads: 1, bar: BAR.none, anchor: ANCHOR.tail },
    { what: "an arrow shorter than its head", at: [0, 0, 0], dir: [0, 1, 0], len: 0.3, heads: 2, bar: BAR.sp, anchor: ANCHOR.tail },
  ];
  for (const c of cases) {
    const r = record(c.at, c.len, c.anchor);
    r.set(c.dir, ARROW.dir);
    r[ARROW.heads] = c.heads;
    r[ARROW.bar] = c.bar;
    assert.equal(layer.draw(r, none), true);
    const twin = expandArrows({ arrows: r, combs: none }, headLen);
    const lines = placed(layer.lines, r, 2), heads = placed(layer.cones, r, 3);
    assert.ok(near(twin.linePositions, lines, 1e-5), `${c.what}: shaft and marks\n${[...twin.linePositions]}\n${lines}`);
    assert.ok(near(twin.conePositions, heads, 1e-5), `${c.what}: heads\n${[...twin.conePositions]}\n${heads}`);
    assert.equal(heads.length, 9 * c.heads, `${c.what}: ${c.heads} head(s)`);
  }
  // A comb bar joins its two arrows' drawn tails; an end with no direction stays at its point.
  const comb = new Float32Array(COMB_STRIDE);
  comb.set([0, 0, 3, 0, 0, -1, 2, 4, 0, 3, 0, 0, 0, 9, 1, 1, 1]);
  assert.equal(layer.draw(none, comb), true);
  const end = layer.combs.geometry.getAttribute("aEnd");
  assert.deepEqual([end.count, end.getX(0), end.getX(1)], [2, 0, 1], "one vertex per end: A then B");
  assert.ok(near(expandArrows({ arrows: none, combs: comb }, headLen).linePositions, [0, 0, 5, 4, 0, 3]));
  layer.dispose();
});

test("the shader moves a tail-anchored tip by the drawn shaft L, so SIZING_EXPR stays the one sizing source", () => {
  // The shafts' vertex shader as three compiles it; the heads are placed by the same source.
  const layer = new ArrowLayer();
  const src = compiledShader(layer.lines).vertexShader;
  assert.equal(compiledShader(layer.cones).vertexShader, src);
  layer.dispose();
  assert.match(src, /vec4 mvAt = modelViewMatrix \* vec4\( aTip, 1\.0 \);/);
  assert.match(src, /float L = shaftLength\( aLen, wpp \);/);
  assert.match(src, /vec4 mvTip = vec4\( mvAt\.xyz \+ dV \* \( aAnchor \* L \), 1\.0 \);/);
  assert.ok(src.includes(SIZING_EXPR.shaft), "shaftLength is SIZING_EXPR.shaft");
  // The pixel scale is measured at the record's point, not at the moved tip.
  assert.match(src, /float wpp = worldPerPixel\( mvAt \);/);
  // And the moved tip is what every vertex is placed from: assigned once, never reset to the point,
  // and the only base of the drawn position (a mutation to `mvTip = mvAt` or to `mvAt.xyz - ...` fails here).
  assert.equal(src.match(/\bmvTip\s*=/g)?.length, 1, "mvTip is assigned once");
  assert.match(src, /vec4 mvPosition = vec4\( mvTip\.xyz /, "the drawn position is placed from the moved tip");
  assert.equal(src.match(/mvAt\.xyz/g)?.length, 1, "the point is used only to place the tip");
});

test("the layer uploads a tail-anchored record's anchor to the shader", () => {
  class Probe extends ArrowLayer {
    draw(a: Float32Array) {
      return drew(this.root, () => this.upload(a, new Float32Array(0), 1));
    }
  }
  const layer = new Probe();
  assert.equal(layer.draw(new Float32Array([...record([0, 0, 0], 1, ANCHOR.tip), ...record([1, 0, 0], 1, ANCHOR.tail)])), true);
  for (const o of [layer.lines, layer.cones]) {
    const a = (o.geometry as THREE.InstancedBufferGeometry).getAttribute("aAnchor");
    assert.deepEqual([a.getX(0), a.getX(1)], [ANCHOR.tip, ANCHOR.tail]);
  }
  layer.dispose();
});
