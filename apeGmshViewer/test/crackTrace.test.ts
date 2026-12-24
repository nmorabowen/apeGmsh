// The crack-line tracer (state/crackTrace.ts) on the four fields CRACK_PLOTS_SPEC.md §5.3 names, where the right
// answer is known without the app: (a) a uniform field gives parallel straight lines at least dsep apart; (b) a radial
// field around a point gives spokes that stop at the uncracked edge; (c) sign flips of the axes change nothing;
// (d) a hole stops the lines. Then (#3467) the lines that come back to themselves: rings, spirals, and the lines that
// only pass near themselves.

import assert from "node:assert/strict";
import { test } from "node:test";
import { traceCracks, traceParamsFor, type Polyline } from "../src/state/crackTrace.ts";

const H = 1;
const P = traceParamsFor(H, 0.05);

/** A square grid of points at pitch H over [0, n) x [0, n), with a trace and an opening from (x, y). */
function grid(n: number, at: (x: number, y: number) => { t: [number, number]; w: number } | null) {
  const p: number[] = [], t: number[] = [], w: number[] = [];
  for (let i = 0; i < n; i++)
    for (let j = 0; j < n; j++) {
      const x = i * H, y = j * H;
      const f = at(x, y);
      if (!f) continue;
      p.push(x, y);
      t.push(...f.t);
      w.push(f.w);
    }
  return { p, t, w };
}

const pts = (l: Polyline) => Array.from({ length: l.w.length }, (_, k) => [l.xy[2 * k]!, l.xy[2 * k + 1]!] as const);

test("(a) a uniform field: straight lines along it, parallel, at least dsep apart", () => {
  const g = grid(20, () => ({ t: [1, 0], w: 1 }));
  const lines = traceCracks(g.p, g.t, g.w, P);
  assert.ok(lines.length >= 5, `${lines.length} lines`);
  const ys: number[] = [];
  for (const l of lines) {
    const ps = pts(l);
    const y0 = ps[0]![1];
    for (const [, y] of ps) assert.ok(Math.abs(y - y0) < 1e-9, "straight along x");
    ys.push(y0);
    const span = ps[ps.length - 1]![0] - ps[0]![0];
    assert.ok(span > 15 * H, `a line runs across the panel (${span})`);
  }
  ys.sort((a, b) => a - b);
  for (let k = 1; k < ys.length; k++) assert.ok(ys[k]! - ys[k - 1]! >= P.dsep - 1e-9, `spacing ${ys[k]! - ys[k - 1]!} >= dsep ${P.dsep}`);
});

test("(b) a radial field: spokes through the centre's direction, stopping at the uncracked edge", () => {
  const c = 10, R = 6;
  const g = grid(21, (x, y) => {
    const dx = x - c, dy = y - c, r = Math.hypot(dx, dy);
    return { t: r > 0 ? [dx / r, dy / r] : [1, 0], w: r <= R ? 1 : 0 };
  });
  const lines = traceCracks(g.p, g.t, g.w, P);
  assert.ok(lines.length >= 4, `${lines.length} spokes`);
  for (const l of lines) {
    for (const [x, y] of pts(l)) assert.ok(Math.hypot(x - c, y - c) <= R + P.rmax, `a spoke stops near the cracked edge (r = ${Math.hypot(x - c, y - c)})`);
    // Radial: the line's end-to-end direction points through the centre's neighbourhood.
    const ps = pts(l);
    const [ax, ay] = ps[0]!, [bx, by] = ps[ps.length - 1]!;
    const lx = bx - ax, ly = by - ay;
    const cross = Math.abs((c - ax) * ly - (c - ay) * lx) / Math.hypot(lx, ly);
    assert.ok(cross < 2 * H, `the spoke's line passes within 2 pitches of the centre (${cross})`);
  }
});

test("(c) sign flips of the axes change nothing", () => {
  const at = (x: number, y: number) => ({ t: [Math.cos(0.3 + 0.02 * y), Math.sin(0.3 + 0.02 * y)] as [number, number], w: 1 + 0.1 * x });
  const a = grid(15, at);
  const b = grid(15, (x, y) => {
    const f = at(x, y);
    return (x + y) % 2 ? { t: [-f.t[0], -f.t[1]], w: f.w } : f;
  });
  const la = traceCracks(a.p, a.t, a.w, P);
  const lb = traceCracks(b.p, b.t, b.w, P);
  assert.equal(la.length, lb.length);
  la.forEach((l, i) => {
    assert.equal(l.w.length, lb[i]!.w.length);
    l.xy.forEach((v, k) => assert.ok(Math.abs(v - lb[i]!.xy[k]!) < 1e-9));
  });
});

test("(d) a hole stops the lines: none enters it", () => {
  const hole = (x: number, y: number) => x >= 8 && x <= 11 && y >= 8 && y <= 11;
  const g = grid(20, (x, y) => (hole(x, y) ? null : { t: [1, 0], w: 1 }));
  const lines = traceCracks(g.p, g.t, g.w, P);
  assert.ok(lines.length > 0);
  for (const l of lines) for (const [x, y] of pts(l)) assert.ok(!(x > 8 + P.rmax && x < 11 - P.rmax && y > 8 + P.rmax && y < 11 - P.rmax), `(${x}, ${y}) is inside the hole`);
  // The rows through the hole are split: lines end on both sides of it.
  const through = lines.filter((l) => pts(l).every(([, y]) => y > 8.5 && y < 10.5));
  assert.ok(through.every((l) => pts(l).every(([x]) => x < 9.5) || pts(l).every(([x]) => x > 9.5)), "no line crosses the hole");
});

test("uncracked points seed nothing; a line shorter than minLen is dropped", () => {
  assert.deepEqual(traceCracks([0, 0, 1, 0], [1, 0, 1, 0], [0.01, 0.01], P), []);
  assert.deepEqual(traceCracks([0, 0], [1, 0], [1], { ...P, minLen: 10 }), []);
});

// -- lines that come back to themselves (#3467) -----------------------------------------------------------------------

/** Points on a square grid of pitch `h` over [-R, R] where `r0 <= r <= r1`, with the trace angle `at` gives there. */
function ringField(h: number, r0: number, r1: number, at: (x: number, y: number, r: number) => number, w: (x: number, y: number) => number = () => 1e-3) {
  const p: number[] = [], t: number[] = [], o: number[] = [];
  for (let x = -r1; x <= r1; x += h)
    for (let y = -r1; y <= r1; y += h) {
      const r = Math.hypot(x, y);
      if (r < r0 || r > r1) continue;
      const a = at(x, y, r);
      p.push(x, y);
      t.push(Math.cos(a), Math.sin(a));
      o.push(w(x, y));
    }
  return { p, t, w: o, params: traceParamsFor(h, 1e-6) };
}
const trace = (f: ReturnType<typeof ringField>) => traceCracks(f.p, f.t, f.w, f.params);
/** The turns a line makes about the origin, signed. */
const winding = (l: Polyline) => {
  let a = 0;
  const ps = pts(l);
  for (let k = 1; k < ps.length; k++) {
    const [x0, y0] = ps[k - 1]!, [x1, y1] = ps[k]!;
    a += Math.atan2(x0 * y1 - y0 * x1, x0 * x1 + y0 * y1);
  }
  return a / (2 * Math.PI);
};
const TANGENT = (x: number, y: number) => Math.atan2(x, -y);

/**
 * Where a line comes back to itself: the pairs of its points less than a step apart, the line's direction at each within
 * the largest turn of the other (`same`) or not (`cross`).
 */
function returns(l: Polyline, step: number, maxTurn: number) {
  const ps = pts(l), n = ps.length;
  assert.ok(n < 20000, `a line of ${n} points: it never ended`);
  const dir = ps.map((_, k) => {
    const [a, b] = [ps[Math.max(0, k - 1)]!, ps[Math.min(n - 1, k + 1)]!];
    return Math.atan2(b[1] - a[1], b[0] - a[0]);
  });
  const same: [number, number][] = [], cross: [number, number][] = [];
  for (let i = 0; i < n; i++)
    for (let k = i + 2; k < n; k++) {
      if (Math.hypot(ps[i]![0] - ps[k]![0], ps[i]![1] - ps[k]![1]) >= 0.999 * step) continue;
      const turn = Math.abs(Math.atan2(Math.sin(dir[i]! - dir[k]!), Math.cos(dir[i]! - dir[k]!)));
      if (turn < 0.5 * maxTurn) same.push([i, k]);
      else if (turn > 1.5 * maxTurn) cross.push([i, k]);
    }
  return { same, cross };
}

test("#3467: a ring's lines close: each goes round once and ends where it began", () => {
  // The issue's field: points on a 0.25 m grid with 1 <= r <= 3 m, cracks tangential.
  for (const w of [() => 1e-3, (x: number, y: number) => 1e-3 * (1 + 0.5 * Math.sin(3 * x) * Math.cos(2 * y))]) {
    const f = ringField(0.25, 1, 3, TANGENT, w);
    assert.equal(f.w.length, 396);
    const lines = trace(f);
    assert.ok(lines.length >= 8 && lines.length <= 11, `${lines.length} rings 0.2 m apart over 2 m`);
    for (const l of lines) {
      const ps = pts(l), r = Math.hypot(...ps[0]!);
      assert.deepEqual(ps[ps.length - 1], ps[0], "the last point is the first");
      assert.ok(Math.abs(Math.abs(winding(l)) - 1) < 1e-9, `${winding(l)} turns`);
      for (const [x, y] of ps) assert.ok(Math.abs(Math.hypot(x, y) - r) < 0.1, "on its circle");
    }
  }
});

/** The 2 x 2 Gauss points of 0.5 m quads over [-R, R] x [-R, R] that lie `inside`: the trace angle `at`, scattered by up to `scatter` degrees, a share `swap` of them turned by 90. */
function quadField(R: number, inside: (x: number, y: number) => boolean, at: (x: number, y: number) => number, scatter: number, rnd: () => number, swap = 0) {
  const p: number[] = [], t: number[] = [], w: number[] = [], g = 0.25 / Math.sqrt(3);
  for (let i = -R; i < R; i += 0.5)
    for (let j = -R; j < R; j += 0.5)
      for (const a of [-g, g])
        for (const b of [-g, g]) {
          const x = i + 0.25 + a, y = j + 0.25 + b;
          if (!inside(x, y)) continue;
          const angle = at(x, y) + (scatter * Math.PI * (rnd() + rnd() - 1)) / 180 + (rnd() < swap ? Math.PI / 2 : 0);
          p.push(x, y);
          t.push(Math.cos(angle), Math.sin(angle));
          w.push(1e-3);
        }
  return { p, t, w, params: traceParamsFor(0.25, 1e-6) };
}
const random = (seed: number) => () => (seed = (seed * 16807) % 2147483647) / 2147483647;
/** Tangential to the level lines of `f`. */
const around = (f: (x: number, y: number) => number) => (x: number, y: number) => {
  const e = 1e-5;
  return Math.atan2(f(x + e, y) - f(x - e, y), f(x, y - e) - f(x, y + e));
};
const lengthOf = (l: Polyline) => pts(l).reduce((s, [x, y], k, a) => (k ? s + Math.hypot(x - a[k - 1]![0], y - a[k - 1]![1]) : 0), 0);

/** Fields whose lines go round: round a column, an ellipse, two columns one by one and then both, and a spiral whose turns are 0.05 to 0.23 m apart (lines may come to 0.1). */
const ROUND = {
  spiral: (n: number, rnd: () => number) => quadField(4, (x, y) => Math.hypot(x, y) > 0.8 && Math.hypot(x, y) < 3.7, (x, y) => TANGENT(x, y) - Math.atan(0.01), n, rnd),
  round: (n: number, rnd: () => number) => quadField(4, (x, y) => Math.hypot(x, y) > 0.8 && Math.hypot(x, y) < 3.7, TANGENT, n, rnd),
  ellipse: (n: number, rnd: () => number) => quadField(8, (x, y) => Math.hypot(x / 2.5, y) > 0.8 && Math.hypot(x / 2.5, y) < 3, around((x, y) => (x * x) / 6.25 + y * y), n, rnd),
  "two columns": (n: number, rnd: () => number) =>
    quadField(6, (x, y) => Math.min(Math.hypot(x - 1.5, y), Math.hypot(x + 1.5, y)) > 0.8 && Math.hypot(x / 1.4, y) < 3.7, around((x, y) => Math.log(Math.hypot(x - 1.5, y) * Math.hypot(x + 1.5, y))), n, rnd),
};

test("#3467: rings and tight spirals, their directions scattered or not: no more is drawn than evenly spaced lines need, and no point is left out", () => {
  for (const [name, field] of Object.entries(ROUND))
    for (const scatter of [0, 3, 6, 10, 20])
      for (let seed = 1; seed <= 6; seed++) {
        const f = field(scatter, random(seed)), { dsep } = f.params, lines = trace(f), what = `${name}, ${scatter} degrees, seed ${seed}`;
        // Each point stands for 0.25 x 0.25 m; lines dsep apart need its area over dsep.
        const ink = lines.reduce((s, l) => s + lengthOf(l), 0) / ((f.w.length * 0.0625) / dsep);
        assert.ok(ink > 0.7 && ink < (name === "spiral" ? 1.4 : 1.25), `${what}: ${ink.toFixed(2)} x the length evenly spaced lines need`);
        const all = lines.flatMap((l) => l.xy);
        const near = (x: number, y: number) => {
          for (let k = 0; k < all.length; k += 2) if ((all[k]! - x) ** 2 + (all[k + 1]! - y) ** 2 < dsep * dsep) return true;
          return false;
        };
        for (let i = 0; i < f.w.length; i++) assert.ok(near(f.p[2 * i]!, f.p[2 * i + 1]!), `${what}: no line near point ${i}`);
        for (const l of lines) {
          // Closed at its start without a hook, or not closed.
          const ps = pts(l), n = ps.length;
          if (ps[0]![0] !== ps[n - 1]![0] || ps[0]![1] !== ps[n - 1]![1]) continue;
          const [a, b, c] = [ps[n - 3]!, ps[n - 2]!, ps[n - 1]!], u = Math.atan2(b[1] - a[1], b[0] - a[0]), v = Math.atan2(c[1] - b[1], c[0] - b[0]);
          assert.ok(Math.cos(u - v) > Math.cos(f.params.maxTurn) - 1e-9, `${what}: the join turns ${((Math.abs(u - v) * 180) / Math.PI).toFixed(0)} degrees`);
        }
      }
});

/**
 * Fields whose lines never come beside themselves after a whole turn, scattered by 3 and by 20 degrees: the lines and the points
 * on them, over two seeds, as the tracer gave them at e1037e801, before it ended a line that comes back to itself.
 */
const OPEN = {
  "a wide spiral": [(n: number, rnd: () => number) => quadField(6, (x, y) => Math.hypot(x, y) > 0.8 && Math.hypot(x, y) < 5.7, (x, y) => TANGENT(x, y) - Math.atan(0.1), n, rnd), [[14, 21691], [14, 22051], [22, 19809], [24, 20355]]],
  hairpins: [(n: number, rnd: () => number) => quadField(4, (x, y) => Math.hypot(x, y) < 3.9, (x, y) => 0.5 * Math.atan2(y, x), n, rnd), [[32, 8946], [34, 9072], [37, 8903], [38, 9205]]],
  "S-shapes": [(n: number, rnd: () => number) => quadField(5, (_, y) => Math.abs(y) < 2.5, (x, y) => 0.5 * (Math.atan2(y - 0.8, x - 1) - Math.atan2(y + 0.8, x + 1)), n, rnd), [[37, 9588], [34, 9194], [40, 9505], [40, 9712]]],
  "steep waves": [(n: number, rnd: () => number) => quadField(5, () => true, (x) => 2.4 * Math.sin(1.1 * x), n, rnd), [[185, 18281], [183, 18160], [197, 18454], [200, 18534]]],
  hyperbolic: [(n: number, rnd: () => number) => quadField(4, () => true, (x, y) => -Math.atan2(y, x), n, rnd), [[74, 11685], [73, 11519], [75, 11527], [78, 11938]]],
  "straight, 5% turned by 90 degrees": [(n: number, rnd: () => number) => quadField(4, () => true, () => 0.3, n, rnd, 0.05), [[78, 12658], [69, 11511], [71, 12178], [75, 12002]]],
} as const;

test("#3467: hairpins, S-shapes and wide spirals are traced as before, to their ends", () => {
  for (const [name, [field, want]] of Object.entries(OPEN)) {
    const got = [3, 20].flatMap((scatter) => [1, 2].map((seed) => trace(field(scatter, random(seed))))).map((ls) => [ls.length, ls.reduce((s, l) => s + l.w.length, 0)]);
    assert.deepEqual(got, want, name);
  }
});

test("#3467: a line that winds onto a ring stops there, and is not drawn over itself", () => {
  // The cracks turn towards the circle r = 2: every line off it winds onto it.
  const f = ringField(0.25, 1, 3, (x, y, r) => TANGENT(x, y) + 0.4 * (r - 2), (x, y) => 1e-3 * (1 + Math.hypot(x, y)));
  const lines = trace(f);
  const wound = lines.filter((l) => Math.abs(winding(l)) > 1.2);
  assert.ok(wound.length > 0, "a line winds onto the circle");
  for (const l of lines) {
    const { same } = returns(l, f.params.step, f.params.maxTurn), n = l.w.length;
    for (const [i, k] of same) assert.ok(i < 3 || k > n - 4, `points ${i} and ${k} of ${n}: the line runs over itself`);
  }
});

test("#3467: a spiral whose turns are further apart than separate lines must be is not cut: it runs from edge to edge", () => {
  const k = 0.1;
  const f = ringField(0.25, 1, 6, (x, y) => TANGENT(x, y) - Math.atan(k));
  const l = trace(f)[0]!;
  const ps = pts(l), radii = [Math.hypot(...ps[0]!), Math.hypot(...ps[ps.length - 1]!)].sort((a, b) => a - b);
  // r = r0 exp(k theta), from the inner edge to the outer: more than two turns.
  const turns = Math.log(radii[1]! / radii[0]!) / k / (2 * Math.PI);
  assert.ok(radii[0]! < 1.1 && radii[1]! > 5.9, `from r = ${radii[0]} to ${radii[1]}`);
  assert.ok(turns > 2 && Math.abs(Math.abs(winding(l)) - turns) < 0.1, `${winding(l)} turns, ${turns} from the closed form`);
});

test("#3467: over random fields, no line runs over itself; one that crosses itself, or comes back the other way, goes on", () => {
  const rnd = random(1);
  let crossed = 0;
  for (let q = 0; q < 240; q++) {
    const noise = [0, 0.35, 0.7, 1.2, 3][q % 5]!, index = [1, 0.5, -0.5][q % 3]!, turn = [0, -0.02, 0.1, 1][q % 4]! + (index === 1 ? Math.PI / 2 : 0);
    const f = ringField(0.25, 0.3 + rnd(), 1.5 + rnd(), (x, y) => index * Math.atan2(y, x) + turn + noise * (rnd() - 0.5), () => 1e-3 * (0.2 + rnd()));
    for (const l of trace(f)) {
      const { same, cross } = returns(l, f.params.step, f.params.maxTurn), n = l.w.length;
      for (const [i, k] of same) assert.ok(i < 3 || k > n - 4, `field ${q}: points ${i} and ${k} of ${n}: the line runs over itself`);
      if (cross.some(([i, k]) => i > 4 && k < n - 5)) crossed++;
    }
  }
  assert.ok(crossed > 0, "some line crosses itself and goes on");
});

test("#3467: a line that comes back to itself with no net turn, as a figure of eight does, ends too", () => {
  // Cracks in every direction on a 9 x 9 grid; this one of some 38,000 has a line that goes round for ever and turns back as much as it turns.
  const rnd = random(38480 * 7919);
  const p: number[] = [], t: number[] = [], w: number[] = [];
  for (let i = 0; i < 9; i++)
    for (let j = 0; j < 9; j++) {
      const a = Math.PI * rnd();
      p.push(i * 0.25, j * 0.25);
      t.push(Math.cos(a), Math.sin(a));
      w.push(1e-3 * (0.2 + rnd()));
    }
  const lines = traceCracks(p, t, w, { ...traceParamsFor(0.25, 1e-6), maxSteps: 3000 });
  assert.ok(Math.max(...lines.map((l) => l.w.length)) < 1000, `${lines.map((l) => l.w.length)} points`);
});

test("#3467: a line of tens of thousands of points is traced, not a stack overflow", () => {
  const n = 7000;
  const p: number[] = [], t: number[] = [], w: number[] = [];
  for (let i = 0; i < n; i++) {
    p.push(i, 0);
    t.push(1, 0);
    w.push(i === 0 ? 2 : 1);
  }
  const lines = traceCracks(p, t, w, P);
  assert.equal(lines.length, 1);
  assert.ok(lines[0]!.w.length > 60000, `${lines[0]!.w.length} points`);
});
