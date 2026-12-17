// ADR 0145 D7, O6: reference goldens. apeGmsh's Python `Results` (not the viewer's reader, not its kernels) computed,
// for a few (stage, step, scale) cases of two fixtures, where every sampled node is deformed to, the nodal values a
// contour colours from, and the elements of every physical group (fixtures/scene.golden.json, written by
// tests/fixtures/ladruno/make_viewer_scene_golden.py; tests/results/test_viewer_scene_golden.py holds that the file
// is what the script gives). The viewer, driven as the app drives it, must put the same numbers on screen:
//
//   - `SceneInputs.points.nodes` (every node of the model, interior ones too, at x + s u) and the drawn vertices
//     (`SceneInputs.positions`, the nodes the primitives carry) are at the golden's deformed coordinates;
//   - the contour kernel (`vertexValues`, the function `contourColours` reads its values through; this test calls it
//     itself on the step's rows, it does not read the colours drawn) gives the golden's component and magnitude at
//     the node;
//   - every physical group holds the elements the golden names, and isolating it draws only those.
//
// Not covered (ADR 0145 O6 names them; the golden does not carry them yet): hinge sites, local frames, and the
// drawn element set per stage (the stage program's activation read from Python).

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { after, test } from "node:test";
import { fileURLToPath } from "node:url";
import type { SceneInputs } from "../../src/renderer/sceneInputs.ts";
import { columnOf, MAGNITUDE, vertexValues } from "../../src/state/contour.ts";
import { contourView } from "../../src/state/selectors.ts";
import type { DeclPath } from "../../src/state/types.ts";
import { opened } from "../contour/harness.ts";
import { settle, viewportOver, type Opened } from "./headless.ts";

interface Case {
  stage: number;
  stageName: string;
  step: number;
  scale: number;
  component: string;
  nodes: number[];
  base: number[];
  deformed: number[];
  values: number[];
  magnitude: number[];
}
interface GoldenFixture {
  name: string;
  model: string;
  results: string;
  reader: string;
  elementGroups: Record<string, number[]>;
  cases: Case[];
}

const fixture = (name: string) => fileURLToPath(new URL(`../../fixtures/${name}`, import.meta.url));
const GOLDEN = JSON.parse(readFileSync(fixture("scene.golden.json"), "utf8")) as { fixtures: GoldenFixture[] };

/** The viewer's name for a Python component: the native file's datasets keep the Python names, a .ladruno's are `DISPLACEMENT/Ux`. */
function viewerField(g: GoldenFixture, python: string): { field: string; component: string } {
  const field = g.reader === "native" ? "displacement" : "DISPLACEMENT";
  if (python === MAGNITUDE) return { field, component: MAGNITUDE };
  return { field, component: g.reader === "native" ? python : `DISPLACEMENT/U${python.at(-1)}` };
}

const rigs: (() => void)[] = [];
after(() => rigs.forEach((f) => f()));

async function rigOf(g: GoldenFixture): Promise<{ h: Opened; v: ReturnType<typeof viewportOver>; x: () => SceneInputs }> {
  const h = await opened(fixture(g.model), fixture(g.results));
  const v = viewportOver(h);
  rigs.push(() => {
    v.dispose();
    h.effects.dispose();
    h.host.close();
  });
  return { h, v, x: () => (v.viewport as unknown as { x: SceneInputs }).x };
}

/** The relative-or-absolute closeness the comparisons use: `tol` of `1 + |want|`. */
function near(got: number, want: number, tol: number, what: string): void {
  if (!(Math.abs(got - want) <= tol * (1 + Math.abs(want)))) assert.fail(`${what}: the viewer has ${got}, the Python side ${want}`);
}

/** What a golden is compared to, for one case: positions as drawn, the node table, and the contour's values. */
export function compareCase(
  g: GoldenFixture,
  c: Case,
  got: { table: (id: number) => readonly number[] | undefined; drawn: (id: number) => readonly (readonly number[])[]; baseOf: (id: number) => readonly number[] | undefined; contour: (key: string) => (id: number) => number | undefined },
): { table: number; drawn: number; contour: number } {
  const what = `${g.name} stage ${c.stage} step ${c.step} scale ${c.scale}`;
  const tally = { table: 0, drawn: 0, contour: 0 };
  c.nodes.forEach((id, i) => {
    const want = c.deformed.slice(3 * i, 3 * i + 3);
    const base = got.baseOf(id);
    assert.ok(base, `${what}: the viewer has no node ${id}`);
    for (let k = 0; k < 3; k++) near(base[k]!, c.base[3 * i + k]!, 1e-9, `${what}: node ${id} base axis ${k}`);
    const t = got.table(id);
    assert.ok(t, `${what}: the viewer's node table has no node ${id}`);
    for (let k = 0; k < 3; k++) near(t[k]!, want[k]!, 1e-9, `${what}: node ${id} axis ${k} in the node table`);
    tally.table++;
    for (const p of got.drawn(id)) {
      for (let k = 0; k < 3; k++) near(p[k]!, want[k]!, 2e-5, `${what}: node ${id} axis ${k} drawn`);
      tally.drawn++;
    }
  });
  for (const [key, want] of [[c.component, c.values], [MAGNITUDE, c.magnitude]] as const) {
    const read = got.contour(key);
    c.nodes.forEach((id, i) => {
      const v = read(id);
      if (v === undefined) return;
      near(v, want[i]!, 1e-9, `${what}: contour ${key} at node ${id}`);
      tally.contour++;
    });
  }
  return tally;
}

for (const g of GOLDEN.fixtures) {
  test(`O6: ${g.name}: every physical group holds the elements the Python side names, and isolating it draws only those`, async () => {
    const { h, v, x } = await rigOf(g);
    const decls = () => h.store.get().decls;
    const byPath = (p: DeclPath) => decls()[p]!.element!;
    const groups = Object.values(decls()).filter((d) => d.kind === "physical_group");
    assert.deepEqual(groups.map((d) => d.path.split("/").at(-1)!).sort(), Object.keys(g.elementGroups).sort(), "the same groups");
    // Stage 1: every group is active (stage 0 has not activated Top, the generator's program).
    h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: g.name === "contour_staged" ? 1 : 0, step: 0 } });
    await settle(h, v.viewport, "the first step");
    for (const grp of groups) {
      const name = grp.path.split("/").at(-1)!;
      const python = new Set(g.elementGroups[name]);
      const viewer = Object.values(decls()).filter((d) => d.kind === "element" && d.element!.groups.includes(grp.path));
      assert.deepEqual(viewer.map((d) => d.element!.femId).sort((a, b) => a! - b!), [...python].sort((a, b) => a - b), `group ${name}: the elements`);
      h.store.dispatch({ type: "isolate", decls: [grp.path] });
      await settle(h, v.viewport, `isolate ${name}`);
      const drawn = [...x().drawn!.elements];
      assert.ok(drawn.length > 0, `isolating ${name} draws something`);
      // An element that is in no group at all (deform_2d's boundary cells) is not hidden by the other groups' being hidden: the viewer keeps it. Whether that is right is a maintainer decision (#3421); this accepts it and asserts nothing more about those elements.
      for (const p of drawn) assert.ok(python.has(byPath(p).femId!) || byPath(p).groups.length === 0, `isolating ${name} draws element ${byPath(p).femId}, which the Python side does not put in it`);
      assert.ok(drawn.some((p) => python.has(byPath(p).femId!)), `isolating ${name} draws some of its elements`);
    }
  });

  g.cases.forEach((c, n) => {
    test(`O6: ${g.name} case ${n} (stage ${c.stage} step ${c.step} scale ${c.scale}): deformed nodes and contour values are the Python side's`, async () => {
      const { h, v, x } = await rigOf(g);
      h.store.dispatch({ type: "setDeform", on: true });
      h.store.dispatch({ type: "setDeformScale", scale: c.scale });
      h.store.dispatch({ type: "setColourBy", by: "contour" });
      h.store.dispatch({ type: "setPhase", at: { kind: "results", stage: c.stage, step: c.step } });
      await settle(h, v.viewport, "the case");
      const s = h.store.get();
      const info = s.mesh!;
      const ids = h.blobs.get(info.nodes!.ids) as Float64Array;
      const xyz = h.blobs.get(info.nodes!.xyz) as Float64Array;
      const row = new Map<number, number>(Array.from(ids, (id, i) => [id, i]));
      const moved = x().points!.nodes(ids, xyz);
      const pos = x().positions!;
      assert.notEqual(pos.key, "base", "the deformed shape is drawn");
      assert.equal(pos.scale, c.scale);
      // Where the primitives carry each node.
      const carried = new Map<number, number[][]>();
      for (const [arr, nodes] of [
        [pos.tri, h.blobs.get(info.vertexNodes.tri) as Float64Array],
        [pos.edge, h.blobs.get(info.vertexNodes.edge) as Float64Array],
        [pos.line, h.blobs.get(info.vertexNodes.line) as Float64Array],
      ] as const) {
        for (let i = 0; i < nodes.length; i++) {
          const list = carried.get(nodes[i]!) ?? [];
          list.push([arr[3 * i]!, arr[3 * i + 1]!, arr[3 * i + 2]!]);
          carried.set(nodes[i]!, list);
        }
      }
      /** The contour's value at each node the triangles carry, for one component of the field, once the viewer has it ready. */
      const contourOf = async (key: string): Promise<(id: number) => number | undefined> => {
        h.store.dispatch({ type: "setContourField", ...viewerField(g, key) });
        await settle(h, v.viewport, `the contour of ${key}`);
        const cv = contourView(h.store.get());
        assert.equal(cv.state, "ready", `the contour of ${key} is ready`);
        assert.ok(cv.state === "ready");
        const step = h.effects.currentStep()!;
        assert.equal(step.stage, c.stage);
        assert.equal(step.step, c.step);
        const rows = cv.component.datasets.map((d) => step.nodal[d]!);
        const triNodes = h.blobs.get(info.vertexNodes.tri) as Float64Array;
        const values = vertexValues(triNodes, columnOf(h.blobs.get(cv.nodeIds) as Float64Array), rows, cv.component.magnitude);
        const byNode = new Map<number, number>();
        triNodes.forEach((id, i) => byNode.set(id, values[i]!));
        return (id) => byNode.get(id);
      };
      const readers = new Map<string, (id: number) => number | undefined>();
      for (const key of [c.component, MAGNITUDE]) readers.set(key, await contourOf(key));
      const tally = compareCase(g, c, {
        table: (id) => (row.has(id) ? [moved[3 * row.get(id)!]!, moved[3 * row.get(id)! + 1]!, moved[3 * row.get(id)! + 2]!] : undefined),
        baseOf: (id) => (row.has(id) ? [xyz[3 * row.get(id)!]!, xyz[3 * row.get(id)! + 1]!, xyz[3 * row.get(id)! + 2]!] : undefined),
        drawn: (id) => carried.get(id) ?? [],
        contour: (key) => readers.get(key)!,
      });
      assert.equal(tally.table, c.nodes.length, "every sampled node is in the node table");
      assert.ok(tally.drawn > c.nodes.length / 4, `the primitives carry some of the sampled nodes (${tally.drawn} placements)`);
      assert.ok(tally.contour > c.nodes.length / 2, `the contour reads some of the sampled nodes (${tally.contour} values)`);
      // The golden's own motion is not nothing, so a viewer that drew the base would be told.
      let moves = 0;
      for (let i = 0; i < c.deformed.length; i++) if (Math.abs(c.deformed[i]! - c.base[i]!) > 1e-3) moves++;
      assert.ok(moves > c.nodes.length / 4, `the golden moves ${moves} coordinates`);
    });
  });
}

// ---------------------------------------------------------------------------
// The negative control: the comparison refuses numbers other than the golden's.

test("O6 negative control: compareCase fails on a node drawn off the golden's place, and on a wrong contour value", () => {
  const g: GoldenFixture = { name: "toy", model: "", results: "", reader: "native", elementGroups: {}, cases: [] };
  const c: Case = { stage: 0, stageName: "s", step: 0, scale: 2, component: "displacement_x", nodes: [7], base: [1, 0, 0], deformed: [3, 0, 0], values: [1], magnitude: [1] };
  const ok = {
    table: () => [3, 0, 0] as const,
    baseOf: () => [1, 0, 0] as const,
    drawn: () => [[3, 0, 0]] as const,
    contour: () => () => 1,
  };
  assert.deepEqual(compareCase(g, c, ok), { table: 1, drawn: 1, contour: 2 });
  assert.throws(() => compareCase(g, c, { ...ok, table: () => [5, 0, 0] }), /node table/);
  assert.throws(() => compareCase(g, c, { ...ok, drawn: () => [[1 + 2 * 2, 0, 0], [5, 0, 0]] }), /drawn/);
  assert.throws(() => compareCase(g, c, { ...ok, contour: () => () => 1.5 }), /contour/);
  assert.throws(() => compareCase(g, c, { ...ok, baseOf: () => [1.1, 0, 0] }), /base/);
});
