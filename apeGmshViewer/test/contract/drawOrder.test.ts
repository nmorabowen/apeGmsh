// ADR 0145 S8c: what draws over what. three draws the opaque objects of one render order in the order their materials were
// made, and the blended ones (at one depth) in the order the objects were: so of two layers that tie in depth, the one
// built again last draws over the other. O1 compares the order on every gesture (./sceneSnapshot.ts `drawOrder`); its two
// runs share the registry's order and what each layer is built from, so the order itself is held here.

import assert from "node:assert/strict";
import { after, test } from "node:test";
import * as THREE from "three";
import { fieldsOf } from "../../src/state/contour.ts";
import type { ParticleFrame } from "../../src/renderer/particles.ts";
import type { Event } from "../../src/state/types.ts";
import { drawnBy } from "./headless.ts";
import { groupsOf, viewportOn } from "./meshDrawings.ts";
import { BASELINE } from "./baseline.ts";
import { differences, DRAW_ORDER, ORDER_BY_HISTORY, snapshot } from "./sceneSnapshot.ts";
import { thick } from "./shellThickness.ts";

const closers: (() => void)[] = [];
after(() => closers.forEach((close) => close()));
type Rig = Awaited<ReturnType<typeof viewportOn>>;

/** The names of what is drawn, in draw order: every opaque object, then every blended one. */
const order = (r: Rig): { opaque: string[]; blended: string[] } => {
  const s = drawnBy(r.v.viewport), names = (k: string) => s[k]!.meta.split(" > ").map((p) => p.split("/").at(-1)!.replace(/#0$/, ""));
  return { opaque: names(DRAW_ORDER[0]), blended: names(DRAW_ORDER[1]) };
};
/** `names` are all in `list`, in this order. */
const inOrder = (list: readonly string[], names: readonly string[], what: string): void => assert.deepEqual(list.filter((n) => names.includes(n)), names, what);

const EXTRUDE = (on: boolean): Event => ({ type: "toggleExtrudeFrames", on });
const OFFSETS = (on: boolean): Event => ({ type: "toggleShowOffsets", on });
/** What builds a drawing of the mesh again, each alone, and back. */
const switches = (r: Rig): [string, Event[]][] => {
  const field = fieldsOf(r.h.store.get().results!.stages[0]!)[0]!;
  const contour: Event[] = [{ type: "setContourField", field: field.name, component: field.components[0]!.key }, { type: "setColourBy", by: "contour" }];
  const hidden = groupsOf(r.h.store.get()).slice(0, 1);
  return [
    ["the theme", [{ type: "setTheme", theme: "light" }]],
    ["the theme back", [{ type: "setTheme", theme: "dark" }]],
    ["by role", [{ type: "setColourBy", by: "role" }]],
    ["by the contour", contour],
    ["by group", [{ type: "setColourBy", by: "group" }]],
    ["the extrusion switched", [EXTRUDE(!r.h.store.get().visibility.extrudeFrames)]],
    ["the extrusion switched back", [EXTRUDE(r.h.store.get().visibility.extrudeFrames)]],
    ["the offsets switched", [OFFSETS(!r.h.store.get().visibility.showOffsets)]],
    ["the offsets switched back", [OFFSETS(r.h.store.get().visibility.showOffsets)]],
    ["a group hidden", [{ type: "setHidden", hidden: true, decls: hidden }]],
    ["all shown", [{ type: "showAll" }]],
  ];
};

test("the offset lines draw over the lines, and their joints over both, as it opens and after each switch", async () => {
  const r = await viewportOn(closers, "ladruno_hinges3d.h5", "ladruno_hinges3d.ladruno");
  inOrder(order(r).opaque, ["lines", "offsetLines", "offsetJoints"], "as it opens");
  let all = 0;
  for (const [what, events] of switches(r)) {
    await r.go(events);
    const { visibility } = r.h.store.get(), { opaque } = order(r);
    // Every segment of this fixture extrudes: no lines then.
    const drawn = [...(visibility.extrudeFrames ? [] : ["lines"]), ...(visibility.showOffsets ? ["offsetLines", "offsetJoints"] : [])].filter((n) => what !== "a group hidden" || opaque.includes(n));
    inOrder(opaque, drawn, what);
    if (drawn.length === 3) all++;
  }
  assert.ok(all >= 7, `the three are drawn together after most switches (${all})`);
});

for (const opacity of [1, 0.4]) {
  test(`the extruded frames draw before the faces, and the outline edges after both, at opacity ${opacity}, as it opens and after each switch`, async () => {
    const r = await viewportOn(closers, "deform_2d.h5", "deform_2d.ladruno");
    await r.go([EXTRUDE(true), { type: "setOpacity", value: opacity }]);
    const check = (what: string) => {
      const { opaque, blended } = order(r), extruded = r.h.store.get().visibility.extrudeFrames;
      const has = (list: string[], names: string[]) => inOrder(list, names.filter((n) => extruded || !n.startsWith("frame")), what);
      if (opacity < 1) has(blended, ["frameFaces", "frameEdges", "faces", "edges"]);
      else {
        has(opaque, ["frameFaces", "faces"]);
        has(blended, ["frameEdges", "edges"]);
      }
      // The plain lines are built with the frames or after them.
      if (opacity === 1) has(opaque, ["frameFaces", "lines"]);
    };
    check("extruded");
    for (const [what, events] of switches(r)) {
      if (what === "a group hidden") continue; // one group holds every face: nothing of them is drawn
      await r.go(events);
      check(what);
    }
  });
}

for (const first of ["the mesh", "the particles"] as const) {
  test(`particles beside a model draw over its faces and lines and their grid over them, ${first} made first, after each switch`, async () => {
    const r = await viewportOn(closers, "ladruno_frame3d.h5", "ladruno_frame3d.ladruno");
    const frame = (stageKey: string, n: number): ParticleFrame => ({ stageKey, ndm: 3, positions: new Float64Array(3 * n), ids: new Float64Array(n), scalar: null, rgb: null, picked: [], range: null, cmap: "viridis", grid: { origin: [0, 0, 0], cellSize: [1, 1, 1], numCells: [1, 1, 1] }, fit: false });
    const over = new Set<string>();
    const check = (after: string) => {
      const { opaque } = order(r), mesh = opaque.filter((n) => ["lines", "frameFaces", "faces"].includes(n));
      for (const n of mesh) over.add(n);
      inOrder(opaque, [...mesh, "particles", "particle grid"], after);
    };
    r.v.viewport.showParticles(frame("a", 4));
    // The mesh's materials made after the particles', then the particles' again after them.
    if (first === "the particles") await r.go([{ type: "setTheme", theme: "light" }, { type: "setTheme", theme: "dark" }]);
    check("both drawn");
    for (const [after, events] of switches(r)) {
      await r.go(events);
      check(after);
    }
    r.v.viewport.showParticles(frame("a", 9));
    check("more particles");
    r.v.viewport.showParticles(frame("b", 4));
    check("another stage");
    assert.deepEqual([...over].sort(), ["faces", "frameFaces", "lines"], "each drawing of the mesh was drawn under them");
  });
}

test("the shell slab draws after the faces it thickens and its rims after it, with the outline edges last, after each switch", async () => {
  const shim = thick(200);
  try {
    const r = await viewportOn(closers, "ladruno_shells3d.h5", "ladruno_shells3d.ladruno");
    await r.go([EXTRUDE(true), { type: "setOpacity", value: 0.4 }]);
    const slab = ["faces", "shellSlab", "shellSlabEdges", "edges"];
    inOrder(order(r).blended, slab, "extruded");
    for (const [what, events] of switches(r)) {
      await r.go(events);
      if (what === "a group hidden") continue;
      inOrder(order(r).blended, r.h.store.get().visibility.extrudeFrames ? slab : ["faces", "edges"], what);
    }
  } finally {
    shim.off();
  }
});

const NODES: Event = { type: "setNodes", on: true }, GAUSS: Event = { type: "setGaussPoints", on: true };
// ladruno_hinges3d draws lines, extruded frames and offsets; ladruno_frame3d lines, extruded frames and faces. Both have
// beam stations on their nodes: a node marker and a Gauss marker of one depth.
for (const [model, mesh] of [["ladruno_hinges3d", ["lines", "extrudedFrames", "offsets"]], ["ladruno_frame3d", ["lines", "extrudedFrames", "surfaces"]]] as const) {
  for (const [what, cards] of [["the nodes switched on first", [NODES, GAUSS]], ["the Gauss points first", [GAUSS, NODES]]] as const) {
    test(`${model}, ${what}: the node markers draw over the mesh (#3456) and the Gauss markers over them, after each switch`, async () => {
      const r = await viewportOn(closers, `${model}.h5`, `${model}.ladruno`);
      for (const e of cards) await r.go([e]);
      const over = new Set<string>();
      const check = (after: string) => {
        const drawn = drawnBy(r.v.viewport)[DRAW_ORDER[0]]!.meta.split(" > ").map((p) => /\/(\w+)\.root#0\//.exec(p)?.[1] ?? p);
        const nodes = drawn.indexOf("nodes"), gauss = drawn.indexOf("gauss");
        assert.ok(nodes >= 0 && gauss >= 0, `${after}: both markers are drawn`);
        assert.ok(gauss > nodes, `${after}: the Gauss markers draw after the node markers (${drawn})`);
        for (const layer of mesh) {
          if (!drawn.includes(layer)) continue;
          over.add(layer);
          assert.ok(nodes > drawn.lastIndexOf(layer), `${after}: the node markers draw after ${layer} (${drawn})`);
        }
      };
      check("both on");
      for (const [after, events] of switches(r)) {
        await r.go(events);
        if (after !== "a group hidden") check(after); // its nodes or its stations may go with it
      }
      assert.deepEqual([...over].sort(), [...mesh].sort(), "each drawing of the mesh was drawn under the markers");
    });
  }
}

test("ORDER_BY_HISTORY only shrinks: each pair of layers is drawn in both orders, by two ways to one state", async () => {
  const wayOf = async (model: string, events: Event[]) => {
    const r = await viewportOn(closers, `${model}.h5`, `${model}.ladruno`);
    for (const e of events) await r.go([e]);
    return drawnBy(r.v.viewport);
  };
  const ways: Record<string, [string, Event[], Event[]]> = {
    "lines,surfaces": ["deform_2d", [OFFSETS(false)], [OFFSETS(true), OFFSETS(false)]],
  };
  assert.deepEqual(ORDER_BY_HISTORY.map(String).sort(), Object.keys(ways).sort(), "each pair has its two ways here");
  assert.deepEqual([...BASELINE.orderByHistory].sort(), Object.keys(ways).sort(), "each pair is one scripts/adr0145-baseline.json `orderByHistory` names");
  for (const pair of ORDER_BY_HISTORY) {
    const [model, one, other] = ways[String(pair)]!;
    const a = await wayOf(model, one), b = await wayOf(model, other);
    assert.deepEqual(differences(a, b), [], `${pair}: one state, but for the order`);
    const layers = (s: typeof a) => s[DRAW_ORDER[0]]!.meta.split(" > ").flatMap((p) => pair.filter((l) => p.includes(`/${l}.root#0/`)));
    assert.deepEqual([...new Set(layers(a))].sort(), [...pair].sort(), `${pair}: both are drawn`);
    assert.notDeepEqual(layers(a), layers(b), `${pair}: fixed, delete it from scripts/adr0145-baseline.json \`orderByHistory\`, and its two ways here`);
  }
});

test("self-test: ORDER_BY_HISTORY excuses the order of its two layers only, never the order inside one of them", () => {
  const scene = (first: string, then: string) => {
    const root = new THREE.Scene(), made = new Map<string, THREE.Group>();
    for (const path of [first, then]) {
      const [layer, name] = path.split("/") as [string, string];
      const group = made.get(layer) ?? new THREE.Group(), mesh = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial());
      group.name = `${layer}.root`;
      mesh.name = name;
      made.set(layer, group);
      root.add(group.add(mesh));
    }
    return snapshot(root);
  };
  const swap = (a: string, b: string) => differences(scene(a, b), scene(b, a)).map((d) => d.at);
  for (const [a, b] of ORDER_BY_HISTORY) {
    assert.deepEqual(swap(`${a}/x`, `${b}/y`), [], `${a} and ${b}: excused`);
    for (const layer of [a, b]) {
      assert.deepEqual(swap(`${layer}/x`, `${layer}/y`), [DRAW_ORDER[0]], `two objects of ${layer}: reported`);
      assert.deepEqual(swap(`${layer}/x`, "other/y"), [DRAW_ORDER[0]], `${layer} and a layer of no pair: reported`);
    }
  }
});

test("self-test: the snapshot reports an order that differs, by the group's order, the render order and what was made last", () => {
  const mesh = (name: string, transparent = false) => {
    const m = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial({ transparent }));
    m.name = name;
    return m;
  };
  const scene = (...objects: THREE.Object3D[]) => snapshot(new THREE.Scene().add(...objects));
  const drawn = (s: ReturnType<typeof snapshot>) => DRAW_ORDER.map((k) => s[k]!.meta);
  for (const transparent of [false, true]) {
    const a = mesh("a", transparent), b = mesh("b", transparent), a2 = mesh("a", transparent), k = transparent ? 1 : 0;
    assert.equal(drawn(scene(b, a))[k], "Scene/a#0 > Scene/b#0", "made first, drawn first");
    assert.deepEqual(differences(scene(a, b), scene(a2, b)), [{ at: DRAW_ORDER[k], what: "Scene/a#0 before Scene/b#0 live, after it fresh" }]);
    a.renderOrder = 1;
    assert.equal(drawn(scene(a, b))[k], "Scene/b#0 > Scene/a#0", "a higher render order later");
    const g = new THREE.Group();
    g.renderOrder = 2;
    assert.equal(drawn(scene(g.add(b), a))[k], "Scene/a#0 > Scene/Group#0/b#0", "a group's order first");
  }
});
