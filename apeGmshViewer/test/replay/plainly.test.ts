// What a replay says of two drawings (plainly.ts), and the looks it compares (test/contract/sceneSnapshot.ts `lookApart`).

import assert from "node:assert/strict";
import { test } from "node:test";
import * as THREE from "three";
import { differences, snapshot } from "../contract/sceneSnapshot.ts";
import { layersApart } from "./plainly.ts";
import { verdict } from "./replay.ts";

/** A scene of one layer, `name`, with `made` in it. */
function scene(name: string, ...made: THREE.Object3D[]): THREE.Scene {
  const root = new THREE.Group();
  root.name = `${name}.root`;
  return new THREE.Scene().add(root.add(...made)) as THREE.Scene;
}
const points = (xyz: number[], look: THREE.PointsMaterialParameters = {}) => new THREE.Points(new THREE.BufferGeometry().setAttribute("position", new THREE.Float32BufferAttribute(xyz, 3)), new THREE.PointsMaterial(look));
const dashed = (dashSize: number) => new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.ShaderMaterial({ uniforms: { dashSize: { value: dashSize }, long: { value: Array.from({ length: 200 }, (_, i) => i) } } }));
const apart = (a: THREE.Scene, b: THREE.Scene) => layersApart(snapshot(a), snapshot(b), ["here", "there"], 10);

test("a look's numbers are compared to the vertices' tolerance, and only the fields that differ are said", () => {
  const looks = (a: number, b: number) => differences(snapshot(scene("x", dashed(a))), snapshot(scene("x", dashed(b)))).map((d) => d.what);
  assert.deepEqual(looks(0.040829675664459187, 0.04082967566445918 + 1e-15), []);
  assert.deepEqual(looks(0.04, 0.05), ["looks u.dashSize=0.04 live, 0.05 fresh"]);
  // Hex digits are text: two colours one step apart are two.
  const coloured = (color: number) => snapshot(scene("x", points([0, 0, 0], { color })));
  assert.deepEqual(differences(coloured(0x1e5000), coloured(0x1e5001)).map((d) => d.what), ["looks color=#1e5000 live, #1e5001 fresh"]);
  // A long value is cut to where it parts, not to its beginning.
  const long = (last: number) => {
    const o = dashed(1);
    (o.material as THREE.ShaderMaterial).uniforms["long"]!.value[199] = last;
    return snapshot(scene("x", o));
  };
  assert.match(differences(long(7), long(8))[0]!.what, /^looks u\.long=\.\.\..*,7\]\.\.\. live, \.\.\..*,8\]\.\.\. fresh$/);
});

test("a sentence per layer: what differs and by how much, then where", () => {
  const [moved, ...none] = apart(scene("extrudedFrames", points([0, 0, 0, 1, 0, 0])), scene("extrudedFrames", points([0, 0, 0, 1, 0, 0.5])));
  assert.deepEqual(none, []);
  assert.equal(moved!.plain, "extruded frames, here and there: 1 of 2 points are elsewhere, by up to 0.5 (5% of the model's size)");
  assert.deepEqual(moved!.details, ["Scene/extrudedFrames.root#0/Points#0:position: [5] is 0 here, 0.5 there"]);
  assert.equal(apart(scene("hinges", points([0, 0, 0], { size: 4 })), scene("hinges", points([0, 0, 0], { size: 5 })))[0]!.plain, "hinges, here and there: another look (size)");
  assert.equal(apart(scene("hinges", points([0, 0, 0])), scene("hinges", points([0, 0, 0, 1, 1, 1])))[0]!.plain, "hinges, here and there: its points number 1 here, 2 there");
  assert.equal(apart(scene("hinges", points([0, 0, 0])), scene("hinges"))[0]!.plain, "hinges, here and there: drawn only here (Points)");
});

test("the last line: nothing found only with no lead either, and an exit code of its own for leads alone", () => {
  const lead = { layer: "hinges", what: "did not move" }, compared = ["the ends"];
  assert.deepEqual([verdict({ findings: [], leads: [], compared }).code, verdict({ findings: ["x"], leads: [lead], compared }).code, verdict({ findings: [], leads: [lead], compared }).code], [0, 1, 3]);
  assert.match(verdict({ findings: [], leads: [], compared }).says, /^Nothing found\. Compared: the ends\./);
  assert.equal(verdict({ findings: ["x"], leads: [lead], compared }).says, "1 finding above, and 1 lead above: look at the hinges first.");
  assert.doesNotMatch(verdict({ findings: [], leads: [lead], compared }).says, /Nothing found/);
});
