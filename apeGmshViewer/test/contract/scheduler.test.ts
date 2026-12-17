// ADR 0145 D4 (S7a): the scene digest (src/renderer/sceneDigest.ts) and the scheduler that asks for a frame iff a pass
// of state-driven writes changed it, held to closed-form cases: each kind of write the digest must see changes it, and
// each it must not (a hidden object, the camera, nothing) leaves it. The viewport's whole behaviour is O2's and O7's
// (scene.test.ts, incremental.test.ts); this file also holds the `.requestRender()` call-site ratchet.

import assert from "node:assert/strict";
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join, relative } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import * as THREE from "three";
import { FrameScheduler, SceneDigest } from "../../src/renderer/sceneDigest.ts";
import { BASELINE } from "./baseline.ts";

/** A scene of one of each kind of drawable the digest walks: a mesh, lines under a group, a light, a camera. */
function scene() {
  const root = new THREE.Scene();
  const position = new THREE.BufferAttribute(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]), 3);
  const geometry = new THREE.BufferGeometry().setAttribute("position", position);
  const shader = new THREE.ShaderMaterial({ uniforms: { uSize: { value: 2 }, uTint: { value: new THREE.Color(1, 0, 0) } } });
  const mesh = new THREE.Mesh(geometry, shader);
  const group = new THREE.Group();
  // alphaTest above 0 already: three bumps the version when it crosses 0, which would hide the field (see its case).
  const linesMaterial = new THREE.LineBasicMaterial({ alphaTest: 0.25 });
  const lines = new THREE.LineSegments(new THREE.BufferGeometry().setAttribute("position", new THREE.BufferAttribute(new Float32Array(6), 3)), linesMaterial);
  group.add(lines);
  // Wide lines (LineSegments2) draw from one interleaved buffer through two attributes, instanced.
  const interleaved = new THREE.InstancedInterleavedBuffer(new Float32Array(12), 6);
  const wide = new THREE.InstancedBufferGeometry();
  wide.setAttribute("instanceStart", new THREE.InterleavedBufferAttribute(interleaved, 3, 0));
  wide.setAttribute("instanceEnd", new THREE.InterleavedBufferAttribute(interleaved, 3, 3));
  wide.instanceCount = 2;
  const wideLines = new THREE.Mesh(wide, new THREE.MeshBasicMaterial());
  const instances = new THREE.InstancedMesh(new THREE.BufferGeometry().setAttribute("position", new THREE.BufferAttribute(new Float32Array(9), 3)), new THREE.MeshBasicMaterial(), 3);
  const texture = new THREE.Texture();
  const mapped = new THREE.MeshBasicMaterial({ map: texture });
  const textured = new THREE.Mesh(new THREE.BufferGeometry().setAttribute("position", new THREE.BufferAttribute(new Float32Array(9), 3)), mapped);
  // The node points' patch keeps its uniforms on userData.nodeUniforms (renderer/nodes.ts).
  const pointsMaterial = new THREE.PointsMaterial({ size: 4 });
  pointsMaterial.userData["nodeUniforms"] = { nodeRim: { value: new THREE.Color(0, 0, 0) }, nodeRimAt: { value: 0.5 } };
  const points = new THREE.Points(new THREE.BufferGeometry().setAttribute("position", new THREE.BufferAttribute(new Float32Array(3), 3)), pointsMaterial);
  instances.setColorAt(0, new THREE.Color(1, 0, 0));
  // An indexed geometry in groups, under a lit material, and an object placed by its matrix.
  const indexed = new THREE.BufferGeometry().setAttribute("position", new THREE.BufferAttribute(new Float32Array(12), 3));
  indexed.setIndex([0, 1, 2, 0, 2, 3]);
  indexed.addGroup(0, 3, 0);
  indexed.addGroup(3, 3, 0);
  const lit = new THREE.MeshStandardMaterial({ emissive: 0x000000 });
  const fixed = new THREE.Mesh(indexed, lit);
  fixed.matrixAutoUpdate = false;
  const dashed = new THREE.LineDashedMaterial();
  const dashes = new THREE.LineSegments(new THREE.BufferGeometry().setAttribute("position", new THREE.BufferAttribute(new Float32Array(6), 3)), dashed);
  const light = new THREE.HemisphereLight(0xffffff, 0x000000, 1);
  root.fog = new THREE.Fog(0xffffff, 1, 10);
  const camera = new THREE.PerspectiveCamera();
  root.add(mesh, group, wideLines, instances, textured, points, fixed, dashes, light, camera);
  return { root, position, geometry, shader, mesh, group, lines, linesMaterial, interleaved, wide, instances, texture, mapped, pointsMaterial, indexed, lit, fixed, dashed, light, camera };
}

test("SceneDigest: every write the GPU draws from changes the digest; a hidden object, the camera and nothing do not", () => {
  const d = new SceneDigest();
  const cases: [string, (s: ReturnType<typeof scene>) => void, boolean][] = [
    ["nothing", () => {}, false],
    ["a buffer written in place (needsUpdate)", (s) => void (s.position.needsUpdate = true), true],
    ["a buffer replaced", (s) => void s.geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(9), 3)), true],
    ["the draw range", (s) => s.geometry.setDrawRange(0, 2), true],
    ["an object hidden", (s) => void (s.mesh.visible = false), true],
    ["an object moved", (s) => void s.mesh.position.set(1, 0, 0), true],
    ["an object added", (s) => void s.group.add(new THREE.Group()), true],
    ["a material's version (needsUpdate)", (s) => void (s.linesMaterial.needsUpdate = true), true],
    ["a material's colour", (s) => void s.linesMaterial.color.set(0x00ff00), true],
    ["a material's opacity", (s) => void (s.linesMaterial.opacity = 0.5), true],
    ["a uniform's number", (s) => void (s.shader.uniforms["uSize"]!.value = 3), true],
    ["a uniform's colour, in place", (s) => void (s.shader.uniforms["uTint"]!.value as THREE.Color).set(0x0000ff), true],
    ["a shader patch's uniform (userData.uniforms)", (s) => void (s.linesMaterial.userData["uniforms"] = { uHead: { value: 4 } }), true],
    ["the selection halo's layer", (s) => void s.lines.layers.enable(3), true],
    ["the clear colour (the background)", (s) => void (s.root.background = new THREE.Color(0xffffff)), true],
    // Each field the walk mixes, alone (review of #3431: a field whose line could be deleted with every test green).
    ["an interleaved buffer written in place (data.version: the deformed wide lines)", (s) => void (s.interleaved.needsUpdate = true), true],
    ["an interleaved buffer replaced", (s) => {
      const next = new THREE.InstancedInterleavedBuffer(new Float32Array(12), 6);
      s.wide.setAttribute("instanceStart", new THREE.InterleavedBufferAttribute(next, 3, 0));
      s.wide.setAttribute("instanceEnd", new THREE.InterleavedBufferAttribute(next, 3, 3));
    }, true],
    ["an instanced geometry's instance count alone", (s) => void (s.wide.instanceCount = 1), true],
    ["an InstancedMesh's count alone", (s) => void (s.instances.count = 2), true],
    ["an InstancedMesh's matrices written in place", (s) => void (s.instances.instanceMatrix.needsUpdate = true), true],
    ["a material's map swapped", (s) => void (s.mapped.map = new THREE.Texture()), true],
    ["a texture written in place (version)", (s) => void (s.texture.needsUpdate = true), true],
    ["a node uniform (userData.nodeUniforms)", (s) => void ((s.pointsMaterial.userData["nodeUniforms"] as { nodeRimAt: { value: number } }).nodeRimAt.value = 0.75), true],
    ["a node uniform's colour, in place", (s) => void (s.pointsMaterial.userData["nodeUniforms"] as { nodeRim: { value: THREE.Color } }).nodeRim.value.set(1, 1, 1), true],
    ["a points material's size", (s) => void (s.pointsMaterial.size = 6), true],
    ["a material hidden (material.visible)", (s) => void (s.linesMaterial.visible = false), true],
    ["a material made transparent", (s) => void (s.linesMaterial.transparent = true), true],
    ["a material's side", (s) => void (s.mapped.side = THREE.DoubleSide), true],
    // The rest of the walk's fields, each alone (round 2 of the review: a line whose deletion left every case green).
    ["an object rotated", (s) => void s.mesh.quaternion.set(0, 0, Math.SQRT1_2, Math.SQRT1_2), true],
    ["an object scaled", (s) => void s.mesh.scale.set(2, 1, 1), true],
    ["an object placed by its matrix (matrixAutoUpdate off)", (s) => void s.fixed.matrix.makeTranslation(1, 0, 0), true],
    ["an object's render order", (s) => void (s.mesh.renderOrder = 5), true],
    ["an object replaced by one drawing the same geometry and material", (s) => {
      s.group.remove(s.lines);
      s.group.add(new THREE.LineSegments(s.lines.geometry, s.linesMaterial));
    }, true],
    ["a geometry replaced by one holding the same attributes", (s) => {
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", s.lines.geometry.getAttribute("position"));
      s.lines.geometry = g;
    }, true],
    ["a material replaced by its clone", (s) => void (s.lines.material = s.linesMaterial.clone()), true],
    ["an index written in place", (s) => void (s.indexed.index!.needsUpdate = true), true],
    ["an index replaced", (s) => void s.indexed.setIndex([0, 1, 3, 0, 3, 2]), true],
    ["a group's count", (s) => void (s.indexed.groups[1]!.count = 2), true],
    ["a group's start", (s) => void (s.indexed.groups[1]!.start = 2), true],
    ["a group's material index", (s) => void (s.indexed.groups[1]!.materialIndex = 1), true],
    ["an interleaved attribute's offset", (s) => void s.wide.setAttribute("instanceEnd", new THREE.InterleavedBufferAttribute(s.interleaved, 3, 2)), true],
    ["an interleaved attribute's item size", (s) => void s.wide.setAttribute("instanceEnd", new THREE.InterleavedBufferAttribute(s.interleaved, 2, 3)), true],
    ["an InstancedMesh's colours written in place", (s) => void (s.instances.instanceColor!.needsUpdate = true), true],
    ["a lit material's emissive", (s) => void s.lit.emissive.set(0x330000), true],
    ["a light's colour", (s) => void s.light.color.set(0xff0000), true],
    ["a light's intensity", (s) => void (s.light.intensity = 0.5), true],
    ["a hemisphere light's ground colour", (s) => void s.light.groundColor.set(0x00ff00), true],
    ["the fog's colour", (s) => void (s.root.fog as THREE.Fog).color.set(0x000000), true],
    ["a line material's width", (s) => void (s.linesMaterial.linewidth = 3), true],
    ["a material's alpha test", (s) => void (s.linesMaterial.alphaTest = 0.5), true],
    ["a material's blending", (s) => void (s.linesMaterial.blending = THREE.AdditiveBlending), true],
    ["a dashed line's dash", (s) => void (s.dashed.dashSize = 7), true],
    ["a dashed line's gap", (s) => void (s.dashed.gapSize = 7), true],
    ["a material's depth test", (s) => void (s.linesMaterial.depthTest = false), true],
    ["a material's depth write", (s) => void (s.linesMaterial.depthWrite = false), true],
    ["a material's vertex colours", (s) => void (s.linesMaterial.vertexColors = true), true],
    ["a material's colour write", (s) => void (s.linesMaterial.colorWrite = false), true],
    ["a material's wireframe", (s) => void (s.mapped.wireframe = true), true],
    ["a points material's size attenuation", (s) => void (s.pointsMaterial.sizeAttenuation = false), true],
    ["the camera moved", (s) => void s.camera.position.set(5, 5, 5), false],
    ["a frame-driven writer's own subtree (userData.frameDriven) laid out", (s) => {
      s.group.userData["frameDriven"] = true;
      const before = d.of(s.root);
      s.lines.position.set(2, 0, 0);
      (s.lines.geometry.getAttribute("position") as THREE.BufferAttribute).needsUpdate = true;
      assert.equal(d.of(s.root), before, "what a frame-driven writer owns is outside the digest (ADR 0145 D4)");
    }, true],
    ["a write under a hidden group", (s) => {
      s.group.visible = false;
      const before = d.of(s.root);
      (s.lines.geometry.getAttribute("position") as THREE.BufferAttribute).needsUpdate = true;
      s.linesMaterial.color.set(0xff00ff);
      assert.equal(d.of(s.root), before, "a hidden subtree's writes draw nothing");
    }, true],
  ];
  const failures: string[] = [];
  for (const [what, write, differs] of cases) {
    const s = scene();
    const before = d.of(s.root);
    assert.equal(d.of(s.root), before, `${what}: the digest of an unchanged scene is stable`);
    write(s);
    if ((d.of(s.root) !== before) !== differs) failures.push(`${what}: the digest ${differs ? "did not change" : "changed"}`);
  }
  assert.deepEqual(failures, [], failures.join("\n"));
});

test("SceneDigest: the extras (the theme, the section planes moved in place) are digested", () => {
  const d = new SceneDigest();
  const s = scene();
  const planes = [new THREE.Plane(new THREE.Vector3(1, 0, 0), 0)];
  const before = d.of(s.root, ["dark", planes]);
  assert.notEqual(d.of(s.root, ["light", planes]), before, "the theme");
  planes[0]!.constant = 0.5;
  assert.notEqual(d.of(s.root, ["dark", planes]), before, "a plane moved in place");
});

test("SceneDigest fails open, loudly: a uniform of a kind it does not know changes the digest on every walk, and warns once", (t) => {
  const warned: string[] = [];
  t.mock.method(console, "warn", (m: string) => void warned.push(m));
  const d = new SceneDigest();
  const s = scene();
  s.shader.uniforms["uOdd"] = { value: new Map() };
  const a = d.of(s.root);
  assert.notEqual(d.of(s.root), a, "an unknown kind is never a skipped frame");
  assert.equal(warned.length, 1, "reported once per digest");
  assert.match(warned[0]!, /a value of kind Map is not digested/);
});

test("FrameScheduler: a frame iff a pass changed the digest; nested passes are one; a pending frame is not asked again", () => {
  let value = "a", pending = false, requests = 0, digests = 0;
  const f = new FrameScheduler(
    () => (digests++, value),
    () => pending,
    () => void (requests++, (pending = true)),
  );
  /** The frame on its way is drawn. */
  const draw = () => {
    pending = false;
    f.drawn();
  };
  f.pass(() => {});
  assert.equal(requests, 1, "nothing drawn yet: the first pass asks for the first frame");
  draw();
  digests = 0;
  f.pass(() => {});
  assert.equal(requests, 1, "a pass that changed nothing asks for no frame");
  assert.equal(digests, 1, "the frame drawn was the scheduler's own: its digest is known, one walk (the pass's end)");
  f.pass(() => {
    f.pass(() => void (value = "b"));
    assert.equal(requests, 1, "an inner pass decides nothing");
  });
  assert.equal(requests, 2, "the outer pass's change: one frame");
  digests = 0;
  f.pass(() => void (value = "c"));
  assert.equal(requests, 2, "a frame is on its way: not asked again");
  assert.equal(digests, 0, "and the digest is not walked");
  draw();
  digests = 0;
  f.pass(() => void (value = "c"));
  assert.equal(requests, 2, "the frame drew c (written while it was on its way): a pass that leaves c asks for none");
  assert.equal(digests, 2, "that frame drew writes the scheduler had not digested: the pass walks its start and its end");
  assert.throws(() => f.pass(() => {
    value = "d";
    throw new Error("planted");
  }), /planted/);
  assert.equal(requests, 3, "a pass that threw after writing still asks for the frame of what it wrote");
  draw();
  // A write outside a pass that asks for its own frame (a hover mark): the frame draws e, which the scheduler never saw.
  value = "e";
  f.external();
  pending = true;
  draw();
  f.pass(() => {});
  assert.equal(requests, 3, "after a frame asked for outside a pass, a pass that changed nothing asks for none");
});

const src = fileURLToPath(new URL("../../src", import.meta.url));

function tsFiles(dir: string): string[] {
  return readdirSync(dir).flatMap((n) => {
    const p = join(dir, n);
    return statSync(p).isDirectory() ? tsFiles(p) : p.endsWith(".ts") ? [p] : [];
  });
}

test("the `.requestRender()` call sites only shrink: their count is the baseline's requestRender (ADR 0145 D4, D8)", () => {
  const sites = tsFiles(src).flatMap((f) => {
    const n = readFileSync(f, "utf8").match(/\.requestRender\(\)/g)?.length ?? 0;
    return n ? [`${relative(src, f).replaceAll("\\", "/")}: ${n}`] : [];
  });
  const total = sites.reduce((a, s) => a + Number(s.split(": ")[1]), 0);
  assert.equal(
    total,
    BASELINE.requestRender,
    `${total} .requestRender() call sites (${sites.join(", ")}), the pin is ${BASELINE.requestRender}: a state-driven write needs no call (the digest scheduler asks for its frame), so lower the pin when one goes; a new one is a maintainer gate (ADR 0145 D8)`,
  );
});
