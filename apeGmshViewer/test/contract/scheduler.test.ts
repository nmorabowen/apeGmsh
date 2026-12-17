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
  const linesMaterial = new THREE.LineBasicMaterial();
  const lines = new THREE.LineSegments(new THREE.BufferGeometry().setAttribute("position", new THREE.BufferAttribute(new Float32Array(6), 3)), linesMaterial);
  group.add(lines);
  const camera = new THREE.PerspectiveCamera();
  root.add(mesh, group, new THREE.HemisphereLight(0xffffff, 0x000000, 1), camera);
  return { root, position, geometry, shader, mesh, group, lines, linesMaterial, camera };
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
