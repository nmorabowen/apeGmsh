// The vertex shader three.js compiles for a material the app patches: the
// material's own `onBeforeCompile`, run on three's shader for that material,
// as the renderer runs it before it compiles the program (test/nodes.test.ts
// probes the node markers the same way). The tests read production's shader
// text and uniforms from here, never a second assembly of the same strings.

import * as THREE from "three";

export interface CompiledShader {
  vertexShader: string;
  fragmentShader: string;
  /** the uniforms the patch hands the program */
  uniforms: Record<string, { value: unknown }>;
}

/** `o`'s material, compiled as far as its `onBeforeCompile`: `lib` names three's shader for it (a line or a basic mesh is `basic`). */
export function compiledShader(o: { material: THREE.Material | THREE.Material[] }, lib: keyof typeof THREE.ShaderLib = "basic"): CompiledShader {
  if (Array.isArray(o.material)) throw new Error("compiledShader: one material per object");
  const source = THREE.ShaderLib[lib]!;
  const shader: CompiledShader = { uniforms: {}, vertexShader: source.vertexShader, fragmentShader: source.fragmentShader };
  o.material.onBeforeCompile(shader as never, undefined as never);
  return shader;
}
