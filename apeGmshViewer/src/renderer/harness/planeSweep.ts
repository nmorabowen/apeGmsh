// The plane-count sweep (ADR 0143 S0): `npm run measure -- <model.h5> --uncapped --planes-sweep`.
// It moved here from a throwaway probe (frame time against 0..96 three.js clipping planes) so the
// maintainer can re-run it on the ledger machine. The orbit is the measure orbit's turntable.

import * as THREE from "three";
import { offsetRange, type Box } from "../../state/clip.ts";
import { nextFrame, type HarnessContext } from "./context.ts";

/** The plane counts of the sweep. */
export const SWEEP_COUNTS = [0, 6, 12, 24, 32, 48, 64, 96] as const;
const FRAMES = 150;
const WARMUP = 10;

export interface SweepRow {
  planes: number;
  firstFrameMs: number;
  medianMs: number;
  p90Ms: number;
  /** the program's link or compile error at this count, or null */
  shaderError: string | null;
}

export interface PlaneSweep {
  gpu: string;
  maxFragmentUniformVectors: number;
  canvas: [number, number];
  frames: number;
  rows: SweepRow[];
}

/**
 * `n` planes that keep every fragment of `box` (the worst case: every fragment runs every test), at
 * varied normals. three.js keeps the side where dot(normal, p) + constant >= 0.
 */
export function keepAllPlanes(n: number, box: Box): THREE.Plane[] {
  const planes: THREE.Plane[] = [];
  for (let i = 0; i < n; i++) {
    const t = (i + 0.5) / Math.max(n, 1);
    const nrm = new THREE.Vector3(Math.cos(7 * t), Math.sin(7 * t), Math.cos(3 * t)).normalize();
    const r = offsetRange([nrm.x, nrm.y, nrm.z], box);
    // r.min is the low end of the box along nrm; one box-diagonal-percent of margin keeps it all
    planes.push(new THREE.Plane(nrm, -r.min + 0.01 * (r.max - r.min) + 1e-6));
  }
  return planes;
}

/**
 * The sweep, on the loaded model: one orbit of FRAMES frames per count. Each frame is `renderNow` and a
 * 1-pixel `gl.readPixels`, the GPU sync (`gl.finish()` does not block in Chromium: a run with it read ~0 ms).
 *
 * The planes go on `renderer.clippingPlanes` (three.js' global planes), deliberately bypassing the store:
 * the store refuses a 7th active plane (state/clip.ts MAX_ACTIVE_PLANES, which this slice does not change).
 * The shader cost is the same loop over the same uniforms as for per-material planes.
 */
export async function planeSweep(ctx: HarnessContext): Promise<PlaneSweep> {
  const { viewport } = ctx;
  const box = viewport.sliderBox();
  if (!box) throw new Error("plane sweep: no mesh");
  const renderer = viewport.renderer;
  const gl = renderer.getContext() as WebGL2RenderingContext;
  const px = new Uint8Array(4);
  const target = viewport.nav.target.clone();
  let shaderErr: string | null = null;
  const before = renderer.debug.onShaderError;
  renderer.debug.onShaderError = (g, p, vs, fs) => {
    shaderErr = String(g.getProgramInfoLog(p) || g.getShaderInfoLog(fs) || g.getShaderInfoLog(vs) || "link failed").slice(0, 160);
  };
  const frame = (dYaw: number) => {
    viewport.nav.orbit(target, dYaw, 0);
    viewport.renderNow();
    gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
  };
  const rows: SweepRow[] = [];
  try {
    for (const n of SWEEP_COUNTS) {
      renderer.clippingPlanes = keepAllPlanes(n, box);
      shaderErr = null;
      await nextFrame();
      const t0 = performance.now();
      frame(0); // every material recompiles for a new plane count
      const firstFrameMs = performance.now() - t0;
      for (let i = 0; i < WARMUP; i++) frame(0.01);
      const ms: number[] = [];
      for (let i = 0; i < FRAMES; i++) {
        const t = performance.now();
        frame((2 * Math.PI) / FRAMES);
        ms.push(performance.now() - t);
      }
      ms.sort((a, b) => a - b);
      rows.push({ planes: n, firstFrameMs, medianMs: ms[Math.floor(ms.length / 2)]!, p90Ms: ms[Math.floor(ms.length * 0.9)]!, shaderError: shaderErr });
    }
  } finally {
    renderer.clippingPlanes = [];
    renderer.debug.onShaderError = before;
    viewport.renderNow();
  }
  const dbg = gl.getExtension("WEBGL_debug_renderer_info");
  return {
    gpu: dbg ? String(gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL)) : String(gl.getParameter(gl.RENDERER)),
    maxFragmentUniformVectors: Number(gl.getParameter(gl.MAX_FRAGMENT_UNIFORM_VECTORS)),
    canvas: [renderer.domElement.width, renderer.domElement.height],
    frames: FRAMES,
    rows,
  };
}
