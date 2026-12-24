// What the viewport takes from the page (ADR 0145 S1): the WebGL renderer, the
// selection halo drawn with it, where key events arrive, the animation frame
// and the resize observer. `pageHost` is the app's, and does what the
// viewport's constructor did before the seam, in the same order. A test hands
// `Viewport` its own host (test/contract/scene.test.ts: a renderer that records
// its renders, a frame queue it flushes, no DOM), so a real viewport runs in
// Node through `onState`.

import * as THREE from "three";
import { DARK, toHexNumber } from "../theme/tokens.ts";
import type { ListenTarget } from "./navigation.ts";
import { SelectionHalo } from "./selection.ts";

/** The halo calls the viewport makes (selection.ts `SelectionHalo`). */
export type Halo = Pick<SelectionHalo, "setTheme" | "resize" | "render" | "release" | "pulse" | "pulsing" | "dispose">;

export interface ViewportHost {
  /** the renderer, its canvas not yet placed on the page */
  renderer(): THREE.WebGLRenderer;
  /** the selection halo drawn with `renderer` */
  halo(renderer: THREE.WebGLRenderer): Halo;
  /** where key events arrive (the navigator's shortcuts) */
  readonly keys: ListenTarget;
  /** run `fn` before the next paint */
  frame(fn: () => void): void;
  /** call `fn` whenever `element` changes size; the returned function stops it */
  observeSize(element: HTMLElement, fn: () => void): () => void;
  /** a layer threw and is hidden (layers/registry.ts): the app logs it and goes on, a test's host throws it */
  layerFailed(label: string, err: unknown): void;
}

/** The page's host: a WebGL canvas at the device pixel ratio, the window's keys, `requestAnimationFrame` and a `ResizeObserver`. */
export function pageHost(): ViewportHost {
  return {
    renderer: () => {
      const r = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
      r.setPixelRatio(window.devicePixelRatio);
      r.setClearColor(toHexNumber(DARK.bg0), 0);
      // V4e1: the section planes are per material (renderer/clip.ts), never the renderer's global ones.
      r.localClippingEnabled = true;
      return r;
    },
    halo: (renderer) => new SelectionHalo(renderer),
    keys: window,
    frame: (fn) => void requestAnimationFrame(fn),
    observeSize: (element, fn) => {
      const o = new ResizeObserver(fn);
      o.observe(element);
      return () => o.disconnect();
    },
    layerFailed: (label, err) => console.error(`apeGmshViewer: not drawn: ${label}:`, err),
  };
}

/** The GPU a renderer draws on, as WebGL names it (the measure mode records it). */
export function gpuName(renderer: THREE.WebGLRenderer): string {
  const gl = renderer.getContext();
  const ext = gl.getExtension("WEBGL_debug_renderer_info");
  return ext ? String(gl.getParameter(ext.UNMASKED_RENDERER_WEBGL)) : String(gl.getParameter(gl.RENDERER));
}
