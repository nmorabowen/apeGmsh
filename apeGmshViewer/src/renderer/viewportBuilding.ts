// The building layers the viewport draws (ADR 0143 S3, S4): the cut's level
// traces and off-axis mark (renderer/buildingMarks.ts) and the grid overlay —
// lines, bubbles, level tags (renderer/buildingOverlay.ts). One lifecycle for
// both, so the `Viewport` class keeps a thin field (it sits at the size
// ratchet's 2,000-line limit, VR0 A5); this reads the viewport through
// `BuildingContext`, never the whole class.

import type * as THREE from "three";
import type { Box } from "../state/clip.ts";
import type { State } from "../state/types.ts";
import type { ThemeMode } from "../theme/tokens.ts";
import { BuildingMarks } from "./buildingMarks.ts";
import { BuildingOverlay } from "./buildingOverlay.ts";
import type { SectionClip } from "./clip.ts";
import type { GizmoView, Rect } from "./gizmo.ts";

/** The camera and canvas size a frame is laid out for (the viewport's `gizmoView`). */
type FrameView = Pick<GizmoView, "camera" | "width" | "height">;

/** What the overlay reads from the viewport each frame, read when it is used. */
interface BuildingContext {
  /** The orbit target: the dash is held in CSS px at its depth. */
  target(): THREE.Vector3;
  /** A building camera tween is in flight: the overlay's kept labels are frozen (§3.4.4). */
  moving(): boolean;
}

export class BuildingLayers {
  readonly marks = new BuildingMarks();
  readonly overlay = new BuildingOverlay();

  private readonly ctx: BuildingContext;

  constructor(ctx: BuildingContext) {
    this.ctx = ctx;
  }

  /** Both layers' lines in the scene (the marks' traces and the view's datums cut by the section planes alone; the overlay's Show grid set cut like the model), their SVG layers inside the canvas host. */
  mount(scene: THREE.Scene, host: HTMLElement): void {
    scene.add(this.marks.root, this.overlay.root);
    if (this.marks.layer) host.appendChild(this.marks.layer);
    if (this.overlay.layer) host.appendChild(this.overlay.layer);
  }

  /** The state's building view (and Show grid) against the slider box; true when either layer changed. */
  sync(s: State, box: Box | null): boolean {
    const marks = this.marks.sync(s.clip.view, s.building, box);
    return this.overlay.sync(s.clip.view, s.clip.showGrid, s.building, box) || marks;
  }

  /** Before the frame draws: the overlay's lines (overshoot, dash) and labels for this camera, in `free` (the whole canvas when null), against the viewport's planes. */
  frame(view: FrameView, free: Rect | null, clip: SectionClip): void {
    const rect = free ?? { left: 0, top: 0, right: view.width, bottom: view.height };
    this.overlay.frame(view.camera, view.width, view.height, rect, this.ctx.target(), this.ctx.moving(), clip);
  }

  /** After the frame: the cut's mark for this camera (hidden while the view is looked at along its axis). */
  frameMarks(view: FrameView): void {
    this.marks.frame(view.camera, view.width, view.height);
  }

  setTheme(mode: ThemeMode): void {
    this.marks.setTheme(mode);
    this.overlay.setTheme(mode);
  }

  dispose(): void {
    this.marks.dispose();
    this.overlay.dispose();
  }
}
