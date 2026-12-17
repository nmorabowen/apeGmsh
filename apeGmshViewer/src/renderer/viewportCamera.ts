// The viewport's camera requests and camera write-back (VR4-g, #3252): a
// `setCamera` request applied (ADR 0128 D1), and the camera written back to
// the store once it holds still (VA1). Moved out of the `Viewport` class
// (renderer/viewport.ts) unchanged; the viewport keeps a thin delegate, and
// this reads the viewport through `CameraContext`, never the whole class.
// What moves the camera (`frame`, `frameGeometry`, `frameTo`, the navigator)
// stays in the viewport and is reached through the context.

import type { BlobStore } from "../state/blobs.ts";
import type { State, Store } from "../state/store.ts";
import type { CameraPose, CameraRequest, GeometryInfo, MeshInfo } from "../state/types.ts";
import { frameFocus, type FullPositions } from "./deform.ts";
import { VIEW_HEADINGS, type Heading, type Navigator } from "./navigation.ts";
import { focusOf, type Focus } from "./selection.ts";
import type { Drawn } from "../state/kernels/visible.ts";

/** What the camera requests read from the viewport, each read when it is used (the viewport's `cameraContext`). */
export interface CameraContext {
  readonly store: Store;
  readonly blobs: BlobStore;
  readonly nav: Navigator;
  readonly geometryInfo: GeometryInfo | null;
  readonly full: FullPositions | null;
  readonly drawn: Drawn | null;
  frame(info: MeshInfo, heading: Heading | null, focus: Focus | null): void;
  frameGeometry(g: GeometryInfo, heading: Heading | null): void;
  fitParticles(heading: Heading | null): boolean;
  fitAem?(heading: Heading | null): boolean;
  frameTo(focus: Focus | null): void;
  currentPose(): CameraPose;
  /** run `fn` before the next paint (the viewport's host: viewportHost.ts) */
  animationFrame(fn: () => void): void;
}

export class ViewportCamera {
  /** VA1: camera moves so far (`moved` counts them), and the count last written back. */
  private cameraMoves = 0;
  private cameraWritten = 0;
  private cameraWritePending = false;
  private readonly ctx: CameraContext;

  constructor(ctx: CameraContext) {
    this.ctx = ctx;
  }

  /** VA1: the navigator moved the camera: count the move and write it back once it holds still. */
  moved(): void {
    this.cameraMoves++;
    this.scheduleCameraWrite();
  }

  /** Reset the view to the default isometric (or 2-D plan) orientation and fit the whole model (the `home` view). */
  private home(): void {
    const c = this.ctx;
    const s = c.store.get();
    if (c.geometryInfo && (s.phase.at?.kind === "geometry" || !s.mesh)) c.frameGeometry(c.geometryInfo, null);
    else if (s.mesh) c.frame(s.mesh, null, null);
    else if (!c.fitParticles(null)) c.fitAem?.(null);
  }

  /**
   * VA1: fit the whole drawn scene at `heading` (the `fit` view and the fixed
   * named views): the geometry on the geometry phase or with no mesh, as `F`
   * does there; else the whole drawn (deformed) model, as `F` with nothing
   * selected does (`frameTo(null)`).
   */
  private fitScene(heading: Heading): void {
    const c = this.ctx;
    const s = c.store.get();
    if (c.geometryInfo && (s.phase.at?.kind === "geometry" || !s.mesh)) c.frameGeometry(c.geometryInfo, heading);
    else if (s.mesh) c.frame(s.mesh, heading, frameFocus(c.full, s.mesh, c.blobs, c.drawn, null, null));
    else if (!c.fitParticles(heading)) c.fitAem?.(heading);
  }

  /**
   * VA1: apply a `setCamera` request (ADR 0128 D1). The reducer has checked
   * it; the camera moves only here, and the move is written back to the
   * store as `cameraMoved` with the next frame.
   */
  applyCamera(s: State, to: CameraRequest): void {
    const c = this.ctx;
    if (typeof to === "string") {
      if (to === "home") this.home();
      else if (to === "fit") this.fitScene(c.nav.heading);
      else if (to === "fit-selection") {
        const focus = s.mesh ? focusOf(s, c.blobs) : null;
        // Nothing of the selection drawn: a defined no-op, as for an empty selection.
        if (focus) c.frameTo(focus);
      } else this.fitScene(VIEW_HEADINGS[to]);
    } else if ("eye" in to) c.nav.place(to);
    else c.nav.snapTo({ yaw: to.yaw, tilt: to.tilt });
  }

  /**
   * VA1: write the camera back to the store once it has held still for a
   * whole frame: the move count is read at one animation frame and must be
   * the same at the next. A drag or the scripted orbit (one move a frame)
   * writes once, when it stops, not every frame: each dispatch runs every
   * panel's listener, and a write per frame cost the measured orbit about
   * 15 MB of renderer working set and about a fifth of its uncapped frame
   * rate. The write runs from an animation frame, so never inside a dispatch.
   */
  private scheduleCameraWrite(): void {
    if (this.cameraWritePending || this.cameraMoves === this.cameraWritten) return;
    this.cameraWritePending = true;
    let seen = -1;
    const tick = () => {
      // Moved since the last look (or this is the first): look again next frame.
      if (this.cameraMoves !== seen) {
        seen = this.cameraMoves;
        this.ctx.animationFrame(tick);
        return;
      }
      this.cameraWritePending = false;
      const pose = this.ctx.currentPose();
      // A refused write raises (loudly, from this frame) and stays unwritten:
      // the count advances only once the store holds the pose, so the next move writes again.
      this.ctx.store.dispatch({ type: "cameraMoved", pose });
      this.cameraWritten = seen;
    };
    this.ctx.animationFrame(tick);
  }
}
