// The Springs card's arrows (`s.springs`): one per zero-length spring of the
// results step on screen (state/springs.ts `buildSprings3D`), drawn by the
// shared arrow engine (renderer/loads.ts `ArrowLayer`) on this card's own
// sizing, colour and thinning.

import { buildAemSpringsArrows3D } from "../state/aem.ts";
import type { BlobStore } from "../state/blobs.ts";
import { buildSprings3D } from "../state/springs.ts";
import type { State } from "../state/types.ts";
import type { AemFrame } from "./aem.ts";
import type { StepValues } from "./contour.ts";
import { overlayInputs } from "./deform.ts";
import { ArrowLayer } from "./loads.ts";
import type { SceneDrawn, SceneInputs } from "./sceneInputs.ts";

const NO_RECORDS = new Float32Array(0);

export class SpringsLayer extends ArrowLayer {
  private appliedKey: string | null = null;
  /** The step data drawn: a re-read of the same step rebuilds the arrows. */
  private drawnStep: StepValues | null = null;
  /** The results stage the arrows on screen were built for. */
  private drawnStage: number | null = null;
  /** the springs of the last build the results file's ids could not join to an element (drawn, as nothing says they are not shown) */
  unjoined = 0;
  /** the drawn set the last build kept the springs of (SceneInputs.drawn: its identity is its version) */
  private appliedDrawn: SceneDrawn | null = null;

  /** Placed on `x.positions`, from `x.held.step`, on the springs of the elements `x.drawn` shows (#3408: a hidden element has no arrow). */
  sync(s: State, blobs: BlobStore, x: SceneInputs): boolean {
    const at = s.phase.at;
    if (!s.springs.on || !s.mesh || at?.kind !== "results") {
      this.unjoined = 0;
      this.appliedKey = null;
      this.appliedDrawn = null;
      this.drawnStep = null;
      this.drawnStage = null;
      return this.hide();
    }
    const { drawn, positions: full, held } = x;
    if (!drawn || !full) throw new Error("SpringsLayer.sync: a mesh with no SceneInputs.drawn or positions");
    const step = held.step;
    const sized = this.size(s.springs);
    // Until the step's springs are here (a scrub), the last step's arrows stay.
    const here = step && step.stage === at.stage && step.step === at.step && step.springs ? step : null;
    const nextKey = [s.mesh.linePositions.id, full.key, s.springs.scale, s.springs.colorBy, s.springs.component, s.contour.sourceUnits ?? "", s.contour.targetUnits ?? "", this.theme].join("|");
    if (!here) {
      // Another stage's arrows, or a step whose read failed, are not this step's springs.
      const failed = (s.resultStep?.stage === at.stage && s.resultStep.step === at.step && s.resultStep.status === "failed") || (step?.stage === at.stage && step.step === at.step && step.springs === null);
      if (this.drawnStage !== at.stage || failed) {
        this.unjoined = 0;
        this.appliedKey = null;
        this.appliedDrawn = null;
        this.drawnStep = null;
        this.drawnStage = null;
        return this.hide() || sized;
      }
      return sized;
    }
    if (this.appliedKey === nextKey && here === this.drawnStep && this.appliedDrawn === drawn) return sized;
    const g = buildSprings3D(s, blobs, here.springs!, { theme: this.theme, ...overlayInputs(full, s.mesh, blobs) }, drawn.shown);
    this.appliedDrawn = drawn;
    this.unjoined = g.unjoined;
    this.drawnStep = here;
    this.drawnStage = at.stage;
    this.appliedKey = nextKey;
    this.upload(g.arrows, NO_RECORDS, s.mesh.radius);
    return true;
  }
}

/**
 * Minor-4 AEM rebar and active-contact arrow glyphs on the shared `ArrowLayer`
 * (ADR 0142 Slice 5), driven by `#springs` controls without requiring an FE mesh.
 */
export class AemArrowsLayer extends ArrowLayer {
  showFrame(frame: AemFrame | null, radius: number): void {
    if (!frame || !frame.showSprings || !frame.step) {
      this.hide();
      return;
    }
    const hasRebars = (frame.model.rebars?.ids.length ?? 0) > 0;
    const hasContacts = (frame.step.contacts?.points.length ?? 0) > 0;
    if (!hasRebars && !hasContacts) {
      this.hide();
      return;
    }
    const effectiveScale = frame.deformOn ? frame.deformScale : 0;
    const built = buildAemSpringsArrows3D(frame.model, frame.step, effectiveScale, radius, {
      scale: frame.springsScale ?? 1,
      colorBy: frame.springsColorBy ?? "mono",
      theme: this.theme,
    });
    this.size({
      scale: frame.springsScale ?? 1,
      headSize: frame.springsHeadSize ?? 12,
      thin: frame.springsThin ?? true,
    });
    if (built.arrows.length === 0) this.hide();
    else this.upload(built.arrows, NO_RECORDS, radius);
  }
}
