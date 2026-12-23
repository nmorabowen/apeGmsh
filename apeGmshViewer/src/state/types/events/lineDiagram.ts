// The lineDiagram slice's events: its part of the store's Event union (types/event.ts).
// Not re-exported by src/state/types.ts, which exports only the whole union.

import type { ContourRange, ContourScan } from "../contour.ts";
import type { LineDiagramBeamSummary, LineDiagramCmap, LineDiagramPlane, LineStationComponent } from "../lineDiagram.ts";

export type LineDiagramEvent =
  | { type: "setLineDiagram"; on: boolean }
  | { type: "setLineDiagramComponent"; component: LineStationComponent }
  | { type: "setLineDiagramScale"; scale: number }
  | { type: "setLineDiagramPlane"; plane: LineDiagramPlane }
  | { type: "setLineDiagramCmap"; cmap: LineDiagramCmap }
  | { type: "setLineDiagramFill"; fill: boolean }
  | { type: "setLineDiagramFlipSign"; flipSign: boolean | null }
  | { type: "setLineDiagramRange"; range: ContourRange; fixed?: { min: number; max: number } }
  | {
      type: "lineDiagramStepRange";
      key: string;
      min: number | null;
      max: number | null;
      notice?: string | null;
      drawnBeams?: readonly LineDiagramBeamSummary[];
      /** ADR 0145 S9e: the full key the range was measured on (the step key alone when absent) */
      context?: string;
      /** ADR 0145 S9e: why measuring it threw */
      error?: string;
    }
  /** the history scan started, progressed, finished or failed; null (S9e) takes a scan no one wants any more out of the slot */
  | { type: "lineDiagramScan"; scan: ContourScan | null };
