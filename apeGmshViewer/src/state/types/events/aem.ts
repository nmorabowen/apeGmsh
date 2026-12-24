// The AEM slice's events (ADR 0142 D5): its part of the store's Event union (types/event.ts).
// Not re-exported by src/state/types.ts, which exports only the whole union.

import type { AemBlockField, AemFrameInfo, AemStageInfo } from "../aem.ts";

export type AemEvent =
  | { type: "aemOpened"; path: string }
  | { type: "aemLoaded"; path: string; stages: AemStageInfo[]; unread: { stage: string; reason: string }[] }
  | { type: "aemFailed"; path: string; error: string }
  | { type: "aemClosed" }
  | { type: "setAemStage"; stage: number }
  | { type: "setAemOutput"; output: number }
  | { type: "setAemColour"; colour: AemBlockField | null }
  | { type: "setAemOn"; on: boolean }
  | { type: "aemFrame"; frame: AemFrameInfo | null };
