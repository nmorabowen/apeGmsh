// The AEM slice types (ADR 0142 D5): rigid-block & dual-interface stages as the
// store keeps them. Plain data only — TypedArrays live in Effects/renderer, never
// in State (enforced by test/store.test.ts).
// One slice of the store's types; src/state/types.ts re-exports it.

/** Scalar fields derived or read per AEM block for block contouring (ADR 0142 D4/D5). */
export type AemBlockField =
  | "|u|"
  | "ux"
  | "uy"
  | "uz"
  | "|rot|"
  | "rx"
  | "ry"
  | "rz"
  | "|v|"
  | "vx"
  | "vy"
  | "vz"
  | "KE"
  | "is_debris";

/** Metadata for one selectable AEM block scalar field. */
export interface AemFieldInfo {
  readonly id: AemBlockField;
  readonly label: string;
  /** Physical dimension string ("L", "rad", "L/t", "F*L", "" dimensionless). */
  readonly dimension: string;
}

/** One Contract 2 AEM stage as the store keeps it: metadata only, plain arrays. */
export interface AemStageInfo {
  readonly id: string;
  readonly name: string;
  readonly ndm: 2 | 3;
  readonly numBlocks: number;
  readonly numInterfaces: number;
  readonly hasInterfaces: boolean;
  readonly nOutputs: number;
  /** (nOutputs,) Domain commit step tags */
  readonly steps: number[];
  /** (nOutputs,) simulation time */
  readonly time: number[];
  readonly fields: AemFieldInfo[];
  /** What the crash-safe committed-prefix rule dropped, or null. */
  readonly torn: string | null;
}

/** Status and scalar summary of the AEM frame last pushed to the viewport. */
export interface AemFrameInfo {
  readonly stage: number;
  readonly output: number;
  readonly status: "loading" | "ready" | "failed";
  readonly error: string | null;
  readonly blocks: number;
  readonly noValue: number;
  readonly range: { readonly min: number; readonly max: number } | null;
  readonly intactInterfaces: number;
  readonly crackedInterfaces: number;
  readonly separatedInterfaces: number;
  readonly debrisBlocks: number;
  readonly activeContacts: number;
}

/**
 * Top-level `s.aem` state slice (ADR 0142 D5, mirroring `s.particles`):
 * null when the open set holds no Contract 2 AEM stages.
 */
export interface AemState {
  readonly path: string;
  readonly status: "loading" | "ready" | "failed";
  readonly error: string | null;
  readonly stages: AemStageInfo[];
  readonly unread: { readonly stage: string; readonly reason: string }[];
  /** Active stage index into `stages`. */
  readonly stage: number;
  /** Active output index `0 .. nOutputs - 1`. */
  readonly output: number;
  /** Active block scalar colouring the blocks, or null for plain theme colour. */
  readonly colour: AemBlockField | null;
  readonly on: boolean;
  /** True once `aemLoaded` has succeeded for `path` (prevents re-reads from overwriting user toggles). */
  readonly initialized: boolean;
  /** Last ready interface counts for the active stage so loading steps never flash "all intact". */
  readonly lastCounts: { readonly intact: number; readonly cracked: number; readonly separated: number } | null;
  readonly frame: AemFrameInfo | null;
}
