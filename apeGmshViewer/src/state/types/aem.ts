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
  readonly formatMinorVersion?: number;
  readonly ndm: 2 | 3;
  readonly numBlocks: number;
  readonly numInterfaces: number;
  readonly hasInterfaces: boolean;
  readonly hasActiveMask?: boolean;
  readonly hasCrackWidth?: boolean;
  readonly hasForce?: boolean;
  readonly hasStateCode?: boolean;
  readonly numRebars?: number;
  readonly hasContacts?: boolean;
  readonly hasDomainEnergy?: boolean;
  readonly geometrySource?: "contract1" | "synthesized" | null;
  readonly unitLength?: string | null;
  readonly unitForce?: string | null;
  readonly unitTime?: string | null;
  readonly unitSystem?: string | null;
  readonly sourceSetId?: string | null;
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
  /** The frame the effects asked for (effects/aem.ts `aemFrameKey`): what a status is a status of (ADR 0145 D5). */
  readonly key?: string;
  readonly stage: number;
  readonly output: number;
  readonly status: "loading" | "ready" | "failed";
  readonly error: string | null;
  readonly blocks: number;
  readonly activeBlocks?: number;
  readonly noValue: number;
  readonly range: { readonly min: number; readonly max: number } | null;
  readonly intactInterfaces: number;
  readonly crackedInterfaces: number;
  readonly separatedInterfaces: number;
  /** Minor-4 5-state counts `[intact, cracked, cut, crushed, separated]`, when STATE_CODE is present. */
  readonly stateCounts?: readonly [number, number, number, number, number] | null;
  /** Max crack opening width across active interfaces at this output, when CRACK_WIDTH is present. */
  readonly maxCrackWidth?: number | null;
  readonly debrisBlocks: number;
  readonly activeContacts: number;
  readonly numRebars?: number;
  readonly yieldedRebars?: number;
  readonly rupturedRebars?: number;
  /** Canonical ON_DOMAIN/energyBalance summary at this output (minor >= 4), or null. */
  readonly domainEnergy?: {
    readonly ke: number;
    readonly ie: number;
    readonly dw: number;
    readonly ulw: number;
    readonly res: number;
    readonly err: number;
  } | null;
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
