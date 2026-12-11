// Split from state/selectors.ts (VR4-f). VR5-k (#3277): the barrel re-exports this file's
// types only; baseName and quoted are for the selectors in this directory.
import { type BlobRef, type RampId, type UserResult } from "../types.ts";
import { type Clim, type ElementComponent, type ElementTopology, type FieldComponent, topologyLabel } from "../contour.ts";

export const baseName = (p: string): string => p.split(/[\\/]/).pop() ?? p;
export const quoted = (name: string): string => JSON.stringify(name);

// -- V4c1: the nodal contour ----------------------------------------------------

/**
 * Why an element contour is refused (V4c2a): each is drawn as no data, and
 * the banner says why. V4c2b: `unsupported`, a node-located topology the
 * field's element types or natural coordinates cannot be carried through.
 * VR5-j7: `join-failed`, the join to the mesh threw twice in a row.
 */
export type ElementRefusal = "unverified" | "components" | "unknown-id" | "duplicate-id" | "join-failed" | "unsupported";

/** One gauss group an element contour reads: its id, size, and its element ids (blob). */
export interface ElementGroupDraw {
  id: string;
  nElements: number;
  nGauss: number;
  eids: BlobRef;
  /** V4c2b: the group's `_natural_coords` (null: not floating point) */
  naturalCoords: number[][] | null;
}

export type ContourView =
  | { state: "off" }
  /** colouring by contour, and nothing can be coloured: the sentence says why (the mesh is drawn as no data) */
  | { state: "unavailable"; reason: string }
  /**
   * V4c2a: an element field that must not be drawn: an unverified file (its
   * rows are not proved to be FEM ids), groups that disagree on the field's
   * components, or rows that do not join the mesh. Drawn as no data, never
   * "with a warning"; the banner says why.
   */
  | { state: "refused"; code: ElementRefusal | "combination" | "difference" | "user"; reason: string }
  /**
   * V4c2a: an element topology whose drawing was not built yet. V4c2b draws
   * every topology, so no view is in this state any more; the variant stays
   * because renderer/viewport.ts (outside this slice) still narrows on it.
   */
  | { state: "not-yet"; topology: "gauss_cell_averaged" | "gauss_node" | "gauss_node_discrete"; reason: string }
  /** V4c2a: an element field, flat per cell; V4c2b: or carried to the nodes */
  | {
      state: "element";
      field: string;
      component: ElementComponent;
      topology: ElementTopology;
      /** what the legend states for the topology (the averaging, in words) */
      topologyLabel: string;
      /**
       * VF (#2940): `topology` is `gauss_node`, and `groups` have no natural
       * coordinates, so each of their elements gives its mean to its corners
       * (`cell_averaged`) while every other group is extrapolated; `reason` is
       * the verdict that refused them. Null when every group is drawn as asked.
       * The banner and the manifest state it.
       */
      fallback: { asked: "gauss_node"; drawn: "cell_averaged"; groups: string[]; reason: string } | null;
      nGauss: number[];
      groups: ElementGroupDraw[];
      stageName: string;
      keys: { step: string; scan: string };
      /** selectors `elementJoinKey`: the join the colours go through */
      joinKey: string;
      clim: Clim;
      cmap: RampId;
      stepMeasured: boolean;
      /** VR5-j8: why measuring the step shown threw (it is then not measured), else null */
      stepFailed: string | null;
      reads: number;
    }
  | {
      state: "ready";
      field: string;
      component: FieldComponent;
      stageName: string;
      keys: { step: string; scan: string };
      clim: Clim;
      cmap: RampId;
      /** the stage's `_ids` blob */
      nodeIds: BlobRef;
      /** the measured range is for the step shown (else it is still loading, or `stepFailed`) */
      stepMeasured: boolean;
      /** VR5-j8: why measuring the step shown threw (it is then not measured), else null */
      stepFailed: string | null;
      /** how many times the results were read (each read can carry other data at the same path, so the colour key names it) */
      reads: number;
    }
  /**
   * VU7b-2 (ADR 0130 D4): a User Combination's value for one nodal quantity,
   * one state with no step. The colours come from the read under `key`
   * (renderer/contour.ts `combinationColours`).
   */
  | {
      state: "combination";
      /** the combination */
      name: string;
      field: string;
      component: FieldComponent;
      /** `combinationRequestOf(s).key`: the read whose values are drawn */
      key: string;
      clim: Clim;
      cmap: RampId;
      /** whether it may draw as a deformed shape (an unsigned one is a contour only) */
      signed: boolean;
    }
  /**
   * VU16 (ADR 0130 D7): one component of a state-free `ON_NODES` user result of
   * the set's `.user.h5`, by node id; it has no state, so it is shown at any
   * phase. The colours come from the read under `key` and `read`
   * (renderer/contour.ts `userResultColours`); a node it gives no finite value
   * is no data. Never a deformed shape.
   */
  | {
      state: "user";
      /** the user result (`field` too: the legend names it as a field); a compare one's is `compareUserName`'s display string */
      name: string;
      field: string;
      /**
       * VF2-d (#2956): a compare variant's user result (VU19) names its variant and
       * its entry here, apart, since the display string `name` can equal a window
       * entry of that literal name; null for the window set's own user result
       */
      compare: { variant: string; entry: string } | null;
      component: FieldComponent;
      /** `userResultRequestOf(s).key`, and the feed's read under it */
      key: string;
      read: number;
      basis: UserResult["basis"];
      clim: Clim;
      cmap: RampId;
      /** the node ids the column lists, and how many hold a finite value */
      nodes: number;
      finite: number;
    }
  /**
   * VU10 (ADR 0132 D9.5): the window variant minus the compare variant for one
   * nodal component, by node id, at the stage and step shown. The colours come
   * from the read under `key` (renderer/contour.ts `differenceColours`); a node
   * either side lacks is no data. Never a deformed shape.
   */
  | {
      state: "difference";
      /** the window variant's label (or the model's file name when the window set is no row) and the compare variant's */
      window: string;
      compare: string;
      field: string;
      component: FieldComponent;
      stageName: string;
      /** `differencePlanOf(s).key`: the read whose values are drawn */
      key: string;
      clim: Clim;
      cmap: RampId;
      /** the window's nodes, and how many of them have no value on one side */
      nodes: number;
      missing: number;
    };
