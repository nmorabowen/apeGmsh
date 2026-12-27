// The results step the phase names, read from main as a Job (ADR 0145 D5, S9b).
// What the job replaced in effects.ts: `stepSeq` (the latest-wins counter and
// the reply check on its echo), `stepKey` (the remembered last key and its
// "held" test), the `step` field it filled, and the `queueMicrotask` that
// started each read.
//
// The state's `resultStep` slot (`loading`, `ready`, `failed` with its error,
// for the step shown) stays the one the selectors and the viewport read: the
// job's `begin` and `deliver` dispatch the same `resultStep` events the effect
// did; the slot, with its `key`, is the job's status, so `jobs` never holds this
// job. The step's data is
// the job's value (`Effects.currentStep()` serves it for the current key only).

import type { BlobStore } from "../state/blobs.ts";
import type { ElementComponent } from "../state/contour.ts";
import { crackFieldOf, principalFieldOf, shellCrackFieldOf } from "../state/selectors.ts";
import { elementShownOf } from "../state/selectors/contour.ts";
import { referenceKeyOf } from "../state/reference.ts";
import { planeDigestOf } from "../state/tensor.ts";
import type { Event, LineStationComponent, State } from "../state/types.ts";
import type { Bridge } from "./bridge.ts";
import { derivedBlocks, derivedReadOf, type StepData } from "./data.ts";
import { Refusal, type JobSpec } from "./job.ts";
import { relativeGauss, relativeNodal, relativeTensor, type ReferenceRead } from "./reference.ts";

/** A refusal of the read; `changed` when main saw the file differ from the one indexed (it is then indexed again). */
class StepRefusal extends Refusal {
  readonly changed: boolean;
  constructor(message: string, changed = false) {
    super(message);
    this.changed = changed;
  }
}

/** What the step shown asks main to read with it. */
interface StepAsk {
  path: string;
  stage: number;
  stageId: string;
  step: number;
  /** V4c2a: an element contour on screen fetches its one Gauss component with the step. */
  component: ElementComponent | null;
  element: string | null;
  derived: boolean;
  lineDiagram: LineStationComponent | null;
  tensor: string[] | null;
  layers: { components: string[]; pick: "faces" | "all" } | null;
  springs: boolean;
  hinges: boolean;
  /** the pinned reference step (its stage index and id), read beside the step and subtracted from it; null: none */
  reference: { stage: number; stageId: string; step: number } | null;
}

/** The read the store asks for, or null when no results step is shown (not the results phase, or its file not read). */
function askOf(s: State): StepAsk | null {
  const at = s.phase.at;
  const info = s.results;
  if (at?.kind !== "results" || !info || s.artifacts.results?.status !== "ready") return null;
  const st = info.stages[at.stage];
  if (!st) return null;
  // V4c2a: only once its rows joined the mesh of a verified file: the contour view is `element` for no other.
  const component = elementShownOf(s);
  // VA6d: a derived scalar is no dataset: its tensor components are read with the step (the Principal card's `tensor` read).
  const derived = component?.derived != null;
  // The Gauss markers place beam stations from any one component's slab (the stations do not depend on it).
  const lineDiagram =
    s.lineDiagram.on && s.lineDiagram.component !== null && st.lineStations?.includes(s.lineDiagram.component)
      ? s.lineDiagram.component
      : s.gaussPoints.on
        ? (st.lineStations?.[0] ?? null)
        : null;
  // The Principal card reads the components of its tensor field (a verified file's only); the Cracks card its nine crack-vector components.
  const components = [
    ...new Set([...((s.principal.on ? principalFieldOf(s)?.components : undefined) ?? []), ...((s.cracks.on ? crackFieldOf(s)?.components : undefined) ?? []), ...(component?.derived?.tensor.components ?? [])]),
  ];
  // The Cracks card's layered shells: their crack-vector components at the two outer layers.
  const shellField = s.cracks.on ? shellCrackFieldOf(s) : null;
  return {
    path: info.path,
    stage: at.stage,
    stageId: st.id,
    step: at.step,
    component,
    element: component?.key ?? null,
    derived,
    lineDiagram,
    tensor: components.length ? components : null,
    layers: shellField && shellField.groups.length ? { components: shellField.components, pick: "faces" } : null,
    springs: s.springs.on && (st.springs ?? 0) > 0,
    hinges: s.hinges.on && (st.hinges ?? 0) > 0,
    reference: s.reference,
  };
}

/** `<path>|<stage id>|<step>|` and what is read with it; a derived scalar's names the model's plane map, so a model re-read that changes it is read again. */
function keyOf(s: State, a: StepAsk): string {
  const plane = a.derived ? `|plane:${planeDigestOf(s.decls)}` : "";
  const layers = a.layers ? `layers:${a.layers.components.join(",")}` : "";
  return `${a.path}|${a.stageId}|${a.step}|${a.element ?? ""}${plane}|${a.lineDiagram ?? ""}|${a.tensor?.join(",") ?? ""}|${layers}|${a.springs ? "springs" : ""}|${a.hinges ? "hinges" : ""}${referenceKeyOf(s)}`;
}

/** The step-read job over the bridge's reader; `store` is read only to say, at landing, which step the request was for. */
export function stepJob(store: { get(): State }, blobs: BlobStore, bridge: Bridge): JobSpec<StepData> {
  /** A request number main echoes: what a reply answers. */
  let asked = 0;
  /** The reference step last read, under the key of its read: scrubbing reads only the step shown. */
  let held: { key: string; read: ReferenceRead } | null = null;
  /** The step slot's event for the request shown, or none when the store has moved on (the reducer would drop it too). */
  const slot = (key: string, status: "loading" | "ready" | "failed", error: string | null): Event[] => {
    const s = store.get();
    const a = askOf(s);
    return a && keyOf(s, a) === key ? [{ type: "resultStep", status: { stage: a.stage, step: a.step, status, error, key } }] : [];
  };
  return {
    name: "resultStep",
    // askOf's and keyOf's reads, and the run's (probed in test/contract/effects.test.ts).
    reads: [
      "phase.at.kind",
      "phase.at.stage",
      "phase.at.step",
      "results",
      "artifacts.results.status",
      // The element component shown (`elementShownOf`): the pick, its rows' join and what pairs the results with the model. Never the scan or the ranges.
      "artifacts.model.status",
      "artifacts.model.zones.opensees.status",
      "artifacts.model.zones.opensees.version",
      "definitions.decls",
      "definitions.program",
      "lineage",
      "visibility.colourBy",
      "variants.difference",
      "variants.shown",
      "contour.source",
      "contour.field",
      "contour.component",
      "contour.gauss",
      "contour.reads",
      "contour.join",
      "mesh.triElement.id",
      // A derived scalar names the model's plane map.
      "decls",
      "lineDiagram.on",
      "lineDiagram.component",
      "gaussPoints.on",
      "principal.on",
      "principal.field",
      "cracks.on",
      "springs.on",
      "hinges.on",
      "reference",
    ],
    // The key names the whole read; only the file read again (a new `results`) makes the same key a new request.
    invalidatedBy: ["results"],
    key: (s) => {
      const a = askOf(s);
      return a ? keyOf(s, a) : null;
    },
    run: async (s, key) => {
      const a = askOf(s);
      if (!a || keyOf(s, a) !== key) throw new StepRefusal("the step asked for is no longer the one shown");
      if (typeof bridge.readResultsStep !== "function") throw new StepRefusal("this build has no results reader");
      const st = s.results!.stages[a.stage]!;
      let derived;
      try {
        derived = a.derived && a.component ? derivedReadOf(a.component, st, s, blobs) : null;
      } catch (err) {
        throw new StepRefusal(err instanceof Error ? err.message : String(err));
      }
      const seq = ++asked;
      const res = await bridge
        .readResultsStep({
          path: a.path,
          stage: a.stageId,
          step: a.step,
          seq,
          // A derived scalar is computed here from the tensor read, never asked of main by name.
          ...(a.element !== null && derived === null ? { element: a.element } : {}),
          ...(a.lineDiagram !== null ? { lineDiagram: a.lineDiagram } : {}),
          ...(a.tensor !== null ? { tensor: a.tensor } : {}),
          ...(a.layers !== null ? { layers: a.layers } : {}),
          ...(a.springs ? { springs: a.springs } : {}),
          ...(a.hinges ? { hinges: a.hinges } : {}),
        })
        .catch((err: unknown) => {
          throw new StepRefusal(err instanceof Error ? err.message : String(err));
        });
      if (!res.ok) throw new StepRefusal(res.error, "changed" in res && res.changed === true);
      if (res.seq !== seq) throw new StepRefusal(`main answered request ${res.seq} to request ${seq}`);
      let nodal = res.nodal;
      let gauss = res.gauss ?? {};
      let tensor = res.tensor;
      if (a.reference !== null) {
        // The change from the reference: its step read with the same element and tensor parts, subtracted by id.
        const r = a.reference;
        const refSt = s.results!.stages[r.stage];
        if (!refSt || refSt.id !== r.stageId) throw new StepRefusal(`the reference stage ${r.stageId} is no longer in the file`);
        const refKey = JSON.stringify([a.path, r.stageId, r.step, a.element !== null && derived === null ? a.element : null, a.tensor, s.contour.reads]);
        if (held?.key !== refKey) {
          const rseq = ++asked;
          const ref = await bridge
            .readResultsStep({
              path: a.path,
              stage: r.stageId,
              step: r.step,
              seq: rseq,
              ...(a.element !== null && derived === null ? { element: a.element } : {}),
              ...(a.tensor !== null ? { tensor: a.tensor } : {}),
            })
            .catch((err: unknown) => {
              throw new StepRefusal(err instanceof Error ? err.message : String(err));
            });
          if (!ref.ok) throw new StepRefusal(`the reference step: ${ref.error}`, "changed" in ref && ref.changed === true);
          if (ref.seq !== rseq) throw new StepRefusal(`main answered request ${ref.seq} to request ${rseq}`);
          held = { key: refKey, read: { nodal: ref.nodal, gauss: ref.gauss ?? {}, ...(ref.tensor ? { tensor: ref.tensor } : {}) } };
        }
        const ref = held.read;
        try {
          nodal = relativeNodal(nodal, st, ref.nodal, refSt, blobs);
          gauss = relativeGauss(gauss, st, ref.gauss, refSt, blobs);
          if (tensor) tensor = relativeTensor(tensor, st, ref.tensor ?? {}, refSt, blobs);
        } catch (err) {
          throw new StepRefusal(err instanceof Error ? err.message : String(err));
        }
      }
      if (derived !== null) {
        // VA6d: the derived scalar at every Gauss point of each group, where the element component would be.
        try {
          gauss = derivedBlocks(derived, tensor ?? {});
        } catch (err) {
          throw new StepRefusal(err instanceof Error ? err.message : String(err));
        }
      }
      return {
        stage: a.stage,
        step: a.step,
        nodal,
        element: a.element,
        gauss,
        ...(tensor ? { tensor } : {}),
        ...(res.layers ? { layers: res.layers } : {}),
        lineDiagram: res.lineDiagram ?? null,
        lineDiagramError: res.lineDiagramError ?? null,
        ...(a.springs ? { springs: res.springs ?? null, springsError: res.springsError ?? null } : {}),
        ...(a.hinges ? { hinges: res.hinges ?? null, hingesError: res.hingesError ?? null } : {}),
        ...(res.elementActive !== undefined ? { elementActive: res.elementActive } : {}),
      };
    },
    // One try: a read that failed is the step's `failed` status; the file indexed again (below) or a new key asks afresh.
    attempts: 1,
    what: "the results step read threw",
    // The `resultStep` slot is the job's status (the reducer resets it when the phase leaves the step, so nothing stale stands).
    slot: (s) => {
      const r = s.resultStep;
      return r?.key === undefined ? null : { key: r.key, status: r.status, ...(r.error !== null ? { reason: r.error } : {}) };
    },
    begin: (key) => slot(key, "loading", null),
    deliver: (key, o) => {
      if (!o.ok) {
        // The file is not the one indexed (main checked): mark it changed, so it is re-indexed and the step fetched again.
        const changed = o.cause instanceof StepRefusal && o.cause.changed;
        const path = askOf(store.get())?.path;
        // The mark first: between the two events the failure would read as final (selectors `stepReadFailure`).
        return [...(changed && path !== undefined ? [{ type: "fileChanged", path } as const] : []), ...slot(key, "failed", o.reason)];
      }
      const events = slot(key, "ready", null);
      const s = store.get();
      // A failed springs read says why on the card; the next good one clears it.
      if (o.value.springs !== undefined) {
        const notice = o.value.springs ? null : (o.value.springsError ?? "the step's spring forces were not read");
        if (s.springs.notice !== notice) events.push({ type: "setSprings", notice });
      }
      if (o.value.hinges !== undefined) {
        const notice = o.value.hinges ? null : `The step's hingeSummary was not read: ${o.value.hingesError ?? "no reason given"}`;
        if (s.hinges.notice !== notice) events.push({ type: "setHinges", notice });
      }
      return events;
    },
  };
}
