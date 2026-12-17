// The Contract 2 AEM reads, as Jobs (ADR 0142 D5; ADR 0145 D5, S9i): the index the open results file calls for
// (its ON_AEM_BLOCKS stages), and the frame the state names (one output of one stage: its static model and its
// step, coloured by a block field, with the interface counts and the look).
// What the jobs replaced in the old `AemFeed`: `syncIndex` with `aemToken` and `aemFor`, `readIndex`, `syncFrame`
// with `aemKey` and `aemSeq`, `fetchFrame` with its `report` closure and the three `queueMicrotask`s that started
// the reads (so a burst of scrubs asked main for every output it passed). The push to the viewport, and the camera
// fit of a set with no mesh, are `Effects.syncAemFrame`'s: it draws the job's value, never reads.
//
// The index job reports to the state's own slot (`s.aem`: loading, ready, failed; its key is the results path). Its
// landing (`AemIndexData.of`) is the read generation, for the stages the state holds: the frame job asks it for
// `a.stages`, which its key names (`invalidatedBy`), so what it reads from the effects is a function of the state.
// A landing is dropped when its index is read again or the AEM closes, and what the frame read (the stage's model,
// the output's step) is kept for a landing, so a closed file's arrays go with it.
//
// The frame job's status is the state's own slot too (`s.aem.frame`, its `key`): `begin` puts the request there as
// loading, `deliver` its outcome, `clear` empties the slot when nothing is wanted (the blocks off), so the store never
// holds a status for a request that is not the one shown. Its value is the frame the viewport draws and the summary
// the panels read. Two reads feed it, each kept for the key it was read for: the static model of a stage and the step
// of an output, so a look, a colour or another output of the stage reads nothing it holds.
//
// Rules that changed with the port, each toward "A -> B -> A equals a fresh run at A":
// - a read replaced in the tick it was asked never asks main (a burst of scrubs asks for the last output only);
// - a read that failed says why for its key (`s.aem.frame.error`), and a request that main answered for another one
//   fails with that reason, where it stayed "loading" before; the blocks turned off take the frame's status with them;
// - the index is read again only for the file it was read from, and a read that fails (or a file closed) drops what
//   was read: nothing is kept for a closed file.

import type { AemFrame } from "../renderer/aem.ts";
import {
  aemScalarRange,
  classifyAemInterface,
  computeAemBlockScalar,
  computeAemDebrisMask,
  type AemModelData,
  type AemStepData,
} from "../state/aem.ts";
import type { Store } from "../state/store.ts";
import type { AemFrameInfo, AemStageInfo, AemState, Event, State } from "../state/types.ts";
import type { Bridge } from "./bridge.ts";
import { Refusal, type JobSpec } from "./job.ts";

function parseDomainEnergy(
  de: { readonly components: string[]; readonly values: Float64Array } | null | undefined,
): { ke: number; ie: number; dw: number; ulw: number; res: number; err: number } | null {
  if (!de || de.components.length === 0) return null;
  const pick = (name: string): number => {
    const idx = de.components.indexOf(name);
    return idx >= 0 ? (de.values[idx] ?? 0) : 0;
  };
  return {
    ke: pick("KE"),
    ie: pick("IE"),
    dw: pick("DW"),
    ulw: pick("ULW"),
    res: pick("RES"),
    err: pick("ERR"),
  };
}

const caught = (err: unknown): string => (err instanceof Error ? err.message : String(err));

/** Whether the results are being read (opened, or stale and to be read again): the AEM follows them once they are settled, and is left as it is till then. */
export function aemIndexWaits(s: State): boolean {
  const r = s.artifacts.results;
  return r !== null && r !== undefined && (r.status === "opened" || (r.status === "ready" && r.stale));
}

/** The index wanted: the open results file's path when it holds ON_AEM_BLOCKS stages, else none. */
function aemIndexKey(s: State): string | null {
  const r = s.artifacts.results;
  return r?.status === "ready" && s.results && s.results.stages.some((st) => st.unread.some((u) => u.startsWith("ON_AEM_BLOCKS"))) ? s.results.path : null;
}

/** An index read as main answers it, with its generation (the stage buffers of a read again are others). */
export interface AemIndexRead {
  stages: AemStageInfo[];
  unread: AemState["unread"];
  gen: number;
}

/** What an index read left for the stages the state holds: the read generation. */
interface AemLanding {
  readonly stages: AemStageInfo[];
  readonly gen: number;
}

/** The landing of the index the state holds, if the stages are the ones it landed. */
interface AemIndexData {
  of(stages: AemStageInfo[]): AemLanding | null;
}

/** A failure of a file that changed under the read: it is told to the state (`fileChanged`) after the failure, so the file is indexed again. */
class ChangedRefusal extends Refusal {}

/** The index job, with the landing of what it read (the state's stages hold the ones it landed). */
export function aemIndexJob(store: Store, bridge: Bridge): { spec: JobSpec<AemIndexRead>; index: AemIndexData } {
  let generation = 0;
  let active: { key: string; cancelled: boolean } | null = null;
  /** What the state holds of the last index that landed: replaced when another is read, dropped when the AEM closes or its read fails. */
  let landing: AemLanding | null = null;
  const spec: JobSpec<AemIndexRead> = {
    name: "aemIndex",
    // `aemIndexKey`'s reads, and the file indexed (its blocks are read again with the results): probed in aemJobs.test.ts.
    reads: ["artifacts.results", "results"],
    invalidatedBy: [],
    identity: (s, key) => (key === null ? null : s.results),
    key: aemIndexKey,
    run: (_s, path) => {
      const me = { key: path, cancelled: false };
      active = me;
      return (async (): Promise<AemIndexRead> => {
        // Past the listener, as the read always started: a burst in one tick asks main for the last index only.
        await undefined;
        if (me.cancelled) throw new Refusal("the AEM index read was stopped");
        if (typeof bridge.aemIndex !== "function") throw new Refusal("this build's bridge has no AEM reader (main's aem:index)");
        const res = await bridge.aemIndex(path).catch((err: unknown) => ({ ok: false as const, error: caught(err) }));
        if (active === me) active = null;
        if (me.cancelled) throw new Refusal("the AEM index read was stopped");
        if (!res.ok) throw "changed" in res && res.changed ? new ChangedRefusal(res.error) : new Refusal(res.error);
        return { stages: res.stages, unread: res.unread, gen: ++generation };
      })();
    },
    // One try: a file main refused is the AEM's `failed` status; the file read again, or another key, asks afresh.
    attempts: 1,
    what: "the AEM index read threw",
    slot: (s) => (s.aem ? { key: s.aem.path, status: s.aem.status, ...(s.aem.error !== null ? { reason: s.aem.error } : {}) } : null),
    begin: (key) => [{ type: "aemOpened", path: key }],
    deliver: (path, o) => {
      // A slot that is not this file's (a value served from the job's cache for a slot that moved on) is opened first.
      const opened: Event[] = store.get().aem?.path === path ? [] : [{ type: "aemOpened", path }];
      if (!o.ok) {
        landing = null;
        return [...opened, { type: "aemFailed", path, error: o.reason }, ...(o.cause instanceof ChangedRefusal ? ([{ type: "fileChanged", path }] as Event[]) : [])];
      }
      landing = { stages: o.value.stages, gen: o.value.gen };
      return [...opened, { type: "aemLoaded", path, stages: o.value.stages, unread: o.value.unread }];
    },
    clear: (s) => {
      landing = null;
      return s.aem ? [{ type: "aemClosed" }] : [];
    },
    abandon: (key) => {
      if (active?.key !== key) return;
      active.cancelled = true;
      active = null;
    },
  };
  return { spec, index: { of: (stages) => (landing !== null && landing.stages === stages ? landing : null) } };
}

/** The ready stage the AEM shows, or null. */
function stageShown(s: State): { a: AemState; st: AemStageInfo } | null {
  const a = s.aem;
  const st = a?.status === "ready" ? a.stages[a.stage] : undefined;
  return a && st ? { a, st } : null;
}

/** The frame wanted: the output of the stage, how it is coloured and looked at; null when nothing is drawn (the blocks off, a stage with no output). */
export function aemFrameKey(s: State): string | null {
  const w = stageShown(s);
  if (!w || !w.a.on || w.st.nOutputs === 0) return null;
  const { a, st } = w;
  return [
    a.path,
    st.id,
    a.stage,
    a.output,
    a.colour ?? "plain",
    s.contour.cmap,
    s.deform.on ? 1 : 0,
    s.deform.scale,
    s.deform.ghost ? 1 : 0,
    s.cracks.on ? 1 : 0,
    s.cracks.aemField,
    s.cracks.cmap,
    s.cracks.minDamage,
    s.cracks.minOpening,
    s.springs.on ? 1 : 0,
    s.springs.scale,
    s.springs.headSize,
    s.springs.colorBy,
    s.springs.thin ? 1 : 0,
    s.visibility.opacity,
    s.visibility.edges ? 1 : 0,
  ].join("|");
}

/** The frame the viewport draws (`fit` is the effects' to decide when they push), with what the state says of it. */
export interface AemFrameRead {
  frame: AemFrame;
  info: AemFrameInfo;
}

/** What the frame job reads from the effects beside the state: the landing of the index. */
interface AemInputs {
  index: AemIndexData;
}

/** A read of the status slot: a key reported with its status. */
function statusOf(info: AemFrameInfo | null | undefined) {
  return info?.key === undefined ? null : { key: info.key, status: info.status, ...(info.error !== null ? { reason: info.error } : {}) };
}

/** What was read for an index: the static model of one stage and the step of one output, each for the key it was read for. */
interface Memo {
  model: { key: string; data: AemModelData } | null;
  step: { key: string; data: AemStepData } | null;
}

/** The frame job over the bridge's model and output readers. */
export function aemFrameJob(store: Store, bridge: Bridge, inputs: AemInputs): JobSpec<AemFrameRead> {
  /** The request main echoes: what an answer answers. */
  let asked = 0;
  /** The read out, stopped when its key stops being wanted. */
  let active: { key: string; cancelled: boolean } | null = null;
  /** What was read, for the index it was read from: a change of look draws it again, a file read again does not. It goes with its landing. */
  const memos = new WeakMap<AemLanding, Memo>();
  const info = (key: string, status: "loading" | "ready" | "failed", error: string | null, rest: Partial<AemFrameInfo> = {}): Event[] => {
    const w = stageShown(store.get());
    // The slot reports the key still wanted: a state that has moved on takes no report for the old one.
    if (!w || aemFrameKey(store.get()) !== key) return [];
    const base: AemFrameInfo = { key, stage: w.a.stage, output: w.a.output, status, error, blocks: 0, noValue: 0, range: null, intactInterfaces: 0, crackedInterfaces: 0, separatedInterfaces: 0, debrisBlocks: 0, activeContacts: 0 };
    return [{ type: "aemFrame", frame: { ...base, ...rest } }];
  };
  return {
    name: "aemFrame",
    // `aemFrameKey`'s reads and the run's: probed in aemJobs.test.ts.
    reads: [
      "aem.path", "aem.status", "aem.stages", "aem.stage", "aem.output", "aem.colour", "aem.on",
      "contour.cmap", "deform.on", "deform.scale", "deform.ghost",
      "cracks.on", "cracks.aemField", "cracks.cmap", "cracks.minDamage", "cracks.minOpening",
      "springs.on", "springs.scale", "springs.headSize", "springs.colorBy", "springs.thin",
      "visibility.opacity", "visibility.edges",
    ],
    // The key names the output, its colour and look; only the index read again (the stages replaced) is the same key on other data.
    invalidatedBy: ["aem.stages"],
    key: aemFrameKey,
    run: (s, key) => {
      const w = stageShown(s);
      if (!w || aemFrameKey(s) !== key) throw new Refusal("the AEM frame asked for is no longer the one shown");
      const { a, st } = w;
      const landing = inputs.index.of(a.stages);
      if (landing === null) throw new Refusal("the AEM index shown is not the one read");
      const { path, output, colour } = a;
      const stageKey = `${path}|${landing.gen}|${st.id}`;
      const modelKey = `${path}|${st.id}`;
      const outKey = `${modelKey}|${output}`;
      const look = {
        cmap: s.contour.cmap,
        deformOn: s.deform.on,
        deformScale: s.deform.scale,
        deformGhost: s.deform.ghost,
        showCracks: s.cracks.on,
        crackField: s.cracks.aemField,
        crackCmap: s.cracks.cmap,
        minDamage: s.cracks.minDamage,
        minOpening: s.cracks.minOpening,
        springs: s.springs,
        opacity: s.visibility.opacity,
        showEdges: s.visibility.edges,
      };
      const build = (model: AemModelData, step: AemStepData): AemFrameRead => {
        const nb = model.blockIds.length;
        const activeMask = step.active ?? null;
        let activeBlocks = nb;
        if (activeMask) {
          activeBlocks = 0;
          for (let b = 0; b < nb; b++) if (activeMask[b] !== 0) activeBlocks++;
        }
        const scalar = colour !== null ? computeAemBlockScalar(model, step, colour) : null;
        const r = scalar && colour !== null ? aemScalarRange(scalar, colour, activeMask) : { range: null, noValue: 0 };
        const debrisMask = computeAemDebrisMask(model, step);
        let debrisCount = 0;
        for (let i = 0; i < debrisMask.length; i++) debrisCount += debrisMask[i]!;

        let intact = 0;
        let cracked = 0;
        let separated = 0;
        const ni = model.interfaces?.ids.length ?? 0;
        const dmgArr = step.interfaces?.damage ?? null;
        const sepArr = step.interfaces?.separated ?? null;
        const cwArr = step.interfaces?.crackWidth ?? null;
        const scArr = step.interfaces?.stateCode ?? null;
        const bp = model.interfaces?.blockPairs ?? null;
        const scCounts: [number, number, number, number, number] | null = scArr ? [0, 0, 0, 0, 0] : null;
        let maxCw: number | null = cwArr ? 0 : null;
        for (let m = 0; m < ni; m++) {
          if (activeMask && bp) {
            const bi = Math.trunc(bp[m * 2]!);
            const bj = Math.trunc(bp[m * 2 + 1]!);
            if ((bi >= 0 && bi < nb && activeMask[bi] === 0) || (bj >= 0 && bj < nb && activeMask[bj] === 0)) continue;
          }
          if (cwArr && maxCw !== null) {
            const cw = cwArr[m]!;
            if (Number.isFinite(cw) && cw > maxCw) maxCw = cw;
          }
          if (scArr && scCounts) {
            const code = Math.min(4, Math.max(0, scArr[m]!));
            scCounts[code] = scCounts[code]! + 1;
          }
          const cls = classifyAemInterface(dmgArr ? dmgArr[m]! : 0, sepArr ? sepArr[m]! : 0);
          if (cls === "separated") separated++;
          else if (cls === "cracked") cracked++;
          else intact++;
        }

        let yieldedRebars = 0;
        let rupturedRebars = 0;
        const nr = model.rebars?.ids.length ?? 0;
        if (step.rebars && nr > 0) {
          for (let k = 0; k < nr; k++) {
            const rsc = step.rebars.stateCode[k]!;
            if (rsc === 1) yieldedRebars++;
            else if (rsc === 2) rupturedRebars++;
          }
        }

        const frame: AemFrame = {
          stageKey,
          ndm: st.ndm,
          model,
          step,
          deformOn: look.deformOn,
          deformScale: look.deformScale,
          deformGhost: look.deformGhost,
          scalar,
          range: r.range,
          cmap: look.cmap,
          showCracks: look.showCracks,
          crackField: look.crackField,
          crackCmap: look.crackCmap,
          minDamage: look.minDamage,
          minOpening: look.minOpening,
          showSprings: look.springs.on,
          springsScale: look.springs.scale,
          springsHeadSize: look.springs.headSize,
          springsColorBy: look.springs.colorBy,
          springsThin: look.springs.thin,
          opacity: look.opacity,
          showEdges: look.showEdges,
          fit: false,
        };
        const summary: AemFrameInfo = {
          key,
          stage: a.stage,
          output,
          status: "ready",
          error: null,
          blocks: nb,
          noValue: r.noValue,
          range: r.range,
          intactInterfaces: intact,
          crackedInterfaces: cracked,
          separatedInterfaces: separated,
          debrisBlocks: debrisCount,
          activeContacts: step.activeContacts,
          activeBlocks,
          stateCounts: scCounts,
          maxCrackWidth: maxCw,
          numRebars: nr,
          yieldedRebars,
          rupturedRebars,
          domainEnergy: parseDomainEnergy(step.domainEnergy),
        };
        return { frame, info: summary };
      };
      let memo = memos.get(landing);
      if (memo === undefined) memos.set(landing, (memo = { model: null, step: null }));
      const held = memo;
      if (held.model?.key === modelKey && held.step?.key === outKey) return build(held.model.data, held.step.data);
      const me = { key, cancelled: false };
      active = me;
      const seq = ++asked;
      const read = async (): Promise<AemFrameRead> => {
        // Past the listener, as the read always started: a burst of scrubs in one tick asks main for the last output only.
        await undefined;
        if (me.cancelled) throw new Refusal("the AEM read was stopped");
        let model: AemModelData;
        if (held.model?.key === modelKey) {
          model = held.model.data;
        } else {
          if (typeof bridge.readAemModel !== "function") throw new Refusal("this build's bridge has no AEM model reader (main's aem:readModel)");
          const res = await bridge.readAemModel({ path, stage: st.id }).catch((err: unknown) => ({ ok: false as const, error: caught(err) }));
          if (me.cancelled) throw new Refusal("the AEM read was stopped");
          if (!res.ok) {
            // The file is not the one indexed: it is re-indexed, then its blocks are read again.
            if ("changed" in res && res.changed) store.dispatch({ type: "fileChanged", path });
            throw new Refusal(res.error);
          }
          model = {
            ndm: res.model.ndm,
            formatMinorVersion: res.model.formatMinorVersion,
            geometrySource: res.model.geometrySource,
            blockIds: res.model.blockIds,
            centroid0: res.model.centroid0,
            localVertices: res.model.localVertices,
            vertexOffsets: res.model.vertexOffsets,
            thickness: res.model.thickness,
            mass: res.model.mass,
            inertia: res.model.inertia,
            interfaces: res.model.interfaces
              ? {
                  ids: res.model.interfaces.ids,
                  blockPairs: res.model.interfaces.blockPairs,
                  faceSegments: res.model.interfaces.faceSegments,
                  faceQuads: res.model.interfaces.faceQuads,
                  numSprings: res.model.interfaces.numSprings,
                }
              : null,
            rebars: res.model.rebars
              ? {
                  ids: res.model.rebars.ids,
                  ifaceIndex: res.model.rebars.ifaceIndex,
                  anchor0: res.model.rebars.anchor0,
                  axis0: res.model.rebars.axis0,
                  area: res.model.rebars.area,
                }
              : null,
          };
          held.model = { key: modelKey, data: model };
        }
        let step: AemStepData;
        if (held.step?.key === outKey) {
          step = held.step.data;
        } else {
          if (typeof bridge.readAemOutput !== "function") throw new Refusal("this build's bridge has no AEM output reader (main's aem:readOutput)");
          const res = await bridge.readAemOutput({ path, stage: st.id, output, seq }).catch((err: unknown) => ({ ok: false as const, seq, error: caught(err) }));
          if (me.cancelled) throw new Refusal("the AEM read was stopped");
          // Main's guard refuses with its own seq (main/ipc.ts): its reason, not a mismatched echo.
          if (!res.ok) {
            if ("changed" in res && res.changed) store.dispatch({ type: "fileChanged", path });
            throw new Refusal(res.error);
          }
          if (res.seq !== seq) throw new Refusal(`main answered request ${res.seq} to request ${seq}`);
          step = {
            output: res.output,
            step: res.step,
            time: res.time,
            displacement: res.displacement,
            velocity: res.velocity,
            active: res.active,
            energy: res.energy,
            domainEnergy: res.domainEnergy,
            activeContacts: res.activeContacts,
            interfaces: res.interfaces,
            rebars: res.rebars,
            contacts: res.contacts,
          };
          held.step = { key: outKey, data: step };
        }
        return build(model, step);
      };
      return read().finally(() => {
        if (active === me) active = null;
      });
    },
    // One try: a read main refused is the key's `failed` status; the file indexed again or another key asks afresh.
    attempts: 1,
    what: "the AEM frame read threw",
    slot: (s) => statusOf(s.aem?.frame),
    begin: (key) => info(key, "loading", null),
    deliver: (key, o) => (o.ok ? info(key, "ready", null, o.value.info) : info(key, "failed", o.reason)),
    clear: (s) => (s.aem?.frame ? [{ type: "aemFrame", frame: null }] : []),
    abandon: (key) => {
      if (active?.key !== key) return;
      active.cancelled = true;
      active = null;
    },
  };
}
