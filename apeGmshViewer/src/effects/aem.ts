// Contract 2 AEM effects feed (ADR 0142 D5), separated from ../effects.ts like
// ./user.ts: indexes ON_AEM_BLOCKS stages lazily via main's loader, caches the
// static stage geometry and active single output step in RAM (never in State),
// computes per-block scalars & interface counts, and pushes `AemFrame` updates
// to the viewport's `FrameTarget.showAem`.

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
import type { AemBlockField, AemStageInfo, ResultsInfo, State } from "../state/types.ts";
import type { Bridge, FrameTarget } from "./bridge.ts";

export class AemFeed {
  private readonly store: Store;
  private readonly bridge: Bridge;
  private frameTarget: FrameTarget | null = null;
  private aemFor: { path: string; results: ResultsInfo | null } | null = null;
  private aemToken = 0;
  private aemKey: string | null = null;
  private aemSeq = 0;
  private aemGen = 0;
  private aemFitted: string | null = null;
  private aemShown: AemFrame | null = null;
  private modelCache: { key: string; model: AemModelData } | null = null;
  private outputCache: { key: string; step: AemStepData } | null = null;

  constructor(store: Store, bridge: Bridge) {
    this.store = store;
    this.bridge = bridge;
  }

  setFrameTarget(target: FrameTarget | null): void {
    this.frameTarget = target;
    if (target !== null && this.aemShown !== null) this.push(this.aemShown);
  }

  private source(s: State): { path: string } | null | "wait" {
    const r = s.artifacts.results;
    if (r && (r.status === "opened" || (r.status === "ready" && r.stale))) return "wait";
    if (r?.status === "ready" && s.results && s.results.stages.some((st) => st.unread.some((u) => u.startsWith("ON_AEM_BLOCKS")))) {
      return { path: s.results.path };
    }
    return null;
  }

  /** Read the AEM stage index whenever the open results file holds ON_AEM_BLOCKS (latest wins). */
  syncIndex(s: State): void {
    const want = this.source(s);
    if (want === "wait") return;
    const had = this.aemFor;
    if (want === null) {
      if (had === null && s.aem === null) return;
      this.aemFor = null;
      this.aemToken++;
      this.aemFitted = null;
      this.modelCache = null;
      this.outputCache = null;
      queueMicrotask(() => {
        if (this.store.get().aem !== null) this.store.dispatch({ type: "aemClosed" });
      });
      return;
    }
    const results = s.results;
    if (had && had.path === want.path && had.results === results) return;
    this.aemFor = { path: want.path, results };
    const token = ++this.aemToken;
    queueMicrotask(() => void this.readIndex(want.path, token));
  }

  private async readIndex(path: string, token: number): Promise<void> {
    if (token !== this.aemToken) return;
    this.store.dispatch({ type: "aemOpened", path });
    const failed = (error: string) => {
      if (token === this.aemToken) this.store.dispatch({ type: "aemFailed", path, error });
    };
    const caught = (err: unknown) => ({ ok: false as const, error: err instanceof Error ? err.message : String(err) });
    if (typeof this.bridge.aemIndex !== "function") return failed("this build's bridge has no AEM reader (main's aem:index)");
    const res = await this.bridge.aemIndex(path).catch(caught);
    if (token !== this.aemToken) return;
    if (!res.ok) {
      failed(res.error);
      if ("changed" in res && res.changed) this.store.dispatch({ type: "fileChanged", path });
      return;
    }
    this.aemGen++;
    this.modelCache = null;
    this.outputCache = null;
    this.store.dispatch({ type: "aemLoaded", path, stages: res.stages, unread: res.unread });
  }

  /** Push the AEM frame the state names to the viewport whenever step, field, deform, cracks, or display changes. */
  syncFrame(s: State): void {
    const a = s.aem;
    const st = a?.status === "ready" ? a.stages[a.stage] : undefined;
    if (!a || !st || !a.on || st.nOutputs === 0) {
      if (this.aemKey !== null || this.aemShown !== null) {
        this.aemKey = null;
        this.aemSeq++;
        this.push(null);
      }
      return;
    }
    const key = [
      a.path,
      this.aemGen,
      st.id,
      a.output,
      a.colour ?? "plain",
      s.contour.cmap,
      s.deform.on ? 1 : 0,
      s.deform.scale,
      s.deform.ghost ? 1 : 0,
      s.cracks.on ? 1 : 0,
      s.cracks.cmap,
      s.cracks.minDamage,
      s.visibility.opacity,
      s.visibility.edges ? 1 : 0,
    ].join("|");
    if (key === this.aemKey) return;
    this.aemKey = key;
    const seq = ++this.aemSeq;
    queueMicrotask(() =>
      void this.fetchFrame(
        seq,
        a.path,
        a.stage,
        st,
        a.output,
        a.colour,
        s.contour.cmap,
        s.deform.on,
        s.deform.scale,
        s.deform.ghost,
        s.cracks.on,
        s.cracks.cmap,
        s.cracks.minDamage,
        s.visibility.opacity,
        s.visibility.edges,
        s.mesh === null && s.geometry === null,
      ),
    );
  }

  private async fetchFrame(
    seq: number,
    path: string,
    stage: number,
    st: AemStageInfo,
    output: number,
    colour: AemBlockField | null,
    cmap: State["contour"]["cmap"],
    deformOn: boolean,
    deformScale: number,
    deformGhost: boolean,
    showCracks: boolean,
    crackCmap: State["cracks"]["cmap"],
    minDamage: number,
    opacity: number,
    showEdges: boolean,
    noScene: boolean,
  ): Promise<void> {
    if (seq !== this.aemSeq) return;
    const report = (
      status: "loading" | "ready" | "failed",
      error: string | null,
      blocks = 0,
      debrisBlocks = 0,
      noValue = 0,
      range: { min: number; max: number } | null = null,
      intactInterfaces = 0,
      crackedInterfaces = 0,
      separatedInterfaces = 0,
      activeContacts = 0,
    ) =>
      this.store.dispatch({
        type: "aemFrame",
        frame: {
          stage,
          output,
          status,
          error,
          blocks,
          noValue,
          range,
          intactInterfaces,
          crackedInterfaces,
          separatedInterfaces,
          debrisBlocks,
          activeContacts,
        },
      });

    const stageKey = `${path}|${this.aemGen}|${st.id}`;
    const outKey = `${stageKey}|${output}`;
    if (this.modelCache?.key !== stageKey || this.outputCache?.key !== outKey) report("loading", null);

    try {
      let model: AemModelData;
      if (this.modelCache?.key === stageKey) {
        model = this.modelCache.model;
      } else {
        if (typeof this.bridge.readAemModel !== "function") throw new Error("this build's bridge has no AEM model reader (main's aem:readModel)");
        const res = await this.bridge.readAemModel({ path, stage: st.id });
        if (seq !== this.aemSeq) return;
        if (!res.ok) {
          report("failed", res.error);
          if ("changed" in res && res.changed) this.store.dispatch({ type: "fileChanged", path });
          return;
        }
        model = {
          ndm: res.model.ndm,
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
        };
        this.modelCache = { key: stageKey, model };
      }

      let step: AemStepData;
      if (this.outputCache?.key === outKey) {
        step = this.outputCache.step;
      } else {
        if (typeof this.bridge.readAemOutput !== "function") throw new Error("this build's bridge has no AEM output reader (main's aem:readOutput)");
        const res = await this.bridge.readAemOutput({ path, stage: st.id, output, seq });
        if (seq !== this.aemSeq || res.seq !== seq) return;
        if (!res.ok) {
          report("failed", res.error);
          if ("changed" in res && res.changed) this.store.dispatch({ type: "fileChanged", path });
          return;
        }
        step = {
          output: res.output,
          step: res.step,
          time: res.time,
          displacement: res.displacement,
          velocity: res.velocity,
          energy: res.energy,
          activeContacts: res.activeContacts,
          interfaces: res.interfaces,
        };
        this.outputCache = { key: outKey, step };
      }

      if (seq !== this.aemSeq) return;
      const scalar = colour !== null ? computeAemBlockScalar(model, step, colour) : null;
      const r = scalar && colour !== null ? aemScalarRange(scalar, colour) : { range: null, noValue: 0 };
      const debrisMask = computeAemDebrisMask(model, step);
      let debrisCount = 0;
      for (let i = 0; i < debrisMask.length; i++) debrisCount += debrisMask[i]!;

      let intact = 0;
      let cracked = 0;
      let separated = 0;
      const ni = model.interfaces?.ids.length ?? 0;
      const dmgArr = step.interfaces?.damage ?? null;
      const sepArr = step.interfaces?.separated ?? null;
      for (let m = 0; m < ni; m++) {
        const cls = classifyAemInterface(dmgArr ? dmgArr[m]! : 0, sepArr ? sepArr[m]! : 0);
        if (cls === "separated") separated++;
        else if (cls === "cracked") cracked++;
        else intact++;
      }

      const fit = noScene && this.aemFitted !== path;
      if (fit) this.aemFitted = path;
      const frame: AemFrame = {
        stageKey,
        ndm: st.ndm,
        model,
        step,
        deformOn,
        deformScale,
        deformGhost,
        scalar,
        range: r.range,
        cmap,
        showCracks,
        crackCmap,
        minDamage,
        opacity,
        showEdges,
        fit,
      };
      this.push(frame);
      report("ready", null, model.blockIds.length, debrisCount, r.noValue, r.range, intact, cracked, separated, step.activeContacts);
    } catch (err) {
      if (seq === this.aemSeq) report("failed", err instanceof Error ? err.message : String(err));
    }
  }

  private push(frame: AemFrame | null): void {
    this.aemShown = frame;
    const t = this.frameTarget;
    if (t === null || typeof t.showAem !== "function") return;
    t.showAem(frame);
  }
}
