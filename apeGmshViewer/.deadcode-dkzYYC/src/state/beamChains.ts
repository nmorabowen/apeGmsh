// Hover-needle projection and multi-beam chain assembly for line diagrams.
// Split from `lineDiagram.ts` (VR4-d); never imports it.

import type {
  BeamChain,
  BeamChainJoint,
  BeamChainSpan,
  BeamChainStationPoint,
  DeclPath,
  State,
} from "./types.ts";

// -- 3-D Hover Needle Helper --------------------------------------------------

export interface HoverNeedleResult {
  decl: DeclPath;
  elementId: number;
  /** Relative distance along beam chord x/L in [0, 1]. */
  xRel: number;
  /** Distance along beam chord x in [0, L]. */
  x: number;
  /** Total chord length L. */
  length: number;
  /** Natural coordinate xi = 2*(x/L) - 1 in [-1, +1]. */
  xi: number;
  /** Linearly interpolated station value at xi. */
  value: number;
  /** True when xi lies within the recorded station range [xiMin, xiMax] (or single-station constant span); false in unmeasured Gauss end zones. */
  withinStationSpan: boolean;
  /** Projected point on the beam chord. */
  pBase: [number, number, number];
  /** Corresponding point on the diagram profile. */
  pTop: [number, number, number];
  /** 6 floats: `[pBase.x, pBase.y, pBase.z, pTop.x, pTop.y, pTop.z]`. */
  needlePositions: Float32Array;
}

export type HoverableBeamSpan = {
  readonly decl: DeclPath;
  readonly elementId: number;
  readonly pStart: readonly [number, number, number];
  readonly pEnd: readonly [number, number, number];
  readonly length: number;
  readonly extrudeDir: readonly [number, number, number];
  readonly xi: ArrayLike<number>;
  readonly values: ArrayLike<number>;
};

const ENDPOINT_XI_TOL = 1e-6;

/** Piecewise-linear interpolation of `value(xi)` across sorted stations `(xiArr, valArr)`. */
export function interpolateStationValue(xiArr: ArrayLike<number>, valArr: ArrayLike<number>, xi: number): number {
  const n = xiArr.length;
  if (n === 0) return Number.NaN;
  if (n === 1 || xi <= xiArr[0]!) return valArr[0]!;
  if (xi >= xiArr[n - 1]!) return valArr[n - 1]!;
  for (let i = 0; i + 1 < n; i++) {
    const x0 = xiArr[i]!;
    const x1 = xiArr[i + 1]!;
    if (xi >= x0 && xi <= x1) {
      const denom = x1 - x0;
      const alpha = denom > 1e-15 ? (xi - x0) / denom : 0;
      return valArr[i]! + alpha * (valArr[i + 1]! - valArr[i]!);
    }
  }
  return valArr[n - 1]!;
}

/**
 * Project a 3-D `hoverPoint` onto `beam`'s chord `pStart -> pEnd`, returning
 * `xRel = x / L` in `[0, 1]`, `xi = 2 * xRel - 1`, the linearly interpolated
 * value `v(xi)`, `withinStationSpan`, and the 3-D needle segment `pBase -> pTop`.
 */
export function projectHoverNeedle(
  beam: HoverableBeamSpan,
  hoverPoint: readonly [number, number, number],
  effectiveScale: number,
  flipSign: boolean,
): HoverNeedleResult {
  const cx = beam.pEnd[0] - beam.pStart[0];
  const cy = beam.pEnd[1] - beam.pStart[1];
  const cz = beam.pEnd[2] - beam.pStart[2];
  const lSq = cx * cx + cy * cy + cz * cz;
  const rawT =
    lSq > 1e-24
      ? ((hoverPoint[0] - beam.pStart[0]) * cx +
          (hoverPoint[1] - beam.pStart[1]) * cy +
          (hoverPoint[2] - beam.pStart[2]) * cz) /
        lSq
      : 0;
  const xRel = Math.min(1, Math.max(0, rawT));
  const x = xRel * beam.length;
  const xi = 2 * xRel - 1;
  const nStations = beam.xi.length;
  let xiMin = -1;
  let xiMax = 1;
  if (nStations >= 2) {
    xiMin = Number.POSITIVE_INFINITY;
    xiMax = Number.NEGATIVE_INFINITY;
    for (let i = 0; i < nStations; i++) {
      const v = beam.xi[i]!;
      if (v < xiMin) xiMin = v;
      if (v > xiMax) xiMax = v;
    }
  } else if (nStations === 0) {
    xiMin = Number.POSITIVE_INFINITY;
    xiMax = Number.NEGATIVE_INFINITY;
  }
  const withinStationSpan =
    nStations === 1 ||
    (nStations >= 2 && xi >= xiMin - ENDPOINT_XI_TOL && xi <= xiMax + ENDPOINT_XI_TOL);
  const value = interpolateStationValue(beam.xi, beam.values, xi);
  const pBase: [number, number, number] = [
    beam.pStart[0] + xRel * cx,
    beam.pStart[1] + xRel * cy,
    beam.pStart[2] + xRel * cz,
  ];
  const signMult = flipSign ? -1 : 1;
  const offset = signMult * value * effectiveScale;
  const pTop: [number, number, number] = [
    pBase[0] + offset * beam.extrudeDir[0],
    pBase[1] + offset * beam.extrudeDir[1],
    pBase[2] + offset * beam.extrudeDir[2],
  ];
  return {
    decl: beam.decl,
    elementId: beam.elementId,
    xRel,
    x,
    length: beam.length,
    xi,
    value,
    withinStationSpan,
    pBase,
    pTop,
    needlePositions: new Float32Array([pBase[0], pBase[1], pBase[2], pTop[0], pTop[1], pTop[2]]),
  };
}

// -- Multi-Beam Chain Builder (2-D Plot Span Ordering) ------------------------

export interface BeamChainInputSpan {
  decl: DeclPath;
  elementId: number;
  nodeStart: number;
  nodeEnd: number;
  length: number;
  xi: ArrayLike<number>;
  values: ArrayLike<number>;
  /** Optional 3-D start/end coordinates or unit chord direction (`nodeStart -> nodeEnd`) for colinear tie-breaking at junctions. */
  pStart?: readonly [number, number, number];
  pEnd?: readonly [number, number, number];
  xLocal?: readonly [number, number, number];
  dir?: readonly [number, number, number];
}

function spanUnitDirection(span: BeamChainInputSpan, reversed: boolean): [number, number, number] | null {
  let dx: number;
  let dy: number;
  let dz: number;
  if (span.xLocal) {
    [dx, dy, dz] = span.xLocal;
  } else if (span.dir) {
    [dx, dy, dz] = span.dir;
  } else if (span.pStart && span.pEnd) {
    dx = span.pEnd[0] - span.pStart[0];
    dy = span.pEnd[1] - span.pStart[1];
    dz = span.pEnd[2] - span.pStart[2];
  } else {
    return null;
  }
  const norm = Math.hypot(dx, dy, dz);
  if (!Number.isFinite(norm) || norm < 1e-12) return null;
  const s = reversed ? -1 / norm : 1 / norm;
  return [dx * s, dy * s, dz * s];
}

const COLINEAR_DOT_THRESHOLD = 0.95;

/**
 * Order selected 1-D beams (`inputSpans`, e.g. from `s.selection.decls`)
 * node-to-node into continuous chains `[0, sum(L)]` (Robot style) with joint
 * markers and cumulative station coordinates for the 2-D SVG plot.
 *
 * Returns one `BeamChain` per connected component (when all selected beams
 * are contiguous, returns `[chain]` with `chain.contiguous === true`).
 */
export function buildBeamChains(inputSpans: readonly BeamChainInputSpan[]): BeamChain[] {
  if (inputSpans.length === 0) return [];

  const n = inputSpans.length;
  const used = new Uint8Array(n);
  const adj = new Map<number, number[]>();
  const outDeg = new Map<number, number>();
  const inDeg = new Map<number, number>();

  inputSpans.forEach((s, idx) => {
    (adj.get(s.nodeStart) ?? adj.set(s.nodeStart, []).get(s.nodeStart)!).push(idx);
    (adj.get(s.nodeEnd) ?? adj.set(s.nodeEnd, []).get(s.nodeEnd)!).push(idx);
    outDeg.set(s.nodeStart, (outDeg.get(s.nodeStart) ?? 0) + 1);
    inDeg.set(s.nodeEnd, (inDeg.get(s.nodeEnd) ?? 0) + 1);
  });

  const chains: BeamChain[] = [];
  const totalComponentsSuggested = () => chains.length === 1 && chains[0]!.spans.length === n;

  while (true) {
    let firstUnused = -1;
    for (let i = 0; i < n; i++) {
      if (!used[i]) {
        firstUnused = i;
        break;
      }
    }
    if (firstUnused < 0) break;

    // Collect all spans in the connected component of `firstUnused`.
    const compIndices: number[] = [];
    const compNodes = new Set<number>();
    const queueNodes = [inputSpans[firstUnused]!.nodeStart, inputSpans[firstUnused]!.nodeEnd];
    const visitedNodes = new Set<number>(queueNodes);
    const inComp = new Set<number>([firstUnused]);

    while (queueNodes.length > 0) {
      const u = queueNodes.shift()!;
      compNodes.add(u);
      for (const edgeIdx of adj.get(u) ?? []) {
        if (used[edgeIdx]) continue;
        inComp.add(edgeIdx);
        const sp = inputSpans[edgeIdx]!;
        const other = sp.nodeStart === u ? sp.nodeEnd : sp.nodeStart;
        if (!visitedNodes.has(other)) {
          visitedNodes.add(other);
          queueNodes.push(other);
        }
      }
    }
    for (const idx of inComp) compIndices.push(idx);
    compIndices.sort((a, b) => a - b);

    // Degree of each node within this component:
    const deg = new Map<number, number>();
    const compOut = new Map<number, number>();
    const compIn = new Map<number, number>();
    for (const idx of compIndices) {
      const sp = inputSpans[idx]!;
      deg.set(sp.nodeStart, (deg.get(sp.nodeStart) ?? 0) + 1);
      deg.set(sp.nodeEnd, (deg.get(sp.nodeEnd) ?? 0) + 1);
      compOut.set(sp.nodeStart, (compOut.get(sp.nodeStart) ?? 0) + 1);
      compIn.set(sp.nodeEnd, (compIn.get(sp.nodeEnd) ?? 0) + 1);
    }

    // Whether an endpoint's path (walking through any intermediate degree-2 nodes)
    // continues colinearly through the first degree >= 3 junction it reaches:
    const hasColinearThroughJunction = (epNode: number): boolean => {
      let curr = epNode;
      let prevEdge = -1;
      for (let step = 0; step < compIndices.length; step++) {
        const inc = (adj.get(curr) ?? []).filter((idx) => idx !== prevEdge && !used[idx] && inComp.has(idx));
        if (inc.length !== 1) return false;
        const e0 = inc[0]!;
        const sp0 = inputSpans[e0]!;
        const rev0 = sp0.nodeStart !== curr;
        const nextNode = rev0 ? sp0.nodeStart : sp0.nodeEnd;
        const nextDeg = deg.get(nextNode) ?? 0;
        if (nextDeg >= 3) {
          const dir0 = spanUnitDirection(sp0, rev0);
          if (!dir0) return false;
          for (const e1 of adj.get(nextNode) ?? []) {
            if (e1 === e0 || used[e1] || !inComp.has(e1)) continue;
            const sp1 = inputSpans[e1]!;
            const rev1 = sp1.nodeStart !== nextNode;
            const dir1 = spanUnitDirection(sp1, rev1);
            if (!dir1) continue;
            const dot = dir0[0] * dir1[0] + dir0[1] * dir1[1] + dir0[2] * dir1[2];
            if (dot > COLINEAR_DOT_THRESHOLD) return true;
          }
          return false;
        }
        if (nextDeg === 2) {
          prevEdge = e0;
          curr = nextNode;
          continue;
        }
        return false;
      }
      return false;
    };

    // Pick start node for the chain walk:
    // 1. Endpoint (degree === 1) with out-degree 1 and in-degree 0 that continues colinearly through a degree >= 3 junction
    // 2. Any endpoint (degree === 1) that continues colinearly through a degree >= 3 junction
    // 3. Endpoint (degree === 1) with out-degree 1 and in-degree 0 (natural tail of directed chain)
    // 4. Any endpoint (degree === 1), earliest in selection order
    // 5. `nodeStart` of the earliest span in the component (closed loop)
    const endpoints = [...deg.entries()].filter(([, d]) => d === 1).map(([node]) => node);
    const directedStarts = endpoints.filter((node) => (compOut.get(node) ?? 0) === 1 && (compIn.get(node) ?? 0) === 0);
    const currentNodeCandidate =
      directedStarts.find((node) => hasColinearThroughJunction(node)) ??
      endpoints.find((node) => hasColinearThroughJunction(node)) ??
      directedStarts[0] ??
      endpoints[0] ??
      inputSpans[compIndices[0]!]!.nodeStart;
    let currentNode: number = currentNodeCandidate;

    const orderedSpans: BeamChainSpan[] = [];
    const joints: BeamChainJoint[] = [{ nodeId: currentNode, x: 0 }];
    let xCursor = 0;
    let prevDir: [number, number, number] | null = null;

    while (true) {
      const candidates = (adj.get(currentNode) ?? []).filter((idx) => !used[idx] && inComp.has(idx));
      if (candidates.length === 0) break;

      const dotForCandidate = (idx: number): number => {
        if (!prevDir) return Number.NEGATIVE_INFINITY;
        const cand = inputSpans[idx]!;
        const candRev = cand.nodeStart !== currentNode;
        const nextDir = spanUnitDirection(cand, candRev);
        if (!nextDir) return Number.NEGATIVE_INFINITY;
        return prevDir[0] * nextDir[0] + prevDir[1] * nextDir[1] + prevDir[2] * nextDir[2];
      };

      // When continuing a chain (`orderedSpans.length > 0` and `prevDir !== null`),
      // prefer a nearly colinear candidate (`dot(prevDir, nextDir) > 0.95`) before
      // falling back to forward orientation, lowest `elementId`, and input order.
      candidates.sort((a, b) => {
        if (orderedSpans.length > 0 && prevDir !== null) {
          const dotA = dotForCandidate(a);
          const dotB = dotForCandidate(b);
          const colA = dotA > COLINEAR_DOT_THRESHOLD;
          const colB = dotB > COLINEAR_DOT_THRESHOLD;
          if (colA !== colB) return colA ? -1 : 1;
          if (colA && colB && dotA !== dotB) return dotB - dotA;
        }
        const aFwd = inputSpans[a]!.nodeStart === currentNode ? 0 : 1;
        const bFwd = inputSpans[b]!.nodeStart === currentNode ? 0 : 1;
        return aFwd - bFwd || inputSpans[a]!.elementId - inputSpans[b]!.elementId || a - b;
      });
      const chosenIdx = candidates[0]!;
      used[chosenIdx] = 1;
      const raw = inputSpans[chosenIdx]!;
      const reversed = raw.nodeStart !== currentNode;
      const nodeStart = reversed ? raw.nodeEnd : raw.nodeStart;
      const nodeEnd = reversed ? raw.nodeStart : raw.nodeEnd;
      const xStart = xCursor;
      const xEnd = xStart + raw.length;
      prevDir = spanUnitDirection(raw, reversed);

      // Expand single-station (xi = 0) to [-1, +1] so a flat span covers [xStart, xEnd].
      // For multi-station spans (e.g. Legendre or Radau interior Gauss points), record
      // `xiMin`, `xiMax`, `startEndKnown`, and `endEndKnown` without clamping interior
      // stations onto the unmeasured beam ends.
      const rawPairs: { xi: number; value: number }[] = [];
      let xiMin = -1;
      let xiMax = 1;
      let startEndKnown = true;
      let endEndKnown = true;
      if (raw.xi.length === 1) {
        const v0 = raw.values[0]!;
        rawPairs.push({ xi: -1, value: v0 }, { xi: 1, value: v0 });
      } else if (raw.xi.length >= 2) {
        xiMin = Number.POSITIVE_INFINITY;
        xiMax = Number.NEGATIVE_INFINITY;
        for (let i = 0; i < raw.xi.length; i++) {
          const xiVal = raw.xi[i]!;
          if (xiVal < xiMin) xiMin = xiVal;
          if (xiVal > xiMax) xiMax = xiVal;
          rawPairs.push({ xi: xiVal, value: raw.values[i]! });
        }
        const elemStartKnown = xiMin <= -1 + ENDPOINT_XI_TOL;
        const elemEndKnown = xiMax >= 1 - ENDPOINT_XI_TOL;
        startEndKnown = reversed ? elemEndKnown : elemStartKnown;
        endEndKnown = reversed ? elemStartKnown : elemEndKnown;
      } else {
        xiMin = Number.NaN;
        xiMax = Number.NaN;
        startEndKnown = false;
        endEndKnown = false;
      }

      const stations: BeamChainStationPoint[] = rawPairs
        .map(({ xi, value }) => {
          const u = reversed ? (1 - xi) * 0.5 : (xi + 1) * 0.5;
          return {
            xi,
            x: xStart + u * raw.length,
            value,
          };
        })
        .sort((a, b) => a.x - b.x);

      orderedSpans.push({
        decl: raw.decl,
        elementId: raw.elementId,
        nodeStart,
        nodeEnd,
        reversed,
        xStart,
        xEnd,
        length: raw.length,
        xiMin,
        xiMax,
        startEndKnown,
        endEndKnown,
        stations,
      });
      xCursor = xEnd;
      currentNode = nodeEnd;
      joints.push({ nodeId: currentNode, x: xCursor });
    }

    chains.push({
      spans: orderedSpans,
      joints,
      totalLength: xCursor,
      contiguous: false,
    });
  }

  const isSingleContiguous = totalComponentsSuggested();
  if (isSingleContiguous && chains[0]) {
    chains[0].contiguous = true;
  }
  return chains;
}

export type ChainableBeamSpan = {
  readonly decl: DeclPath;
  readonly elementId: number;
  readonly segmentIndex?: number;
  readonly endSegmentIndex?: number;
  readonly nodeStart?: number;
  readonly nodeEnd?: number;
  readonly pStart: readonly [number, number, number];
  readonly pEnd: readonly [number, number, number];
  readonly length: number;
  readonly xLocal: readonly [number, number, number];
  readonly xi: ArrayLike<number>;
  readonly values: ArrayLike<number>;
};

/**
 * Build the selected `BeamChain` list from `State.selection.decls` and `diagram3D.beams`.
 * Returns `[]` when no drawn 1-D beam is selected (never falls back to every beam in the model).
 */
export function buildSelectedBeamChainsFromState(
  s: Pick<State, "selection">,
  diagram3D: { readonly beams: readonly ChainableBeamSpan[] },
  lineNodes?: ArrayLike<number>,
): BeamChain[] {
  const byDecl = new Map<DeclPath, ChainableBeamSpan>();
  for (const b of diagram3D.beams) byDecl.set(b.decl, b);
  const selected = s.selection.decls.filter((d) => byDecl.has(d));
  if (selected.length === 0) return [];
  const spans: BeamChainInputSpan[] = [];
  for (const decl of selected) {
    const b = byDecl.get(decl);
    if (!b) continue;
    const segIdx = b.segmentIndex ?? 0;
    const endSeg = b.endSegmentIndex ?? segIdx;
    const nodeStart = b.nodeStart ?? (lineNodes ? lineNodes[segIdx * 2]! : 0);
    const nodeEnd = b.nodeEnd ?? (lineNodes ? lineNodes[endSeg * 2 + 1]! : 0);
    spans.push({
      decl: b.decl,
      elementId: b.elementId,
      nodeStart,
      nodeEnd,
      length: b.length,
      xi: b.xi,
      values: b.values,
      pStart: b.pStart,
      pEnd: b.pEnd,
      xLocal: b.xLocal,
    });
  }
  return buildBeamChains(spans);
}

