// What each registered layer (src/renderer/layers/registry.ts) owes the deformed shape, and where a node is and goes: the
// table and the two lookups layers.test.ts holds its rules C2-C4 with, and the replay of a saved bug (test/replay/replay.ts)
// its movement probe. The table's exemptions are held to scripts/adr0145-baseline.json `layerExemptions` when this module
// loads, so neither reads one the file (and `land_pr.py` check 13) does not name.

import type { LAYER_SPECS } from "../../src/renderer/layers/registry.ts";
import type { Event, State } from "../../src/state/types.ts";
import { BASELINE } from "./baseline.ts";
import type { Opened } from "./headless.ts";

/** What C2-C4 check of a registered layer beside its spec: how it is made to draw, and the property it holds instead of following the deformed shape linearly. */
export interface Contract {
  /** the events beside its card's switch (the spec's `card`) that make it draw */
  on?: Event[];
  /** C4: why this layer does not follow the deformed shape (absent: it must) */
  staysUndeformed?: string;
  /**
   * C4: the layer's offset points turn with the deformed chord, so they are not linear in the scale (absent: they
   * are). The exemption is a property: `risers` is the drawing (its key suffix) whose vertices pair up as (base, top)
   * per station, and every pair keeps its length at 0, s and 2s: the offset rotates, it does not stretch. The points
   * on nodes are checked all the same.
   */
  turnsWithChord?: { risers: string };
  /**
   * C4: the layer draws the cut of the solid by its planes, which slides along the cells with the scale, so it is not
   * linear in it. The exemption is a property: its `position` attribute of every cap is `sliceSolids` of the node table
   * of the solid moved by s u of each node's own displacement, at s = 0, the scale and twice it, the displacement being
   * the effects' (never the layer's own).
   */
  slicesMovedSolid?: true;
  /**
   * C4: of coincident nodes, the layer draws on one that moves. Without it a point on a spring's node may answer for its
   * ground, which stands at the same place, so a layer that never moves passes.
   */
  onMovingNode?: true;
}

/** A registry name. */
export type LayerName = keyof typeof LAYER_SPECS;

/**
 * Every registered layer's contract, by its registry name: tsc refuses a registry layer with no entry here. A layer
 * that is not an overlay on the analysis mesh says why, and C2-C4 do not run on it. The exemptions may only shrink.
 */
export const CONTRACTS: Record<LayerName, Contract | { notAMeshOverlay: string }> = {
  // ADR 0145 S8c: the faces (and, with the frames extruded, their slab) and their outline edges, on every drawn vertex.
  surfaces: {},
  edges: {},
  // ADR 0145 S8c: the segments, as thick lines or as the solids of the extruded frames, and their rigid offsets.
  lines: {},
  extrudedFrames: { on: [{ type: "toggleExtrudeFrames", on: true }] },
  offsets: { on: [{ type: "toggleShowOffsets", on: true }] },
  // ADR 0145 S8c: the selection highlight: the walks select elements and nodes (test/contract/moves.ts).
  highlight: {},
  lineDiagram: { turnsWithChord: { risers: "/LineSegments#2:position" } },
  loads: {},
  reactions: {},
  vectors: {},
  principal: {},
  cracks: {},
  // The arrow's tip is the spring's second node, over its ground in the fixtures.
  springs: { onMovingNode: true },
  hinges: {},
  supports: {},
  entities: { notAMeshOverlay: "the .user.h5's /entities (cuts, storeys, point sets): no results, undeformed, and no fixture here has them" },
  gauss: {},
  caps: {
    // A section plane through the solid (contour_staged's column is x in 0..1): the other fixtures have no solid, so it caps nothing there.
    on: [{ type: "addClipPlane", normal: [1, 0, 0] }, { type: "setClipOffset", id: "plane-1", offset: 0.5 }],
    slicesMovedSolid: true,
  },
  // ADR 0145 S8b: the node markers (renderer/nodeLayer.ts), a point on every drawn node: they follow the deformed shape linearly.
  nodes: {},
  // ADR 0145 S8a: the deformed shape's own drawings (renderer/ghost.ts). The ghost's switch is a control of the deformed shape, not a card.
  ghost: { on: [{ type: "setReferenceGhost", on: true }], staysUndeformed: "the reference ghost is the undeformed mesh, drawn beside the deformed one" },
  missingMarkers: { staysUndeformed: "drawn on the deformed shape at the drawn nodes that have no displacement, which it draws where they are (contour_nodata's stage erect)" },
};

/** Where `contracts` and scripts/adr0145-baseline.json `layerExemptions` differ: every key of an entry is an exemption, so a new kind counts too, but `on` and `onMovingNode`, which asks for more. */
export function exemptionDrift(contracts: Readonly<Record<string, object>>): string[] {
  const held = Object.entries(contracts).flatMap(([name, c]) =>
    Object.entries(c as Contract).filter(([kind]) => kind !== "on" && kind !== "onMovingNode").map(([kind, v]) => `${kind}: ${name}${kind === "turnsWithChord" ? (v as { risers: string }).risers : ""}`),
  );
  const { notMadeByTheRegistry: _classes, ...byLayer } = BASELINE.layerExemptions; // layers.test.ts holds these
  const named = Object.entries(byLayer).flatMap(([kind, names]) => names.map((n) => `${kind}: ${n}`));
  return [
    ...held.filter((x) => !named.includes(x)).map((x) => `new ${x}: a maintainer gate (ADR 0145 D8)`),
    ...named.filter((x) => !held.includes(x)).map((x) => `gone ${x}: delete it from the file`),
  ];
}
const drift = exemptionDrift(CONTRACTS);
if (drift.length) throw new Error(`layerContracts.ts and scripts/adr0145-baseline.json layerExemptions differ: ${drift.join("; ")}`);

/** The attributes that place a drawing. */
export const POSITION_ATTRS = new Set(["position", "aTip", "aTipA", "aTipB", "instanceStart", "instanceEnd"]);

/** The mesh nodes at a point (exactly, to float32 rounding): coincident nodes all answer. */
export function nodeLookup(h: Opened, s: State): (x: number, y: number, z: number) => number[] {
  const ids = h.blobs.get(s.mesh!.nodes!.ids) as Float64Array;
  const xyz = h.blobs.get(s.mesh!.nodes!.xyz) as Float64Array;
  const q = (v: number) => Math.round(Math.fround(v) * 1e4) / 1e4;
  const at = new Map<string, number[]>();
  for (let i = 0; i < ids.length; i++) {
    const k = `${q(xyz[3 * i]!)},${q(xyz[3 * i + 1]!)},${q(xyz[3 * i + 2]!)}`;
    at.set(k, [...(at.get(k) ?? []), ids[i]!]);
  }
  return (x, y, z) => at.get(`${q(x)},${q(y)},${q(z)}`) ?? [];
}

/** A node's recorded displacement at the step shown ([0, 0, 0] when it has none: it is drawn undeformed). */
export function nodalDisplacement(h: Opened): (id: number) => [number, number, number] {
  const n = h.effects.currentDisplacement()?.nodal;
  return (id) => {
    const r = n?.column.get(id);
    if (r === undefined || !n) return [0, 0, 0];
    const v = (a: Float64Array | null) => (a && Number.isFinite(a[r]!) ? a[r]! : 0);
    return [v(n.rows[0]), v(n.rows[1]), v(n.rows[2])];
  };
}
