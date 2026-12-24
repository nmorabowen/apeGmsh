// The automatic marker sizes, as Jobs (ADR 0145 D5, S9j): the node markers', the hinge markers' and the Gauss
// markers' size, chosen when they are on, the size is automatic (`null`) and a mesh is shown. What
// `Effects.syncNodeSize`, `syncHingeSize` and `syncGaussSize` did by hand: compute in the store listener, then
// `queueMicrotask` the dispatch behind a guard on `size === null`.
//
// The guard saw only the size, never the mesh: two loads in one tick (the first one's size lands after the second
// one reset the size) left the second model with the first one's marker size. A job lands only for the key and the
// mesh it was asked for, so the size that lands is the one of the mesh on screen. The size also depends on the window
// (its pixels), which no store read names: nothing is kept (`cache: false`), so a size asked again is measured again.
// A throw while measuring (a blob released) ends the job `failed` with its reason in `s.jobs`; it stood as an
// exception in the listener before, and the size was asked again by every later event.

import { smartNodeSize } from "../state/nodes.ts";
import { buildHinges3D, smartHingeSize } from "../state/hinges.ts";
import type { BlobStore } from "../state/blobs.ts";
import type { Event, State } from "../state/types.ts";
import type { JobSpec } from "./job.ts";

/** The window's smaller side, in pixels: the size is chosen against it. */
const viewportPx = (): number => (typeof window === "undefined" ? 900 : Math.min(window.innerWidth, window.innerHeight));

/** The mesh's beam and edge segments, as the markers' size is measured against them. */
function segmentsOf(s: State, blobs: BlobStore): Float32Array {
  const edges = blobs.f32(s.mesh!.edgePositions);
  return edges.length ? edges : blobs.f32(s.mesh!.linePositions);
}

/** One automatic size: wanted while its markers are on with no size chosen, over the mesh shown. */
function sizeJob(name: "nodeSize" | "hingeSize" | "gaussSize", reads: readonly string[], wanted: (s: State) => boolean, measure: (s: State) => number, event: (size: number) => Event): JobSpec<number> {
  return {
    name,
    reads,
    key: (s) => (s.mesh && wanted(s) ? "auto" : null),
    run: (s) => measure(s),
    attempts: 1,
    what: `the ${name === "nodeSize" ? "node" : name === "hingeSize" ? "hinge" : "Gauss"} marker size`,
    cache: false,
    deliver: (_key, o) => (o.ok ? [event(o.value)] : []),
  };
}

export const nodeSizeJob = (blobs: BlobStore): JobSpec<number> =>
  sizeJob("nodeSize", ["nodes.on", "nodes.size", "mesh"], (s) => s.nodes.on && s.nodes.size === null, (s) => smartNodeSize(segmentsOf(s, blobs), s.mesh!.radius, viewportPx()), (size) => ({ type: "setNodeSize", size, auto: true }));

export const gaussSizeJob = (blobs: BlobStore): JobSpec<number> =>
  // Smaller than the nodes', so the two read apart when both are on.
  sizeJob("gaussSize", ["gaussPoints.on", "gaussPoints.size", "mesh"], (s) => s.gaussPoints.on && s.gaussPoints.size === null, (s) => Math.max(2, smartNodeSize(segmentsOf(s, blobs), s.mesh!.radius, viewportPx()) - 2), (size) => ({ type: "setGaussSize", size, auto: true }));

export const hingeSizeJob = (blobs: BlobStore): JobSpec<number> =>
  sizeJob(
    "hingeSize",
    ["hinges.on", "hinges.size", "hinges.colorBy", "mesh", "decls", "blocks"],
    (s) => s.hinges.on && s.hinges.size === null,
    (s) => smartHingeSize(buildHinges3D(s, blobs, null, null, undefined, "every site").positions, s.mesh!.radius, viewportPx()),
    (size) => ({ type: "setHinges", size, auto: true }),
  );
