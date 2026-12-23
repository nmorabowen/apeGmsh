// ADR 0145 S8c (D6, one rule in one module): how the drawings of the mesh are coloured and dimmed. The faces and their
// slab (renderer/surfaces.ts), their outline edges, the lines and the extruded frames each colour their own primitives
// by these rules, so a group, a role or the selection's dim reads the same on all of them. The contour's colours are
// computed once for all of them (SceneInputs.shades, renderer/sceneInputs.ts).

import type { BlobStore } from "../state/blobs.ts";
import { roleColouring } from "../state/roles.ts";
import { legendEntryColour, selectedElementsOf } from "../state/selectors.ts";
import type { LegendEntry, MeshInfo, State } from "../state/types.ts";
import { themeTokens, toHexNumber, type ThemeMode } from "../theme/tokens.ts";
import { toLinear } from "./colormapTexture.ts";

/**
 * What the unselected model's colours are multiplied by while something is selected. Material colours are linear; the
 * renderer writes sRGB, so 0.07 reads as about 30 % brightness on screen.
 */
export const DIM = 0.07;
/** The outline edges' opacity while the model is dimmed. */
export const DIM_EDGE_OPACITY = 0.2;

/** The outline edges' opacity at rest, by theme (the faces' rims and the extruded frames' edges too). */
export const edgeOpacity = (theme: ThemeMode): number => (theme === "light" ? 0.72 : 0.45);

/** The selection dims the rest of the model: an element (a selected declaration that holds one) or a node is selected. */
export const selectionDims = (s: State): boolean => s.selection.nodes.length > 0 || selectedElementsOf(s).length > 0;

/**
 * What colours the primitives: by physical group (the loader's legend and per-primitive group blobs) or by the
 * structural role the file records (state/roles.ts, per element, mapped to the primitives here). Not for the contour,
 * whose colours are SceneInputs.shades.
 */
export function colourSource(s: State, info: MeshInfo, blobs: BlobStore): { legend: readonly LegendEntry[]; line: Int32Array; tri: Int32Array } {
  if (s.visibility.colourBy === "group") return { legend: info.legend, line: blobs.i32(info.lineGroup), tri: blobs.i32(info.triGroup) };
  const r = roleColouring(s);
  if (!r) throw new Error("meshColours: colour by role with no mesh");
  const perPrim = (element: Int32Array) => Int32Array.from(element, (e) => r.byElement[e]!);
  return { legend: r.legend, line: perPrim(blobs.i32(info.lineElement)), tri: perPrim(blobs.i32(info.triElement)) };
}

/** The outline edges' colour: the role edge while coloured by role, else the theme's edge. */
export function edgeColour(colourBy: State["visibility"]["colourBy"], theme: ThemeMode): number {
  const t = themeTokens(theme);
  return toHexNumber(colourBy === "role" ? t.edgeRole : t.edge);
}

/** Vertex colours of the drawn primitives from a legend and a per-primitive row index. */
export function colours(legend: readonly LegendEntry[], group: Int32Array, map: Int32Array, perPrim: number, theme: ThemeMode): Float32Array {
  const out = new Float32Array(map.length * perPrim * 3);
  // LineMaterial (perPrim === 2) is unlit and runs linearToSRGB on output; linearising in light mode keeps 1-D beams true to their legend chip.
  const linearise = perPrim === 2 && theme === "light";
  for (let d = 0; d < map.length; d++) {
    const entry = legend[group[map[d]!]!];
    if (!entry) throw new Error(`meshColours: primitive ${map[d]} has no legend row`);
    const srgb = legendEntryColour(entry, theme);
    const c = linearise ? [toLinear(srgb[0]), toLinear(srgb[1]), toLinear(srgb[2])] : srgb;
    for (let v = 0; v < perPrim; v++) out.set(c, (d * perPrim + v) * 3);
  }
  return out;
}
