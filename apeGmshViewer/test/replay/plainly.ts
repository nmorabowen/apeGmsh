// What two drawings differ in, a sentence per layer for whoever reads a replay (replay.ts): the layer, what differs and by
// how much, then where exactly.

import { POSITION_ATTRS } from "../contract/layerContracts.ts";
import { differences, DRAW_ORDER, lookApart, type SceneSnapshot } from "../contract/sceneSnapshot.ts";

/** A layer as a reader says it: `extrudedFrames` is "extruded frames". */
export const inWords = (layer: string): string => layer.replace(/([a-z])([A-Z])/g, "$1 $2").toLowerCase();
/** The layer an object's path is in: the scene's own child that holds it. */
const layerOf = (path: string): string => (path.split("/")[1] ?? path).split(":")[0]!.replace(/(\.root)?#\d+$/, "");
const amount = (x: number): string => String(Number(x.toPrecision(3)));

/** How many details a sentence is followed by. */
const DETAILS = 4;

/** A sentence for each layer that `a` and `b` draw apart, and its details; `size` is the model's, to say how much is much. */
export function layersApart(a: SceneSnapshot, b: SceneSnapshot, [inA, inB]: readonly [string, string], size: number | null): { plain: string; details: string[] }[] {
  const layers = new Map<string, string[]>(), orders = new Map<string, Set<string>>();
  for (const { at, what } of differences(a, b, 10_000)) {
    const swap = (DRAW_ORDER as readonly string[]).includes(at) ? /^(.*) before (.*) live/.exec(what) : null;
    const layer = layerOf(swap ? swap[1]! : at);
    const said = what.replace(/\blive\b/g, inA).replace(/\bfresh\b/g, inB);
    layers.set(layer, [...(layers.get(layer) ?? []), `${at}: ${said}`]);
    if (swap) orders.set(layer, (orders.get(layer) ?? new Set()).add(inWords(layerOf(swap[2]!))));
  }
  return [...layers].map(([layer, details]) => {
    const parts: string[] = [];
    let moved = 0, points = 0, far = 0, recoloured = 0, colours = 0;
    const onlyA: string[] = [], onlyB: string[] = [], counts: string[] = [], looks = new Set<string>(), others = new Set<string>();
    for (const path of new Set([...Object.keys(a), ...Object.keys(b)])) {
      if ((DRAW_ORDER as readonly string[]).includes(path) || layerOf(path) !== layer) continue;
      const x = a[path], y = b[path], name = path.split("/").at(-1)!.replace(/#0$/, "");
      if (!x || !y) {
        (x ? onlyA : onlyB).push(name);
        continue;
      }
      for (const { field } of lookApart(x.meta, y.meta)) looks.add(field);
      for (const [attr, u] of Object.entries(x.values)) {
        const v = y.values[attr];
        if (!v || v.length !== u.length) {
          if (POSITION_ATTRS.has(attr)) counts.push(`its points number ${u.length / 3} ${inA}, ${(v?.length ?? 0) / 3} ${inB}`);
          else others.add(attr);
          continue;
        }
        const apart = (i: number) => Math.abs(u[i]! - v[i]!) > 1e-6 * Math.max(1, Math.abs(v[i]!));
        const triples = POSITION_ATTRS.has(attr) || /colou?r/i.test(attr);
        for (let i = 0; i < u.length; i += triples ? 3 : 1) {
          if (!triples) {
            if (apart(i)) others.add(attr);
            continue;
          }
          const off = apart(i) || apart(i + 1) || apart(i + 2);
          if (POSITION_ATTRS.has(attr)) {
            points++;
            if (off) moved++, (far = Math.max(far, Math.hypot(u[i]! - v[i]!, u[i + 1]! - v[i + 1]!, u[i + 2]! - v[i + 2]!)));
          } else {
            colours++;
            if (off) recoloured++;
          }
        }
      }
    }
    if (onlyA.length) parts.push(`drawn only ${inA} (${[...new Set(onlyA)].join(", ")})`);
    if (onlyB.length) parts.push(`drawn only ${inB} (${[...new Set(onlyB)].join(", ")})`);
    if (moved) parts.push(`${moved} of ${points} points are elsewhere, by up to ${amount(far)}${size ? ` (${amount((100 * far) / size)}% of the model's size)` : ""}`);
    if (counts.length) parts.push([...new Set(counts)].join("; "));
    if (recoloured) parts.push(`${recoloured} of ${colours} colours are not the same`);
    if (looks.size) parts.push(`another look (${[...looks].join(", ")})`);
    if (others.size) parts.push(`other drawn values are not the same (${[...others].join(", ")})`);
    if (orders.has(layer)) parts.push(`drawn before ${[...orders.get(layer)!].join(", ")} ${inA} and after ${inB}, so what covers what may change`);
    return {
      plain: `${inWords(layer)}, ${inA} and ${inB}: ${parts.join("; ")}`,
      details: [...details.slice(0, DETAILS), ...(details.length > DETAILS ? [`and ${details.length - DETAILS} more`] : [])],
    };
  });
}
