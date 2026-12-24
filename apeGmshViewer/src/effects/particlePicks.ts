// ADR 0134 Amendment 5: what the particle frame shows besides the read (body colour, hidden bodies, the
// picks, the theme the body colours are for), and the frame's drawn particles. The reads themselves, the
// frame's, the picked particles' and their history, are Jobs (./particles.ts, ADR 0145 D5).

import { componentOf, particleRange } from "../renderer/particles.ts";
import { bodyColour, shownRows, takeRows } from "../state/particlePick.ts";
import type { ParticleStageInfo } from "../state/types.ts";

export /** Amendment 5: what the particle frame shows besides the read (body colour, hidden bodies, picks, the theme the body colours are for). */
interface ParticleLookAsked {
  byBody: boolean;
  hidden: number[];
  picked: number[];
  theme: "dark" | "light";
}

/** The read particles the frame draws: a hidden body's are dropped (not drawn, not pickable), then coloured by body or by the field. */
export function shownParticles(
  st: ParticleStageInfo,
  read: { positions: Float64Array; values: Float64Array | null; nComp: number; ids: Float64Array; bodies: Int32Array | null },
  colour: { field: string; component: number } | null,
  look: ParticleLookAsked,
): { positions: Float64Array; ids: Float64Array; scalar: Float64Array | null; rgb: Float32Array | null; range: { min: number; max: number } | null; noValue: number } {
  const keep = shownRows(read.bodies, look.hidden);
  const positions = takeRows(read.positions, st.ndm, keep);
  const ids = takeRows(read.ids, 1, keep);
  if (!look.byBody) {
    const scalar = colour && read.values ? componentOf(takeRows(read.values, read.nComp, keep), read.nComp, colour.component) : null;
    const r = scalar ? particleRange(scalar) : { range: null, noValue: 0 };
    return { positions, ids, scalar, rgb: null, range: r.range, noValue: r.noValue };
  }
  if (read.bodies === null) throw new Error("these particles carry no body id, so they cannot be coloured by body");
  const bodies = takeRows(read.bodies, 1, keep);
  const rgb = new Float32Array(bodies.length * 3);
  const memo = new Map<number, [number, number, number]>();
  for (let i = 0; i < bodies.length; i++) {
    const b = bodies[i]!;
    let c = memo.get(b);
    if (c === undefined) memo.set(b, (c = bodyColour(st, b, look.theme)));
    rgb.set(c, i * 3);
  }
  return { positions, ids, scalar: null, rgb, range: null, noValue: 0 };
}
