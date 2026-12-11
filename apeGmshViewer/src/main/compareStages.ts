// The compare set's stages, as `variants:compare` answers them (W4d #2843).
//
// A module of its own, with type-only imports (VR5-u2, #3240): main.ts needs this
// one function, and importing it from ./results.ts would put the module that wraps
// a reader (`ResultsHost`) beside a value main.ts may take. With it here,
// .dependency-cruiser.cjs `main-reads-in-loader` names main/results.ts, so main
// cannot construct `ResultsHost` without lint failing.

import type { CompareStageIn } from "../state/types.ts";
import type { ResultsMeta } from "./results.ts";

/**
 * The compare set's stages as `variants:compare` answers them (state/types.ts
 * `CompareStageIn`): the difference matches the window's stage by
 * `programName`, so it is carried (W4d #2843). main.ts and the tests share it.
 */
export function compareStagesOf(meta: Pick<ResultsMeta, "stages">): CompareStageIn[] {
  return meta.stages.map((s) => ({ id: s.id, name: s.name, programName: s.programName, nodal: [...s.nodal], time: [...s.time] }));
}
