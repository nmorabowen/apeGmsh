// The state selectors' single-slot memo (VR5-e #3295): one key, one value, one comparison.
//
// Each `memoSelector` call returns a fresh slot, so its owner (a module, or an
// instance) holds its own. Pure: no three.js and no DOM.

import type { State } from "./types.ts";

/** Whether two keys are the same: the same length, and each element `===` (NaN never equals itself). */
const sameKey = (a: readonly unknown[], b: readonly unknown[]): boolean => a.length === b.length && a.every((v, i) => v === b[i]);

/** The memoised selector: `fn`'s last value, while `inputs` gives the same key. */
export type MemoSelector<A extends readonly unknown[], R> = ((...args: A) => R) & {
  /** The parts of the State the selector reads (test/state/memo.test.ts holds it to them), when it declares them. */
  readonly reads?: readonly (keyof State)[];
  /** Forget the slot: the next call recomputes. */
  reset(): void;
};

const declared = new Map<string, readonly (keyof State)[]>();

/**
 * `fn` memoised on the key `inputs` gives: a call whose key has the length of
 * the last one and `===` elements returns the last value, any other call
 * recomputes. A throw inside `fn` writes nothing, so the next call retries.
 * `opts.reads` declares the `State` parts the selector reads; a second
 * selector declaring under the same `opts.name` raises.
 */
export function memoSelector<A extends readonly unknown[], K extends readonly unknown[], R>(
  inputs: (...args: A) => K,
  fn: (key: K, ...args: A) => R,
  opts?: { name: string; reads?: readonly (keyof State)[] },
): MemoSelector<A, R> {
  let slot: { key: K; value: R } | null = null;
  const selector = (...args: A): R => {
    const key = inputs(...args);
    if (slot && sameKey(slot.key, key)) return slot.value;
    const value = fn(key, ...args);
    slot = { key, value };
    return value;
  };
  if (opts?.reads) {
    if (declared.has(opts.name)) throw new Error(`memoSelector: a selector named '${opts.name}' already declares its reads`);
    declared.set(opts.name, opts.reads);
  }
  return Object.assign(selector, {
    reads: opts?.reads,
    reset: () => {
      slot = null;
    },
  });
}

/** The selectors that declare their reads, by name, in the order declared (test/state/memo.test.ts probes each). */
export function declaredReads(): ReadonlyMap<string, readonly (keyof State)[]> {
  return declared;
}

/** The `State` parts selector `name` declares; raises for a name no selector declares under. */
export function readsOf(name: string): readonly (keyof State)[] {
  const r = declared.get(name);
  if (!r) throw new Error(`memoSelector: no selector named '${name}' declares its reads (declared: ${[...declared.keys()].join(", ") || "none"})`);
  return r;
}
