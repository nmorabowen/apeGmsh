// The state selectors' single-slot memo (VR5-e #3295): one key, one value, one comparison.
//
// Each `memoSelector` call returns a fresh slot, so its owner (a module, or an
// instance) holds its own. Pure: no three.js and no DOM.

import type { State } from "./types.ts";

/** Whether two keys are the same: the same length, and each element `===` (NaN never equals itself). */
const sameKey = (a: readonly unknown[], b: readonly unknown[]): boolean => a.length === b.length && a.every((v, i) => v === b[i]);

/** A slot as the registry hands it out: its arguments are its own, so a caller outside its module casts. */
type BuiltSlot = ((...args: never[]) => unknown) & { readonly reads?: readonly (keyof State)[]; reset(): void };

/** Every slot `memoSelector` built, held weakly: the registry keeps no slot (or the value it holds) alive. */
const built: WeakRef<BuiltSlot>[] = [];

/**
 * `fn` memoised on the key `inputs` gives: a call whose key has the length of
 * the last one and `===` elements returns the last value; any other call
 * recomputes. A throw inside `fn` writes nothing, so the next call retries.
 *
 * `opts.name` names the selector (stack traces, profiles). `opts.reads`
 * declares every `State` part the selector reads, the parts its key is built
 * on. Every slot is registered (`memoSelector.built()`), exported or not, and
 * test/state/memo.test.ts holds each one that declares `reads` to them (#3307).
 */
export function memoSelector<A extends readonly unknown[], K extends readonly unknown[], R>(
  inputs: (...args: A) => K,
  fn: (key: K, ...args: A) => R,
  opts?: { name: string; reads?: readonly (keyof State)[] },
): ((...args: A) => R) & { readonly reads?: readonly (keyof State)[]; reset(): void } {
  let slot: { key: K; value: R } | null = null;
  const selector = (...args: A): R => {
    const key = inputs(...args);
    if (slot && sameKey(slot.key, key)) return slot.value;
    const value = fn(key, ...args);
    slot = { key, value };
    return value;
  };
  if (opts) Object.defineProperty(selector, "name", { value: opts.name });
  const memo = Object.assign(selector, {
    reads: opts?.reads,
    /** Forget the slot: the next call recomputes. */
    reset: () => {
      slot = null;
    },
  });
  built.push(new WeakRef(memo as BuiltSlot));
  return memo;
}

/** The slots `memoSelector` built that are still alive, in build order (a module's slots live as long as the module). */
memoSelector.built = (): BuiltSlot[] => built.flatMap((r) => r.deref() ?? []);
