// The one state store (ADR 0112 D6).
//
// Artifacts load into a single state; views render from it; user actions
// are events that a pure reducer applies (reduce.ts). No view keeps its own
// copy of model data, and no view calls another view: panels dispatch
// events and read selectors (selectors.ts); side effects live in
// src/effects.ts. The types are in types.ts.

import { initialState, reduce } from "./reduce.ts";
import type { Event, State } from "./types.ts";

export type { Event, State } from "./types.ts";
export { initialState, reduce } from "./reduce.ts";

export type Listener = (s: State, prev: State) => void;

export class Store {
  private state: State = initialState;
  private listeners: Listener[] = [];

  get(): State {
    return this.state;
  }

  dispatch(e: Event): void {
    const prev = this.state;
    const next = reduce(prev, e);
    if (next === prev) return;
    this.state = next;
    // One listener throwing never stops the ones after it (ADR 0145 D5): all run, then the error is thrown, so it stays loud.
    const errors: unknown[] = [];
    for (const l of this.listeners) {
      try {
        l(next, prev);
      } catch (err) {
        errors.push(err);
      }
    }
    if (errors.length === 1) throw errors[0];
    if (errors.length > 1) throw new AggregateError(errors, `${errors.length} listeners threw on "${e.type}"`);
  }

  /** Subscribe; the returned function unsubscribes. */
  subscribe(l: Listener): () => void {
    this.listeners = [...this.listeners, l];
    return () => {
      this.listeners = this.listeners.filter((x) => x !== l);
    };
  }
}
