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

/** Who dispatched: the person at the window (a gesture, a panel), or the app on its own account (the effects, a feed). */
export type Origin = "user" | "app";
/** Told of every dispatch before it is reduced, no-ops included (bugLog.ts, which never throws). */
type Observer = (e: Event, origin: Origin, s: State) => void;

export class Store {
  private state: State = initialState;
  private listeners: Listener[] = [];
  private observer: Observer | null = null;

  get(): State {
    return this.state;
  }

  /** The one observer of the dispatches (the bug log). */
  observe(o: Observer): void {
    this.observer = o;
  }

  dispatch(e: Event, origin: Origin = "user"): void {
    const prev = this.state;
    this.observer?.(e, origin, prev);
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

class AppStore extends Store {
  private readonly base: Store;

  constructor(base: Store) {
    super();
    this.base = base;
  }

  override get(): State {
    return this.base.get();
  }

  override dispatch(e: Event): void {
    this.base.dispatch(e, "app");
  }

  override subscribe(l: Listener): () => void {
    return this.base.subscribe(l);
  }
}

/** `store` for a dispatcher that is not the person at the window: the same state and listeners, its events marked `app`. */
export function asApp(store: Store): Store {
  return new AppStore(store);
}
