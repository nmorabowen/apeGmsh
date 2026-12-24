// The shape of a model-definition window's view.
//
// A view is pure: `(state, act) -> DOM`. It reads the state and selectors,
// and a click dispatches an event through `act`; it never calls another
// panel or window (ADR 0112 D6). The frame (frame.ts) mounts it and calls it
// again whenever the state it reads changes.

import type { Event, State } from "../../state/store.ts";

export type WindowView = (s: State, act: (e: Event) => void) => HTMLElement;
