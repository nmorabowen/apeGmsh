// "Save this bug" (ADR 0145 Amendment 1), the page's side: record what happens (`recordBugs`, from the first
// dispatch on), and, when the store asks, hand it to main's save door (`followBugSaves`, the human's window only).
// main/saveBug.ts adds the files, the picture and the version, and writes where the save dialog says.

import type { PreloadApi } from "../main/ipc.ts";
import { bugFactsOf, BugLog, bugNameOf, type BugPage, type PageError } from "../state/bugLog.ts";
import type { State, Store } from "../state/store.ts";
import { thrownText } from "./job.ts";

/** The page's last errors kept, and how much of each. */
const MAX_ERRORS = 20, MESSAGE_CHARS = 1000, STACK_CHARS = 4000;

/** Watch `store` and the page's errors from now on; the returned function is the report as it stands: its text, and the name to suggest. */
export function recordBugs(store: Store, page: Pick<EventTarget, "addEventListener">): () => { text: string; name: string } {
  const log = new BugLog(() => performance.now());
  store.observe(log.observe);
  const errors: PageError[] = [];
  const keep = (err: unknown, said?: string) => {
    // The browser's notice that a resize will be told next frame, not a failure.
    if (said?.startsWith("ResizeObserver loop")) return;
    const stack = err instanceof Error && err.stack ? err.stack.slice(0, STACK_CHARS) : null;
    errors.push({ t: Math.round(performance.now()), message: (said || thrownText(err)).slice(0, MESSAGE_CHARS), stack });
    if (errors.length > MAX_ERRORS) errors.shift();
  };
  page.addEventListener("error", (e) => keep((e as ErrorEvent).error, (e as ErrorEvent).message));
  page.addEventListener("unhandledrejection", (e) => keep((e as PromiseRejectionEvent).reason));
  return () => {
    const s = store.get();
    const report: BugPage = { log: log.snapshot(s), facts: bugFactsOf(s), errors };
    return { text: JSON.stringify(report), name: bugNameOf(s, new Date()) };
  };
}

/** Carry each `saveBug` to main and its answer back to the store; the window can save one from here on. */
export function followBugSaves(store: Store, door: PreloadApi["saveBug"], report: ReturnType<typeof recordBugs>): () => void {
  const save = async () => {
    // Read before the first await: the state the person saw when they asked.
    const { text, name } = report();
    return door(text, name);
  };
  const failed = (note: string) => store.dispatch({ type: "bugStatus", status: { status: "failed", note } });
  const carry = (s: State, prev: State) => {
    if (s.bug?.status !== "saving" || prev.bug?.status === "saving") return;
    save().then(
      (a) => (a.ok ? store.dispatch({ type: "bugStatus", status: { status: "saved", note: a.path } }) : a.cancelled ? store.dispatch({ type: "bugStatus", status: { status: "ready", note: null } }) : failed(a.error)),
      (err: unknown) => failed(thrownText(err)),
    );
  };
  const off = store.subscribe(carry);
  store.dispatch({ type: "bugStatus", status: { status: "ready", note: null } });
  return off;
}
