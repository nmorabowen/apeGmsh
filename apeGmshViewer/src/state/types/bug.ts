// "Save this bug" (ADR 0145 Amendment 1): what the button, the shortcut and the note show.
// One slice of the store's types; src/state/types.ts re-exports it, and the
// panels import it from there. A slice file imports sibling files, never the barrel.

/** The save of a bug report; null where the window saves none (every mode but view). */
export type BugState = {
  status: "ready" | "saving" | "saved" | "failed";
  /** saved: the file written; failed: why it was not; else null */
  note: string | null;
} | null;
