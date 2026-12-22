// "Save this bug" (ADR 0145 Amendment 1): the header's button, Ctrl+Shift+B, and the note that says where the file
// went or why it was not saved. Mounted in the human's window only (renderer/app.ts). The header hides itself with no
// model and when the results failed with none; the shortcut, the Spotlight command and the note do not.

import type { State, Store } from "../state/store.ts";
import { byId, el, listen } from "../ui/dom.ts";

/** How long the note of a save stays; a failure stays until it is clicked, or until the next save. */
const NOTE_MS = 8000;

/** What the note says, or null for none. */
export function bugNoteOf(bug: State["bug"]): string | null {
  if (bug?.status === "saved") return `Bug saved to ${bug.note}`;
  return bug?.status === "failed" ? `The bug was not saved: ${bug.note}` : null;
}

export function mountSaveBug(store: Store): () => void {
  const button = el("button", "spotlight-pill", "Save bug");
  button.title = "Save what is open and what you did since, as an .apebug.json to replay (Ctrl+Shift+B)";
  byId("header").append(button);
  const note = el("div", "bug-note");
  note.setAttribute("role", "status");
  note.title = "click to close";
  document.body.append(note);
  let timer: ReturnType<typeof setTimeout> | undefined;
  const render = (s: State, prev: State | null) => {
    if (prev && s.bug === prev.bug) return;
    button.disabled = s.bug === null || s.bug.status === "saving";
    const text = bugNoteOf(s.bug);
    note.textContent = text ?? "";
    note.hidden = text === null;
    note.classList.toggle("refused", s.bug?.status === "failed");
    clearTimeout(timer);
    if (s.bug?.status === "saved") timer = setTimeout(() => (note.hidden = true), NOTE_MS);
  };
  const onKey = (e: KeyboardEvent) => {
    if (!(e.ctrlKey || e.metaKey) || !e.shiftKey || e.altKey || e.repeat || e.key.toLowerCase() !== "b") return;
    e.preventDefault();
    store.dispatch({ type: "saveBug" });
  };
  window.addEventListener("keydown", onKey);
  const offs = [listen(button, "click", () => store.dispatch({ type: "saveBug" })), listen(note, "click", () => (note.hidden = true)), store.subscribe(render)];
  render(store.get(), null);
  return () => {
    window.removeEventListener("keydown", onKey);
    clearTimeout(timer);
    for (const off of offs) off();
    button.remove();
    note.remove();
  };
}
