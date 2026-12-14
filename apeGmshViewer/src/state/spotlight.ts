// Spotlight (`Ctrl+K` / `Cmd+K`) state, exhaustive EventType ledger, and pure
// command & declaration palette selector (ADR 0112 D6).
//
// Architectural guarantees:
// 1. Exhaustive EventType ledger (`SPOTLIGHT_EVENT_LEDGER`): every member of
//    `EventType` must be classified as `"expose"`, `"gesture"`, or `"system"`.
//    Adding a new `Event` to `types.ts` without classifying it here is a
//    TypeScript compile error, and `test/spotlight.test.ts` checks that every
//    entry carries a non-empty reason/command.
// 2. One search engine: Spotlight's declaration & filter queries delegate
//    directly to `src/state/search.ts` (`parseSearchText`, `runSearchTerms`,
//    `indexOfModel`), so Spotlight and the Search window never drift.


import { clauseLabel, indexOfModel, runSearchTerms, type ParsedTerm } from "./search.ts";
import { type DeclKind, type DeclPath, type Event, type SearchClause, type SearchState, type SpotlightMode, type SpotlightState, type State } from "./types.ts";
import { type SpotlightItem, SPOTLIGHT_ITEM_CAP, queryTermsOfSpotlight, activeSpotlightTerms, MODE_META, normText, makeItem, scoreMatch } from "./spotlightItems.ts";
import { SEARCH_VERB_PREFIX_RE, buildRootCommands } from "./spotlightCommands.ts";
import { declSpotlightItem, type FixedRangeFrom, buildDrillDownItems } from "./spotlightDrillDown.ts";

export { SPOTLIGHT_EVENT_LEDGER } from "./spotlightLedger.ts";
export type { EventLedgerEntry } from "./spotlightLedger.ts";
export { FIXED_NOTHING_TO_START } from "./spotlightDrillDown.ts";
export type { FixedRangeFrom } from "./spotlightDrillDown.ts";
export { SPOTLIGHT_ITEM_CAP } from "./spotlightItems.ts";
export type { SpotlightAction, SpotlightItem } from "./spotlightItems.ts";

export const initialSpotlight: SpotlightState = {
  open: false,
  mode: "root",
  query: "",
  clauses: [],
  seq: 0,
};

export const initialSearch: SearchState = {
  text: "",
  clauses: [],
  seq: 0,
};

// ---- Spotlight Item Model ---------------------------------------------------

export interface SpotlightClauseView extends SearchClause {
  readonly label: string;
}

export interface SpotlightView {
  readonly open: boolean;
  readonly mode: SpotlightMode;
  readonly modeLabel: string | null;
  readonly modeTitle: string;
  readonly placeholder: string;
  readonly query: string;
  readonly clauses: readonly SpotlightClauseView[];
  readonly summary: string | null;
  readonly items: readonly SpotlightItem[];
  readonly hint: string;
}

function pendingClauseMods(raw: string, queryTerms: readonly ParsedTerm[]): { join: "and" | "or"; negate: boolean } {
  if (queryTerms.length > 0) {
    const last = queryTerms[queryTerms.length - 1]!;
    return { join: last.join, negate: last.negate };
  }
  let join: "and" | "or" = "and";
  let negate = false;
  for (const tok of raw.trim().split(/\s+/).filter(Boolean)) {
    const low = normText(tok);
    if (low === "or" || low === "|" || low === "||") join = "or";
    else if (low === "and" || low === "&" || low === "&&") join = "and";
    else if (low === "not" || low === "!") negate = !negate;
  }
  return { join, negate };
}

function isDuplicateLabelRow(s: State, r: { kind: DeclKind; name: string }): boolean {
  return r.kind === "label" && s.decls[`mesh/physical_group/${r.name}`] !== undefined;
}

/**
 * Pure selector returning what Spotlight (`Ctrl+K`) renders for `s`.
 * `fixedFrom` is the range a pick of "fixed" starts from; the contour range
 * list refuses to build without it (state/selectors.ts `spotlightViewOf`
 * hands it in, VF2-d #2956), and no other list reads it.
 */
export function spotlightViewOf(s: State, fixedFrom?: FixedRangeFrom): SpotlightView {
  const { open, mode, query, clauses } = s.spotlight;
  const meta = MODE_META[mode];
  const clauseViews: SpotlightClauseView[] = clauses.map((c, idx) => ({
    ...c,
    label: `${idx > 0 ? `${c.join.toUpperCase()} ` : ""}${clauseLabel(c)}`,
  }));
  const hint =
    mode === "root"
      ? "Enter: run / select+frame · Shift+Enter: actions (hide/isolate/add) · Tab: pin filter chip · Alt+Enter: toggle hide/pin · Ctrl+Enter: source"
      : "Enter: apply · Alt+Enter: apply & keep open · Backspace (empty) / Esc: back";

  if (mode !== "root") {
    return {
      open,
      mode,
      modeLabel: meta.label,
      modeTitle: meta.label ?? mode,
      placeholder: meta.placeholder,
      query,
      clauses: clauseViews,
      summary: null,
      items: buildDrillDownItems(s, mode, query, fixedFrom),
      hint,
    };
  }

  const q = query.trim();
  const rootCommands = buildRootCommands(s);

  // When no query and no clauses are typed yet: show top commands + physical groups & materials.
  if (!q && clauses.length === 0) {
    const items: SpotlightItem[] = rootCommands.slice(0, 12).map((c) => c.item);
    if (s.artifacts.model?.status === "ready") {
      const summary = runSearchTerms(s, [], 40);
      for (const r of summary.rows) {
        if (r.kind === "element" || isDuplicateLabelRow(s, r)) continue;
        items.push(declSpotlightItem(s, r));
        if (items.length >= SPOTLIGHT_ITEM_CAP) break;
      }
    }
    return {
      open,
      mode,
      modeLabel: meta.label,
      modeTitle: "Spotlight",
      placeholder: meta.placeholder,
      query,
      clauses: clauseViews,
      summary: null,
      items,
      hint,
    };
  }

  const items: SpotlightItem[] = [];
  let summaryText: string | null = null;
  const isSearchPrefix = /^search\b/i.test(q);
  const isHelpPrefix = q === "?" || /^help\b/i.test(q);
  const isBareVerb = /^(?:select|find|filter|hide|isolate|show)$/i.test(q);

  // 1. Score commands when no filter clauses are pinned (or when "search"/"help" is explicitly typed)
  let topCmdScore = 0;
  if ((!isBareVerb && clauses.length === 0) || isSearchPrefix || isHelpPrefix) {
    const candidateCmds =
      clauses.length === 0
        ? rootCommands
        : rootCommands.filter((c) => c.item.id === "cmd:open-search-window" || c.item.id === "cmd:help");
    const scoredCmds = candidateCmds
      .map((c) => {
        const base = scoreMatch(q, c.item.title, c.item.detail, c.keywords);
        const boost =
          (isSearchPrefix && c.item.id === "cmd:open-search-window") || (isHelpPrefix && c.item.id === "cmd:help") ? 200 : 0;
        return { item: c.item, score: base + boost };
      })
      .filter((x) => x.score > 0)
      .sort((a, b) => b.score - a.score);
    topCmdScore = scoredCmds[0]?.score ?? 0;
    for (const c of scoredCmds.slice(0, 16)) items.push(c.item);
  }

  // 2. If a model is loaded, evaluate the Search Engine on `(clauses + query)`
  if (s.artifacts.model?.status === "ready") {
    const queryTerms = queryTermsOfSpotlight(s);
    const terms = activeSpotlightTerms(s);
    const mods = pendingClauseMods(q, queryTerms);
    if (terms.length === 0 && isBareVerb) {
      summaryText = "Type group/type names (e.g. beam_V50x70 and beam_V95x70), or press ↓ then Tab to pin chips";
      const allDecls = runSearchTerms(s, [], 48);
      for (const r of allDecls.rows) {
        if (r.kind === "element" || isDuplicateLabelRow(s, r)) continue;
        items.push(declSpotlightItem(s, r, mods));
        if (items.length >= SPOTLIGHT_ITEM_CAP) break;
      }
    } else if (terms.length > 0) {
      const idx = indexOfModel(s);
      if (q) {
        const lastTok = normText(q.split(/\s+/).pop()!);
        let typeFacetCount = 0;
        for (const t of idx.types) {
          if (normText(t).includes(lastTok) && !clauses.some((c) => c.field === "type" && c.value === t)) {
            const typeClause: Omit<SearchClause, "id"> = { join: mods.join, negate: mods.negate, field: "type", op: ":", value: t };
            items.push(
              makeItem({
                id: `facet:type:${t}`,
                category: "filter",
                section: "Filters",
                badge: "type filter",
                title: `Filter by Type: ${t}`,
                detail: "Press Tab to add as a filter chip, or Enter to filter by this type",
                action: {
                  events: [
                    { type: "addSpotlightClause", clause: typeClause },
                    { type: "setSpotlightQuery", query: "" },
                  ],
                  close: false,
                  tabClause: typeClause,
                },
              }),
            );
            typeFacetCount++;
            if (typeFacetCount >= 4) break;
          }
        }
      }

      const summary = runSearchTerms(s, terms, SPOTLIGHT_ITEM_CAP);
      summaryText = `${summary.totalDecls.toLocaleString()} matching declarations · ${summary.elementDecls.length.toLocaleString()} elements`;
      if (summary.elementDecls.length > 0) {
        const desc = terms
          .map((t, i) => `${i > 0 && t.join === "or" ? "OR " : ""}${clauseLabel(t)}`)
          .join(" ");
        const queryClauses: Omit<SearchClause, "id">[] = queryTerms.map((t) => ({
          join: t.join,
          negate: t.negate,
          field: t.field,
          op: t.op,
          ...(t.key !== undefined ? { key: t.key } : {}),
          value: t.value,
        }));
        const toSelectionActionsEvents: Event[] = [
          ...queryClauses.map((clause): Event => ({ type: "addSpotlightClause", clause })),
          { type: "setSpotlightMode", mode: "selectionActions" },
        ];
        const transferEvents: Event[] = [{ type: "openWindow", window: "search" }, { type: "clearSearch" }];
        const cleanedQuery = s.spotlight.query.trim().replace(SEARCH_VERB_PREFIX_RE, "");
        if (cleanedQuery) {
          transferEvents.push({ type: "setSearchText", text: cleanedQuery });
        }
        for (const c of s.spotlight.clauses) {
          transferEvents.push({
            type: "addSearchClause",
            clause: {
              join: c.join,
              negate: c.negate,
              field: c.field,
              op: c.op,
              ...(c.key !== undefined ? { key: c.key } : {}),
              value: c.value,
            },
          });
        }
        const batchItems: SpotlightItem[] = [
          makeItem({
            id: "batch:select-matched",
            category: "search",
            section: "Matched Elements",
            badge: `${summary.elementDecls.length.toLocaleString()} elements`,
            title: `Select ${summary.elementDecls.length.toLocaleString()} Matching Elements (${desc})`,
            detail: "Enter: select & frame · Shift+Enter: choose action (Hide / Isolate / Add) · Tab: pin filter · Alt+Enter: hide",
            action: {
              events: [{ type: "selectDecls", decls: summary.elementDecls }, { type: "frameSelection" }],
              close: true,
              ...(queryClauses.length > 0 ? { tabClauses: queryClauses } : {}),
              shiftEvents: toSelectionActionsEvents,
              shiftMode: "selectionActions",
              altEvents: [{ type: "setHidden", decls: summary.elementDecls, hidden: true }],
            },
          }),
          makeItem({
            id: "batch:actions-matched",
            category: "search",
            section: "Matched Elements",
            badge: "actions…",
            title: `Actions on ${summary.elementDecls.length.toLocaleString()} Matching Elements (Hide, Isolate, Add…)`,
            detail: `Apply a batch visibility or selection action to (${desc})`,
            action: {
              events: toSelectionActionsEvents,
              close: false,
              nextMode: "selectionActions",
              ...(queryClauses.length > 0 ? { tabClauses: queryClauses } : {}),
            },
          }),
          makeItem({
            id: "batch:open-in-search",
            category: "search",
            section: "Matched Elements",
            badge: "search window",
            title: `Open in Search Window (${summary.totalDecls.toLocaleString()} matches)…`,
            detail: "Transfer query and filter chips to the visual Search window builder",
            action: {
              events: transferEvents,
              close: true,
            },
          }),
        ];
        const hasStructuredTerm =
          clauses.length > 0 ||
          terms.length > 1 ||
          terms.some((t) => t.field !== "any" || t.negate || t.join === "or");
        if (!isSearchPrefix && !isHelpPrefix && (hasStructuredTerm || topCmdScore < 85)) {
          items.unshift(...batchItems);
        } else {
          items.push(...batchItems);
        }
      }

      const wantsElements =
        clauses.length > 0 ||
        /\d|#|^el/i.test(q) ||
        terms.some(
          (t) =>
            t.field !== "any" ||
            /beam|column|shell|wall|slab|solid|brick|truss|disp|displacement|force|element|quad|tri|hex|tet|line/i.test(
              normText(t.value),
            ),
        );
      const shownPaths = new Set<DeclPath>();
      for (const r of summary.rows) {
        if (r.kind === "element" && !wantsElements) continue;
        if (isDuplicateLabelRow(s, r)) continue;
        shownPaths.add(r.path);
        items.push(declSpotlightItem(s, r, mods));
        if (items.length >= SPOTLIGHT_ITEM_CAP) break;
      }

      // When chips are pinned and the query box is empty (right after pressing Tab),
      // also list remaining unpinned groups & sections so the user can add another with Tab.
      if (!q && clauses.length > 0 && items.length < SPOTLIGHT_ITEM_CAP) {
        const allDecls = runSearchTerms(s, [], 48);
        for (const r of allDecls.rows) {
          if (r.kind === "element" || isDuplicateLabelRow(s, r) || shownPaths.has(r.path)) continue;
          if (clauses.some((c) => c.value === r.name)) continue;
          items.push(declSpotlightItem(s, r, { join: "and", negate: false }, "Add Another Group / Section (Tab to add)"));
          if (items.length >= SPOTLIGHT_ITEM_CAP) break;
        }
      }
    }
  }

  return {
    open,
    mode,
    modeLabel: meta.label,
    modeTitle: "Spotlight",
    placeholder: meta.placeholder,
    query,
    clauses: clauseViews,
    summary: summaryText,
    items: items.slice(0, SPOTLIGHT_ITEM_CAP),
    hint,
  };
}
