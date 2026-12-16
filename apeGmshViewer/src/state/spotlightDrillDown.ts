import { CMAP_NAMES, elementContourFields, fieldsOf, rangeKindOf, rangeOptionsOf } from "./contour.ts";
import { runSearchTerms } from "./search.ts";
import { WINDOW_KINDS, type ColourBy, type DeclKind, type DeclPath, type Event, type GaussMode, type SearchClause, type SpotlightMode, type State } from "./types.ts";
import { UNIT_DISPLAY_OPTIONS, UNIT_SYSTEM_IDS, UNIT_SYSTEMS } from "./units.ts";
import { type SpotlightItem, SPOTLIGHT_ITEM_CAP, activeSpotlightTerms, MODE_META, makeItem, scoreMatch, commandItem, activeResultsStage } from "./spotlightItems.ts";

export function declSpotlightItem(
  s: State,
  d: { path: DeclPath; kind: DeclKind; name: string; type: string; detail: string; elementCount: number },
  mods: { join: "and" | "or"; negate: boolean } = { join: "and", negate: false },
  sectionOverride?: string,
): SpotlightItem {
  const isGroup = d.kind === "physical_group" || d.kind === "label";
  const hidden = s.visibility.hidden.includes(d.path);
  const pinned = s.inspector.pinned.includes(d.path);
  const selected = s.selection.decls.includes(d.path);
  const hasSource = Boolean(s.decls[d.path]?.provenance?.recorded);

  const tabClause: Omit<SearchClause, "id"> | undefined = isGroup
    ? { join: mods.join, negate: mods.negate, field: "group", op: ":", value: d.name }
    : d.kind !== "element"
      ? { join: mods.join, negate: mods.negate, field: "uses", op: ":", value: d.name }
      : undefined;

  return makeItem({
    id: `decl:${d.path}`,
    category: isGroup ? "group" : d.kind === "element" ? "element" : "declaration",
    section: sectionOverride ?? (isGroup ? "Groups & Labels" : d.kind === "element" ? "Elements" : "Materials & Sections"),
    badge: isGroup ? (hidden ? `${d.kind} · hidden` : d.kind) : d.kind,
    title: `${d.name}${d.type && d.type !== d.kind ? ` · ${d.type}` : ""}`,
    detail: d.detail,
    active: selected || pinned,
    decl: d.path,
    action: {
      events: [
        { type: "select", pick: { decl: d.path, at: null, nodes: null } },
        { type: "frameSelection" },
      ],
      close: true,
      ...(tabClause ? { tabClause } : {}),
      shiftEvents: [
        { type: "selectAdd", pick: { decl: d.path, at: null, nodes: null } },
        { type: "frameSelection" },
      ],
      altEvents: isGroup
        ? [{ type: "setHidden", decls: [d.path], hidden: !hidden }]
        : [pinned ? { type: "inspectorUnpin", decl: d.path } : { type: "inspectorPin", decl: d.path }],
      ...(hasSource ? { ctrlEvents: [{ type: "requestSource", decl: d.path }] } : {}),
    },
  });
}

/**
 * The range a pick of "fixed" starts from (state/selectors.ts
 * `fixedRangeFrom`, the legend's too). It reads the contour view, which this
 * module cannot import (selectors.ts imports it), so selectors.ts hands it in.
 */
export type FixedRangeFrom = (s: State) => { min: number; max: number } | null;

/**
 * The palette's "fixed" with no stored range and no range shown: picking it
 * changes nothing (as the legend's button), and the legend's min and max
 * boxes appear only once a fixed range is stored, so the way to one is the
 * typed `min max` this list turns into "Set Fixed Range [min, max]".
 */
export const FIXED_NOTHING_TO_START =
  "No range is shown to start from, so picking this changes nothing: type a min and a max into this list (as `min max`) to set a fixed range";

export function buildDrillDownItems(s: State, mode: Exclude<SpotlightMode, "root">, q: string, fixedFrom: FixedRangeFrom | undefined): SpotlightItem[] {
  const items: SpotlightItem[] = [];
  const low = q.trim().toLowerCase();
  const section = MODE_META[mode].label ?? "Options";
  const filter = (it: SpotlightItem) => !low || scoreMatch(low, it.title, it.detail, it.badge) > 0;

  switch (mode) {
    case "help": {
      const sampleGroups = Object.values(s.decls)
        .filter((d) => d.kind === "physical_group")
        .map((d) => d.name)
        .slice(0, 2);
      const ex1 = sampleGroups[0] ?? "BeamX_V50x70";
      const ex2 = sampleGroups[1] ?? "BeamY_V50x70";
      const helpEntries: { id: string; badge: string; title: string; detail: string; events: readonly Event[]; close: boolean }[] = [
        {
          id: "help:multi-select",
          badge: "step 1 · select",
          title: `Combine Groups with 'and' / 'or' — e.g. "select ${ex1} and ${ex2}"`,
          detail: "Type one or more group/section names separated by 'and', 'or', or ',' → press Enter to select & frame all of them",
          events: [
            { type: "setSpotlightMode", mode: "root" },
            { type: "setSpotlightQuery", query: `select ${ex1} and ${ex2}` },
          ],
          close: false,
        },
        {
          id: "help:partial-match",
          badge: "step 2 · wildcards",
          title: `Partial & Pattern Names — e.g. "beam_V50x70" matches BeamO/X/Y_V50x70`,
          detail: "Underscore patterns match across prefixes: typing 'beam_V50x70' matches every Beam*_V50x70 group at once",
          events: [
            { type: "setSpotlightMode", mode: "root" },
            { type: "setSpotlightQuery", query: ex1 },
          ],
          close: false,
        },
        {
          id: "help:tab-chips",
          badge: "step 3 · Tab key",
          title: `Pin Filter Chips with Tab (⇥) — Build Multi-Chip Queries Step by Step`,
          detail: `Type "${ex1}" → press Tab to pin it as a chip → type "${ex2}" → press Tab → press Enter to select or Shift+Enter for actions`,
          events: [
            { type: "setSpotlightMode", mode: "root" },
            { type: "addSpotlightClause", clause: { join: "and", negate: false, field: "group", op: ":", value: ex1 } },
          ],
          close: false,
        },
        {
          id: "help:shift-enter",
          badge: "step 4 · Shift+Enter",
          title: `Hide, Isolate, Show, or Add to Selection (Shift+Enter)`,
          detail: "Once your query matches elements, press Shift+Enter to open batch actions → type 'hide' or 'isolate' → press Enter",
          events: [
            { type: "setSpotlightMode", mode: "root" },
            { type: "setSpotlightQuery", query: ex1 },
          ],
          close: false,
        },
        {
          id: "help:set-props",
          badge: "step 5 · viewer",
          title: `Change Viewer Settings — Type "set", "opacity", "colour", "edges", "planes"`,
          detail: "Press Enter to try typing 'set' and browse all viewer display, contour, deform, and section-plane controls",
          events: [
            { type: "setSpotlightMode", mode: "root" },
            { type: "setSpotlightQuery", query: "set" },
          ],
          close: false,
        },
        {
          id: "help:search-win",
          badge: "step 6 · window",
          title: `Open the Full Visual Search Window — Type "search" + Enter`,
          detail: "Opens the dedicated Search Window with dropdown facets (group, type, uses, parameter comparisons) and batch buttons",
          events: [{ type: "openWindow", window: "search" }],
          close: true,
        },
      ];
      for (const h of helpEntries) {
        const it = makeItem({
          id: h.id,
          category: "command",
          section: "Spotlight Guide (Press Enter on any row to try it)",
          badge: h.badge,
          title: h.title,
          detail: h.detail,
          action: { events: h.events, close: h.close },
        });
        if (filter(it)) items.push(it);
      }
      return items;
    }

    case "opacity": {
      const num = Number(q.trim().replace(/%$/, ""));
      if (q.trim() !== "" && Number.isFinite(num)) {
        const val = q.trim().endsWith("%") || num > 1 ? Math.min(1, Math.max(0, num / 100)) : Math.min(1, Math.max(0, num));
        items.push(
          commandItem(
            `val:opacity-custom`,
            "custom",
            `Set Opacity to ${Math.round(val * 100)}% (${val.toFixed(2)})`,
            "Apply custom surface opacity",
            [{ type: "setOpacity", value: val }],
            false,
            [{ type: "setOpacity", value: val }],
            section,
          ),
        );
      }
      for (const [pct, desc] of [
        [100, "Opaque (default)"],
        [75, "Light transparency"],
        [50, "Half transparent"],
        [35, "See-through solids (rebar visibility)"],
        [20, "Faint surfaces"],
        [10, "Ghost-like surfaces"],
      ] as const) {
        const val = pct / 100;
        const active = Math.abs(s.visibility.opacity - val) < 1e-3;
        const it = commandItem(
          `val:opacity-${pct}`,
          "opacity",
          `${pct}% (${val.toFixed(2)})`,
          desc,
          [{ type: "setOpacity", value: val }],
          active,
          [{ type: "setOpacity", value: val }],
          section,
        );
        if (filter(it)) items.push(it);
      }
      return items;
    }

    case "colourBy": {
      const specs: readonly { by: ColourBy; title: string; detail: string }[] = [
        { by: "group", title: "Physical Groups", detail: "Colour each element by its most specific element-side physical group" },
        { by: "role", title: "Structural Roles", detail: "Colour elements by their group's @role attribute (column, wall, beam, concrete, void)" },
        { by: "contour", title: "Results Contour", detail: "Colour vertices or cells by a nodal or element (Gauss) results field" },
      ];
      for (const sp of specs) {
        const it = commandItem(
          `val:colour-${sp.by}`,
          "colour",
          sp.title,
          sp.detail,
          [{ type: "setColourBy", by: sp.by }],
          s.visibility.colourBy === sp.by,
          [{ type: "setColourBy", by: sp.by }],
          section,
        );
        if (filter(it)) items.push(it);
      }
      return items;
    }

    case "phase": {
      for (const k of s.phase.axis) {
        const label =
          k.kind === "geometry"
            ? "Geometry (/geometry sibling)"
            : k.kind === "mesh"
              ? "Mesh (undeformed model)"
              : k.kind === "stage"
                ? `Stage ${k.index + 1}`
                : k.kind === "results"
                  ? `Results Stage ${k.stage + 1}: ${s.results?.stages[k.stage]?.name || s.results?.stages[k.stage]?.id || k.stage}`
                  : `User Combination ${k.name}`;
        const active =
          s.phase.at?.kind === k.kind &&
          (k.kind !== "results" || (s.phase.at.kind === "results" && s.phase.at.stage === k.stage));
        const it = commandItem(
          `val:phase-${JSON.stringify(k)}`,
          "phase",
          label,
          active ? "Currently shown on viewport" : "Switch viewport phase",
          [{ type: "setPhase", at: k }],
          active,
          [{ type: "setPhase", at: k }],
          section,
        );
        if (filter(it)) items.push(it);
      }
      if (s.sequence.status === "ready") {
        const nameIdx = s.sequence.stages.columns.indexOf("name");
        s.sequence.stages.rows.forEach((row, idx) => {
          const name = nameIdx >= 0 ? String(row[nameIdx] ?? "") : "";
          const active = s.stage === idx;
          const it = commandItem(
            `val:seq-stage-${idx}`,
            "sequence",
            `Select Sequence Stage ${idx}${name ? ` · ${name}` : ""}`,
            active ? "Currently selected in Stages window" : "Select this stage row in the sequence",
            [{ type: "selectStage", index: idx }],
            active,
            [{ type: "selectStage", index: idx }],
            section,
          );
          if (filter(it)) items.push(it);
        });
      }
      return items;
    }

    case "step": {
      const t = activeResultsStage(s);
      if (!t) return [];
      const num = Number(q.trim());
      if (q.trim() !== "" && Number.isInteger(num) && num >= 1 && num <= t.steps) {
        items.push(
          commandItem(
            `val:step-custom-${num}`,
            "step",
            `Jump to Step ${num} / ${t.steps}`,
            `Set result step index to ${num - 1}`,
            [{ type: "setResultStep", step: num - 1 }],
            t.step === num - 1,
            [{ type: "setResultStep", step: num - 1 }],
            section,
          ),
        );
      }
      const times = t.stage.time;
      for (let i = 0; i < t.steps; i++) {
        const timeVal = times[i];
        const title = `Step ${i + 1} / ${t.steps}`;
        const detail = timeVal !== undefined ? (t.stage.kind === "mode" ? `mode shape · f/λ = ${timeVal}` : `t = ${timeVal}`) : "";
        const it = commandItem(
          `val:step-${i}`,
          "step",
          title,
          detail,
          [{ type: "setResultStep", step: i }],
          i === t.step,
          [{ type: "setResultStep", step: i }],
          section,
        );
        if (filter(it)) items.push(it);
        if (items.length >= SPOTLIGHT_ITEM_CAP) break;
      }
      return items;
    }

    case "contourField": {
      const at = s.phase.at;
      const st = at?.kind === "results" ? s.results?.stages[at.stage] : undefined;
      if (!st) return [];
      for (const f of fieldsOf(st)) {
        for (const c of f.components) {
          const active = s.contour.source === "nodal" && s.contour.field === f.name && s.contour.component === c.key;
          const it = commandItem(
            `val:cfield-nodal-${f.name}-${c.key}`,
            "nodal",
            `${f.name} · ${c.label}`,
            `Nodal contour (${c.datasets.join(", ")})`,
            [
              { type: "setColourBy", by: "contour" },
              { type: "setContourField", field: f.name, component: c.key, source: "nodal" },
            ],
            active,
            [
              { type: "setColourBy", by: "contour" },
              { type: "setContourField", field: f.name, component: c.key, source: "nodal" },
            ],
            section,
          );
          if (filter(it)) items.push(it);
        }
      }
      // VA6d (#2766): the picker's catalog, so a derived scalar (von_mises_stress) is listed where the picker lists it.
      for (const f of elementContourFields(st.gauss)) {
        for (const c of f.components) {
          const active = s.contour.source === "element" && s.contour.field === f.name && s.contour.component === c.key;
          const it = commandItem(
            `val:cfield-elem-${f.name}-${c.key}`,
            "element",
            `${f.name} · ${c.label}`,
            c.derived ? `Element Gauss contour, derived from ${c.datasets.join(", ")}` : `Element Gauss contour (${c.datasets.join(", ")})`,
            [
              { type: "setColourBy", by: "contour" },
              { type: "setContourField", field: f.name, component: c.key, source: "element" },
            ],
            active,
            [
              { type: "setColourBy", by: "contour" },
              { type: "setContourField", field: f.name, component: c.key, source: "element" },
            ],
            section,
          );
          if (filter(it)) items.push(it);
        }
      }
      return items.slice(0, SPOTLIGHT_ITEM_CAP);
    }

    case "contourGauss": {
      const modes: readonly { mode: GaussMode; title: string; detail: string }[] = [
        { mode: "cell", title: "Per Cell (flat)", detail: "Flat per cell: one Gauss point or element mean" },
        { mode: "cell_averaged", title: "Cell, Averaged at Nodes", detail: "Cell values averaged to shared nodes across elements" },
        { mode: "node", title: "Extrapolated at Nodes (averaged)", detail: "Gauss points extrapolated to corners and averaged at shared nodes" },
        { mode: "node_discrete", title: "Extrapolated at Nodes, Per Element (discrete)", detail: "Extrapolated to element corners without averaging across elements" },
      ];
      for (const m of modes) {
        const it = commandItem(
          `val:gauss-${m.mode}`,
          "topology",
          m.title,
          m.detail,
          [{ type: "setContourGauss", mode: m.mode }],
          s.contour.gauss === m.mode,
          [{ type: "setContourGauss", mode: m.mode }],
          section,
        );
        if (filter(it)) items.push(it);
      }
      return items;
    }

    case "contourRange": {
      const parts = q.trim().split(/[\s,]+/).map(Number);
      if (parts.length === 2 && Number.isFinite(parts[0]) && Number.isFinite(parts[1]) && parts[0]! < parts[1]!) {
        items.push(
          commandItem(
            "val:range-fixed-custom",
            "fixed",
            `Set Fixed Range [${parts[0]}, ${parts[1]}]`,
            "Apply custom min and max colour limits",
            [{ type: "setContourRange", range: "fixed", fixed: { min: parts[0]!, max: parts[1]! } }],
            false,
            [{ type: "setContourRange", range: "fixed", fixed: { min: parts[0]!, max: parts[1]! } }],
            section,
          ),
        );
      }
      // VF2 (#2949): the legend's rule (state/contour.ts rangeOptionsOf), so a one-range contour offers its own range once.
      // VF2-d (#2956): "fixed" is offered with no stored range too, as the legend offers it, and starts from the same range.
      if (!fixedFrom) throw new Error("spotlightViewOf: the contour range list needs the range a fixed range starts from; read it through state/selectors.ts spotlightViewOf");
      const from = fixedFrom(s);
      for (const r of rangeOptionsOf(rangeKindOf(s), s.contour.range)) {
        // As the legend: the own range leaves a fixed range for `r.range`, and otherwise changes nothing (it only closes the palette);
        // "fixed" starts from the stored range, else the range shown, and with neither changes nothing.
        const pick: readonly Event[] =
          r.range === "fixed"
            ? from
              ? [{ type: "setContourRange", range: "fixed", fixed: from }]
              : [{ type: "closeSpotlight" }]
            : r.own && r.on
              ? [{ type: "closeSpotlight" }]
              : [{ type: "setContourRange", range: r.range }];
        const it = commandItem(
          r.own ? "val:range-own" : `val:range-${r.range}`,
          "range",
          `Range: ${r.label}`,
          r.title ??
            (r.range === "history"
              ? "Scale colours across all steps of the stage"
              : r.range === "step"
                ? "Scale colours to the min/max of the current step"
                : !from
                  ? FIXED_NOTHING_TO_START
                  : s.contour.fixed
                    ? `Fixed range [${from.min}, ${from.max}]`
                    : `Fixed range, starting from the range shown [${from.min}, ${from.max}]`),
          pick,
          r.on,
          pick,
          section,
        );
        if (filter(it)) items.push(it);
      }
      return items;
    }

    case "contourCmap": {
      for (const cmap of CMAP_NAMES) {
        const it = commandItem(
          `val:cmap-${cmap}`,
          "cmap",
          `Colormap: ${cmap}`,
          `Use the ${cmap} colour ramp`,
          [{ type: "setContourCmap", cmap }],
          s.contour.cmap === cmap,
          [{ type: "setContourCmap", cmap }],
          section,
        );
        if (filter(it)) items.push(it);
      }
      return items;
    }

    case "contourUnits": {
      for (const opt of UNIT_DISPLAY_OPTIONS) {
        const active = s.contour.targetUnits === opt.value;
        const it = commandItem(
          `val:unit-target-${opt.value}`,
          "display units",
          `Display in ${opt.label}`,
          active ? "Currently active display unit system" : `Convert contour values to ${opt.label}`,
          [{ type: "setContourUnits", target: opt.value }],
          active,
          [{ type: "setContourUnits", target: opt.value }],
          section,
        );
        if (filter(it)) items.push(it);
      }
      if (s.contour.declaredUnits === null) {
        for (const src of UNIT_SYSTEM_IDS) {
          const spec = UNIT_SYSTEMS[src];
          const active = s.contour.sourceUnits === src;
          const it = commandItem(
            `val:unit-source-${src}`,
            "native units",
            `Native File Units: ${spec.label}`,
            active ? "Currently assumed native unit system" : `Assume file values are stored in ${spec.label}`,
            [{ type: "setContourUnits", source: src }],
            active,
            [{ type: "setContourUnits", source: src }],
            section,
          );
          if (filter(it)) items.push(it);
        }
      }
      return items;
    }

    case "deformScale": {
      const num = Number(q.trim().replace(/x$/i, ""));
      if (q.trim() !== "" && Number.isFinite(num) && num > 0) {
        items.push(
          commandItem(
            "val:deform-custom",
            "custom",
            `Set Deform Scale to ${num}×`,
            "Turn on deformed shape with custom magnification",
            [
              { type: "setDeform", on: true },
              { type: "setDeformScale", scale: num },
            ],
            false,
            [
              { type: "setDeform", on: true },
              { type: "setDeformScale", scale: num },
            ],
            section,
          ),
        );
      }
      for (const sc of [1, 2, 5, 10, 20, 50, 100, 200, 500] as const) {
        const active = s.deform.on && Math.abs(s.deform.scale - sc) < 1e-6;
        const it = commandItem(
          `val:deform-${sc}`,
          "scale",
          `${sc}× (${sc === 1 ? "true scale" : `magnified ${sc}×`})`,
          "Enable deformed shape at this scale factor",
          [
            { type: "setDeform", on: true },
            { type: "setDeformScale", scale: sc },
          ],
          active,
          [
            { type: "setDeform", on: true },
            { type: "setDeformScale", scale: sc },
          ],
          section,
        );
        if (filter(it)) items.push(it);
      }
      return items;
    }

    case "windows": {
      for (const w of WINDOW_KINDS) {
        const open = s.windows.open.includes(w);
        const it = commandItem(
          `val:win-${w}`,
          open ? "open" : "closed",
          `${open ? "Close" : "Open"} ${w[0]!.toUpperCase() + w.slice(1)} Window`,
          `Toggle the ${w} window`,
          [{ type: open ? "closeWindow" : "openWindow", window: w }],
          open,
          [{ type: open ? "closeWindow" : "openWindow", window: w }],
          section,
        );
        if (filter(it)) items.push(it);
      }
      return items;
    }

    case "planes": {
      for (const [axis, normal] of [["X", [1, 0, 0]], ["Y", [0, 1, 0]], ["Z", [0, 0, 1]]] as const) {
        const it = commandItem(
          `val:plane-add-${axis}`,
          "add plane",
          `Add Plane Normal to ${axis}`,
          `Add a section plane normal to ${axis}`,
          [{ type: "addClipPlane", normal }],
          false,
          [{ type: "addClipPlane", normal }],
          section,
        );
        if (filter(it)) items.push(it);
      }
      const toggleCuts = commandItem(
        "val:plane-apply-cuts",
        "clip",
        s.clip.applyCuts ? "Disable Section Cuts (Keep Planes)" : "Enable Section Cuts",
        `Apply cuts is currently ${s.clip.applyCuts ? "ON" : "OFF"}`,
        [{ type: "setApplyCuts", on: !s.clip.applyCuts }],
        s.clip.applyCuts,
        [{ type: "setApplyCuts", on: !s.clip.applyCuts }],
        section,
      );
      if (filter(toggleCuts)) items.push(toggleCuts);

      const toggleGizmos = commandItem(
        "val:plane-gizmos",
        "clip",
        s.clip.showGizmos ? "Hide Section Plane Traces" : "Show Section Plane Traces",
        `Show traces is ${s.clip.showGizmos ? "ON" : "OFF"}`,
        [{ type: "setShowGizmos", on: !s.clip.showGizmos }],
        s.clip.showGizmos,
        [{ type: "setShowGizmos", on: !s.clip.showGizmos }],
        section,
      );
      if (filter(toggleGizmos)) items.push(toggleGizmos);

      const toggleCap = commandItem(
        "val:plane-cut-face",
        "clip",
        s.clip.cutFace ? "Disable Contour on Cut Face" : "Enable Contour on Cut Face",
        `Solid cut-face cap is currently ${s.clip.cutFace ? "ON" : "OFF"}`,
        [{ type: "setCutFace", on: !s.clip.cutFace }],
        s.clip.cutFace,
        [{ type: "setCutFace", on: !s.clip.cutFace }],
        section,
      );
      if (filter(toggleCap)) items.push(toggleCap);

      for (const p of s.clip.planes) {
        const num = Number(q.trim());
        if (q.trim() !== "" && Number.isFinite(num)) {
          items.push(
            commandItem(
              `val:plane-offset-${p.id}`,
              p.id,
              `Set ${p.id} Offset to ${num}`,
              `Current offset: ${p.offset}`,
              [{ type: "setClipOffset", id: p.id, offset: num }],
              false,
              [{ type: "setClipOffset", id: p.id, offset: num }],
              section,
            ),
          );
        }
        const flip = commandItem(
          `val:plane-flip-${p.id}`,
          p.id,
          `Flip ${p.id}`,
          `Currently ${p.flipped ? "flipped" : "normal"}`,
          [{ type: "setClipFlipped", id: p.id, flipped: !p.flipped }],
          p.flipped,
          [{ type: "setClipFlipped", id: p.id, flipped: !p.flipped }],
          section,
        );
        if (filter(flip)) items.push(flip);
        const act = commandItem(
          `val:plane-act-${p.id}`,
          p.id,
          `${p.active ? "Deactivate" : "Activate"} ${p.id}`,
          `Cutting is ${p.active ? "ON" : "OFF"}`,
          [{ type: "setClipActive", id: p.id, active: !p.active }],
          p.active,
          [{ type: "setClipActive", id: p.id, active: !p.active }],
          section,
        );
        if (filter(act)) items.push(act);
        const giz = commandItem(
          `val:plane-giz-${p.id}`,
          p.id,
          `${p.gizmo ? "Stop editing" : "Edit"} ${p.id}`,
          `Edit is ${p.gizmo ? "ON" : "OFF"} (one plane at a time)`,
          [{ type: "setClipGizmo", id: p.id, visible: !p.gizmo }],
          p.gizmo,
          [{ type: "setClipGizmo", id: p.id, visible: !p.gizmo }],
          section,
        );
        if (filter(giz)) items.push(giz);
        const del = commandItem(
          `val:plane-del-${p.id}`,
          p.id,
          `Remove ${p.id}`,
          "Delete this section plane",
          [{ type: "removeClipPlane", id: p.id }],
          false,
          undefined,
          section,
        );
        if (filter(del)) items.push(del);
      }
      return items;
    }

    case "selectionActions": {
      const terms = activeSpotlightTerms(s);
      const summary = runSearchTerms(s, terms, 10);
      const decls = summary.elementDecls.length > 0 ? summary.elementDecls : summary.rows.map((r) => r.path);
      if (decls.length === 0) return [];
      const countLabel = `${decls.length.toLocaleString()} matched ${summary.elementDecls.length ? "elements" : "declarations"}`;
      const actions: { item: SpotlightItem; keywords: string }[] = [
        {
          item: commandItem(
            "act:select",
            "select",
            `Select & Frame (${countLabel})`,
            "Replace selection with all matched elements and frame them in 3D",
            [{ type: "selectDecls", decls }, { type: "frameSelection" }],
            false,
            undefined,
            section,
          ),
          keywords: "select frame focus",
        },
        {
          item: commandItem(
            "act:select-add",
            "select",
            `Add to Selection (${countLabel})`,
            "Add all matched elements to the current selection and frame",
            [{ type: "selectDecls", decls, add: true }, { type: "frameSelection" }],
            false,
            undefined,
            section,
          ),
          keywords: "add append selection",
        },
        {
          item: commandItem(
            "act:hide",
            "visibility",
            `Hide / Turn Off (${countLabel})`,
            "Hide all matched elements from the 3D viewport",
            [{ type: "setHidden", decls, hidden: true }],
            false,
            [{ type: "setHidden", decls, hidden: true }],
            section,
          ),
          keywords: "hide off turn off",
        },
        {
          item: commandItem(
            "act:show",
            "visibility",
            `Show / Unhide (${countLabel})`,
            "Unhide all matched elements in the 3D viewport",
            [{ type: "setHidden", decls, hidden: false }],
            false,
            [{ type: "setHidden", decls, hidden: false }],
            section,
          ),
          keywords: "show unhide on",
        },
        {
          item: commandItem(
            "act:isolate",
            "visibility",
            `Isolate Only These (${countLabel})`,
            "Show only the matched elements and hide the rest of the model",
            [{ type: "isolate", decls }],
            false,
            [{ type: "isolate", decls }],
            section,
          ),
          keywords: "isolate solo only",
        },
      ];
      if (s.spotlight.clauses.length > 0 && low) {
        const scored = actions
          .map((a) => ({ item: a.item, score: scoreMatch(low, a.item.title, a.item.detail, a.keywords) }))
          .filter((x) => x.score >= 25)
          .sort((a, b) => b.score - a.score);
        if (scored.length > 0) return scored.map((x) => x.item);
      }
      return actions.map((a) => a.item);
    }
  }
}
