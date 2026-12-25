import { gaussUnavailable } from "./gaussNotes.ts";
import { reactionComponentsOf } from "./loads.ts";
import { hingeSitesOf } from "./hinges.ts";
import { springCountOf } from "./springs.ts";
import { tensorFields } from "./tensor.ts";
import { crackFieldOf } from "./cracks.ts";
import { vectorFieldOf } from "./vectors.ts";
import { CMAP_NAMES, cmapLabel, rangeKindOf } from "./contour.ts";
import { referenceLabelOf } from "./reference.ts";
import { WINDOW_KINDS, type Event, type State } from "./types.ts";
import { type SpotlightItem, drillDownItem, contourRangeEntry, commandItem, activeResultsStage } from "./spotlightItems.ts";

export const SEARCH_VERB_PREFIX_RE = /^(?:select|find|filter|hide|isolate|search)\b\s*/i;

export function buildRootCommands(s: State): { item: SpotlightItem; keywords: string }[] {
  const out: { item: SpotlightItem; keywords: string }[] = [];
  const hasModel = s.artifacts.model?.status === "ready";
  const hasMesh = s.mesh !== null;
  const resStage = activeResultsStage(s);

  // 1. Open Search Window (or transfer current Spotlight query/clauses to the Search Window)
  const transferEvents: Event[] = [{ type: "openWindow", window: "search" }];
  const cleanedRootQ = s.spotlight.query.trim().replace(SEARCH_VERB_PREFIX_RE, "");
  if (cleanedRootQ || s.spotlight.clauses.length > 0) {
    transferEvents.push({ type: "clearSearch" });
    if (cleanedRootQ) {
      transferEvents.push({ type: "setSearchText", text: cleanedRootQ });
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
  }
  out.push({
    item: commandItem(
      "cmd:open-search-window",
      "search",
      s.windows.open.includes("search") ? "Focus Search Window" : "Open Search Window…",
      s.spotlight.query.trim() || s.spotlight.clauses.length
        ? "Open the visual query builder with the current query and filter chips"
        : "Visual query builder for intricate AND / OR / NOT searches and batch actions",
      transferEvents,
      s.windows.open.includes("search"),
    ),
    keywords: "search find query filter builder window",
  });
  // ADR 0137 H1: the tool host's first tool, in a window of its own beside the model window.
  // ADR 0137 H4: tiles of the registered tools in a tool window; a tile goes to the newest window, or opens one.
  const anyOpen = Object.values(s.tools.windows).some((w) => w.status === "open" || w.status === "opening" || w.status === "unresponsive");
  for (const [tool, label, detail] of [
    ["step", "Step Readout", "The results stage, step and playback, previous and next step, and a component's range over the nodes"],
    ["history", "Node History", "The picked node's history of a nodal component over the stage, the step on screen marked"],
  ] as const) {
    out.push({
      item: commandItem(`cmd:tool-${tool}`, "tool", anyOpen ? `Add Tile: ${label}` : `Open Tool Window: ${label}`, anyOpen ? `${detail}, as a tile in the newest tool window` : `${detail}, in a separate window`, [{ type: "openTool", tool }]),
      keywords: `tool tile window ${label.toLowerCase()} separate monitor second screen`,
    });
  }
  out.push({
    item: commandItem("cmd:tool-new-window", "tool", "New Tool Window", "Another tool window (for another monitor), starting with a Step Readout tile", [{ type: "openTool", tool: "step", newWindow: true }]),
    keywords: "tool window new another second monitor screen tiles",
  });
  out.push({
    item: drillDownItem(
      "cmd:help",
      "help",
      "How Spotlight Works (Help & Examples)…",
      "Step-by-step guide: selecting multiple groups, Tab filter chips, Shift+Enter actions (hide/isolate), and set commands",
      "help",
    ),
    keywords: "help ? how guide tutorial examples syntax procedure instructions",
  });

  if (s.bug !== null) {
    out.push({
      item: commandItem("cmd:save-bug", "bug", "Save Bug… (Ctrl+Shift+B)", "Save what is open and what you did since, as an .apebug.json an agent can replay", [{ type: "saveBug" }]),
      keywords: "save bug report problem wrong broken replay record",
    });
  }

  if (hasMesh) {
    out.push({
      item: commandItem(
        "cmd:frame-selection",
        "view",
        s.selection.decls.length ? `Frame Selection (${s.selection.decls.length})` : "Fit Whole Model (F)",
        "Move camera to fit the current selection or the entire model",
        [{ type: "frameSelection" }],
      ),
      keywords: "frame fit zoom center camera f",
    });

    if (s.selection.decls.length > 0) {
      out.push({
        item: commandItem(
          "cmd:clear-selection",
          "select",
          `Clear Selection (${s.selection.decls.length} selected)`,
          "Deselect all declarations and restore full model brightness",
          [{ type: "clearSelection" }],
        ),
        keywords: "clear deselect none selection",
      });
      out.push({
        item: commandItem(
          "cmd:isolate-selection",
          "visibility",
          `Isolate Current Selection (${s.selection.decls.length})`,
          "Show only the currently selected declarations and hide the rest",
          [{ type: "isolate", decls: [...s.selection.decls] }],
        ),
        keywords: "isolate selection only solo",
      });
      out.push({
        item: commandItem(
          "cmd:hide-selection",
          "visibility",
          `Hide Current Selection (${s.selection.decls.length})`,
          "Hide the currently selected declarations from the 3D viewport",
          [{ type: "setHidden", decls: [...s.selection.decls], hidden: true }],
        ),
        keywords: "hide off turn off selection",
      });
    }

    if (s.visibility.hidden.length > 0) {
      out.push({
        item: commandItem(
          "cmd:show-all",
          "visibility",
          `Show All Hidden (${s.visibility.hidden.length} hidden)`,
          "Restore visibility of all hidden physical groups and elements",
          [{ type: "showAll" }],
        ),
        keywords: "show all unhide reset visibility restore",
      });
    }

    out.push({
      item: commandItem(
        "cmd:toggle-edges",
        "display",
        s.visibility.edges ? "Turn Off Mesh Edges" : "Turn On Mesh Edges",
        `Outline edges are currently ${s.visibility.edges ? "ON" : "OFF"}`,
        [{ type: "setEdges", on: !s.visibility.edges }],
        s.visibility.edges,
        [{ type: "setEdges", on: !s.visibility.edges }],
      ),
      keywords: "set edges wireframe outline mesh lines toggle",
    });

    if (s.mesh?.frameExtrusion?.hasExtrudableFrames) {
      out.push({
        item: commandItem(
          "cmd:toggle-extrude-frames",
          "display",
          s.visibility.extrudeFrames ? "Turn Off 3-D Frame Extrusion" : "Turn On 3-D Frame Extrusion",
          `3-D frame cross-section extrusion is currently ${s.visibility.extrudeFrames ? "ON" : "OFF"}`,
          [{ type: "toggleExtrudeFrames" }],
          s.visibility.extrudeFrames,
          [{ type: "toggleExtrudeFrames" }],
        ),
        keywords: "extrude frames sections 3d beam column profile cross-section toggle",
      });
    }

    if (s.mesh) {
      out.push({
        item: commandItem(
          "cmd:toggle-nodes",
          "display",
          s.nodes.on ? "Hide Nodes" : "Show Nodes",
          `Node markers are currently ${s.nodes.on ? "ON" : "OFF"}`,
          [{ type: "setNodes", on: !s.nodes.on }],
          s.nodes.on,
          [{ type: "setNodes", on: !s.nodes.on }],
        ),
        keywords: "nodes points markers circles toggle",
      });
    }

    // Offered when the Display row can do something, or to turn the markers off.
    if (s.results && (s.gaussPoints.on || gaussUnavailable(s) === null)) {
      out.push({
        item: commandItem(
          "cmd:toggle-gauss-points",
          "display",
          s.gaussPoints.on ? "Hide Gauss Points" : "Show Gauss Points",
          `Gauss point and beam station markers are currently ${s.gaussPoints.on ? "ON" : "OFF"}`,
          [{ type: "setGaussPoints", on: !s.gaussPoints.on }],
          s.gaussPoints.on,
          [{ type: "setGaussPoints", on: !s.gaussPoints.on }],
        ),
        keywords: "gauss integration points stations markers toggle",
      });
    }

    if (s.mesh?.frameExtrusion?.hasJointOffsets) {
      out.push({
        item: commandItem(
          "cmd:toggle-show-offsets",
          "display",
          s.visibility.showOffsets ? "Hide Rigid Joint Offsets" : "Show Rigid Joint Offsets",
          `Rigid joint-offset links (-jntOffset / InsertionPoint / -endZones) are currently ${s.visibility.showOffsets ? "ON" : "OFF"}`,
          [{ type: "toggleShowOffsets" }],
          s.visibility.showOffsets,
          [{ type: "toggleShowOffsets" }],
        ),
        keywords: "offsets jntoffset insertionpoint endzones rigid joint links toggle",
      });
    }

    out.push({
      item: drillDownItem(
        "cmd:set-opacity",
        "display",
        `Set Surface Opacity… (currently ${Math.round(s.visibility.opacity * 100)}%)`,
        "Change mesh face transparency (presets or custom 0..1)",
        "opacity",
      ),
      keywords: "set opacity transparency alpha surface ghost",
    });

    out.push({
      item: drillDownItem(
        "cmd:set-colour-by",
        "display",
        `Set Colour By… (currently ${s.visibility.colourBy})`,
        "Colour mesh by physical group, structural role, or results contour",
        "colourBy",
      ),
      keywords: "set colour color by group role contour mode legend",
    });

    for (const by of ["group", "role", "contour"] as const) {
      out.push({
        item: commandItem(
          `cmd:colour-by-${by}`,
          "display",
          `Colour by ${by === "group" ? "Physical Group" : by === "role" ? "Structural Role" : "Results Contour"}`,
          s.visibility.colourBy === by ? "Currently active" : `Switch mesh colouring to ${by}`,
          [{ type: "setColourBy", by }],
          s.visibility.colourBy === by,
        ),
        keywords: `set colour color by ${by}`,
      });
    }
  }

  if (hasModel) {
    out.push({
      item: drillDownItem(
        "cmd:windows",
        "window",
        `Toggle Windows… (${s.windows.open.length} open)`,
        "Open or close Search, Stages, Analysis, Patterns, Recorders, or Materials",
        "windows",
      ),
      keywords: "window windows open close stages analysis patterns recorders materials search",
    });

    for (const w of WINDOW_KINDS) {
      const open = s.windows.open.includes(w);
      out.push({
        item: commandItem(
          `cmd:window-${w}`,
          "window",
          `${open ? "Close" : "Open"} ${w[0]!.toUpperCase() + w.slice(1)} Window`,
          open ? "Window is currently open" : `Open the ${w} window card`,
          [{ type: open ? "closeWindow" : "openWindow", window: w }],
          open,
          [{ type: open ? "closeWindow" : "openWindow", window: w }],
        ),
        keywords: `window open close ${w}`,
      });
    }
  }

  const seqStageCount = s.sequence.status === "ready" ? s.sequence.stages.rows.length : 0;
  if (s.phase.axis.length > 1 || seqStageCount > 0) {
    out.push({
      item: drillDownItem(
        "cmd:phase",
        "phase",
        "Switch Phase or Construction Stage…",
        "Switch between geometry, mesh, sequence stages, and results stages",
        "phase",
      ),
      keywords: "set phase stage geometry mesh results sequence",
    });
  }

  // Not results-only: the 3-D loads convert through the same target units, and they draw on the mesh.
  if (hasMesh || s.phase.axis.some((k) => k.kind === "results")) {
    out.push({
      item: drillDownItem(
        "cmd:contour-units",
        "contour",
        `Set Display Units… (${s.contour.targetUnits === "as_stored" ? "as stored" : s.contour.targetUnits})`,
        "Convert contour, load, and line-diagram values between consistent baseUnits systems (kN-m, tf-m, N-mm, kip-in…)",
        "contourUnits",
      ),
      keywords: "set display contour loads line diagram units baseunits kn tf kgf mm kip mpa kpa",
    });
  }

  if (hasMesh) {
    out.push({
      item: commandItem(
        "cmd:toggle-loads",
        "loads",
        s.loads.on ? "Turn Off 3-D Structural Loads" : "Turn On 3-D Structural Loads",
        `3-D forces, moments, distributed loads, and prescribed SPs are currently ${s.loads.on ? `ON (scale ${s.loads.scale}×)` : "OFF"}`,
        [{ type: "setLoads", on: !s.loads.on }],
        s.loads.on,
        [{ type: "setLoads", on: !s.loads.on }],
      ),
      keywords: "set loads forces moments pressure distributed beam sp prescribed toggle",
    });
  }

  if (reactionComponentsOf(s)) {
    out.push({
      item: commandItem(
        "cmd:toggle-reactions",
        "loads",
        s.reactions.on ? "Turn Off Reaction Arrows" : "Turn On Reaction Arrows",
        `Reaction forces of the step on screen, pointing at the supports, are currently ${s.reactions.on ? "ON" : "OFF"}`,
        [{ type: "setReactions", on: !s.reactions.on }],
        s.reactions.on,
        [{ type: "setReactions", on: !s.reactions.on }],
      ),
      keywords: "reactions reaction forces supports arrows toggle results",
    });
  }

  if (springCountOf(s) > 0) {
    out.push({
      item: commandItem(
        "cmd:toggle-springs",
        "loads",
        s.springs.on ? "Turn Off Spring Force Arrows" : "Turn On Spring Force Arrows",
        `Zero-length spring forces of the step on screen are currently ${s.springs.on ? "ON" : "OFF"}`,
        [{ type: "setSprings", on: !s.springs.on }],
        s.springs.on,
        [{ type: "setSprings", on: !s.springs.on }],
      ),
      keywords: "springs spring zerolength zero-length interface forces arrows toggle results",
    });
  }

  if (s.mesh && hingeSitesOf(s.decls).sites.length > 0) {
    out.push({
      item: commandItem(
        "cmd:toggle-hinges",
        "loads",
        s.hinges.on ? "Turn Off Hinge Markers" : "Turn On Hinge Markers",
        `Beam hinge markers are currently ${s.hinges.on ? "ON" : "OFF"}`,
        [{ type: "setHinges", on: !s.hinges.on }],
        s.hinges.on,
        [{ type: "setHinges", on: !s.hinges.on }],
      ),
      keywords: "hinges hinge plastic moment rotation cohesive imk markers toggle",
    });
  }

  // selectors.principalFieldsOf, restated: the selectors import this module.
  const shownStage = s.phase.at?.kind === "results" ? s.results?.stages[s.phase.at.stage] : undefined;
  if (s.mesh && shownStage && s.results?.elementIndex?.verified && tensorFields(shownStage.gauss).some((f) => f.groups.length > 0)) {
    out.push({
      item: commandItem(
        "cmd:toggle-principal",
        "loads",
        s.principal.on ? "Turn Off Principal Arrows" : "Turn On Principal Arrows",
        `Principal stress or strain directions at the Gauss points are currently ${s.principal.on ? "ON" : "OFF"}`,
        [{ type: "setPrincipal", on: !s.principal.on }],
        s.principal.on,
        [{ type: "setPrincipal", on: !s.principal.on }],
      ),
      keywords: "principal stress strain directions gauss tension compression arrows toggle results",
    });
  }
  // selectors.crackFieldOf, restated for the same reason.
  if (s.mesh && shownStage && s.results?.elementIndex?.verified && crackFieldOf(shownStage.gauss)?.groups.length) {
    out.push({
      item: commandItem(
        "cmd:toggle-cracks",
        "loads",
        s.cracks.on ? "Turn Off Cracks" : "Turn On Cracks",
        `Smeared-crack discs at the Gauss points are currently ${s.cracks.on ? "ON" : "OFF"}`,
        [{ type: "setCracks", on: !s.cracks.on }],
        s.cracks.on,
        [{ type: "setCracks", on: !s.cracks.on }],
      ),
      keywords: "cracks crack pattern width opening concrete asdconcrete3d gauss discs toggle results",
    });
  }

  const vectorField = vectorFieldOf(s);
  if (vectorField) {
    out.push({
      item: commandItem(
        "cmd:toggle-vectors",
        "loads",
        s.vectors.on ? "Turn Off Vector Arrows" : "Turn On Vector Arrows",
        `${vectorField.name} of the step on screen, arrows starting at the nodes, is currently ${s.vectors.on ? "ON" : "OFF"}`,
        [{ type: "setVectors", on: !s.vectors.on }],
        s.vectors.on,
        [{ type: "setVectors", on: !s.vectors.on }],
      ),
      keywords: "vectors vector field displacement velocity acceleration rotation arrows glyphs toggle results",
    });
  }

  if (s.phase.axis.some((k) => k.kind === "results")) {
    out.push({
      item: drillDownItem(
        "cmd:contour-field",
        "contour",
        `Set Contour Field… (${s.contour.field ? `${s.contour.field} · ${s.contour.component}` : "none"})`,
        "Pick a nodal or element (Gauss) field and component to colour by",
        "contourField",
      ),
      keywords: "set contour field component nodal element gauss displacement stress force",
    });
    out.push({
      item: drillDownItem(
        "cmd:contour-gauss",
        "contour",
        `Set Element Contour Topology… (currently ${s.contour.gauss})`,
        "Pick per-cell, cell averaged at nodes, extrapolated at nodes, or discrete",
        "contourGauss",
      ),
      keywords: "set contour gauss topology mode cell node averaged discrete extrapolation",
    });
    out.push(contourRangeEntry(s));
    out.push({
      item: drillDownItem(
        "cmd:contour-cmap",
        "contour",
        `Set Contour Colormap… (currently ${cmapLabel(s.contour.cmap)})`,
        `Switch between ${CMAP_NAMES.length} colormaps (viridis, coolwarm, turbo, inferno, magma, plasma, jet…)`,
        "contourCmap",
      ),
      keywords: `set contour cmap colormap palette ${CMAP_NAMES.join(" ")}`,
    });
    out.push({
      item: commandItem(
        "cmd:toggle-deform",
        "deform",
        s.deform.on ? "Turn Off Deformed Shape" : "Turn On Deformed Shape",
        `Deformed shape is currently ${s.deform.on ? `ON (scale ${s.deform.scale}×)` : "OFF"}`,
        [{ type: "setDeform", on: !s.deform.on }],
        s.deform.on,
        [{ type: "setDeform", on: !s.deform.on }],
      ),
      keywords: "set deform deformed shape displacement toggle",
    });
    out.push({
      item: drillDownItem(
        "cmd:deform-scale",
        "deform",
        `Set Deform Scale… (currently ${s.deform.scale}×)`,
        "Set the displacement magnification factor",
        "deformScale",
      ),
      keywords: "set deform scale factor magnification",
    });
    out.push({
      item: commandItem(
        "cmd:toggle-ghost",
        "deform",
        s.deform.ghost ? "Hide Undeformed Reference Ghost" : "Show Undeformed Reference Ghost",
        `Reference ghost mesh is currently ${s.deform.ghost ? "ON" : "OFF"}`,
        [{ type: "setReferenceGhost", on: !s.deform.ghost }],
        s.deform.ghost,
        [{ type: "setReferenceGhost", on: !s.deform.ghost }],
      ),
      keywords: "set deform reference ghost undeformed toggle",
    });
    const at = s.phase.at;
    const ref = referenceLabelOf(s);
    if (ref !== null || at?.kind === "results") {
      const pin: Event = ref !== null || at?.kind !== "results" ? { type: "setReference", at: null } : { type: "setReference", at: { stage: at.stage, step: at.step } };
      out.push({
        item: commandItem(
          "cmd:toggle-reference",
          "deform",
          ref !== null ? `Unpin the Reference Step (${ref})` : "Pin This Step as the Reference",
          ref !== null ? "Show the deformed shape and the contours as stored again" : "Show the deformed shape and the contours as the change from the step shown",
          [pin],
          ref !== null,
          [pin],
        ),
        keywords: "pin reference step relative change from previous stage baseline incremental delta displacement strain",
      });
    }
    out.push({
      item: commandItem(
        "cmd:toggle-line-diagram",
        "diagram",
        s.lineDiagram.on ? "Turn Off 3-D Line Diagrams" : "Turn On 3-D Line Diagrams",
        `1-D beam/frame diagrams are currently ${s.lineDiagram.on ? `ON (${s.lineDiagram.component ?? "auto"})` : "OFF"}`,
        [{ type: "setLineDiagram", on: !s.lineDiagram.on }],
        s.lineDiagram.on,
        [{ type: "setLineDiagram", on: !s.lineDiagram.on }],
      ),
      keywords: "set line diagram beam moment shear axial ribbon mvy mz vy n toggle",
    });
  } else if (
    s.visibility.colourBy === "contour" &&
    rangeKindOf(s) === "user" &&
    (s.variants.shown !== null ? s.variants.compareUser?.status : s.user?.status) === "ready"
  ) {
    // VF2 (#2949): a user result draws with no results file (VU16), and the legend offers its range there too,
    // once its user file is read; with none read the legend shows the refusal and no range.
    out.push(contourRangeEntry(s));
  }

  if (resStage) {
    out.push({
      item: drillDownItem(
        "cmd:result-step",
        "results",
        `Go to Result Step… (step ${resStage.step + 1}/${resStage.steps})`,
        "Jump to a specific time step or mode shape",
        "step",
      ),
      keywords: "set step time result scrub jump",
    });
  }

  if (hasMesh) {
    out.push({
      item: drillDownItem(
        "cmd:planes",
        "clip",
        `Section Planes… (${s.clip.planes.length} planes)`,
        "Add X / Y / Z section planes, flip, toggle cuts, traces, edit, or cut-face caps",
        "planes",
      ),
      keywords: "set section plane planes clip cut gizmo cap x y z",
    });
    for (const [axis, normal] of [["X", [1, 0, 0]], ["Y", [0, 1, 0]], ["Z", [0, 0, 1]]] as const) {
      out.push({
        item: commandItem(
          `cmd:add-plane-${axis.toLowerCase()}`,
          "clip",
          `Add Section Plane Normal to ${axis}`,
          `Cut the model with a plane normal to ${axis} through the centre`,
          [{ type: "addClipPlane", normal }],
        ),
        keywords: `add section plane clip cut ${axis.toLowerCase()}`,
      });
    }
  }

  if (s.inspector.pinned.length > 0) {
    out.push({
      item: commandItem(
        "cmd:unpin-all",
        "inspector",
        `Unpin All Inspector Cards (${s.inspector.pinned.length})`,
        "Remove all pinned declarations from the inspector",
        s.inspector.pinned.map((decl) => ({ type: "inspectorUnpin" as const, decl })),
      ),
      keywords: "unpin clear inspector pin",
    });
  }

  return out;
}
