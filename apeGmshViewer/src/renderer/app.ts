// Renderer entry: wires the store, the BlobStore, the effects, the viewport
// and the panels, then runs the mode main asked for (view here; measure and
// capture in ./harness/; ADR 0128's render and describe in ./agentRender.ts).

import * as THREE from "three";
import type { Invoke, PreloadApi } from "../main/ipc.ts";
import { BulkInbox } from "../bulk.ts";
import { followBugSaves, recordBugs } from "../effects/bugReport.ts";
import { checkCombinationDraft, Effects, saveCombinationEdit, type Bridge } from "../effects.ts";
import { mountCombine } from "../panels/combine.ts";
import { mountToolLinks, type ToolBridge } from "./tools.ts";
import { mountBanner } from "../panels/banner.ts";
import { mountEmpty } from "../panels/empty.ts";
import { mountHeader } from "../panels/header.ts";
import { mountInspector } from "../panels/inspector.ts";
import { mountLegend } from "../panels/legend.ts";
import { mountLineDiagram } from "../panels/lineDiagram.ts";
import { mountParticleScale } from "../panels/particleScale.ts";
import { mountParticles } from "../panels/particles.ts";
import { mountAemScale } from "../panels/aemScale.ts";
import { mountLoads } from "../panels/loads.ts";
import { mountCracks } from "../panels/cracks.ts";
import { mountPrincipal } from "../panels/principal.ts";
import { mountReactions } from "../panels/reactions.ts";
import { mountHinges } from "../panels/hinges.ts";
import { mountSprings } from "../panels/springs.ts";
import { mountVectors } from "../panels/vectors.ts";
import { mountModalTable } from "../panels/modalTable.ts";
import { mountOfferBadge, mountOffers } from "../panels/offers.ts";
import { mountPhase } from "../panels/phase.ts";
import { mountPlanes } from "../panels/planes.ts";
import { mountBuilding } from "../panels/building.ts";
import { mountSources } from "../panels/sources.ts";
import { mountSpotlight } from "../panels/spotlight.ts";
import { mountWindows } from "../panels/windows/frame.ts";
import { mountSelectionBar } from "../panels/selectionBar.ts";
import { mountSaveBug } from "../panels/saveBug.ts";
import { BlobStore } from "../state/blobs.ts";
import { userPathOf } from "../state/reduce.ts";
import { derivedPlaneOf, layerFailureLine } from "../state/selectors.ts";
import { asApp, Store } from "../state/store.ts";
import { DEFAULT_PANEL_IDS, mountCollapsibleChrome } from "../ui/collapse.ts";
import { OfferRunner, snapshotManifest } from "../spec/snapshot.ts";
import { APP_LAYERS, type AppLayer } from "../spec/spec.ts";
import type { OfferIn } from "../state/types.ts";
import { autoScaleOf, onScreenOf, runAgentMode, type Layout, type RenderBridge } from "./agentRender.ts";
import { CombinationFeed, UserResultFeed, VariantRunner } from "./contour.ts";
import { mountVariants } from "../panels/variants.ts";
import { mountSets } from "../panels/sets.ts";
import { runCapture } from "./harness/capture.ts";
import { painted, type HarnessContext } from "./harness/context.ts";
import { runMeasure } from "./harness/measure.ts";
import { mountViewCube } from "./viewcube.ts";
import { Viewport } from "./viewport.ts";

// #3130: the preload's openModel returns the id of a bulk answer (../bulk.ts), which the page takes here, so
// Effects keeps the Bridge contract (an answer) and the model never crosses contextBridge's copy.
// Review finding 5: `window.viewer` is the preload's object exactly (main/ipc.ts `PreloadApi`, which the preload
// `satisfies`); every door below takes it without a cast, so a door that drifts from main's answers fails the typecheck.
const viewerDoor = (window as unknown as { viewer: PreloadApi }).viewer;
const inbox = new BulkInbox(window);
const bridge: Bridge = {
  ...viewerDoor,
  // The bulk answer is main's `model:open` answer, sent as one structured clone (../bulk.ts).
  openModel: (path) => inbox.take(viewerDoor.openModel(path)) as Promise<Invoke["model:open"]["res"]>,
};

const store = new Store();
// ADR 0145 Amendment 1: "Save this bug" hears every dispatch from the first on. What the effects and the column feeds send
// on their own goes through `own`, so a replay, whose own effects send it again, does not send it twice. The offer runner
// keeps `store`: it carries out the person's Apply, and a replay has no runner to do it.
const bugReport = recordBugs(store, window);
const own = asApp(store);
const blobs = new BlobStore();
const effects = new Effects(own, blobs, bridge);
// VA1: the theme is the store's; the effect styles the page with it (and does so now).
effects.setThemeTarget(document);
const viewport = new Viewport(document.getElementById("viewport")!, store, blobs);
effects.setFrameTarget(viewport);
// V4c1: the contour colours from the step the effects fetched (never kept in the store).
viewport.setStepSource(() => effects.currentStep());
// V4d: the deformed shape moves the drawn vertices by the displacement the effects computed for the step shown.
viewport.setDisplacementSource(() => effects.currentDisplacement());
// 3-D line diagrams: ribbon + profile + risers from the step the effects fetched.
viewport.setLineDiagramSource(() => effects.currentLineDiagram());
viewport.setStationsSource(() => effects.stationsOfStep());
// The column feeds (renderer/contour.ts `ColumnFeed`, VR3-d) fetch through the effects, which alone call the bridge.
// VU7b-2 (ADR 0130 D4): the User Combination shown, read through main's `user:readCase` and combined by VU4's
// evaluator (effects.ts `userCombinationColumn`); its values stay in the feed, as a step's stay in the effects.
const combinations = new CombinationFeed(own, effects.combinationColumn);
// VU16 (ADR 0130 D7): the user result picked, read through main's `user:readResult` (which refuses a stale entry);
// its column stays in the feed (`held`).
const userResults = new UserResultFeed(own, effects.userResultColumn);
// VU10 (ADR 0132 D9): main's study, a switch, the compare set and the difference, through main's variant doors
// (effects.ts `variantDoor`, which fails closed on a preload without them): a variant is named by row index and
// label, never a path. The difference is subtracted from the window's own step (the effects'), and its column
// stays in the runner (`heldDifference`). VU19: the compare user result is kept in the user-result feed's holder,
// so it is drawn as any user result.
const variantRunner = new VariantRunner(own, blobs, effects.variantDoor(), () => effects.currentStep(), userResults.holder);
// ADR 0145 D1: the viewport holds the three columns in SceneInputs.held (its surfaces and caps draw them); the agent
// render's manifest reads the same three feeds.
const columns = { combination: () => combinations.held, userResult: () => userResults.held, difference: () => variantRunner.heldDifference };
viewport.setColumnSources(columns);
// VU9b (ADR 0130 A4): the combination authoring panel, below the sets; the phase bar's + Combination opens it.
// Its check is the effects' (the readers' rules, then VU4's evaluator), its save main's `combinations:save`.
// A module `let` that stays (scripts/adr0145-baseline.json): this is the renderer bundle's entry, which no module or test
// imports, so its scope is one window's; the panel is mounted in the list's order and the phase bar's opener reads it.
let combine: ReturnType<typeof mountCombine> | null = null;
const panels = [
  combinations.start(),
  userResults.start(),
  variantRunner.start(),
  // VA5 (ADR 0128 D5): first, so its box opens the right rail above the inspector.
  mountOffers(store),
  // VU10: below the offers, above the inspector.
  mountVariants(store),
  // VU9a (ADR 0132): the window set's named sets, below the variants; the effects carry its saves to main's workspace door.
  mountSets(store),
  (combine = mountCombine(store, { check: (draft) => checkCombinationDraft(bridge, store.get(), draft), save: (edit) => saveCombinationEdit(bridge, edit) })).dispose,
  // ADR 0130 D6 (VU7a): the .user.h5 modal table, below the offers, while a mode is shown.
  mountModalTable(store),
  mountHeader(store),
  // VF2 (#2924 item 6): a derived contour's out-of-plane line needs the element-id blobs, which a panel never holds.
  mountBanner(store, (s) => derivedPlaneOf(s, blobs)?.warning ?? null),
  // ADR 0137 H1: the links to tool windows (opened from Spotlight).
  mountToolLinks(store, viewerDoor satisfies ToolBridge),
  mountLineDiagram(store, (fn) => viewport.onViewChange(fn)),
  // ADR 0134 D5 (owner D7 on #2992): the particles' colour scale, in #scale-stack after the line diagram's.
  mountParticleScale(store),
  // ADR 0134 Amendment 5: the Particles card (pick, history, colour and filter by body), in the left rail.
  mountParticles(store),
  // ADR 0142 D5: the AEM rigid-block contour colour scale, in #scale-stack.
  mountAemScale(store),
  mountLoads(store, (fn) => viewport.onViewChange(fn)),
  mountReactions(store, (fn) => viewport.onViewChange(fn)),
  mountPrincipal(store),
  mountCracks(store),
  mountVectors(store, (fn) => viewport.onViewChange(fn)),
  mountSprings(store, (fn) => viewport.onViewChange(fn)),
  mountHinges(store),
  mountLegend(store, (fn) => viewport.onViewChange(fn)),
  mountInspector(store),
  mountEmpty(store),
  mountPhase(store, { newCombination: () => combine?.open() }),
  mountSources(store),
  mountWindows(store),
  mountSelectionBar(store),
  mountSpotlight(store),
];
// ADR 0143 S3: the Building card, above Section planes; the diagram's plan rectangle is the reference model's box.
panels.push(mountBuilding(store, { box: () => viewport.sliderBox() }));
// V4e1: the section planes panel; its slider box and the view direction come from the viewport.
panels.push(mountPlanes(store, { box: () => viewport.sliderBox(), viewNormal: () => viewport.viewNormal(), sliding: (on) => viewport.setSliding(on) }));
panels.push(
  mountViewCube({
    visible: () => {
      const s = store.get();
      return s.mesh !== null || s.geometry !== null || (s.aem?.status === "ready" && s.aem.stages.length > 0);
    },
    heading: () => viewport.nav.heading,
    projection: () => viewport.projection,
    setProjection: (mode) => viewport.setProjection(mode),
    // VA1: the theme and every ViewCube click, drag and button go through the store (setTheme, setCamera).
    theme: () => store.get().theme,
    setTheme: (mode) => store.dispatch({ type: "setTheme", theme: mode }),
    snapTo: (h) => store.dispatch({ type: "setCamera", to: { yaw: h.yaw, tilt: h.tilt } }),
    orbit: (dYaw, dTilt) => {
      // A turntable orbit about the pivot is a turn to the heading it reaches (navigation.ts orbitAbout).
      const h = viewport.nav.heading;
      store.dispatch({ type: "setCamera", to: { yaw: h.yaw + dYaw, tilt: h.tilt + dTilt } });
    },
    home: () => store.dispatch({ type: "setCamera", to: "home" }),
    subscribe: (fn) => viewport.onViewChange(fn),
  }),
);
const chrome = mountCollapsibleChrome({
  panelIds: [...DEFAULT_PANEL_IDS, "line-diagram", "loads", "reactions", "vectors", "principal", "cracks", "springs", "hinges", "particles", "offers", "modal-table"],
  visible: () => {
    const s = store.get();
    return s.mesh !== null || s.provenance.length > 0;
  },
  onRailToggle: (collapsed) => viewport.setRailCollapsed(collapsed),
});
// VA5: a collapsed rail hides the offers panel; its toggle carries the count (the toggle exists once the chrome is mounted).
panels.push(mountOfferBadge(store));
const unsubChrome = store.subscribe(() => chrome.syncVisibility());
panels.push(() => {
  unsubChrome();
  chrome.dispose();
});
window.addEventListener("beforeunload", () => {
  for (const d of panels) d();
  effects.dispose();
  viewport.dispose();
});

/**
 * ADR 0128 D9: the page elements each app layer omits from the layout. A
 * layer that is off sets `data-still-omit` on its elements (style.css:
 * `display: none`); every panel is an overlay on the fixed viewport, so the
 * viewport keeps its position and size. Model mode omits every element of
 * the page but the viewport.
 */
const PANEL_LAYERS: Readonly<Record<AppLayer, readonly string[]>> = {
  header: ["header"],
  phase: ["phase"],
  viewcube: ["viewcube"],
  // #scale-stack holds the contour's and line diagram's colour bars, which #2701 moved off their left-rail cards, and the particles'.
  left_rail: ["left-rail", "scale-stack"],
  rail: ["rail", "rail-toggle"],
  windows: ["windows-menu", "windows", "selection-bar"],
  banner: ["banner"],
};

const stillLayout: Layout = {
  apply(chrome, layers) {
    document.body.dataset["stillChrome"] = chrome;
    const omitted: HTMLElement[] = [];
    for (const layer of APP_LAYERS) {
      if (chrome === "app" && typeof layers[layer] !== "boolean") throw new Error(`render: app layer ${layer} has no state`);
      for (const id of PANEL_LAYERS[layer]) {
        const node = document.getElementById(id);
        if (!node) throw new Error(`render: the ${layer} layer's element #${id} is not on the page`);
        const off = chrome === "app" && layers[layer] === false;
        node.toggleAttribute("data-still-omit", off);
        if (off) omitted.push(node);
      }
    }
    // The DOM check: an omitted panel has no layout box (never merely covered or transparent).
    const left = omitted.filter((n) => n.getClientRects().length > 0);
    if (left.length) throw new Error(`render: ${left.map((n) => `#${n.id}`).join(", ")} still in the layout after being omitted`);
  },
  inLayout() {
    return [...document.body.children]
      .filter((n) => n.id !== "viewport" && n.getClientRects().length > 0)
      .map((n) => (n.id ? `#${n.id}` : n.tagName.toLowerCase()));
  },
};

/** VA5: main's door for `--present` and `--snapshot` (main/preload.ts); the Effects bridge does not carry them. */
interface OfferBridge {
  onOffers(cb: (offers: OfferIn[]) => void): () => void;
  onSnapshotRequest(cb: (req: { id: number; image: [number, number] }) => void): () => void;
  snapshotReply(id: number, reply: unknown): Promise<unknown>;
  offerOpen(path: string, needs: readonly string[]): Promise<unknown>;
}

/**
 * ADR 0128 D5, D6, view mode only: an offer that reaches the window is listed
 * and nothing else (INV-5); the runner carries out the human's clicks. A
 * snapshot paints nothing and dispatches nothing: main has captured the page,
 * and this reads the same view back as a spec and its manifest entry.
 */
function mountOfferFlow(): void {
  const door: OfferBridge = viewerDoor;
  const runner = new OfferRunner({
    store,
    open: (path, needs) => door.offerOpen(path, needs),
    onScreen: (s) => onScreenOf(s, viewport, effects),
    pose: () => (store.get().mesh ? viewport.currentPose() : null),
    settle: async () => {
      viewport.renderNow();
      await painted();
      await painted();
    },
    autoScale: (s) => autoScaleOf(s, effects, blobs),
  });
  panels.push(runner.start());
  panels.push(door.onOffers((offers) => runner.receive(offers)));
  panels.push(
    door.onSnapshotRequest(({ id, image }) => {
      void door.snapshotReply(id, snapshotReplyOf(runner, image));
    }),
  );
}

/** The reply to one `--snapshot`; a view the manifest cannot state is refused (INV-6), never a still without its numbers. */
function snapshotReplyOf(runner: OfferRunner, image: [number, number]) {
  const result = runner.snapshot(image);
  if (!result.ok) return result;
  try {
    const canvas = viewport.renderer.domElement.getBoundingClientRect();
    const manifest = snapshotManifest(store.get(), result.snapshot, {
      image,
      fov: viewport.camera instanceof THREE.PerspectiveCamera ? viewport.camera.fov : null,
      layout: { viewport: [canvas.x, canvas.y, canvas.width, canvas.height], panels: stillLayout.inLayout() },
      blobs,
      step: effects.currentStep(),
      userResult: userResults.held,
    });
    return { ok: true, view: result.snapshot.view, manifest };
  } catch (err) {
    return { ok: false, reason: `the manifest cannot state this view: ${err instanceof Error ? err.message : String(err)}` };
  }
}

async function main() {
  const cfg = await bridge.config();
  await effects.followStudy();
  // ADR 0128 D4: the agent modes (render, describe) run their own flow; the config's mode union predates them.
  const mode: string = cfg.mode;
  // ADR 0143 S3 (§4.3): a building view's camera moves at once outside a person's window, so no still catches a frame in flight.
  viewport.buildingCamera.instant = mode !== "view";
  if (mode === "render" || mode === "describe") {
    const renderBridge: RenderBridge = viewerDoor;
    if (mode === "render") {
      // ADR 0130: the spec's set has a `.user.h5` when one is beside its model; it is read before the shots, so every still states it.
      const job = await renderBridge.renderJob();
      const path = job.mode === "render" ? userPathOf(job) : null;
      if (job.mode === "render" && path !== null) await effects.user.read({ path, model: job.model, results: job.results, known: false });
      // VU9a: the job's `<stem>.workspace.h5`, read (never written) before the shots, so a still shows its sets and verdicts.
      if (job.mode === "render") await effects.readWorkspace();
    }
    await runAgentMode({ store, blobs, effects, viewport, bridge: renderBridge, layout: stillLayout, columns: () => ({ combination: columns.combination(), userResult: columns.userResult(), difference: columns.difference() }) });
    return;
  }
  if (cfg.mode === "view") {
    // style.css: the Ladruño corner mark is drawn in a person's window only, never in a still.
    document.body.dataset["mode"] = "view";
    effects.attach();
    // After the effects' own onOpen, so a set's model read has started before the user feed looks at it.
    effects.followUser();
    mountOfferFlow();
    panels.push(followBugSaves(own, viewerDoor.saveBug, bugReport), mountSaveBug(store));
    // With V2f's `onOpen`, main replays the open set on subscription; loading
    // `config().file` here as well would read the model twice.
    if (cfg.file && !effects.hasOpenFeed()) await effects.open(cfg.file);
    return;
  }
  if (!cfg.file || !(await effects.open(cfg.file))) {
    await bridge.fail(store.get().artifacts.model?.error ?? "no --file given");
    return;
  }
  // #3471: a run nobody watches ends when a layer cannot be drawn; the window carries on without it.
  store.subscribe((s) => void (s.layerFailures[0] && bridge.fail(layerFailureLine(s.layerFailures[0]))));
  // The measure and capture harness (renderer/harness/): a throw inside it reaches the catch below.
  const harness: HarnessContext = { store, blobs, effects, viewport, bridge, ...(combine ? { combine } : {}) };
  if (cfg.mode === "measure") await runMeasure(harness, cfg);
  else {
    // VU9b: a capture reads the set's `.user.h5` (main reads it for capture too, and never writes it), so its stills state it.
    const user = userPathOf({ model: cfg.file, results: cfg.results ?? null });
    if (user !== null) await effects.user.read({ path: user, model: cfg.file, results: cfg.results ?? null, known: false });
    await runCapture(harness, cfg, cfg.file);
  }
}

main().catch((err) => {
  console.error(err);
  void bridge.fail(err instanceof Error ? `${err.message}\n${err.stack}` : String(err));
});
