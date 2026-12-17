// The AEM rigid-block contour colour scale in the viewport (`#aem-scale`; ADR 0142 D5).
// Mirrors panels/particleScale.ts: uses the shared `fillScale` and `mountScaleChrome`
// (ui/scaleChrome.ts) driven by `aemScaleOf` (state/aem.ts).
//
// Follows ADR 0112 D6 (`panel-allow-list`): imports only `store`, `selectors` and `ui/`.

import { aemScaleOf, NO_DATA_RGB, rampCss, type AemScale } from "../state/selectors.ts";
import type { State, Store } from "../state/store.ts";
import { byId, el } from "../ui/dom.ts";
import { fillScale, mountScaleChrome, type ScaleChrome } from "../ui/scaleChrome.ts";

const css = (rgb: readonly number[]): string => `rgb(${rgb.map((c) => Math.round(c * 255)).join(",")})`;

/** Draw `v` into the AEM viewport scale: shared title, bar, ticks, range, optional no-value notes. */
function fillAemScale(scale: HTMLElement, v: AemScale, unlisten: (() => void)[], onOrient: () => void): void {
  fillScale(scale, { title: v.title, tooltip: v.tooltip, ramp: rampCss(v.cmap), ticks: v.ticks, range: v.range }, unlisten, onOrient);
  if (v.noValue !== null) {
    const row = el("div", "legend-row aem-novalue");
    const chip = el("span", "chip");
    chip.style.backgroundColor = css(NO_DATA_RGB);
    const text = el("span", "contour-nodata", v.noValue);
    text.title = "a block with a non-finite scalar value is drawn in this grey, never mapped onto the ramp";
    row.append(chip, text);
    scale.append(row);
  }
}

export function mountAemScale(store: Store): () => void {
  const scale = byId("aem-scale");
  const unlisten: (() => void)[] = [];
  let drawn: string | null | undefined;
  const render = (s: State, force = false): void => {
    const v = aemScaleOf(s);
    const key = v === null ? null : JSON.stringify(v);
    if (!force && key === drawn) return;
    drawn = key;
    for (const u of unlisten.splice(0)) u();
    if (v === null) {
      scale.hidden = true;
      scale.replaceChildren();
      return;
    }
    fillAemScale(scale, v, unlisten, () => {
      render(store.get(), true);
      chrome?.clamp();
      chrome?.save();
    });
    scale.hidden = false;
    chrome?.clamp();
  };
  const chrome: ScaleChrome | null = typeof window === "undefined" ? null : mountScaleChrome(scale, "apegmsh.viewer.aemScale");
  render(store.get());
  const unsubscribe = store.subscribe((s) => render(s));
  return () => {
    unsubscribe();
    chrome?.dispose();
    for (const u of unlisten) u();
  };
}
