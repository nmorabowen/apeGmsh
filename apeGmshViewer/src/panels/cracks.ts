// The Cracks card (`#cracks`): at each Gauss point of a smeared-crack material's
// `crackPattern` (ASDConcrete3D), a disc in each crack plane, coloured by the
// opening (renderer/cracks.ts `CracksLayer`, state/cracks.ts), the 3-D twin of
// Python's `results.plot.cracks`. Auto-hidden unless the stage on screen has a
// crack pattern a verified file places at its Gauss points.
//
// Layered shells (state/shellCracks.ts): a tick along each crack's trace on the
// outer concrete layers, red on the face toward the positive global axis, blue on
// the other; the face picker shows one or both.
//
// Follows ADR 0112 D6 (`panel-allow-list`): imports only `store`, `selectors`,
// `types`, and `ui/dom`.

import { aemCracksOf, CMAP_NAMES, CRACK_FACE, crackFieldOf, fmtValue, rampCss, shellCrackFieldOf } from "../state/selectors.ts";
import type { State, Store } from "../state/store.ts";
import type { ContourCmap, Event } from "../state/types.ts";
import { byId, el, listen } from "../ui/dom.ts";

export function mountCracks(store: Store): () => void {
  const panel = byId("cracks");
  let unlisten: (() => void)[] = [];
  let lastSig = "";
  const render = (s: State) => {
    const f = crackFieldOf(s);
    const sh = shellCrackFieldOf(s);
    const aem = aemCracksOf(s);
    const sig = JSON.stringify([s.cracks, f && [f.groups.map((g) => g.id), f.refused], sh && [sh.groups.map((g) => g.id), sh.refused], aem]);
    if (sig === lastSig) return;
    lastSig = sig;
    for (const u of unlisten) u();
    unlisten = [];
    const content = renderCracks(s, (e) => store.dispatch(e), unlisten);
    panel.hidden = content === null;
    panel.replaceChildren(...(content ? [...content.children] : []));
  };
  render(store.get());
  const unsubscribe = store.subscribe((s) => render(s));
  return () => {
    unsubscribe();
    for (const u of unlisten) u();
  };
}

export function renderCracks(s: State, dispatch: (e: Event) => void = () => {}, unlisten: (() => void)[] = []): HTMLElement | null {
  const field = crackFieldOf(s);
  const shells = shellCrackFieldOf(s);
  const aem = aemCracksOf(s);
  if (!field && !shells && !aem) return null;
  const c = s.cracks;
  const box = el("div", "cracks");
  box.append(el("h3", "cracks-header", "Cracks"));

  const aemOnly = aem !== null && !field && !shells;
  const modes = el("div", "legend-mode cracks-modes");
  const toggle = el("button", "cracks-toggle" + (c.on ? " on" : ""), aemOnly ? "AEM cracks" : "3D cracks");
  toggle.title = aemOnly
    ? "Draw AEM interface cracks and separated faces coloured by interface damage"
    : field
      ? "Draw a disc in each crack plane at every Gauss point, coloured by the crack's opening"
      : "Draw a tick along each crack's trace on the shells' outer concrete layers";
  const cmapSelect = el("select", "cracks-cmap");
  cmapSelect.title = aemOnly
    ? "colour ramp for interface damage over [min damage .. 1]"
    : "the colour of the opening, over the minimum opening..the largest opening on screen";
  for (const name of CMAP_NAMES) {
    const o = el("option", undefined, name);
    o.value = name;
    o.selected = c.cmap === name;
    cmapSelect.append(o);
  }
  unlisten.push(
    listen(toggle, "click", () => dispatch({ type: "setCracks", on: !c.on })),
    listen(cmapSelect, "change", () => dispatch({ type: "setCracks", cmap: cmapSelect.value as ContourCmap })),
  );
  modes.append(toggle, ...(field || aem ? [cmapSelect] : []));
  box.append(modes);

  if (aemOnly) {
    const fieldRow = el("div", "deform-scale-row cracks-row aem-cracks-row");
    const fieldSelect = el("select", "cracks-field");
    fieldSelect.title = "AEM interface scalar field driving the crack colour ramp";
    const dmgOpt = el("option", undefined, "damage");
    dmgOpt.value = "damage";
    dmgOpt.selected = true;
    fieldSelect.append(dmgOpt);
    const minInput = el("input", "deform-scale cracks-min");
    minInput.type = "number";
    minInput.step = "0.05";
    minInput.min = "0";
    minInput.max = "1";
    minInput.value = fmtValue(Math.max(0, Math.min(1, c.minOpening)));
    minInput.title = "unseparated interfaces with damage below this threshold are hidden (0 shows intact interfaces too)";
    unlisten.push(
      listen(minInput, "change", () => {
        const v = Number(minInput.value);
        if (minInput.value.trim() !== "" && Number.isFinite(v) && v >= 0 && v <= 1) {
          dispatch({ type: "setCracks", minOpening: v });
        } else {
          minInput.setCustomValidity("the minimum damage must be a number between 0 and 1");
        }
      }),
    );
    fieldRow.append(el("span", undefined, "field"), fieldSelect, el("span", undefined, "min dmg"), minInput);
    box.append(fieldRow);

    const ramp = el("div", "legend-row cracks-ramp-row");
    const chip = el("span", "chip cracks-ramp");
    chip.style.background = rampCss(c.cmap);
    chip.title = "interface damage colour over [min damage .. 1.0 (separated)]";
    ramp.append(el("span", "cracks-range-min", fmtValue(Math.max(0, Math.min(1, c.minOpening)))), chip, el("span", "cracks-range-max", "1.0"));
    box.append(ramp);

    box.append(
      el(
        "div",
        "legend-note cracks-note aem-cracks-counts",
        `AEM interfaces (${aem.numInterfaces.toLocaleString()}): ${aem.intact.toLocaleString()} intact · ${aem.cracked.toLocaleString()} cracked · ${aem.separated.toLocaleString()} separated`,
      ),
    );
    return box;
  }

  if (shells) {
    const faceRow = el("div", "deform-scale-row cracks-face-row");
    const faceSelect = el("select", "cracks-face");
    faceSelect.title = "the shell faces the ticks are drawn on; the + face (drawn red) faces the positive global axis the shell's normal is most along (a slab's top), the - face (drawn blue) the other";
    for (const [value, label] of [
      ["both", "both faces"],
      ["plus", "+ face only"],
      ["minus", "- face only"],
    ] as const) {
      const o = el("option", undefined, label);
      o.value = value;
      o.selected = c.face === value;
      faceSelect.append(o);
    }
    unlisten.push(listen(faceSelect, "change", () => dispatch({ type: "setCracks", face: faceSelect.value as "both" | "plus" | "minus" })));
    const red = el("span", "chip cracks-face-plus");
    red.style.background = CRACK_FACE.plus;
    const blue = el("span", "chip cracks-face-minus");
    blue.style.background = CRACK_FACE.minus;
    const styleSelect = el("select", "cracks-style");
    styleSelect.title = "lines: continuous crack lines traced through the crack field; ticks: one tick per crack at each Gauss point";
    for (const [value, label] of [
      ["lines", "lines"],
      ["ticks", "ticks"],
    ] as const) {
      const o = el("option", undefined, label);
      o.value = value;
      o.selected = c.style === value;
      styleSelect.append(o);
    }
    unlisten.push(listen(styleSelect, "change", () => dispatch({ type: "setCracks", style: styleSelect.value as "lines" | "ticks" })));
    faceRow.append(el("span", undefined, "shells"), styleSelect, faceSelect, red, el("span", undefined, "+"), blue, el("span", undefined, "-"));
    box.append(faceRow);
  }

  const row = el("div", "deform-scale-row cracks-row");
  const minInput = el("input", "deform-scale cracks-min");
  minInput.type = "number";
  minInput.step = "any";
  minInput.min = "0";
  minInput.value = fmtValue(c.minOpening);
  minInput.title = "a crack whose opening is below this is not drawn (the file's length unit)";
  const scaleInput = el("input", "deform-scale cracks-scale");
  scaleInput.type = "number";
  scaleInput.step = "any";
  scaleInput.min = "0";
  scaleInput.value = String(c.scale);
  scaleInput.title = field
    ? "disc size multiplier: 1 is 0.4 x the Gauss point spacing across"
    : "tick length multiplier: 1 is 0.35 x the element across";
  unlisten.push(
    listen(minInput, "change", () => {
      const v = Number(minInput.value);
      if (minInput.value.trim() !== "" && Number.isFinite(v) && v >= 0) dispatch({ type: "setCracks", minOpening: v });
      else minInput.setCustomValidity("the minimum opening must be a number of 0 or more");
    }),
    listen(scaleInput, "change", () => {
      const v = Number(scaleInput.value);
      if (Number.isFinite(v) && v > 0) dispatch({ type: "setCracks", scale: v });
      else scaleInput.setCustomValidity("the size must be a number above 0");
    }),
  );
  row.append(el("span", undefined, "min opening"), minInput, el("span", undefined, "size"), scaleInput);
  box.append(row);

  if (field) {
    const ramp = el("div", "legend-row cracks-ramp-row");
    const chip = el("span", "chip cracks-ramp");
    chip.style.background = rampCss(c.cmap);
    chip.title = "the colour of the opening, over the minimum opening..the largest opening of the step on screen";
    ramp.append(el("span", "cracks-range-min", fmtValue(c.minOpening)), chip, el("span", "cracks-range-max", "largest"));
    box.append(ramp);
    box.append(el("div", "legend-note cracks-note", "inside a solid: lower the surface opacity, hide the faces or cut with a section plane to see them"));
    for (const why of field.refused) box.append(el("div", "legend-note cracks-note", `not drawn: ${why}`));
  }
  if (shells) {
    box.append(
      el(
        "div",
        "legend-note cracks-note",
        c.style === "lines"
          ? "shells: crack lines traced through the outer concrete layer of each face, wider where the crack opens more (log scale); the line spacing is a drawing choice, the direction and the cracked extent are the model's"
          : "shells: one tick per crack at each Gauss point, on the outer concrete layer of each face; the tick length is a drawing choice, the direction and the cracked extent are the model's",
      ),
    );
    for (const why of shells.refused) box.append(el("div", "legend-note cracks-note", `not drawn: ${why}`));
  }
  if (aem) {
    box.append(
      el(
        "div",
        "legend-note cracks-note aem-cracks-counts",
        `AEM interfaces (${aem.numInterfaces.toLocaleString()}): ${aem.intact.toLocaleString()} intact · ${aem.cracked.toLocaleString()} cracked · ${aem.separated.toLocaleString()} separated`,
      ),
    );
  }
  return box;
}
