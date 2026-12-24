// The type of ADR 0145's one "is this element shown" rule (kernels/visible.ts `shownRuleOf` builds it, the viewport's
// SceneInputs.drawn.shown carries it). Its own module, with no imports, so the builders that take a rule (loads,
// springs, Gauss points) do not close an import cycle through the selectors the kernel reads.

import type { DeclPath } from "./types.ts";

/**
 * Whether an element is shown: not hidden (by the list, a group, a material or a section it belongs to), present at
 * the stage shown, and not deactivated by the step. The one rule of every layer that places a glyph on an element
 * (ADR 0145 D6): `elementMaskOf` applies it to the drawn primitives, and an element that draws no primitive of its
 * own (a solid's interior element, which still carries Gauss points) is judged by the same rule. Immutable.
 */
export interface ShownRule {
  has(path: DeclPath): boolean;
  /** whether `other` shows the same elements (the sets by content, so an equal rule built again is the same rule) */
  sameAs(other: ShownRule): boolean;
}
