// Line-diagram field/component metadata and the component-keyed lookups the
// 3-D builder and the hub share. A base module: it imports nothing from the
// other `lineDiagram*` files, so `lineDiagram.ts` can re-export it without a cycle.

import { normalizeLineStationComponent, type LineStationComponent } from "../schema/lineStation.ts";
import { CMAP_NAMES } from "./contour.ts";
import type { LineDiagramCmap } from "./types.ts";

export type LineDiagramFieldName = "section_force" | "section_deformation";

export const LINE_DIAGRAM_CMAP_NAMES: readonly LineDiagramCmap[] = ["sign", ...CMAP_NAMES];

export const LINE_DIAGRAM_PREFERRED_COMPONENTS: readonly LineStationComponent[] = [
  "Mz",
  "My",
  "Vy",
  "Vz",
  "N",
  "T",
  "kappaZ",
  "kappaY",
  "eps",
  "gammaY",
  "gammaZ",
  "theta",
];

export interface LineDiagramComponentMeta {
  readonly key: LineStationComponent;
  readonly canonical: string;
  readonly label: string;
  readonly field: LineDiagramFieldName;
  /** Local beam axis along which the diagram is extruded when `plane === "local"`. */
  readonly axis: "y" | "z";
  /** Default tension-side sign convention (`true` for bending moments `My, Mz` and curvatures `kappaY, kappaZ`, `false` otherwise). */
  readonly defaultFlipSign: boolean;
  /** Whether a 3-D beam requires an explicit local frame (`LOCAL_AXES` or `geomTransf.vecxz`) when `plane === "local"`. */
  readonly requires3dFrame: boolean;
}

export interface LineDiagramField {
  readonly name: LineDiagramFieldName;
  readonly label: string;
  readonly components: readonly LineDiagramComponentMeta[];
}

export const LINE_DIAGRAM_COMPONENT_META: Readonly<Record<LineStationComponent, LineDiagramComponentMeta>> = {
  N: {
    key: "N",
    canonical: "axial_force",
    label: "N (axial)",
    field: "section_force",
    axis: "z",
    defaultFlipSign: false,
    requires3dFrame: false,
  },
  Vy: {
    key: "Vy",
    canonical: "shear_y",
    label: "Vy",
    field: "section_force",
    axis: "y",
    defaultFlipSign: false,
    requires3dFrame: true,
  },
  Vz: {
    key: "Vz",
    canonical: "shear_z",
    label: "Vz",
    field: "section_force",
    axis: "z",
    defaultFlipSign: false,
    requires3dFrame: true,
  },
  T: {
    key: "T",
    canonical: "torsion",
    label: "T",
    field: "section_force",
    axis: "y",
    defaultFlipSign: false,
    requires3dFrame: false,
  },
  My: {
    key: "My",
    canonical: "bending_moment_y",
    label: "My",
    field: "section_force",
    axis: "z",
    defaultFlipSign: true,
    requires3dFrame: true,
  },
  Mz: {
    key: "Mz",
    canonical: "bending_moment_z",
    label: "Mz",
    field: "section_force",
    axis: "y",
    defaultFlipSign: true,
    requires3dFrame: true,
  },
  eps: {
    key: "eps",
    canonical: "axial_strain",
    label: "eps",
    field: "section_deformation",
    axis: "z",
    defaultFlipSign: false,
    requires3dFrame: false,
  },
  gammaY: {
    key: "gammaY",
    canonical: "shear_strain_y",
    label: "gammaY",
    field: "section_deformation",
    axis: "y",
    defaultFlipSign: false,
    requires3dFrame: true,
  },
  gammaZ: {
    key: "gammaZ",
    canonical: "shear_strain_z",
    label: "gammaZ",
    field: "section_deformation",
    axis: "z",
    defaultFlipSign: false,
    requires3dFrame: true,
  },
  theta: {
    key: "theta",
    canonical: "torsional_strain",
    label: "theta",
    field: "section_deformation",
    axis: "y",
    defaultFlipSign: false,
    requires3dFrame: false,
  },
  kappaY: {
    key: "kappaY",
    canonical: "curvature_y",
    label: "kappaY",
    field: "section_deformation",
    axis: "z",
    defaultFlipSign: true,
    requires3dFrame: true,
  },
  kappaZ: {
    key: "kappaZ",
    canonical: "curvature_z",
    label: "kappaZ",
    field: "section_deformation",
    axis: "y",
    defaultFlipSign: true,
    requires3dFrame: true,
  },
};

export const LINE_DIAGRAM_FIELDS: readonly LineDiagramField[] = [
  {
    name: "section_force",
    label: "section_force",
    components: [
      LINE_DIAGRAM_COMPONENT_META.N,
      LINE_DIAGRAM_COMPONENT_META.Vy,
      LINE_DIAGRAM_COMPONENT_META.Vz,
      LINE_DIAGRAM_COMPONENT_META.T,
      LINE_DIAGRAM_COMPONENT_META.My,
      LINE_DIAGRAM_COMPONENT_META.Mz,
    ],
  },
  {
    name: "section_deformation",
    label: "section_deformation",
    components: [
      LINE_DIAGRAM_COMPONENT_META.eps,
      LINE_DIAGRAM_COMPONENT_META.gammaY,
      LINE_DIAGRAM_COMPONENT_META.gammaZ,
      LINE_DIAGRAM_COMPONENT_META.theta,
      LINE_DIAGRAM_COMPONENT_META.kappaY,
      LINE_DIAGRAM_COMPONENT_META.kappaZ,
    ],
  },
];

/** Default `flipSign` for `component`: `true` for bending moments (`My, Mz`) and curvatures (`kappaY, kappaZ`), `false` otherwise. */
export function defaultFlipSignFor(component: string): boolean {
  const c = normalizeLineStationComponent(component);
  return c ? LINE_DIAGRAM_COMPONENT_META[c].defaultFlipSign : false;
}

/** Effective boolean `flipSign` from a component and a nullable user override (`null` uses component default), or from `LineDiagramState`. */
export function effectiveFlipSign(
  componentOrState: string | null | { component: string | null; flipSign: boolean | null },
  flipSign?: boolean | null,
): boolean {
  if (componentOrState !== null && typeof componentOrState === "object") {
    return effectiveFlipSign(componentOrState.component, componentOrState.flipSign);
  }
  if (typeof flipSign === "boolean") return flipSign;
  return componentOrState ? defaultFlipSignFor(componentOrState) : false;
}

/** Local beam axis (`"y"` or `"z"`) along which `component` is extruded when `plane === "local"`. */
export function localAxisForComponent(component: string): "y" | "z" {
  const c = normalizeLineStationComponent(component);
  if (!c) throw new RangeError(`unknown line-diagram component ${JSON.stringify(component)}`);
  return LINE_DIAGRAM_COMPONENT_META[c].axis;
}

/** Whether `component` requires an explicit 3-D beam frame (`LOCAL_AXES` or `geomTransf.vecxz`) on a 3-D model when `plane === "local"`. */
export function requires3dFrame(component: string): boolean {
  const c = normalizeLineStationComponent(component);
  if (!c) throw new RangeError(`unknown line-diagram component ${JSON.stringify(component)}`);
  return LINE_DIAGRAM_COMPONENT_META[c].requires3dFrame;
}
