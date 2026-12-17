// The building slice from the `/building` zone (ADR 0143 S2c): the families of
// the grid lines, ordered by first appearance with their rows in order, and the
// stories, story i between level i-1 and level i. Pure: state/load.ts calls it
// once per model load.

import type { BuildingZone } from "../model/types.ts";
import type { BuildingFamily, BuildingState, BuildingStory } from "./types/building.ts";

export function buildingState(zone: BuildingZone): BuildingState {
  switch (zone.status) {
    case "absent":
      return { status: "absent" };
    case "refused":
      return { status: "refused", reason: zone.reason, detail: zone.detail };
    case "ready": {
      const reg = zone.registration;
      const families: BuildingFamily[] = [];
      const byName = new Map<string, BuildingFamily>();
      for (const line of reg.grids) {
        let f = byName.get(line.family);
        if (f === undefined) {
          f = { name: line.family, grids: [] };
          byName.set(line.family, f);
          families.push(f);
        }
        f.grids.push(line);
      }
      const stories: BuildingStory[] = reg.levels.slice(1).map((top, k) => ({ index: k + 1, name: top.name, bottom: reg.levels[k]!, top }));
      return { status: "ready", version: zone.version, registration: reg, families, stories };
    }
    default: {
      const unknown: never = zone;
      throw new Error(`buildingState: unknown /building state ${JSON.stringify(unknown)}`);
    }
  }
}
