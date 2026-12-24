"""Write a synthetic office-building model of about 62k cells with results, for measuring apeGmshViewer at size.

    python scripts/make_viewer_large_model.py <out dir>            # 62.2k cells, 52.2k nodes, 14 steps
    python scripts/make_viewer_large_model.py <out dir> --levels 1 # an eighth of it, for a quick look

It writes ``large_building.h5`` (the model) and ``large_building.ladruno`` (its results), about 55 MB together: never
commit them. Needs numpy and h5py only; no solver runs, every value is a closed form of the node's place and the step,
so two runs write the same data. ``apeGmshViewer/scripts/gestureCost.ts --model=... --results=...`` reads the pair.

The building: ``--levels`` floor slabs of 90 x 60 shell quads (0.5 m), four cores of shell walls between them, beams
along the slab's grid lines and columns at their crossings, each divided as the mesh is. What is recorded, in the
layout the fork's recorder writes (fixtures/make_ladruno_fixtures.py holds the fork-written ones it follows):

* nodal ``DISPLACEMENT`` and ``ROTATION``;
* shells: ``section.force`` at the 2 x 2 Gauss points, and ``section.fiber.crackPattern`` of a concrete, steel,
  concrete layered section, whose cracks open and spread with the steps;
* frames: ``section.force`` at 3 stations.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

VLEN_UTF8 = h5py.string_dtype("utf-8")
STAMP = {"writer": "apeGmsh synthetic model (make_viewer_large_model.py)", "model_hash": "1" * 32, "fem_hash": "2" * 32,
         "element_index_space": "fem", "stage_names": json.dumps(["push"]), "unsupported": "[]"}

STEP = 0.5  # m, the mesh size
NX, NY, NZ = 90, 60, 6  # quads along x and y, and up a storey
BAY = 10  # quads between grid lines
GP2 = 1.0 / np.sqrt(3.0)
QUAD_GP = np.array([[-GP2, -GP2], [GP2, -GP2], [GP2, GP2], [-GP2, GP2]])
XI = np.array([-1.0, 0.0, 1.0])


class Mesh:
    """Nodes by their grid index (i, j, k), numbered as they are first used, and the elements on them."""

    def __init__(self) -> None:
        self.tag: dict[tuple[int, int, int], int] = {}
        self.quads: list[list[int]] = []
        self.normal: list[int] = []  # the axis each quad's normal is along
        self.lines: list[list[int]] = []
        self.kind: list[int] = []  # 0 a column, 1 a beam

    def node(self, *ijk: int) -> int:
        return self.tag.setdefault(ijk, len(self.tag) + 1)

    def quad(self, axis: int, *corners: tuple[int, int, int]) -> None:
        self.quads.append([self.node(*c) for c in corners])
        self.normal.append(axis)

    def line(self, kind: int, a: tuple[int, int, int], b: tuple[int, int, int]) -> None:
        self.lines.append([self.node(*a), self.node(*b)])
        self.kind.append(kind)


def building(levels: int) -> Mesh:
    m = Mesh()
    for level in range(1, levels + 1):
        k = level * NZ
        for j in range(NY):
            for i in range(NX):
                m.quad(2, (i, j, k), (i + 1, j, k), (i + 1, j + 1, k), (i, j + 1, k))
        for j in range(0, NY + 1, BAY):
            for i in range(NX):
                m.line(1, (i, j, k), (i + 1, j, k))
        for i in range(0, NX + 1, BAY):
            for j in range(NY):
                m.line(1, (i, j, k), (i, j + 1, k))
        for z in range(k - NZ, k):
            for i in range(0, NX + 1, BAY):
                for j in range(0, NY + 1, BAY):
                    m.line(0, (i, j, z), (i, j, z + 1))
            # Four cores, one bay by half a bay, off the column lines.
            for ci, cj in ((13, 13), (63, 13), (13, 43), (63, 43)):
                for i in range(ci, ci + 10):
                    for j in (cj, cj + 5):
                        m.quad(1, (i, j, z), (i + 1, j, z), (i + 1, j, z + 1), (i, j, z + 1))
                for j in range(cj, cj + 5):
                    for i in (ci, ci + 10):
                        m.quad(0, (i, j, z), (i, j + 1, z), (i, j + 1, z + 1), (i, j, z + 1))
    return m


#: The shell frame (e1, e2, e3 = rows) by the axis of the normal, as the scalar-first quaternion the recorder writes.
FRAMES = {2: (1.0, 0.0, 0.0, 0.0), 1: (-np.sqrt(0.5), np.sqrt(0.5), 0.0, 0.0), 0: (-0.5, 0.5, 0.5, 0.5)}


def text(o: h5py.HLObject, **values: str) -> None:
    for name, value in values.items():
        o.attrs.create(name, data=value, dtype=VLEN_UTF8)


def write_model(path: Path, m: Mesh, xyz: np.ndarray, line_ids: np.ndarray, quad_ids: np.ndarray) -> None:
    with h5py.File(path, "w") as f:
        meta = f.create_group("meta")
        text(meta, neutral_schema_version="2.35.0", opensees_schema_version="2.24.0")
        meta.attrs["ndm"], meta.attrs["ndf"] = np.int64(3), np.int64(6)
        text(meta.create_group("lineage"), model_hash=STAMP["model_hash"], fem_hash=STAMP["fem_hash"])
        nodes = f.create_group("nodes")
        nodes["ids"], nodes["coords"] = np.arange(1, len(xyz) + 1, dtype=np.int64), xyz
        elements = f.create_group("elements")
        for name, code, dim, ids, conn in (("line2", 1, 1, line_ids, m.lines), ("quad4", 3, 2, quad_ids, m.quads)):
            g = elements.create_group(name)
            c = np.asarray(conn, dtype=np.int64)
            g.attrs["code"], g.attrs["dim"], g.attrs["npe"] = np.int64(code), np.int64(dim), np.int64(c.shape[1])
            g["ids"], g["connectivity"] = ids, c
        side = f.create_group("physical_groups").create_group("element_side")
        kind, normal = np.asarray(m.kind), np.asarray(m.normal)
        groups = (("Columns", 1, line_ids[kind == 0]), ("Beams", 1, line_ids[kind == 1]),
                  ("Slabs", 2, quad_ids[normal == 2]), ("Walls", 2, quad_ids[normal != 2]))
        for tag, (name, dim, ids) in enumerate(groups, start=1):
            g = side.create_group(name)
            g.attrs["dim"], g.attrs["tag"] = np.int64(dim), np.int64(tag)
            g["element_ids"] = ids
        ops = f.create_group("opensees")
        for tag, (name, vecxz) in enumerate((("Linear_1", (1.0, 0.0, 0.0)), ("Linear_2", (0.0, 0.0, 1.0))), start=1):
            tr = ops.require_group("transforms").create_group(name)
            text(tr, type="Linear")
            tr.attrs["tag"], tr.attrs["params"] = np.int64(tag), np.array(vecxz)
            tr["per_element_vecxz"], tr["per_element_emitted_tag"] = np.array([vecxz]), np.array([tag], dtype=np.int64)
        em = ops.create_group("element_meta").create_group("elasticBeamColumn")
        em["ids"], em["fem_eids"] = line_ids, line_ids
        em["args"] = np.array([[0.09, 2.5e10, 1.0e10, 1.1e-3, 6.75e-4, 6.75e-4, k + 1.0] for k in m.kind])


def result(on: h5py.Group, name: str, ids: np.ndarray, times: np.ndarray, data: list[np.ndarray]) -> h5py.Group:
    g = on.create_group(name)
    g["ID"], g["TIME"], g["STEP"] = ids.astype(np.int32).reshape(-1, 1), times, np.arange(len(times), dtype=np.int32)
    d = g.create_dataset("DATA", (len(times), *data[0].shape), "f8", chunks=(1, *data[0].shape), compression="gzip", compression_opts=1, shuffle=True)
    for k, v in enumerate(data):
        d[k] = v
    return g


def column_map(g: h5py.Group, names: list[str], gauss: list[int], level: int) -> None:
    g.attrs["NUM_COLUMNS"] = np.array([g["DATA"].shape[2]], dtype=np.int32)
    cm = g.create_group("COLUMN_MAP")
    cm.attrs["COMP_NAMES"] = np.array(["\n".join(names).encode()])
    n = len(names)
    col = {"GAUSS_ID": gauss, "NUM_COMP": [len(x.split(",")) if x else 0 for x in names], "MULTIPLICITY": [1] * n,
           "LEVELS": [level] * n, "SECTION_TAG": [-1] * n, "FIBER_ID": [-1] * n}
    for name, v in col.items():
        cm[name] = np.array(v, dtype=np.int32).reshape(-1, 1)


def element_block(model: h5py.Group, key: str, conn: np.ndarray, ids: np.ndarray, gp: np.ndarray, topology: bytes) -> None:
    b = model.require_group("ELEMENTS").create_group(key)
    for attr, value in (("PARAM_DOMAIN", b"[-1,1]"), ("TOPOLOGY", topology), ("FAMILY", b"lagrange")):
        b.attrs[attr] = np.array([value])
    b["CONNECTIVITY"] = np.column_stack([ids, conn]).astype(np.int32)
    b.create_group("QUADRATURE")["GP_PARAM"] = gp


def write_results(path: Path, m: Mesh, xyz: np.ndarray, line_ids: np.ndarray, quad_ids: np.ndarray, steps: int, cracked: float) -> None:
    times = np.arange(1, steps + 1) / steps
    lines, quads, normal = np.asarray(m.lines), np.asarray(m.quads), np.asarray(m.normal)
    height, width = xyz[:, 2].max(), xyz[:, 0].max()
    bay = BAY * STEP
    # The slabs sag between the grid lines, and the building sways.
    sag = -0.01 * np.abs(np.sin(np.pi * xyz[:, 0] / bay) * np.sin(np.pi * xyz[:, 1] / bay)) * (xyz[:, 2] > 0)
    sway = (xyz[:, 2] / height) ** 1.5
    disp = [np.column_stack([0.08 * t * sway, 0.03 * t * t * sway * (xyz[:, 0] / width - 0.5), t * sag]) for t in times]
    rot = [np.column_stack([0.002 * t * sag * 50, 0.004 * t * sway, 0.001 * t * t * sway]) for t in times]

    corners = xyz[quads - 1]  # (E, 4, 3)
    shape = np.array([[(1 - x) * (1 - y), (1 + x) * (1 - y), (1 + x) * (1 + y), (1 - x) * (1 + y)] for x, y in QUAD_GP]) / 4
    at = np.einsum("gn,enk->egk", shape, corners)  # (E, 4, 3), the Gauss points
    slab = (normal == 2)[:, None]
    wave = np.sin(np.pi * at[..., 0] / bay) * np.sin(np.pi * at[..., 1] / bay)
    # How far each point is loaded, on its first (-e3) and last (+e3) concrete layer, 1 at the most loaded.
    demand = np.stack([np.where(slab, np.abs(wave), 1 - 0.7 * at[..., 2] / height), np.where(slab, 1 - np.abs(wave), 0.9 - 0.7 * at[..., 2] / height)], axis=-1)
    # The crack normal's angle in the shell: it turns slowly across a slab and never by a right angle, so no crack closes on
    # itself (a closed one is traced to the tracer's step limit, state/crackTrace.ts `maxSteps`).
    angle = np.where(slab, 0.8 * np.sin(np.pi * at[..., 0] / (3 * bay)) * np.cos(np.pi * at[..., 1] / (2 * bay)), np.pi / 4)[..., None]
    crack = []
    for t in times:
        c = np.zeros((*demand.shape, 9))
        # The most loaded faces crack first: a share `cracked` of them at the last step, a quarter of those cracked twice.
        first, second = (2e-3 * np.maximum(0, demand - np.quantile(demand, 1 - cracked * t * x)) for x in (1.0, 0.25))
        c[..., 0], c[..., 1] = first * np.cos(angle), first * np.sin(angle)
        c[..., 3], c[..., 4] = -second * np.sin(angle), second * np.cos(angle)
        crack.append(c.reshape(len(quads), -1))
    forces = [np.stack([1e3 * t * f * demand[..., 0] for f in range(1, 9)], axis=-1).reshape(len(quads), -1) for t in times]
    mid = xyz[lines - 1].mean(axis=1)
    station = np.stack([np.stack([-50 * np.ones(len(lines)), 10 * x * np.ones(len(lines)), mid[:, 0], 0 * mid[:, 0], 5 * (1 - x * x) * mid[:, 1], 30 * x * mid[:, 2]], axis=-1) for x in XI], axis=1)
    sections = [t * station.reshape(len(lines), -1) for t in times]

    with h5py.File(path, "w") as f:
        info = f.create_group("INFO")
        text(info, GENERATOR="Ladruno")
        info.attrs["FORMAT_VERSION"], info.attrs["FORMAT_MINOR_VERSION"], info.attrs["SPATIAL_DIM"] = np.int32(1), np.int32(1), np.int32(3)
        text(info.create_group("PROVENANCE"), **STAMP)
        stage = f.create_group("MODEL_STAGE[1]")
        text(stage, KIND="static")
        model = stage.create_group("MODEL")
        model.create_group("NODES")["COORDINATES"] = xyz
        model["NODES/ID"] = np.arange(1, len(xyz) + 1, dtype=np.int32)
        shell, frame = "203-ASDShellQ4[201:0", "74-ForceBeamColumn3d[1000:1"
        element_block(model, f"{shell}]", quads, quad_ids, QUAD_GP, b"quad")
        element_block(model, f"{frame}]", lines, line_ids, XI.reshape(-1, 1), b"line")
        axes = model.create_group("LOCAL_AXES").create_group("203-ASDShellQ4")
        axes["ID"], axes["FRAME"] = quad_ids.astype(np.int32), np.array([FRAMES[a] for a in normal])
        section = model.create_group("SECTION_ASSIGNMENTS").create_group("SECTION_1[LayeredShell]")
        section.attrs["ID"], section.attrs["KIND"], section.attrs["NAME"] = np.array([1], dtype=np.int32), np.array([b"fiber"]), np.array([b"LayeredShell"])
        section["ASSIGNMENT"] = np.column_stack([np.repeat(quad_ids, 4), np.tile(np.arange(4), len(quads))]).astype(np.int32)
        section["FIBER_DATA"] = np.array([[0.0, -0.0505, 0.099], [0.0, 0.0, 0.002], [0.0, 0.0505, 0.099]])
        section["FIBER_MATERIALS"] = np.array([2, 4, 2], dtype=np.int32)
        results = stage.create_group("RESULTS")
        nodal = results.create_group("ON_NODES")
        for name, labels, rows in (("DISPLACEMENT", "Ux,Uy,Uz", disp), ("ROTATION", "Rx,Ry,Rz", rot)):
            text(result(nodal, name, np.arange(1, len(xyz) + 1), times, rows), COMPONENTS=labels)
        on = results.create_group("ON_ELEMENTS")
        cracks = ",".join(f"C{j}{a}" for j in (1, 2, 3) for a in "xyz")
        column_map(result(on, f"section.fiber.crackPattern/{shell}:0]", quad_ids, times, crack), [cracks, "", cracks] * 4, [g for g in range(4) for _ in range(3)], 4)
        column_map(result(on, f"section.force/{shell}:0]", quad_ids, times, forces), ["Fxx,Fyy,Fxy,Mxx,Myy,Mxy,Vxz,Vyz"] * 4, [0, 1, 2, 3], 3)
        column_map(result(on, f"section.force/{frame}:0]", line_ids, times, sections), ["N,Vy,Vz,T,My,Mz"] * 3, [0, 1, 2], 2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path, help="the directory to write into")
    ap.add_argument("--levels", type=int, default=8)
    ap.add_argument("--steps", type=int, default=14)
    ap.add_argument("--cracked", type=float, default=0.03, help="the share of the shells' faces cracked at the last step (default 0.03)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    m = building(a.levels)
    xyz = STEP * np.array(list(m.tag), dtype=np.float64)
    n = len(m.lines)
    line_ids, quad_ids = np.arange(1, n + 1, dtype=np.int64), np.arange(n + 1, n + len(m.quads) + 1, dtype=np.int64)
    write_model(a.out / "large_building.h5", m, xyz, line_ids, quad_ids)
    write_results(a.out / "large_building.ladruno", m, xyz, line_ids, quad_ids, a.steps, a.cracked)
    size = sum((a.out / f"large_building.{e}").stat().st_size for e in ("h5", "ladruno")) / 1e6
    print(f"{a.out}: {len(xyz)} nodes, {n} frames, {len(m.quads)} shells, {a.steps} steps, {size:.0f} MB")


if __name__ == "__main__":
    main()
