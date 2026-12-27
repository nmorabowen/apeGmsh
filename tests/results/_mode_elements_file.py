"""A small ``.ladruno`` whose eigen stage holds the element results of its modes.

Written with ``h5py``, no solver. A 2-D model: two elastic beams (elements 1
and 2), a force beam with three stations (3) and a quad (4). The values are
random and seeded, so every entry is unique and a row, a column or a mode
read in another's place shows.

``RESULTS/ON_ELEMENTS/MODES_OF_VIBRATION/DATA/STEP_<k>`` lies beside the shapes
of ``RESULTS/ON_NODES/MODES_OF_VIBRATION(U)/DATA/STEP_<k>``: ``MODE`` lists the
``<i>`` of the ``MODE_<i>`` shapes, ``LAMBDA`` their eigenvalues, and each
``<result>/<bucket>/DATA`` has one row per entry of ``MODE``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import h5py
import numpy as np

#: Three modes; the first two are 2.5 % apart in frequency, so CQC is not SRSS.
LAMBDA = (400.0, 420.0, 2500.0)
STEP = "STEP_0"
STAGE = "MODEL_STAGE[1]"
SHAPES = f"{STAGE}/RESULTS/ON_NODES/MODES_OF_VIBRATION(U)"
MODAL = f"{STAGE}/RESULTS/ON_ELEMENTS/MODES_OF_VIBRATION"
SET = f"{MODAL}/DATA/{STEP}"

BEAM = "3-ElasticBeam2d[1:0:0]"
FORCE_BEAM = "73-ForceBeamColumn2d[1000:1:0]"
QUAD = "31-FourNodeQuad[201:0:0]"
XI = (-1.0, 0.0, 1.0)

#: ``(result, bucket): (element ids, COMP_NAMES lines, LEVELS)``
BUCKETS = {
    ("localForce", BEAM): ((1, 2), ["N_1,V_1,M_1,N_2,V_2,M_2"], 0),
    ("globalForce", BEAM): ((1, 2), ["Px_1,Py_1,Mz_1,Px_2,Py_2,Mz_2"], 0),
    ("section.force", FORCE_BEAM): ((3,), ["P,Mz"] * 3, 2),
    ("stress", QUAD): ((4,), ["sigma11,sigma22,sigma12"] * 4, 1),
}


def modal_values(result: str, bucket: str) -> np.ndarray:
    """``(mode, element, column)`` of one bucket, modes in the order 0, 1, 2."""
    ids, names, _ = BUCKETS[(result, bucket)]
    seed = 100 + list(BUCKETS).index((result, bucket))
    width = sum(len(line.split(",")) for line in names)
    return np.random.default_rng(seed).normal(size=(len(LAMBDA), len(ids), width))


def put_bucket(grp: h5py.Group, ids, names, level, data) -> None:
    grp.attrs["NUM_COLUMNS"] = np.array([data.shape[2]], dtype="i4")
    grp.create_dataset("ID", data=np.array(ids, dtype="i4").reshape(-1, 1))
    grp.create_dataset("DATA", data=data)
    cm = grp.create_group("COLUMN_MAP")
    n = len(names)
    columns = {
        "LEVELS": [level] * n,
        "GAUSS_ID": [-1] if level == 0 else list(range(n)),
        "SECTION_TAG": [-1] * n, "FIBER_ID": [-1] * n, "MULTIPLICITY": [1] * n,
        "NUM_COMP": [len(line.split(",")) for line in names],
    }
    for key, column in columns.items():
        cm.create_dataset(key, data=np.array(column, dtype="i4").reshape(-1, 1))
    cm.attrs["COMP_NAMES"] = np.array(["\n".join(names).encode()])


def put_modal_elements(
    f: h5py.File, *, modes: Sequence[int] = (0, 1, 2),
    elements: Sequence[int] = (1, 2, 3, 4),
) -> None:
    """Write the element results of ``modes``, rows in that order."""
    out = f.create_group(SET)
    out.create_dataset("MODE", data=np.array(modes, dtype="i4"))
    out.create_dataset("LAMBDA", data=np.array([LAMBDA[i] for i in modes]))
    for (result, bucket), (ids, names, level) in BUCKETS.items():
        rows = [i for i, e in enumerate(ids) if e in elements]
        if rows:
            put_bucket(
                out.create_group(f"{result}/{bucket}"), [ids[i] for i in rows],
                names, level, modal_values(result, bucket)[list(modes)][:, rows])


def write_modes(
    path: Path, *, forces: bool = True, host_steps: bool = False,
    modes: Sequence[int] = (0, 1, 2), elements: Sequence[int] = (1, 2, 3, 4),
    part: Optional[tuple[int, int]] = None,
) -> Path:
    """The file. ``forces`` writes the element results of the modes,
    ``host_steps`` two recorded steps of the stage itself (displacements,
    ``localForce`` and ``stress``), ``part`` makes it part ``(k, n)`` holding ``elements``."""
    with h5py.File(path, "w") as f:
        info = f.create_group("INFO").attrs
        info["GENERATOR"] = np.bytes_("Ladruno")
        info["FORMAT_VERSION"] = np.array([1], dtype="i4")
        info["SPATIAL_DIM"] = np.array([2], dtype="i4")
        k, n = part if part is not None else (0, 1)
        info["PARTITIONED"] = np.array([int(part is not None)], dtype="i4")
        info["PARTITION_ID"] = np.array([k], dtype="i4")
        info["NUM_PARTITIONS"] = np.array([n], dtype="i4")
        stage = f.create_group(STAGE)
        stage.attrs["KIND"] = np.array([b"eigen"])
        ids = np.arange(1, 7, dtype="i4").reshape(-1, 1)
        xy = np.array([[0, 0], [0, 3], [4, 3], [4, 0], [8, 3], [8, 0]], dtype=float)
        stage.create_dataset("MODEL/NODES/ID", data=ids)
        stage.create_dataset("MODEL/NODES/COORDINATES", data=xy)
        for key, conn in (
            ("3-ElasticBeam2d[1:0]", [[1, 1, 2], [2, 2, 3]]),
            ("73-ForceBeamColumn2d[1000:1]", [[3, 3, 4]]),
            ("31-FourNodeQuad[201:0]", [[4, 4, 6, 5, 3]]),
        ):
            mine = np.array([c for c in conn if c[0] in elements], dtype="i4")
            if not mine.size:
                continue
            grp = stage.create_group(f"MODEL/ELEMENTS/{key}")
            grp.create_dataset("CONNECTIVITY", data=mine)
            if "ForceBeam" in key:
                grp.attrs.update({
                    "PARAM_DOMAIN": np.array([b"[-1,1]"]), "ORDER": np.array([1], dtype="i4"),
                    "FAMILY": np.array([b"lagrange"]), "TOPOLOGY": np.array([b"line"])})
                grp.create_dataset("QUADRATURE/GP_PARAM", data=np.array(XI).reshape(-1, 1))
        shapes = stage.create_group("RESULTS/ON_NODES/MODES_OF_VIBRATION(U)")
        shapes.attrs["COMPONENTS"] = np.array([b"Ux,Uy"])
        shapes.create_dataset("ID", data=ids)
        phi = np.random.default_rng(7).normal(size=(len(LAMBDA), 6, 2))
        for i, lam in enumerate(LAMBDA):
            block = shapes.create_dataset(f"DATA/{STEP}/MODE_{i}", data=phi[i])
            block.attrs["LAMBDA"] = np.array([lam])
        if host_steps:
            u = stage.create_group("RESULTS/ON_NODES/DISPLACEMENT")
            u.attrs["COMPONENTS"] = np.array([b"Ux,Uy"])
            u.create_dataset("ID", data=ids)
            u.create_dataset("DATA", data=np.arange(24.0).reshape(2, 6, 2))
            groups = [u]
            for result, bucket in (("localForce", BEAM), ("stress", QUAD)):
                ids, names, level = BUCKETS[(result, bucket)]
                mine = [e for e in ids if e in elements]
                if not mine:
                    continue
                width = modal_values(result, bucket).shape[2]
                groups.append(stage.create_group(f"RESULTS/ON_ELEMENTS/{result}/{bucket}"))
                put_bucket(groups[-1], mine, names, level, 1000.0 + np.arange(
                    2.0 * len(mine) * width).reshape(2, len(mine), width))
            for grp in groups:
                grp.create_dataset("STEP", data=np.array([1, 2], dtype="i4"))
                grp.create_dataset("TIME", data=np.array([0.5, 1.0]))
        if forces:
            put_modal_elements(f, modes=modes, elements=elements)
    return path
