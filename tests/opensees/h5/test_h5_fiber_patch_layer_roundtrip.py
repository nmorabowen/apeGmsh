"""A Fiber section with patches and layers survives ``model.h5`` replay.

The writer stores ``/patches/coords`` as ``float[8]`` and ``/layers/line``
as ``float[6]``, padding the shorter kinds with NaN (``h5-schema.md``,
Fiber section). The reader copied the padded slots into the replayed
``patch`` / ``layer`` args, so ``OpenSeesModel.from_h5(...).build()``
refused every Fiber section with a rect patch or a straight layer: the
emitters' non-finite guard (#1356) saw the trailing NaNs. The reader now
drops the padding, but never below the kind's own arity, so a NaN inside
a patch's real coordinates still fails loudly.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import h5py
import pytest

from apeGmsh.opensees import OpenSeesModel, apeSees
from apeGmsh.opensees._internal.build.errors import BridgeError
from apeGmsh.opensees.section.fiber import CircPatch, RectPatch, StraightLayer

from tests.opensees.h5._opensees_model_fixtures import build_simple_frame_fem


def _author_fiber_column() -> apeSees:
    """A 2-D forceBeamColumn whose Fiber section has two rect patches,
    a circ patch and one straight layer: every padded shape the writer
    produces for the typed section API."""
    ops = apeSees(build_simple_frame_fem(ndm=2))
    ops.model(ndm=2, ndf=3)
    conc = ops.uniaxialMaterial.Concrete01(
        fpc=-30e6, epsc0=-0.002, fpcu=-20e6, epsU=-0.006,
    )
    steel = ops.uniaxialMaterial.Steel02(fy=420e6, E=200e9, b=0.01)
    sec = ops.section.Fiber(
        patches=(
            RectPatch(material=conc, ny=10, nz=1,
                      yI=-0.20, zI=-0.15, yJ=0.0, zJ=0.15),
            RectPatch(material=conc, ny=10, nz=1,
                      yI=0.0, zI=-0.15, yJ=0.20, zJ=0.15),
            CircPatch(material=steel, n_circ=8, n_rad=1,
                      yC=0.0, zC=0.0, int_rad=0.0, ext_rad=0.01),
        ),
        layers=(
            StraightLayer(material=steel, n_bars=3, area=5e-4,
                          yI=-0.15, zI=-0.10, yJ=-0.15, zJ=0.10),
        ),
    )
    ops.element.forceBeamColumn(
        pg="Cols", transf=ops.geomTransf.Linear(),
        integration=ops.beamIntegration.Lobatto(section=sec, n_ip=5),
    )
    return ops


def _write(tmp_path: Path) -> "tuple[Path, apeSees]":
    ops = _author_fiber_column()
    out = tmp_path / "fiber_column.h5"
    ops.h5(str(out))
    return out, ops


def _section_lines(text: str) -> list[str]:
    """The ``patch`` / ``layer`` lines of a Tcl or Python deck."""
    keep = ("patch", "layer", "ops.patch", "ops.layer")
    return [s for s in (ln.strip() for ln in text.splitlines())
            if s.split("(", 1)[0].split(None, 1)[0] in keep]


def test_padding_is_on_disk(tmp_path: Path) -> None:
    """The file carries the schema's NaN padding, so the replay tests
    below exercise the reader's strip, not a writer that stopped padding."""
    src, _ = _write(tmp_path)
    with h5py.File(src, "r") as f:
        g = f["opensees/sections/Fiber_1"]
        rect = g["patches"][0]["coords"]
        assert list(rect[:4]) == [-0.20, -0.15, 0.0, 0.15]
        assert all(v != v for v in rect[4:])
        line = g["layers"][0]["line"]
        assert all(v != v for v in line[4:])


@pytest.mark.parametrize("target", ["py", "tcl"])
def test_build_replays_fiber_patches_and_layers(
    tmp_path: Path, target: str,
) -> None:
    """``from_h5(...).build()`` re-emits exactly the authored patch and
    layer lines: no NaN slots, nothing truncated."""
    src, ops = _write(tmp_path)
    rebuilt = OpenSeesModel.from_h5(src).build(target)
    assert isinstance(rebuilt, str)

    direct = tmp_path / f"direct.{target}"
    getattr(ops, target)(str(direct))
    expected = _section_lines(direct.read_text(encoding="utf-8"))

    assert len(expected) == 4
    assert _section_lines(rebuilt) == expected
    assert "nan" not in "\n".join(_section_lines(rebuilt)).lower()


def test_nan_inside_a_patch_arity_still_refused(tmp_path: Path) -> None:
    """The strip stops at the kind's arity: a NaN in a rect patch's own
    four coordinates is a bad value, not padding, and the deck emitter
    refuses it (#1356) instead of emitting a short ``patch rect``."""
    src, _ = _write(tmp_path)
    with h5py.File(src, "r+") as f:
        ds = f["opensees/sections/Fiber_1/patches"]
        rows = ds[:]
        rows["coords"][0, 3] = float("nan")
        ds[...] = rows
    with pytest.raises(BridgeError, match="nan"):
        OpenSeesModel.from_h5(src).build("py")


@pytest.mark.live
@pytest.mark.skipif(
    importlib.util.find_spec("openseespy") is None,
    reason="openseespy not importable",
)
def test_build_live_accepts_replayed_fiber_section(tmp_path: Path) -> None:
    """OpenSees itself accepts the replayed section in-process.

    A padded NaN that reaches openseespy can end the process.
    ``build('py')`` runs first, so a reader regression fails here as the
    deck emitter's ``BridgeError`` and never puts the shared pytest
    process at the mercy of the live path."""
    src, _ = _write(tmp_path)
    model = OpenSeesModel.from_h5(src)
    model.build("py")
    model.build("live")
