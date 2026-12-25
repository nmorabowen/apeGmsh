"""Whole-valued floats survive an H5 round trip as floats (schema 2.22.0).

``_write_param_array`` stores every numeric param slot in one float64
array, which cannot tell ``101`` from ``101.0``. Before 2.22.0 the
reader guessed from the value — whole means ``int`` — a guess that is
right for a slot that *was* an ``int`` (``-matrixType 2`` must not
replay as ``2.0``; the fork reads it with ``OPS_GetIntInput``) and
wrong for a whole-valued ``float``. A ``ManzariDafalias`` declared at
``P_atm=101.0, z_max=4.0, cz=600.0, rho=2.0`` emitted those four slots
correctly to ``.tcl`` but replayed from H5 as ``101 4 600 2``.

The fix is a companion ``{key}_is_int`` uint8 mask, written only when
some slot is ambiguous, so files that were never mis-read keep their
bytes (and their ``model_hash``).

Both directions matter, and both are asserted here: whole floats stay
floats, and authored ints stay ints in the very same command.
"""
from __future__ import annotations

from pathlib import Path

import h5py

from apeGmsh.opensees import OpenSeesModel
from apeGmsh.opensees.apesees import apeSees

from tests.opensees.h5.test_h5_stages_reader import build_two_quad_fem


#: Every slot below is a whole-valued float except the three ints in
#: the integration tail — which is exactly the mix that used to fail.
_MD_KW = dict(
    G0=125.0, nu=0.05, e_init=0.8, Mc=1.25, c=0.712, lambda_c=0.019,
    e0=0.934, ksi=0.7, P_atm=101.0, m=0.01, h0=7.05, Ch=0.968, nb=1.1,
    A0=0.704, nd=3.5, z_max=4.0, cz=600.0, rho=2.0,
)


def _sanisand_bridge() -> apeSees:
    ops = apeSees(build_two_quad_fem(), default_orientation=None)
    ops.model(ndm=2, ndf=2)
    # int_scheme / tan_type / jaco_type are ints; tol_f / tol_r floats.
    mat = ops.nDMaterial.ManzariDafalias(
        **_MD_KW, int_scheme=45, tan_type=0, jaco_type=1,
    )
    ops.element.FourNodeQuad(pg="Rock", thickness=1.0, material=mat)
    ops.element.FourNodeQuad(pg="Fill", thickness=1.0, material=mat)
    ops.fix(pg="Base", dofs=(1, 1))
    return ops


def _elastic_bridge() -> apeSees:
    """No ambiguous slot anywhere — every value is a non-whole float,
    so the pre-2.22.0 guess was already right and this material must
    keep its exact 2.21.x bytes.

    The values are deliberately un-round: a plausible ``E=1.5e6``
    stores as ``1500000.0``, which *is* whole and would pull the mask
    in."""
    ops = apeSees(build_two_quad_fem(), default_orientation=None)
    ops.model(ndm=2, ndf=2)
    mat = ops.nDMaterial.ElasticIsotropic(E=1234.5, nu=0.3, rho=1.7)
    ops.element.FourNodeQuad(pg="Rock", thickness=0.5, material=mat)
    ops.element.FourNodeQuad(pg="Fill", thickness=0.5, material=mat)
    ops.fix(pg="Base", dofs=(1, 1))
    return ops


def _deck_line(deck: str, token: str) -> str:
    (line,) = [ln for ln in deck.splitlines() if token in ln]
    return line


def _round_trip_line(bridge: apeSees, tmp_path: Path, token: str) -> str:
    h5 = tmp_path / "model.h5"
    bridge.h5(str(h5))
    return _deck_line(OpenSeesModel.from_h5(str(h5)).build("tcl"), token)


def test_material_deck_is_byte_exact_across_the_round_trip(
    tmp_path: Path,
) -> None:
    tcl = tmp_path / "direct.tcl"
    _sanisand_bridge().tcl(str(tcl), progress=False)
    expected = _deck_line(tcl.read_text(encoding="utf-8"), "ManzariDafalias")

    replayed = _round_trip_line(
        _sanisand_bridge(), tmp_path, "ManzariDafalias",
    )

    # Byte-exact, not numerically equal: `101` for `101.0` is the defect.
    assert replayed == expected


def test_whole_floats_and_ints_keep_their_own_types(tmp_path: Path) -> None:
    replayed = _round_trip_line(
        _sanisand_bridge(), tmp_path, "ManzariDafalias",
    )
    # The four whole-valued floats stay floats ...
    assert " 101.0 " in replayed
    assert replayed.endswith("4.0 600.0 2.0 45 0 1 1e-07 1e-07")
    # ... and the three ints in the same command stay ints.
    assert " 45 0 1 " in replayed


def test_the_mask_is_written_and_marks_exactly_the_int_slots(
    tmp_path: Path,
) -> None:
    h5 = tmp_path / "model.h5"
    _sanisand_bridge().h5(str(h5))
    with h5py.File(str(h5), "r") as f:
        (name,) = list(f["opensees"]["materials"]["nd"])
        g = f["opensees"]["materials"]["nd"][name]
        mask = [int(v) for v in g.attrs["params_is_int"]]
    # 18 doubles, then int_scheme / tan_type / jaco_type, then two tols.
    assert mask == [0] * 18 + [1, 1, 1] + [0, 0]


def test_a_file_with_no_ambiguous_slot_carries_no_mask(
    tmp_path: Path,
) -> None:
    # The mask costs bytes and moves model_hash, so it is written only
    # where it changes an answer.
    h5 = tmp_path / "elastic.h5"
    _elastic_bridge().h5(str(h5))
    with h5py.File(str(h5), "r") as f:
        (name,) = list(f["opensees"]["materials"]["nd"])
        attrs = set(f["opensees"]["materials"]["nd"][name].attrs)
    assert "params" in attrs
    assert "params_is_int" not in attrs


def test_unambiguous_file_still_round_trips_byte_exact(
    tmp_path: Path,
) -> None:
    tcl = tmp_path / "direct.tcl"
    _elastic_bridge().tcl(str(tcl), progress=False)
    expected = _deck_line(tcl.read_text(encoding="utf-8"), "ElasticIsotropic")

    replayed = _round_trip_line(
        _elastic_bridge(), tmp_path, "ElasticIsotropic",
    )
    assert replayed == expected


def test_legacy_file_without_the_mask_falls_back_to_the_old_guess(
    tmp_path: Path,
) -> None:
    """A 2.21.x file has no mask; the reader must still open it and use
    the pre-2.22.0 whole-value-means-int rule (ADR 0023's two-version
    window keeps the previous minor readable)."""
    h5 = tmp_path / "legacy.h5"
    _sanisand_bridge().h5(str(h5))
    with h5py.File(str(h5), "r+") as f:
        f["meta"].attrs["opensees_schema_version"] = "2.21.0"
        for name in f["opensees"]["materials"]["nd"]:
            del f["opensees"]["materials"]["nd"][name].attrs["params_is_int"]

    replayed = _deck_line(
        OpenSeesModel.from_h5(str(h5)).build("tcl"), "ManzariDafalias",
    )
    # The old guess: whole floats come back as ints. Asserting the
    # legacy behaviour, not endorsing it — this is what those archives
    # have always replayed as.
    assert " 101 " in replayed
    assert replayed.endswith("4 600 2 45 0 1 1e-07 1e-07")
