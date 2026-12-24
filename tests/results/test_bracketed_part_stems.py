"""A part set is found whole when its file name holds glob characters (#2700).

Five places list the ``<stem>.part-<N>`` files of a set. Each globbed the
stem unescaped, so the ``[1]`` of ``sw[1].part-0.mpco`` was a character
class: the set lost every part but the one named, and could match the parts
of a set called ``sw1`` instead.

Oracles: the file names laid out by the test; the same bytes under a plain
name; and the closed-form shared reaction of the fork's two-rank
reproduction (``readers/test_partition_reduction.py``), (0, 10) + (20, 20).
"""
from __future__ import annotations

import ast
import fnmatch
import re
import shutil
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import h5py
import numpy as np
import pytest

from apeGmsh.opensees._internal.build.errors import BridgeError
from apeGmsh.opensees._results_route import _history_files
from apeGmsh.results import MPCOConversionRefused, Results
from apeGmsh.results.readers import _ladruno_multi, _mpco_multi
from apeGmsh.results.readers._ladruno_from_mpco import _refuse_existing
from apeGmsh.results.readers._ladruno_live import existing_fork_files
from apeGmsh.results.user._fingerprint import results_fingerprint
from tests.results.readers.test_partition_reduction import (
    _DISP_PART0,
    _DISP_PART1,
    _REACTION_PART0,
    _REACTION_PART1,
    _mpco_part,
    _stitched,
)

LADRUNO = Path(__file__).parents[1] / "fixtures" / "ladruno"


# ---------------------------------------------------------------------------
# The five sites: each finds every part of the set, and nothing else
# ---------------------------------------------------------------------------


def _ladruno_parts(d: Path, stem: str) -> list[str]:
    found = _ladruno_multi.discover_partition_files(d / f"{stem}.part-0.ladruno")
    return [p.name for p in found]


def _mpco_parts(d: Path, stem: str) -> list[str]:
    found = _mpco_multi.discover_partition_files(d / f"{stem}.part-0.mpco")
    return [p.name for p in found]


def _live_files(d: Path, stem: str) -> list[str]:
    return [p.name for p in existing_fork_files(d / f"{stem}.ladruno")]


def _converter_strays(d: Path, stem: str) -> list[str]:
    """Part 0, then every stray the converter refuses on (one per refusal)."""
    targets = [d / f"{stem}.part-0.ladruno"]
    while True:
        try:
            _refuse_existing(targets, d / "none.partial", overwrite=True)
        except MPCOConversionRefused as e:
            stray = Path(str(e).split(" is a part of ")[0])
            assert stray not in targets
            targets.append(stray)
        else:
            return [p.name for p in targets]


def _deck_parts(d: Path, stem: str) -> list[str]:
    """What the deck route calls stale for a run of no ranks: every part."""
    run = SimpleNamespace(cwd=d, partitioned=True, built=SimpleNamespace(
        fem=SimpleNamespace(partitions=[])))
    rec = SimpleNamespace(file=f"{stem}.mpco")
    try:
        assert _history_files(cast(Any, run), cast(Any, rec)) == []
    except BridgeError as e:
        m = re.search(r"also holds (\[.*\]), which", str(e))
        assert m is not None, str(e)
        return list(ast.literal_eval(m.group(1)))
    return []


SITES: dict[str, tuple[str, Callable[[Path, str], list[str]]]] = {
    "ladruno-reader": (".ladruno", _ladruno_parts),
    "mpco-reader": (".mpco", _mpco_parts),
    "live-route": (".ladruno", _live_files),
    "converter": (".ladruno", _converter_strays),
    "deck-route": (".mpco", _deck_parts),
}

#: stem -> a neighbour's stem. Read as a pattern, the first matches the
#: second (but for the plain stem).
STEMS = {"sw[1]": "sw1", "sw[a-b]": "swa", "sw[!x]": "swy", "sw": "sw1"}


def _names(stem: str, suffix: str, n: int) -> list[str]:
    return [f"{stem}.part-{k}{suffix}" for k in range(n)]


@pytest.mark.parametrize("stem", STEMS)
@pytest.mark.parametrize("site", SITES)
def test_every_part_is_found_and_nothing_else(
    tmp_path: Path, site: str, stem: str,
) -> None:
    suffix, seen = SITES[site]
    own, other = _names(stem, suffix, 2), _names(STEMS[stem], suffix, 3)
    for name in own + other:
        (tmp_path / name).write_bytes(b"x")
    assert seen(tmp_path, stem) == own
    assert seen(tmp_path, STEMS[stem]) == other


@pytest.mark.parametrize("stem, neighbour", [("sw*", "sw_b"), ("sw?", "sw1")])
@pytest.mark.parametrize("site", SITES)
def test_a_star_or_question_mark_is_literal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    site: str, stem: str, neighbour: str,
) -> None:
    """Windows allows neither in a file name, so the directory is a list."""
    suffix, seen = SITES[site]
    own = _names(stem, suffix, 2)
    listing = own + _names(neighbour, suffix, 3)

    def glob_listing(self: Path, pattern: str) -> Iterator[Path]:
        return iter([self / n for n in listing if fnmatch.fnmatchcase(n, pattern)])

    monkeypatch.setattr(Path, "glob", glob_listing)
    assert seen(tmp_path, stem) == own


@pytest.mark.parametrize("site", SITES)
def test_a_folder_with_brackets_works(tmp_path: Path, site: str) -> None:
    suffix, seen = SITES[site]
    folder = tmp_path / "run[1]"
    folder.mkdir()
    own = _names("sw", suffix, 2)
    for name in own:
        (folder / name).write_bytes(b"x")
    assert seen(folder, "sw") == own


# ---------------------------------------------------------------------------
# The same nodes, values and digest as under a plain name
# ---------------------------------------------------------------------------


def _truss_set(d: Path, stem: str) -> Path:
    for k in range(2):
        shutil.copy(LADRUNO / f"truss2d.part-{k}.ladruno",
                    d / f"{stem}.part-{k}.ladruno")
    return d / f"{stem}.part-0.ladruno"


def _scale_disp(path: Path, factor: float) -> None:
    with h5py.File(path, "r+") as f:
        f["MODEL_STAGE[1]/RESULTS/ON_NODES/DISPLACEMENT/DATA"][...] *= factor


def _last_ux(path: Path) -> dict[int, float]:
    results = Results.from_ladruno(path)
    try:
        assert results.fem is not None
        slab = results.nodes.get(component="displacement_x", time=-1)
        assert sorted(results.fem.nodes.ids) == sorted(slab.node_ids)
        return {int(n): float(v) for n, v in zip(slab.node_ids, slab.values[-1])}
    finally:
        results.close()


@pytest.mark.parametrize("named", [0, 1])
def test_a_bracketed_ladruno_set_reads_as_a_plain_one(
    tmp_path: Path, named: int,
) -> None:
    """Beside ``sw1``, whose values are 10 times larger: neither set reads
    the other's parts."""
    plain = _last_ux(LADRUNO / "truss2d.part-0.ladruno")
    assert sorted(plain) == [1, 2, 3]
    assert sum(plain.values()) == pytest.approx(0.03)

    _truss_set(tmp_path, "sw[1]")
    _truss_set(tmp_path, "sw1")
    for k in range(2):
        _scale_disp(tmp_path / f"sw1.part-{k}.ladruno", 10.0)

    assert _last_ux(tmp_path / f"sw[1].part-{named}.ladruno") == plain
    assert _last_ux(tmp_path / f"sw1.part-{named}.ladruno") == pytest.approx(
        {n: 10.0 * v for n, v in plain.items()})


@pytest.mark.parametrize("stem", ["sw", "sw[1]", "sw[a-b]", "sw[!x]"])
def test_a_bracketed_mpco_set_sums_the_shared_reaction(
    tmp_path: Path, stem: str,
) -> None:
    _mpco_part(tmp_path / f"{stem}.part-0.mpco", _REACTION_PART0, _DISP_PART0)
    _mpco_part(tmp_path / f"{stem}.part-1.mpco", _REACTION_PART1, _DISP_PART1)
    reader = _mpco_multi.MPCOMultiPartitionReader(cast(
        Any, _mpco_multi.discover_partition_files(tmp_path / f"{stem}.part-0.mpco")))
    try:
        ry = _stitched(reader, "reaction_force_y")
    finally:
        reader.close()
    assert sorted(ry) == [1, 2, 3]
    np.testing.assert_allclose(ry[1], [15.0, 30.0])


def test_the_digest_covers_every_part_of_a_bracketed_set(tmp_path: Path) -> None:
    """ADR 0130 A6: the digest is over every part, whatever the name."""
    part0 = _truss_set(tmp_path, "sw[1]")
    before = results_fingerprint(part0)
    assert before == results_fingerprint(LADRUNO / "truss2d.part-0.ladruno")
    _scale_disp(tmp_path / "sw[1].part-1.ladruno", 2.0)
    assert results_fingerprint(part0) != before
