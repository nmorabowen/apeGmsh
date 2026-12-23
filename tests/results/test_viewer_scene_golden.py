"""The viewer's O6 golden is what the Python side computes (ADR 0145 D7, O6).

``apeGmshViewer/fixtures/scene.golden.json`` holds deformed node positions,
nodal contour values and the elements of each physical group, computed by
``apeGmsh.results.Results`` (``tests/fixtures/ladruno/make_viewer_scene_golden.py``).
The viewer's own test (``apeGmshViewer/test/contract/golden.test.ts``) holds
what the app draws against that file; this test holds the file against the
Python side, so the reference cannot drift from the code it stands for:

1. the committed file is what ``build()`` gives now (to float round-off);
2. the numbers satisfy the generators' closed forms, restated here from the
   fixtures' docstrings (``scripts/make_viewer_results_fixtures.py``), so a
   reader that returned the wrong column would be told: the golden is not
   only "what the reader said".

Reads committed fixtures only; no OpenSees and no Ladruno fork is needed.
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]
MAKER = REPO / "tests" / "fixtures" / "ladruno" / "make_viewer_scene_golden.py"
GOLDEN = REPO / "apeGmshViewer" / "fixtures" / "scene.golden.json"

#: contour_staged's steps per stage (scripts/make_viewer_results_fixtures.py STAGED_STEPS).
STAGED_STEPS = [3, 2, 4]


def _maker():
    spec = importlib.util.spec_from_file_location("make_viewer_scene_golden", MAKER)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _same(a: Any, b: Any, path: str = "") -> None:
    """Equal structure, numbers within float round-off."""
    if isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), f"{path}: keys {sorted(a)} vs {sorted(b)}"
        for k in a:
            _same(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b), f"{path}: {len(a)} vs {len(b) if isinstance(b, list) else b!r}"
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{path}[{i}]")
    elif isinstance(a, float) or isinstance(b, float):
        assert math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-14), f"{path}: {a!r} vs {b!r}"
    else:
        assert a == b, f"{path}: {a!r} vs {b!r}"


@pytest.fixture(scope="module")
def committed() -> dict[str, Any]:
    return json.loads(GOLDEN.read_text(encoding="utf-8"))


def test_golden_is_reproducible(committed: dict[str, Any]) -> None:
    _same(_maker().build(), committed)


def test_golden_has_no_nan_and_a_few_hundred_numbers_at_least(committed: dict[str, Any]) -> None:
    text = GOLDEN.read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text
    assert 5_000 < len(text) < 100_000


def test_contour_staged_matches_the_generators_closed_form(committed: dict[str, Any]) -> None:
    # s = 0.01 (stage + 1) (k + 1) / T; ux = s z, uy = 0.5 s x, uz = -0.2 s (x + z).
    fx = next(f for f in committed["fixtures"] if f["name"] == "contour_staged")
    assert fx["cases"]
    for c in fx["cases"]:
        s = 0.01 * (c["stage"] + 1) * (c["step"] + 1) / STAGED_STEPS[c["stage"]]
        for i, _node in enumerate(c["nodes"]):
            x, y, z = c["base"][3 * i : 3 * i + 3]
            u = (s * z, 0.5 * s * x, -0.2 * s * (x + z))
            want = [b + c["scale"] * d for b, d in zip((x, y, z), u)]
            assert c["deformed"][3 * i : 3 * i + 3] == pytest.approx(want, rel=1e-9, abs=1e-12)
            comp = ("displacement_x", "displacement_y", "displacement_z").index(c["component"])
            assert c["values"][i] == pytest.approx(u[comp], rel=1e-9, abs=1e-12)
            assert c["magnitude"][i] == pytest.approx(math.sqrt(sum(d * d for d in u)), rel=1e-9, abs=1e-12)


def test_deform_2d_matches_the_generators_closed_form(committed: dict[str, Any]) -> None:
    # s = 0.01 (k + 1); ux = s y, uy = s (0.5 x + 0.25 y); ndm 2, z = 0.
    fx = next(f for f in committed["fixtures"] if f["name"] == "deform_2d")
    assert fx["cases"]
    for c in fx["cases"]:
        s = 0.01 * (c["step"] + 1)
        for i, _node in enumerate(c["nodes"]):
            x, y, z = c["base"][3 * i : 3 * i + 3]
            assert z == 0.0
            u = (s * y, s * (0.5 * x + 0.25 * y), 0.0)
            want = [b + c["scale"] * d for b, d in zip((x, y, z), u)]
            assert c["deformed"][3 * i : 3 * i + 3] == pytest.approx(want, rel=1e-9, abs=1e-12)
            comp = ("displacement_x", "displacement_y", "displacement_z").index(c["component"])
            assert c["values"][i] == pytest.approx(u[comp], rel=1e-9, abs=1e-12)
            assert c["magnitude"][i] == pytest.approx(math.hypot(u[0], u[1]), rel=1e-9, abs=1e-12)


def test_the_reproducibility_check_can_fail(committed: dict[str, Any]) -> None:
    """A golden with one deformed coordinate off is refused by ``_same``."""
    other = json.loads(json.dumps(committed))
    other["fixtures"][0]["cases"][0]["deformed"][0] += 1e-6
    with pytest.raises(AssertionError):
        _same(other, committed)
