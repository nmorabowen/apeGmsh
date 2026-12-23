"""Tests — ADR 0080 B7: the handoff snippet.

The handoff gate is that the fiber snippet's deck is byte-identical to
the document's own ``to_section`` handoff: a snippet that drifts from
the bridge is worse than no snippet. (The B7 catalog picker left with
the Qt section builder in V5.)
"""
from __future__ import annotations

import pytest

from apeGmsh.sections import SectionDocument, handoff_snippet


# ─────────────────────────────────────────────────────────────────────
# handoff snippet
# ─────────────────────────────────────────────────────────────────────

def _rc_fiber_doc() -> SectionDocument:
    doc = SectionDocument.new(name="col40x40", kind="fiber")
    doc.set_material("conc", uniaxial=("ElasticMaterial", {"E": 25e3}))
    doc.set_material("steel", uniaxial=("ElasticMaterial", {"E": 200e3}))
    doc.add_template(
        "rc_rect_column", materials={"concrete": "conc", "bars": "steel"},
        b=400.0, h=400.0, cover=50.0, bars_x=3, bars_y=3, bar_area=510.0,
    )
    doc.set_GJ(1.0e12)
    return doc


def _plate_doc(*, bars: bool = False) -> SectionDocument:
    doc = SectionDocument.new(name="plate")
    doc.set_material(
        "steel", E=200e3, nu=0.3,
        uniaxial=("ElasticMaterial", {"E": 200e3}),
    )
    doc.add_shape("rect_face", id="plate", material="steel", b=4.0, h=2.0)
    doc.set_mesh(lc=0.5)
    if bars:
        doc.add_bar(material="steel", x=1.0, y=0.5, area=0.01)
    return doc


@pytest.mark.parametrize(
    "doc", [_rc_fiber_doc(), _plate_doc(), _plate_doc(bars=True)],
    ids=["fiber", "continuum", "continuum-bars"],
)
def test_every_snippet_compiles(doc):
    compile(handoff_snippet(doc), "<handoff>", "exec")


def test_fiber_snippet_deck_equals_the_document_handoff(tmp_path):
    """The gate: exec the snippet on one bridge, call ``to_section`` on
    another, and the emitted decks must match byte for byte."""
    from typing import cast

    from apeGmsh.opensees import apeSees

    from tests.opensees.fixtures.fem_stub import make_two_node_beam

    doc = _rc_fiber_doc()

    def deck_via(factory, tag):
        ops = apeSees(cast("object", make_two_node_beam()))  # type: ignore[arg-type]
        ops.model(ndm=3, ndf=6)
        sec = factory(ops)
        transf = ops.geomTransf.Linear(vecxz=(1.0, 0.0, 0.0))
        integ = ops.beamIntegration.Lobatto(section=sec, n_ip=3)
        ops.element.forceBeamColumn(
            pg="Cols", transf=transf, integration=integ,
        )
        path = tmp_path / f"{tag}.tcl"
        ops.tcl(str(path))
        return path.read_text(encoding="utf-8")

    def via_snippet(ops):
        ns: dict = {"ops": ops}
        exec(compile(handoff_snippet(doc), "<handoff>", "exec"), ns)
        return ns["col40x40"]

    assert deck_via(via_snippet, "snippet") == deck_via(
        lambda ops: doc.to_section(ops), "doc",
    )


def test_fiber_snippet_carries_template_provenance():
    text = handoff_snippet(_rc_fiber_doc())
    assert "expanded from template rc_rect_column(" in text
    assert "ops.uniaxialMaterial.ElasticMaterial(" in text
    assert "ops.section.Fiber(" in text
    # a snippet, not a module: no def, no import of apeGmsh.sections
    assert "def build_section" not in text


def test_continuum_snippet_reopens_the_document_by_path():
    """Numbers are never hand-copied out of the GUI — the continuum
    handoff re-opens the document and lowers it late."""
    text = handoff_snippet(_plate_doc(), path="C:/models/plate.section.json")
    assert 'SectionDocument.open("C:/models/plate.section.json")' in text
    assert "ops.section.ComputedSection(" in text
    assert "analysis=doc.build()" in text


def test_continuum_snippet_without_a_path_uses_a_placeholder():
    text = handoff_snippet(_plate_doc())
    assert 'SectionDocument.open("plate.section.json")' in text


def test_continuum_with_bars_prefers_the_fiber_lowering():
    """A bars overlay only exists through ``to_section`` (ADR 0080 B3);
    the elastic ``ComputedSection`` would silently drop it, so the
    snippet leads with the right call and demotes the other to a
    comment."""
    text = handoff_snippet(_plate_doc(bars=True))
    assert "doc.to_section(ops" in text
    assert "1 bars entry" in text
    for line in text.splitlines():
        if "ComputedSection(" in line:
            assert line.lstrip().startswith("#")


def test_snippet_variable_is_a_valid_identifier():
    doc = SectionDocument.new(name="600 mm girder", kind="fiber")
    doc.set_material("m", uniaxial=("ElasticMaterial", {"E": 1.0}))
    doc.add_point(material="m", y=1.0, z=0.0, area=1.0)
    text = handoff_snippet(doc)
    compile(text, "<handoff>", "exec")
    assert "s_600_mm_girder = ops.section.Fiber(" in text
