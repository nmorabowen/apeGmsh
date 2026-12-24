"""What an emit checks when the model has AEM blocks (ADR 0146 D2 to D4)."""
from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any


from .aem_file import AEMFile
from .build.errors import BridgeError
from .contact_solver_gate import refuse_symmetric_system

if TYPE_CHECKING:
    from ..aem import Blocks
    from ..emitter.base import Emitter
    from .types import Element

__all__ = ["AEMUnweldedWarning", "begin_aem", "validate_aem_solver"]


class AEMUnweldedWarning(UserWarning):
    """Finite elements touch AEM blocks that nothing joins them to."""


def begin_aem(
    bm: Any, blocks: Blocks, elements: Sequence[Element], emitter: Emitter,
) -> None:
    """Refuse a model that mixes the two methods in one cell, and open the
    model file of this emit."""
    from ..aem import _AEMInterface2D
    from .build.ndf import aem_mesh_nodes
    from .build.pg_expand import expand_spec_to_elements

    cells = blocks.graph.block_cells
    corners = aem_mesh_nodes(blocks)
    for spec in elements:
        if isinstance(spec, _AEMInterface2D):
            continue
        fan = expand_spec_to_elements(bm.fem, spec)
        both, touches = [], False
        for eid, nodes in fan:
            if eid in cells:
                both.append(int(eid))
            touches = touches or not corners.isdisjoint(int(n) for n in nodes)
        if both:
            raise BridgeError(
                f"{type(spec).__name__}(pg={getattr(spec, 'pg', None)!r}) covers {len(both)} "
                f"cell(s) that are already AEM blocks, for example {both[0]}; a cell is a block "
                "or a finite element, not both")
        if touches and not emitter.caps.archival:
            warnings.warn(
                f"{type(spec).__name__}(pg={getattr(spec, 'pg', None)!r}) touches AEM blocks, "
                "but nothing joins them: the weld is a later slice of ADR 0146. Tie its nodes to "
                "block nodes yourself, or they part freely", AEMUnweldedWarning, stacklevel=4)
    if getattr(emitter, "_aem_file", None) is None:
        setattr(emitter, "_aem_file", AEMFile.of(blocks, bm.fem))


def validate_aem_solver(
    blocks: Blocks, *, enforce: bool, staged: bool, flat_systems: Sequence[Any],
    flat_integrators: Sequence[Any], stages: Sequence[Any],
    is_explicit: Any,
) -> None:
    """A cracked face that slides under pressure has a non-symmetric stiffness.

    An explicit step solves the mass alone, so any system will do there.
    """
    from ..aem import Concrete

    if not any(isinstance(m, Concrete) for m in blocks.materials.values()):
        return
    if not staged and flat_integrators and is_explicit(flat_integrators[-1]):
        return

    def why(token: str, where: str, detail: str) -> str:
        return (f"AEM blocks {blocks.name!r} with system {token} ({where}): {detail} A cracked "
                "face that slides under pressure has an unsymmetric stiffness, so the solve "
                "would use half of it and report no error.")

    refuse_symmetric_system(
        why, enforce=enforce, staged=staged, partitioned=False, flat_systems=flat_systems,
        stage_systems=[(repr(s.name), s.system) for s in stages
                       if not is_explicit(getattr(s, "integrator", None))])
