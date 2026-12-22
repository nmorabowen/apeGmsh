"""Applied Element Method models: a mesh to a graph of rigid blocks (ADR 0146).

>>> from apeGmsh.mesh.aem import AEMRegion, build_block_graph
>>> graph = build_block_graph(
...     fem, [AEMRegion("Wall", material="concrete", density=2400.0, thickness=0.2)],
...     supports={"Base": (1, 1, 1)})
>>> graph.quality().max_angle_deg

This is the 2D mesher (``tri3`` and ``quad4``). Writing the deck and the
``.aem.h5`` file from the graph is a later slice of ADR 0146.
"""
from __future__ import annotations

from ._graph import AEMMeshWarning, BlockGraph, GraphQuality
from ._mesher2d import AEMBar, AEMRegion, build_block_graph

__all__ = [
    "AEMBar", "AEMMeshWarning", "AEMRegion", "BlockGraph", "GraphQuality",
    "build_block_graph",
]
