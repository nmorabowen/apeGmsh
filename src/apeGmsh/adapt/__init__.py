"""Adaptive mesh convergence, Level A (ADR 0136 D1, D6).

:func:`converge` reruns a user's ``build(g, size_field)`` on a **fresh**
``apeGmsh`` session per iteration, calls ``run(fem, k)``, estimates the
per-element error, stops on a predicate or at ``max_iter``, and builds the
next size field. No session is remeshed (INV-1), and each iteration is a row
of ``<study>.variants.json`` beside its model archive (D6).

The estimator is any callable ``estimate(product, fem, k) -> eta`` (R1).
:func:`zz` and :func:`indicator` wrap ``results.error`` (ADR 0136 D3) into
that contract. The product of ``run`` is opaque (R2); a run that fails
returns :class:`RunFailed`.
"""
from __future__ import annotations

from ._driver import (
    AdaptBudgetWarning,
    AdaptMeasuredBudgetWarning,
    AdaptError,
    AdaptRefused,
    Iteration,
    MeshAdaptHook,
    RunFailed,
    Study,
    converge,
)
from ._estimators import indicator, zz
from ._invariants import Declaration, DeclarationCensus, InvariantBroken

__all__ = [
    "AdaptBudgetWarning",
    "AdaptMeasuredBudgetWarning",
    "AdaptError",
    "AdaptRefused",
    "Declaration",
    "DeclarationCensus",
    "InvariantBroken",
    "Iteration",
    "MeshAdaptHook",
    "RunFailed",
    "Study",
    "converge",
    "indicator",
    "zz",
]
