"""Adapters from ``results.error`` (ADR 0136 D3) to the R1 estimator contract.

The driver takes any callable ``estimate(product, fem, k) -> eta`` (R1).
``results.error.zz(step)`` and ``results.error.indicator(field, kind=...)``
keep their D3 signatures (owner ruling O14, 2026-12-04); :func:`zz` and
:func:`indicator` wrap each into an R1 callable that reads the product's
``error`` composite. A product without one (``run`` did not return a
``Results``, or ADR 0136 S1 is not in this build) is refused by name.
"""
from __future__ import annotations

from typing import Any, Callable

from ._invariants import AdaptRefused

__all__ = ["Estimator", "indicator", "zz"]

#: The R1 contract: ``(product, fem, k) -> eta``, one value per broker element.
Estimator = Callable[[Any, Any, int], Any]


def _error_of(product: Any, adapter: str) -> Any:
    try:
        return product.error
    except AttributeError:
        raise AdaptRefused(
            "no-estimator",
            f"apeGmsh.adapt.{adapter}: the product of run() is a "
            f"{type(product).__name__} with no `error` composite. "
            f"results.error (ADR 0136 S1) is not in this build, or run() "
            f"did not return a Results; pass an estimate(product, fem, k) "
            f"of your own") from None


def zz(step: Any) -> Estimator:
    """The R1 callable for ``product.error.zz(step)`` (ADR 0136 D3)."""

    def estimate(product: Any, fem: Any, k: int) -> Any:
        return _error_of(product, "zz").zz(step)

    estimate.__qualname__ = estimate.__name__ = f"zz({step!r})"
    return estimate


def indicator(field: Any, *, kind: str) -> Estimator:
    """The R1 callable for ``product.error.indicator(field, kind=kind)``."""

    def estimate(product: Any, fem: Any, k: int) -> Any:
        return _error_of(product, "indicator").indicator(field, kind=kind)

    estimate.__qualname__ = estimate.__name__ = f"indicator({field!r}, kind={kind!r})"
    return estimate
