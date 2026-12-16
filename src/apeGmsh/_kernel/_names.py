"""The name rule of ADR 0130 A2, shared by the ``.user.h5`` tables and the
building registration (ADR 0143 Amendment 1).

Stdlib only: a leaf every package may import. ``opensees._internal.
_combination_rules`` re-exports :func:`name_problem` for its callers.
"""
from __future__ import annotations

import unicodedata
from typing import Any, Optional

__all__ = ["name_problem"]


def name_problem(name: Any) -> Optional[str]:
    """Why ``name`` breaks the name rule of A2, or ``None`` when it holds.

    A name is non-empty NFC UTF-8 with no control character and no leading or
    trailing whitespace. A lone surrogate has no UTF-8 form, so it is refused.
    """
    if not isinstance(name, str):
        return f"not a string: {name!r}"
    if not name:
        return "empty"
    try:
        name.encode("utf-8")
    except UnicodeEncodeError:
        return "not valid UTF-8"
    if not unicodedata.is_normalized("NFC", name):
        return "not NFC"
    if any(unicodedata.category(c) == "Cc" for c in name):
        return "has a control character"
    if name != name.strip():
        return "has leading or trailing whitespace"
    return None
