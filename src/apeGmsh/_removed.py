"""Removed methods that, for one release, say what replaces them (V5 ruling 5).

``__getattr__ = removed_attributes("g.model", {"render": "..."})`` in a class
body: a name in the table raises ``AttributeError`` naming its replacement,
and every other missing name raises the plain ``AttributeError``. The hook
runs only for names the class does not have, so nothing that exists changes,
and ``hasattr`` stays ``False`` for a removed name. The hook is marked so the
skill's static resolver (``tests/_doc_resolver.py``) still proves the removed
names absent (``skills/apegmsh/scripts/removed_symbols.json``).
"""
from __future__ import annotations

from typing import Any, Callable


def removed_attributes(owner: str, table: dict[str, str]) -> Callable[[Any, str], Any]:
    """A ``__getattr__`` that names the replacement of each removed attribute."""

    def __getattr__(self: Any, name: str) -> Any:
        use = table.get(name)
        if use is None:
            # Python also lands here when a property's getter raises
            # AttributeError (Results.eigenvalue on a non-mode stage):
            # run the descriptor again so its own message reaches the caller.
            for klass in type(self).__mro__:
                if name in vars(klass) and hasattr(vars(klass)[name], "__get__"):
                    return vars(klass)[name].__get__(self, type(self))
            raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")
        raise AttributeError(f"{owner}.{name} was removed (apeGmshViewer is the only viewer): {use}")

    __getattr__.apegmsh_removed_only = True  # type: ignore[attr-defined]
    return __getattr__
