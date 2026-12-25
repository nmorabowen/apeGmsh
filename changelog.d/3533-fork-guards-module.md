### The fork-build guards move to their own module

The fork-build tables, guards and deck check lines move from `opensees/_internal/build/stage_emit.py` to `fork_guards.py`; `stage_emit` still exports every public name, so no import changes.
