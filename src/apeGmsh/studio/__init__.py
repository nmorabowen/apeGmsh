"""Agent + script habitat (ADR 0095 S1–S2).

Standalone sidecar — same administrative shape as :mod:`apeGmsh.hpc`
and :mod:`apeGmsh.assess`. Not a session composite and not re-exported
from ``apeGmsh.__init__``.

Public door::

    python -m apeGmsh.studio script.py
    python -m apeGmsh.studio script.py --phase mesh
    python -m apeGmsh.studio --status
    python -m apeGmsh.studio --assess model.h5 --json
    python -m apeGmsh.studio --pin --model-h5 model.h5 --results run.h5
    python -m apeGmsh.studio --emit-report
    python -m apeGmsh.studio --emit-report --format html
    python -m apeGmsh.studio --emit-report --format canvas
    python -m apeGmsh.studio.mcp
    python -m apeGmsh.studio.lookup SYMBOL
    python -m apeGmsh.studio.profile
    python -m apeGmsh.studio.profile --promote

``run_until(phase=)`` is a real gate: ``model`` stops before
``generate()``, ``mesh`` before ``apeSees`` / ``Results``. A successful
stop writes ``.apegmsh/names.json`` and appends ``.apegmsh/runs.jsonl``.
The names-first :class:`SelectionEnvelope` types (``.apegmsh/selection.json``)
stay so a test or skill can project / read an envelope; the Qt host that
wrote one from picks left in V5 (2026-12-16), with its ``highlight`` /
``get_selection`` / ``promote_selection`` verbs and ``--animate``.
"""

from ._envelope import (
    ENVELOPE_SCHEMA,
    NameRecord,
    PickEvidence,
    SelectionEnvelope,
    dumps,
    loads,
    project,
    project_state,
    read_envelope,
    write_envelope,
)
from ._ledger import last_run, read_runs
from ._paths import (
    DEFAULT_ENVELOPE_REL,
    DEFAULT_LEDGER_REL,
    DEFAULT_NAMES_REL,
    DEFAULT_VISORS_REL,
    envelope_path,
    ledger_path,
    names_path,
    resolve_root,
    visors_path,
)
from ._contract import CONTRACT_VERSION, ContractError, validate as validate_contract
from ._replay import PHASES, ReplayResult, ReplayRunner, StopAtPhase, allowed_phases
from ._status import brief_status, collect_status, format_status

__all__ = [
    "CONTRACT_VERSION",
    "ContractError",
    "DEFAULT_ENVELOPE_REL",
    "DEFAULT_LEDGER_REL",
    "DEFAULT_NAMES_REL",
    "DEFAULT_VISORS_REL",
    "ENVELOPE_SCHEMA",
    "PHASES",
    "NameRecord",
    "PickEvidence",
    "ReplayResult",
    "ReplayRunner",
    "SelectionEnvelope",
    "StopAtPhase",
    "allowed_phases",
    "brief_status",
    "collect_status",
    "dumps",
    "envelope_path",
    "format_status",
    "last_run",
    "ledger_path",
    "loads",
    "names_path",
    "project",
    "project_state",
    "read_envelope",
    "read_runs",
    "resolve_root",
    "validate_contract",
    "visors_path",
    "write_envelope",
]
