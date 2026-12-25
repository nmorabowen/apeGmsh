"""Single source of truth for schema versions used in test fixtures.

Tests stamping ``/meta/schema_version`` or ``/meta/opensees_schema_version``
in synthetic h5 fixtures must import from here so the next minor bump
is a one-file edit.  Per ADR 0023's two-version reader window,
``*_PRIOR_MINOR`` is the oldest version the current reader accepts.
"""
OPENSEES_CURRENT     = "2.22.0"  # param-array int/float fidelity ({key}_is_int mask)
OPENSEES_PRIOR_MINOR = "2.21.0"  # SSI-2.E (/opensees/stages/*/update_material_stage)
NEUTRAL_CURRENT      = "2.31.0"  # 2D mortar: additive `thickness` column on contact_payload_dtype
NEUTRAL_PRIOR_MINOR  = "2.30.0"  # 2D contact: master_nps/slave_nps value domain widens to {2,3,4}
