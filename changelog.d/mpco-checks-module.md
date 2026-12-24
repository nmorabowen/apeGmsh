### The MPCO reader's module helpers move to `_mpco_checks.py`

`results/readers/_mpco.py` keeps `MPCOReader`; its warnings, refusals and
stage and step-group helpers now live in `results/readers/_mpco_checks.py`.
A pure move: every name imported from `readers._mpco` still is. The three
public classes (`MPCOGaussDimensionMixed`, `MPCOLineStationSourcesMixed`,
`MPCOStrainNotRecorded`) report the new module in `__module__`.
