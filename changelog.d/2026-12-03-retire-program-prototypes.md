### Program: the expired panel prototypes folder is deleted

`internal_docs/program/prototypes/` expired on 2026-11-30, and its retirement-ledger row then failed `lock-tests` on every PR. The maintainer chose deletion over a new date on 2026-12-03. The folder's last two scripts, `closures.py` (S3) and `prstats2.py` (T's weekly KPIs), were never turned into production code; they stay in git history. The ledger row goes with the folder, and PROGRAM.md §11 and the `prog-auditor` role no longer point at it.
