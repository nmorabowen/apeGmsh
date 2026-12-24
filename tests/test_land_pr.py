"""scripts/land_pr.py replays: the lost-work PRs are refused or flagged, a clean PR lands.

The recordings are what `gh pr view --json ...`, `gh api .../pulls/N/files`,
`gh api .../compare` and `git ls-remote` returned for the real PRs, trimmed
to the fields the script reads. Nothing here needs `gh` or a network: both
seams are replaced by `Replay`, which fails on any call that was not
recorded.

- #858 and #1057 merged into a stacked base (#858 reached main 62 days later,
  in #1169): refused at check 1.
- #1097's SHAs (merged head `4b8fdfdb`, squash `740107cc`, the commit that
  stayed on its branch, `a7237433`) exercise the post-merge race path: a
  branch tip that is not the merged head is flagged. (As it happened, #1097
  was pushed to after its landing; that is the nightly orphan detector's
  job, #1230, not this script's.)
- #1218 (A1.2): every check passes, the merge runs, compare reads `behind`.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "land_pr.py"


def _load():
    spec = importlib.util.spec_from_file_location("land_pr", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


land_pr = _load()


@pytest.fixture(autouse=True)
def _as_mains_copy(monkeypatch):
    """Run `main` in-process as if it were origin/main's copy (no re-exec); the
    ruling-2 tests at the bottom drop this to exercise the hop itself."""
    monkeypatch.setenv(land_pr.MAIN_COPY_ENV, os.path.abspath(land_pr.__file__))


class Replay:
    """Recorded responses keyed by the joined argv; refuses an unrecorded call."""

    def __init__(self, responses: dict[str, str]) -> None:
        self.responses = responses
        self.calls: list[str] = []

    def __call__(self, args: list[str]) -> str:
        key = " ".join(args)
        self.calls.append(key)
        if key not in self.responses:
            raise AssertionError(f"unrecorded call: {key}")
        return self.responses[key]


#: The Actions run every `_rollup` check belongs to (check 11 reads its job log), and when it started.
RUN_ID = "38000000001"
STARTED = "2026-10-13T10:00:00Z"


JOB_IDS = {name: 9000 + i for i, name in enumerate((*land_pr.REQUIRED_CHECKS, "qt-window-tests", "build", "app-tests", "app-capture"))}


def _job(name, run=RUN_ID):
    return f"https://github.com/nmorabowen/apeGmsh/actions/runs/{run}/job/{JOB_IDS[name]}"


def _rollup(names=land_pr.REQUIRED_CHECKS, **overrides):
    runs = [{"__typename": "CheckRun", "name": n, "status": "COMPLETED", "conclusion": "SUCCESS",
             "startedAt": STARTED, "detailsUrl": _job(n)} for n in names]
    return [dict(run, **overrides.get(run["name"], {})) for run in runs]


def _context(name, state):
    return {"__typename": "StatusContext", "context": name, "state": state}


# gh pr view <n> --json ..., as each PR stood before its merge.
PR_858 = {
    "state": "OPEN", "isDraft": False,
    "baseRefName": "claude/apegmsh-facet-extractor-bug-e37f5c",
    "headRefName": "claude/apegmsh-2d-finite-strain",
    "headRefOid": "7c05d2a8b927815c825b70448abb2de2b97e24cb",
    "mergeable": "MERGEABLE", "statusCheckRollup": [],
}
PR_1057 = {
    "state": "OPEN", "isDraft": False,
    "baseRefName": "claude/adr-0098-derived-contour",
    "headRefName": "claude/adr-0098-shell-thickness",
    "headRefOid": "04de26dd42da83756d1f015d0e6b83e6aaeef42d",
    "mergeable": "MERGEABLE", "statusCheckRollup": [],
}
PR_1097 = {
    "state": "OPEN", "isDraft": False, "baseRefName": "main",
    "headRefName": "claude/ladruno-sanisand-integrator-guide-adb316",
    "headRefOid": "4b8fdfdb7121405e0d6523669196d508a32026d3",
    "mergeable": "MERGEABLE", "statusCheckRollup": _rollup(),
}
FILES_1097 = ["src/apeGmsh/opensees/_internal/ns/nd.py", "src/apeGmsh/studio/_api_index.json"]
SQUASH_1097 = "740107cc2cb361f93b581b64bc405cd1f7d3945f"
ORPHAN_1097 = "a7237433ab270c4280735f29242e4a8d5b00554b"
PR_1218 = {
    "state": "OPEN", "isDraft": False, "baseRefName": "main",
    "headRefName": "guppi/vibrant-meitner-w7x8bs-a1-apiindex",
    "headRefOid": "704e2bed841c1866e54ddc193d31f1c1320a5295",
    "mergeable": "MERGEABLE",
    "statusCheckRollup": _rollup(names=(*land_pr.REQUIRED_CHECKS, "qt-window-tests", "build")),
}
FILES_1218 = [
    "CHANGELOG.md", "src/apeGmsh/studio/_api_index.json",
    "src/apeGmsh/studio/_index_build.py", "tests/studio/test_lookup.py",
]
SQUASH_1218 = "21de232c633892deb7d5e38da3fbd3af207c7617"
COMPARE = "api repos/{owner}/{repo}/compare/main..."  # the post-merge proof, not check 11
MAIN_COMMITS_CALL = f"api {land_pr.MAIN_COMMITS} --jq {land_pr.MAIN_COMMITS_JQ}"
MAIN_RUNS_CALL = f"api {land_pr.MAIN_RUNS} --jq {land_pr.MAIN_RUNS_JQ}"
MAIN_TIP = "6f66fd2383255cc7d19daed275ce7665e0b2853a"
FRESH_BASE = "f" * 40
LABELS = [{"name": "program"}, {"name": "slice"}, {"name": "semantic"}]
FREEZE_STUDIO = [*LABELS, {"name": "freeze:src/apeGmsh/studio/*"}]


def _files_call(number):
    """The one files listing checks 5, 7 and 8 read (#1775, #1686)."""
    return f"api repos/{{owner}}/{{repo}}/pulls/{number}/files --paginate --jq {land_pr.FILES_JQ}"


def _row(path, status="modified", previous=None, patch="@@ -1 +1 @@\n-a\n+b"):
    """One `gh api .../pulls/N/files --jq FILES_JQ` line: [filename, status, previous, changes, patch]."""
    changes = 0 if patch is None else sum(ln[:1] in "+-" for ln in patch.splitlines() if not ln.startswith("@@"))
    return json.dumps([path, status, previous, changes, patch])


def _run_row(run_id, sha, status="completed", conclusion="success", attempt=1):
    """One row of `gh api MAIN_RUNS --jq MAIN_RUNS_JQ`: main's Tests push runs, newest first."""
    return {"id": run_id, "head_sha": sha, "status": status, "conclusion": conclusion, "run_attempt": attempt}


#: By default main's head is MAIN_TIP and its Tests run there is completed and green.
MAIN_GREEN = [_run_row(38373760364, MAIN_TIP)]


def _jobs_call(run_id):
    return f"api {land_pr.MAIN_JOBS.format(run=run_id)} --jq {land_pr.MAIN_JOBS_JQ}"


def _job_rows(status="completed", conclusion="success", **overrides):
    """`gh api MAIN_JOBS --jq MAIN_JOBS_JQ` for one run: the five required jobs plus a
    non-required one, each `status`/`conclusion` unless overridden by name."""
    jobs = [{"name": n, "status": status, "conclusion": conclusion} for n in (*land_pr.REQUIRED_CHECKS, "qt-window-tests")]
    jobs = [dict(job, **overrides.get(job["name"], {})) for job in jobs]
    return {"total": len(jobs), "jobs": jobs}


def _jobs_for(run):
    """By default a run's jobs mirror its row: in progress, or completed with its conclusion."""
    return _job_rows(run["status"], run["conclusion"])


def _ancestry_call(tip, base):
    """Check 10's question: does the checks' base contain main's head (ahead or identical)?"""
    return f"api repos/{{owner}}/{{repo}}/compare/{tip}...{base} --jq .status"


def _group_call(g, h):
    """The group rule's read of G..H (#2919): `compare/G...H`, by SHA."""
    return f"api repos/{{owner}}/{{repo}}/compare/{g}...{h} --jq {land_pr.GROUP_JQ}"


def _group_listing(commits, files, *, status="ahead", ahead=None, behind=0):
    """One `compare/G...H --jq GROUP_JQ` response: G..H's commits oldest first, and its files
    as [filename, previous_filename] (a bare name is an unrenamed file)."""
    pairs = [list(f) if isinstance(f, tuple) else [f, None] for f in files]
    return json.dumps({"status": status, "ahead": len(commits) if ahead is None else ahead, "behind": behind,
                       "commits": list(commits), "files": pairs})


def _checkout(head, base=FRESH_BASE):
    """The job-log line actions/checkout prints for a pull_request run (check 11 reads it)."""
    return f"2026-10-13T10:00:05.0000000Z HEAD is now at 54b621b Merge {head} into {base}\n"


def _log_call(job_url):
    return f"api repos/{{owner}}/{{repo}}/actions/jobs/{job_url.rsplit('/', 1)[1]}/logs"


def _behind_call(base=FRESH_BASE):
    return f"api repos/{{owner}}/{{repo}}/compare/{base}...main --jq {land_pr.BEHIND_JQ}"


def _recording(number, pr, squash, files=FILES_1218, *, compare="behind", tip="", labels=LABELS, local=None,
               porcelain="", rows=None, issues=None, shows=None, cards=None, main=MAIN_GREEN, main_order=(MAIN_TIP,),
               logs=None, behind=(0, None), jobs=None):
    pr = {"labels": [], "body": "", "closingIssuesReferences": [], **pr}
    head = pr["headRefOid"]
    if rows is None:
        rows = [_row(f) for f in files]
    gh = Replay({
        f"pr view {number} --json {land_pr.PR_FIELDS}": json.dumps(pr),
        "label list --limit 200 --json name": json.dumps(labels),
        _files_call(number): "".join(r + "\n" for r in rows),
        **{
            f"issue view {n} --json labels": json.dumps({"labels": [{"name": lab} for lab in names]})
            for n, names in (issues or {}).items()
        },
        **{f"issue view {n} --json body,comments": json.dumps(card) for n, card in (cards or {}).items()},
        f"pr merge {number} --squash --match-head-commit {head}": "",
        f"pr view {number} --json mergeCommit": json.dumps({"mergeCommit": {"oid": squash}}),
        f"api repos/{{owner}}/{{repo}}/compare/main...{squash} --jq .status": compare + "\n",
        MAIN_COMMITS_CALL: json.dumps(list(main_order)),
        MAIN_RUNS_CALL: json.dumps(main),
        **{_jobs_call(run["id"]): json.dumps((jobs or {}).get(run["id"]) or _jobs_for(run)) for run in main},
        **{
            _log_call(run["detailsUrl"]): _checkout(head)
            for run in pr["statusCheckRollup"] if "/actions/runs/" in (run.get("detailsUrl") or "")
        },
        **(logs or {}),
        _behind_call(): json.dumps(list(behind)),
    })
    git = Replay({
        "rev-parse HEAD": (local or head) + "\n",
        "status --porcelain": porcelain,
        f"ls-remote origin refs/heads/{pr['headRefName']}": tip,
        **_test_shows(rows, head),  # check 12 (#3023) reads each changed test; unmarked by default
        **{f"show {head}:{path}": text for path, text in (shows or {}).items()},
    })
    return gh, git


def _test_shows(rows, head):
    """An unmarked body for every `tests/**.py` name check 12 reads: at the head, or on
    origin/main for a deleted file or the old name of a rename."""
    shows = {}
    for row in rows:
        path, status, previous = json.loads(row)[:3]
        for name in (path, previous):
            if name and name.startswith("tests/") and name.endswith(".py"):
                rev = head if name == path and status != "removed" else "origin/main"
                shows[f"show {rev}:{name}"] = "def test_stock():\n    pass\n"
    return shows


def _run(number, gh, git, **kw):
    return land_pr.land(number, gh, git, sleep=lambda _s: None, **kw)


def _merged(gh: Replay) -> bool:
    return any(call.startswith("pr merge") for call in gh.calls)


@pytest.mark.parametrize("number, pr", [(858, PR_858), (1057, PR_1057)])
def test_stacked_base_is_refused_at_check_1(number, pr):
    gh, git = _recording(number, pr, "unused")
    with pytest.raises(land_pr.LandError, match=r"check 1: .*not main.*#858"):
        _run(number, gh, git)
    assert not _merged(gh)
    assert git.calls == [], "check 1 refuses before anything local is read"


def test_push_racing_the_merge_is_flagged_1097_shas():
    tip = f"{ORPHAN_1097}\trefs/heads/{PR_1097['headRefName']}\n"
    gh, git = _recording(1097, PR_1097, SQUASH_1097, FILES_1097, tip=tip)
    with pytest.raises(land_pr.LandError, match=rf"now reads {ORPHAN_1097[:12]}.*raced the merge"):
        _run(1097, gh, git)
    assert _merged(gh), "the race is caught after a real merge"


def test_clean_landing_1218(capsys):
    gh, git = _recording(1218, PR_1218, SQUASH_1218)
    assert _run(1218, gh, git) == 0
    merge = f"pr merge 1218 --squash --match-head-commit {PR_1218['headRefOid']}"
    assert merge in gh.calls, "the merge pins the head the checks saw"
    assert not any("--auto" in c or "--delete-branch" in c for c in gh.calls)
    assert gh.calls.index(merge) > gh.calls.index(_files_call(1218))
    out = capsys.readouterr().out
    assert f"landed #1218 as {SQUASH_1218[:12]}" in out
    assert f"{PR_1218['headRefName']} is gone" in out


def test_dry_run_checks_and_never_merges(capsys):
    gh, git = _recording(1218, PR_1218, SQUASH_1218)
    assert _run(1218, gh, git, dry_run=True) == 0
    assert not _merged(gh)
    assert "dry-run" in capsys.readouterr().out


def test_check_5_reads_the_diff_not_the_100_file_view():
    """`gh pr view --json files` stops at 100 entries; the frozen file is the 101st."""
    view = {**PR_1218, "files": [{"path": f"src/apeGmsh/opensees/f{i}.py"} for i in range(100)]}
    files = [f["path"] for f in view["files"]] + ["src/apeGmsh/studio/_api_index.json"]
    gh, git = _recording(1218, view, SQUASH_1218, files, labels=FREEZE_STUDIO)
    with pytest.raises(land_pr.LandError, match=r"check 5: .*_api_index\.json.*freeze:"):
        _run(1218, gh, git)
    assert not _merged(gh)


def test_a_failed_run_before_a_green_rerun_refuses():
    """The rollup keeps every run of a name; a later SUCCESS does not hide a FAILURE."""
    history = [*_rollup(names=("suite",), suite={"conclusion": "FAILURE"}), *PR_1218["statusCheckRollup"]]
    gh, git = _recording(1218, {**PR_1218, "statusCheckRollup": history}, SQUASH_1218)
    with pytest.raises(land_pr.LandError, match=r"check 6: .*'suite' is FAILURE"):
        _run(1218, gh, git)
    assert not _merged(gh)


def test_status_context_success_is_green():
    """Check 6 reads a StatusContext's state. The PR touches no tests/, so check 11, which
    needs an Actions job for every required check, does not apply."""
    rollup = [_context("lock-tests", "SUCCESS"), *_rollup(names=land_pr.REQUIRED_CHECKS[1:])]
    gh, git = _recording(1218, {**PR_1218, "statusCheckRollup": rollup}, SQUASH_1218, FILES_1097)
    assert _run(1218, gh, git) == 0
    assert _merged(gh)


# Each refusal: (overrides to the #1218 recording, the message it must carry).
REFUSALS = {
    "2-draft": (dict(pr={"isDraft": True}), r"check 2: .*draft"),
    "2-merged": (dict(pr={"state": "MERGED"}), r"check 2: .*already merged.*#335"),
    "3-local-head": (dict(local="0" * 40), r"check 3: .*#555"),
    "4-dirty-tree": (dict(porcelain=" M src/x.py\n"), r"check 4"),
    "5-freeze-label": (dict(labels=FREEZE_STUDIO), r"check 5: .*_api_index\.json.*freeze:"),
    "6-conflicting": (dict(pr={"mergeable": "CONFLICTING"}), r"check 6: .*CONFLICTING, not MERGEABLE"),
    "6-unknown": (dict(pr={"mergeable": "UNKNOWN"}), r"check 6: .*UNKNOWN, not MERGEABLE"),
    "6-pending": (dict(pr={"statusCheckRollup": _rollup(suite={"status": "IN_PROGRESS", "conclusion": None})}), r"check 6: .*'suite' is IN_PROGRESS"),
    "6-failed": (dict(pr={"statusCheckRollup": _rollup(**{"live-stock": {"conclusion": "FAILURE"}})}), r"check 6: .*'live-stock' is FAILURE"),
    "6-missing": (dict(pr={"statusCheckRollup": _rollup(names=land_pr.REQUIRED_CHECKS[:-1])}), r"check 6: .*'live-stock' has not reported"),
    "6-status-context-pending": (
        dict(pr={"statusCheckRollup": [_context("lock-tests", "PENDING"), *_rollup(names=land_pr.REQUIRED_CHECKS[1:])]}),
        r"check 6: .*'lock-tests' is PENDING",
    ),
}


@pytest.mark.parametrize("case", sorted(REFUSALS))
def test_each_check_refuses(case):
    overrides, message = REFUSALS[case]
    overrides = dict(overrides)
    pr = {**PR_1218, **overrides.pop("pr", {})}
    gh, git = _recording(1218, pr, SQUASH_1218, **overrides)
    with pytest.raises(land_pr.LandError, match=message):
        _run(1218, gh, git)
    assert not _merged(gh)


def test_diverged_compare_fails_after_merge():
    gh, git = _recording(1218, PR_1218, SQUASH_1218, compare="diverged")
    with pytest.raises(land_pr.LandError, match=r"diverged.*#858"):
        _run(1218, gh, git)


def test_compare_retry_is_bounded():
    gh, git = _recording(1218, PR_1218, SQUASH_1218, compare="ahead")
    with pytest.raises(land_pr.LandError, match=rf"after {land_pr.COMPARE_TRIES} tries"):
        _run(1218, gh, git)
    assert sum(c.startswith(COMPARE) for c in gh.calls) == land_pr.COMPARE_TRIES


def test_main_reports_refusal_on_stderr(monkeypatch, capsys):
    gh, git = _recording(858, PR_858, "unused")
    monkeypatch.setattr(land_pr, "run_gh", gh)
    monkeypatch.setattr(land_pr, "run_git", git)
    assert land_pr.main(["858"]) == 1
    assert "land_pr: check 1" in capsys.readouterr().err


# --- #1682: post-merge reads are retried; --verify-only; MERGED BUT UNVERIFIED -------------------


class Flaky(Replay):
    """Fails the first `fail` calls whose key starts with `prefix`, then replays."""

    def __init__(self, responses, prefix, fail):
        super().__init__(responses)
        self.prefix, self.fail, self.failed = prefix, fail, 0

    def __call__(self, args):
        key = " ".join(args)
        if key.startswith(self.prefix) and self.failed < self.fail:
            self.failed += 1
            self.calls.append(key)
            raise land_pr.subprocess.CalledProcessError(1, ["gh", *args])
        return super().__call__(args)


def _flaky(prefix, fail):
    gh, git = _recording(1218, PR_1218, SQUASH_1218)
    return Flaky(gh.responses, prefix, fail), git


def test_first_post_merge_read_fails_then_proof_completes(capsys):
    gh, git = _flaky("pr view 1218 --json mergeCommit", 1)
    sleeps: list[float] = []
    assert land_pr.land(1218, gh, git, sleep=sleeps.append) == 0
    assert gh.calls.count("pr view 1218 --json mergeCommit") == 2
    assert sleeps == [land_pr.READ_WAIT_S]
    assert f"landed #1218 as {SQUASH_1218[:12]}" in capsys.readouterr().out


def test_compare_read_is_retried():
    gh, git = _flaky(COMPARE, 2)
    assert _run(1218, gh, git) == 0
    assert gh.failed == 2


def test_ls_remote_read_is_retried():
    gh, git0 = _recording(1218, PR_1218, SQUASH_1218)
    git = Flaky(git0.responses, "ls-remote", 1)
    assert _run(1218, gh, git) == 0
    assert git.failed == 1


def test_all_retries_fail_is_merged_but_unverified(monkeypatch, capsys):
    gh, git = _flaky("pr view 1218 --json mergeCommit", 99)
    monkeypatch.setattr(land_pr, "run_gh", gh)
    monkeypatch.setattr(land_pr, "run_git", git)
    monkeypatch.setattr(land_pr.time, "sleep", lambda _s: None)
    assert land_pr.main(["1218"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("MERGED BUT UNVERIFIED: #1218")
    assert "land_pr.py --verify-only 1218" in err
    assert gh.calls.count("pr view 1218 --json mergeCommit") == land_pr.READ_TRIES


def test_the_merge_call_is_never_retried():
    gh, git = _flaky("pr view 1218 --json mergeCommit", 99)
    with pytest.raises(land_pr.UnverifiedError, match="MERGED BUT UNVERIFIED"):
        _run(1218, gh, git)
    assert sum(c.startswith("pr merge") for c in gh.calls) == 1

    gh, git = _flaky("pr merge", 99)  # the merge call itself fails: one attempt, no retry
    with pytest.raises(land_pr.subprocess.CalledProcessError):
        _run(1218, gh, git)
    assert gh.failed == 1


def _verify_recording(state, squash=SQUASH_1218, tip=""):
    view = {"state": state, "headRefName": PR_1218["headRefName"], "headRefOid": PR_1218["headRefOid"]}
    gh = Replay({
        "pr view 1218 --json state,headRefName,headRefOid": json.dumps(view),
        "pr view 1218 --json mergeCommit": json.dumps({"mergeCommit": {"oid": squash}}),
        f"api repos/{{owner}}/{{repo}}/compare/main...{squash} --jq .status": "identical\n",
    })
    git = Replay({f"ls-remote origin refs/heads/{PR_1218['headRefName']}": tip})
    return gh, git


def test_verify_only_on_a_merged_pr(capsys):
    gh, git = _verify_recording("MERGED")
    assert _run(1218, gh, git, verify_only=True) == 0
    assert not _merged(gh)
    assert git.calls == [f"ls-remote origin refs/heads/{PR_1218['headRefName']}"], "no pre-checks"
    assert f"landed #1218 as {SQUASH_1218[:12]} on main (compare: identical)" in capsys.readouterr().out


def test_verify_only_refuses_an_open_pr():
    gh, git = _verify_recording("OPEN")
    with pytest.raises(land_pr.LandError, match="not merged"):
        _run(1218, gh, git, verify_only=True)
    assert git.calls == []


def test_main_verify_only_exit_code(monkeypatch, capsys):
    gh, git = _verify_recording("OPEN")
    monkeypatch.setattr(land_pr, "run_gh", gh)
    monkeypatch.setattr(land_pr, "run_git", git)
    assert land_pr.main(["1218", "--verify-only"]) == 1
    assert "not merged" in capsys.readouterr().err


def test_null_merge_commit_is_retried_then_succeeds():
    gh, git = _recording(1218, PR_1218, SQUASH_1218)
    answers = iter([{"mergeCommit": None}, {"mergeCommit": {"oid": SQUASH_1218}}])
    responses = dict(gh.responses)
    key = "pr view 1218 --json mergeCommit"

    class Seq(Replay):
        def __call__(self, args):
            if " ".join(args) == key:
                self.calls.append(key)
                return json.dumps(next(answers))
            return super().__call__(args)

    seq = Seq(responses)
    assert _run(1218, seq, git) == 0
    assert seq.calls.count(key) == 2


def test_verify_only_with_dry_run_is_refused(capsys):
    with pytest.raises(SystemExit) as exc:
        land_pr.main(["1218", "--verify-only", "--dry-run"])
    assert exc.value.code == 2
    assert "mutually exclusive" in capsys.readouterr().err


# --- #1686: ADR 0121 D4 (invariant 8) and the check-5 freeze holder ---------------------------------
#
# The two ADR patches are what `gh api repos/{owner}/{repo}/pulls/N/files` returned for the real
# PRs, trimmed to the header: #1512 flipped ADR 0116 from Proposed to Accepted; #1522 added ADR
# 0117 born Accepted. Both landed before this check existed.

PATCH_1512 = (
    "@@ -1,7 +1,7 @@\n"
    " # ADR 0116 — Render technologies: three.js in apeGmshViewer and matplotlib; VTK in sunset\n"
    " \n"
    "-**Status:** Proposed (2026-10-05). The maintainer accepts it by merging the\n"
    "-X1-c slice (#1483), which is a human gate (PROGRAM.md §4).\n"
    "+**Status:** Accepted (2026-10-06). The maintainer accepted it by merging the\n"
    "+X1-c slice (#1483) as #1493 (`2e6626d6`), and confirmed it in the T session.\n"
    " \n"
    " **Owner:** nmora\n"
)
ROWS_1512 = [
    _row("architecture/decisions/0116-render-technologies.md", patch=PATCH_1512),
    _row("architecture/decisions/README.md"),
]
PATCH_1522 = (
    "@@ -0,0 +1,383 @@\n"
    "+# ADR 0117 — Assembly (compose v2): instances of model files, rehydrated into one forward bridge\n"
    "+\n"
    "+**Status:** Accepted (2026-10-06). Design brief by the Fable architect on\n"
    "+issue #1517 (grounded on `main` `ad515ffe`), ratified by the maintainer on\n"
)
ROWS_1522 = [
    _row("architecture/decisions/0117-assembly-compose-v2.md", "added", patch=PATCH_1522),
    _row("architecture/decisions/README.md"),
]


def _d4(rows, **kw):
    return _recording(1218, kw.pop("pr", PR_1218), SQUASH_1218, [json.loads(r)[0] for r in rows], rows=rows, **kw)


def test_proposed_to_accepted_flip_is_refused_1512():
    gh, git = _d4(ROWS_1512)
    with pytest.raises(land_pr.LandError, match=r"check 7: .*0116-render-technologies\.md sets Status Accepted"):
        _run(1218, gh, git)
    assert not _merged(gh)


#: The head's copy of the born file, as `git show <head>:<path>` returns it.
HEAD_0117 = "".join(line[1:] + "\n" for line in PATCH_1522.splitlines()[1:])
ADR_0117 = "architecture/decisions/0117-assembly-compose-v2.md"
PROPOSED = "# ADR 0131 — new\n\n**Status:** Proposed (2026-10-11).\n"


def test_new_adr_born_accepted_is_refused_1522():
    gh, git = _d4(ROWS_1522, shows={ADR_0117: HEAD_0117})
    with pytest.raises(land_pr.LandError, match=r"check 7: .*0117-assembly-compose-v2\.md is a new ADR born with Status Accepted"):
        _run(1218, gh, git)
    assert not _merged(gh)


def test_human_gate_does_not_lift_the_accepted_refusal():
    """D4 (a) has no label exemption: accepting an ADR is the maintainer's web merge."""
    gh, git = _d4(ROWS_1512, pr={**PR_1218, "labels": [{"name": land_pr.HUMAN_GATE}]})
    with pytest.raises(land_pr.LandError, match=r"check 7"):
        _run(1218, gh, git)


@pytest.mark.parametrize("patch", [
    # an Accepted ADR's Status line reworded: it was already Accepted
    "@@ -1,3 +1,3 @@\n # ADR 0121 — x\n \n-**Status:** Accepted (2026-10-11).\n+**Status:** Accepted (2026-10-11; errata below).\n",
    # a body edit that never touches the Status line (#1689's errata)
    "@@ -449,3 +449,5 @@ them\n   its scope\n+\n+## Errata (2026-10-11)\n",
    # a new ADR born Proposed
    "@@ -0,0 +1,3 @@\n+# ADR 0199 — x\n+\n+**Status:** Proposed (2026-10-11).\n",
])
def test_status_edits_that_do_not_accept_pass(patch):
    gh, git = _d4([_row("architecture/decisions/0121-charter-v2-b-with-amendments.md", patch=patch)])
    assert _run(1218, gh, git) == 0


# --- amendment notes: a body `**Status:** Accepted` below the header ---------------------------------
#
# #3078 added an amendment note to ADR 0138 with its own Status line, Accepted, at line 160:
# below the 30-line header `parse_adr` reads, so check 7 let it through (the maintainer did
# accept it in chat; #3031, "ADR 0114: mark the 2026-11-13 amendment note Accepted", was
# treated as the maintainer's act). The patch is `pulls/3078/files`, trimmed after the note's
# first paragraph line.
ADR_0138 = "architecture/decisions/0138-apegmshviewer-selection.md"
PATCH_3078 = (
    "@@ -157,3 +157,9 @@ Each slice with a screen change carries the maintainer's approval stills (ADR 01\n"
    " - **Ray casting only.** It has no answer for a box that must respect what is visible, and it tests every triangle per click.\n"
    " - **A bounding-volume tree or a worker for picking.** Not needed at the sizes measured: every region update fit in one frame\n"
    "   on the page thread.\n"
    "+\n"
    "+## Amendment note — 2026-11-19 — D5: clicks read the ID image\n"
    "+\n"
    "+**Status:** Accepted (2026-11-19; the maintainer chose to move clicks after the diagnostic). Lands with SEL-2's first PR.\n"
    "+\n"
    "+D5 kept the ray cast for clicks until each difference with the ID image was explained. A diagnostic launch on the slab\n"
)
PATCH_3078_PROPOSED = PATCH_3078.replace(
    "**Status:** Accepted (2026-11-19; the maintainer chose to move clicks after the diagnostic).",
    "**Status:** Proposed (2026-11-19); the maintainer accepts it.",
)


def test_amendment_note_added_accepted_is_refused_3078():
    gh, git = _d4([_row(ADR_0138, patch=PATCH_3078)])
    with pytest.raises(land_pr.LandError, match=r"check 7: .*0138-apegmshviewer-selection\.md sets Status Accepted"):
        _run(1218, gh, git)
    assert not _merged(gh)


@pytest.mark.parametrize("patch", [
    # a body line formatted as a Status line is one, wherever it sits
    "@@ -40,2 +40,3 @@\n text\n+**Status:** Accepted is what the maintainer sets.\n text\n",
    # one amendment re-wrapped, and a second amendment added Accepted in the same diff
    "@@ -300,2 +300,6 @@\n-**Status:** Accepted. The maintainer ruled (a)\n+**Status:** Accepted. The maintainer\n+ruled (a)\n"
    " text\n+\n+## Amendment 2 (2026-11-19)\n+\n+**Status:** Accepted (2026-11-19).\n",
    # an amendment's Status flipped from Proposed (the #3031 shape)
    "@@ -381,1 +381,1 @@\n-**Status:** Proposed (2026-11-13).\n+**Status:** Accepted (ratified 2026-11-13).\n",
])
def test_body_status_set_accepted_is_refused(patch):
    assert land_pr._sets_accepted(patch) is True


@pytest.mark.parametrize("patch", [
    # #3078's note as an agent should have written it: Proposed
    PATCH_3078_PROPOSED,
    # an Accepted amendment's Status line re-wrapped in place
    "@@ -302,2 +302,2 @@\n-**Status:** Accepted. The maintainer ruled (a) on #2447 and approved this\n"
    "+**Status:** Accepted. The maintainer ruled (a) on #2447\n-amendment.\n+and approved this amendment.\n",
    # an Accepted amendment moved down the file, Status line and all
    "@@ -100,4 +100,0 @@\n-## Amendment 1\n-\n-**Status:** Accepted (2026-10-21).\n-\n"
    "@@ -200,0 +196,4 @@\n+## Amendment 1\n+\n+**Status:** Accepted (2026-10-21).\n+\n",
    # an Accepted amendment demoted to Superseded
    "@@ -267,1 +267,1 @@\n-**Status:** Accepted (2026-10-21).\n+**Status:** Superseded by Amendment 2.\n",
])
def test_body_status_edits_that_do_not_accept_pass(patch):
    gh, git = _d4([_row(ADR_0138, patch=patch)])
    assert _run(1218, gh, git) == 0


def test_adr_with_no_patch_fails_closed():
    rows = [json.dumps([ADR_0117, "modified", None, 383, None])]
    gh, git = _d4(rows)
    with pytest.raises(land_pr.LandError, match=r"check 7: GitHub returned no patch"):
        _run(1218, gh, git)


# The review's rename hole (round 2): a rename's patch is against the OLD file, so an
# Accepted header inherited through the rename never shows as an added line.
ADR_0131 = "architecture/decisions/0131-new.md"
REPRO_B = (  # the reviewer's reproducer B: 0050 renamed to 0131, header rewritten, Accepted kept
    "@@ -1,3 +1,3 @@\n-# ADR 0050 — old\n+# ADR 0131 — new\n \n"
    "-**Status:** Accepted (2025).\n+**Status:** Accepted (2026-10-11).\n"
)
ACCEPTED_0131 = "# ADR 0131 — new\n\n**Status:** Accepted (2026-10-11).\n"


@pytest.mark.parametrize("previous, patch", [
    ("internal_docs/plan_new.md", None),  # a non-ADR file renamed in whole (pure rename: no patch)
    ("internal_docs/plan_new.md", "@@ -1 +1 @@\n-# Plan\n+# ADR 0131 — new\n"),  # Status line untouched
    ("architecture/decisions/0050-old.md", REPRO_B),  # one ADR number to another (reproducer B)
    ("architecture/decisions/0050-old.md", None),  # 0050 -> 0131 with no content change
])
def test_rename_into_a_new_adr_born_accepted_is_refused(previous, patch):
    row = json.dumps([ADR_0131, "renamed", previous, 0 if patch is None else 4, patch])
    gh, git = _d4([row], shows={ADR_0131: ACCEPTED_0131})
    with pytest.raises(land_pr.LandError, match=rf"check 7: .*0131-new\.md \(renamed from {previous}\) is a new ADR born with Status Accepted"):
        _run(1218, gh, git)
    assert not _merged(gh)


@pytest.mark.parametrize("previous", ["architecture/decisions/0050-old.md", "internal_docs/plan_new.md"])
def test_copy_into_a_new_adr_born_accepted_is_refused(previous):
    """A copied row has no patch against an empty file either: judge the head's header."""
    row = json.dumps([ADR_0131, "copied", previous, 0, None])
    gh, git = _d4([row], shows={ADR_0131: ACCEPTED_0131})
    with pytest.raises(land_pr.LandError, match=r"check 7: .*0131-new\.md is a new ADR born with Status Accepted"):
        _run(1218, gh, git)
    assert not _merged(gh)


def test_reproducer_b_patch_alone_reads_as_no_flip():
    """Why the rename needs the head's file: judged as a patch, B is not a flip."""
    assert land_pr._sets_accepted(REPRO_B) is False


@pytest.mark.parametrize("status, previous", [("added", None), ("renamed", "internal_docs/plan_new.md")])
def test_new_adr_born_proposed_passes(status, previous):
    gh, git = _d4([json.dumps([ADR_0131, status, previous, 3, None])], shows={ADR_0131: PROPOSED})
    assert _run(1218, gh, git) == 0


def test_rename_within_one_adr_number_is_judged_as_a_patch():
    """0121's slug renamed with its Accepted Status untouched: not a birth, not a flip."""
    row = json.dumps(["architecture/decisions/0121-charter-v2.md", "renamed",
                      "architecture/decisions/0121-charter-v2-b-with-amendments.md", 0, None])
    gh, git = _d4([row])
    assert _run(1218, gh, git) == 0


def test_status_reading_agrees_with_adr_index_on_every_adr():
    """`_accepted` mirrors scripts/adr_index.py::parse_adr; if that parser changes, this fails."""
    root = SCRIPT.parents[1]
    spec = importlib.util.spec_from_file_location("adr_index", root / "scripts" / "adr_index.py")
    assert spec is not None and spec.loader is not None
    adr_index = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adr_index)
    adrs = sorted((root / "architecture" / "decisions").glob("[0-9][0-9][0-9][0-9]-*.md"))
    assert len(adrs) > 100
    for path in adrs:
        header = path.read_text(encoding="utf-8").splitlines()[: land_pr.ADR_HEADER_LINES]
        status = next(ln for ln in header if ln.startswith("**Status:**"))
        assert land_pr._accepted(status) == (adr_index.parse_adr(path)[1] == "Accepted"), path.name


def test_baseline_names_existing_files_including_the_retirement_ledger():
    """A misspelt BASELINE path would never match a PR file, so check 8 would never fire."""
    root = SCRIPT.parents[1]
    assert "internal_docs/program/retirement_ledger.toml" in land_pr.BASELINE  # X4-a, #1806
    assert [p for p in land_pr.BASELINE if not (root / p).is_file()] == []


@pytest.mark.parametrize("path", land_pr.BASELINE)
def test_baseline_edit_without_human_gate_is_refused(path):
    gh, git = _d4([_row(path)])
    with pytest.raises(land_pr.LandError, match=rf"check 8: .*{path}.*'human-gate'"):
        _run(1218, gh, git)
    assert not _merged(gh)


def test_loc_ratchet_escapes_pins_are_human_gated():
    """G4 on #1884 (#1886): the escape guards' pins are baseline. Revert-proof: with the
    BASELINE entry removed this fails at the membership assert."""
    path = "tests/test_loc_ratchet_escapes.py"
    assert path in land_pr.BASELINE
    gh, git = _d4([_row(path)])
    with pytest.raises(land_pr.LandError, match=r"check 8: .*test_loc_ratchet_escapes\.py.*'human-gate'"):
        _run(1218, gh, git)
    assert not _merged(gh)


def test_lazy_import_ratchet_baseline_is_human_gated():
    """C4 (#1967): the lazy-share pair and its snapshot are baseline. Revert-proof: with
    either BASELINE entry removed this fails at the membership assert."""
    for path in ("tests/test_lazy_import_ratchet.py", "tests/lazy_import_snapshot.txt"):
        assert path in land_pr.BASELINE
        gh, git = _d4([_row(path)])
        with pytest.raises(land_pr.LandError, match=rf"check 8: .*{re.escape(path)}.*'human-gate'"):
            _run(1218, gh, git)
        assert not _merged(gh)


def test_baseline_renamed_away_is_refused():
    gh, git = _d4([_row("tests/freeze_census_v2.py", "renamed", previous="tests/freeze_census.py")])
    with pytest.raises(land_pr.LandError, match=r"check 8: .*tests/freeze_census\.py"):
        _run(1218, gh, git)


def test_baseline_edit_with_human_gate_lands():
    gh, git = _d4([_row("tests/freeze_census.py")], pr={**PR_1218, "labels": [{"name": land_pr.HUMAN_GATE}]})
    assert _run(1218, gh, git) == 0
    assert _merged(gh)


# Check 5's holder: S2-a #1702 (body "Slice: #1696 ...") split build.py under the
# freeze:src/apeGmsh/opensees/_internal/build.py label that its slice issue #1696 carried.
# The label had to be lifted by hand before #1702 could land.
BUILD = "src/apeGmsh/opensees/_internal/build.py"
FREEZE_BUILD = [*LABELS, {"name": f"freeze:{BUILD}"}]
BODY_1702 = "Slice: #1696 (link S2-a, chain #1200)\nAuthor-model: Sonnet (prog-mechanic)\n"


def test_freeze_holder_via_slice_issue_lands_1702(capsys):
    pr = {**PR_1218, "body": BODY_1702, "labels": [{"name": "program"}]}  # #2012: a Slice: PR carries the label
    gh, git = _recording(1218, pr, SQUASH_1218, [BUILD], labels=FREEZE_BUILD,
                         issues={1696: ["program", "slice", f"freeze:{BUILD}"]},
                         cards={1696: {"body": f"### Owned files\n- `{BUILD}`\n", "comments": []}})
    assert _run(1218, gh, git) == 0
    assert "issue view 1696 --json labels" in gh.calls
    assert "held by #1696; allowed" in capsys.readouterr().out


def test_freeze_holder_via_closing_reference_lands():
    pr = {**PR_1218, "closingIssuesReferences": [{"number": 1696}]}
    gh, git = _recording(1218, pr, SQUASH_1218, [BUILD], labels=FREEZE_BUILD, issues={1696: [f"freeze:{BUILD}"]})
    assert _run(1218, gh, git) == 0


def test_freeze_holder_via_pr_label_lands():
    pr = {**PR_1218, "labels": [{"name": f"freeze:{BUILD}"}]}
    gh, git = _recording(1218, pr, SQUASH_1218, [BUILD], labels=FREEZE_BUILD)
    assert _run(1218, gh, git) == 0


@pytest.mark.parametrize("body, issues", [
    ("", {}),  # names no issue
    ("Slice: #1661\n", {1661: ["program", "slice"]}),  # names an issue that does not hold the freeze
    ("Overlap with #1696 (whichever lands second rebases).\n", {}),  # a mention is not a Slice: line
])
def test_freeze_non_holder_is_refused(body, issues):
    gh, git = _recording(1218, {**PR_1218, "body": body}, SQUASH_1218, [BUILD], labels=FREEZE_BUILD, issues=issues)
    with pytest.raises(land_pr.LandError, match=r"check 5: .*build\.py.*holds the freeze"):
        _run(1218, gh, git)
    assert not _merged(gh)


# --- Ruling 2 on #1686: the rules that run are origin/main's, never the checkout's ----------------

SHOW_MAIN = f"show origin/main:{land_pr.SELF}"


def _load_as(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_main_runs_origin_mains_copy_in_a_subprocess(monkeypatch, capfd):
    """The checkout's copy fetches main, writes main's file out and runs THAT; the
    copy recognises itself by MAIN_COPY_ENV naming its own path."""
    monkeypatch.delenv(land_pr.MAIN_COPY_ENV)
    fake_main = (
        "import os, sys\n"
        f"print('main copy', os.environ[{land_pr.MAIN_COPY_ENV!r}] == os.path.abspath(__file__), sys.argv[1:])\n"
        "sys.exit(7)\n"
    )
    git = Replay({"fetch origin main": "", SHOW_MAIN: fake_main})
    monkeypatch.setattr(land_pr, "run_git", git)
    monkeypatch.setattr(land_pr, "run_gh", Replay({}))  # hermetic if the hop is reverted
    assert land_pr.main(["1218", "--dry-run"]) == 7
    assert git.calls == ["fetch origin main", SHOW_MAIN]
    assert "main copy True ['1218', '--dry-run']" in capfd.readouterr().out


@pytest.mark.parametrize("env", [None, "C:/elsewhere/land_pr.py"])
def test_a_missing_or_stale_marker_still_hops(monkeypatch, env):
    if env is None:
        monkeypatch.delenv(land_pr.MAIN_COPY_ENV)
    else:
        monkeypatch.setenv(land_pr.MAIN_COPY_ENV, env)
    seen: list[list[str]] = []
    monkeypatch.setattr(land_pr, "run_gh", Replay({}))  # hermetic if the hop is reverted
    monkeypatch.setattr(land_pr, "run_git", Replay({"fetch origin main": "", SHOW_MAIN: "pass\n"}))
    monkeypatch.setattr(land_pr, "run_python", lambda argv, e: seen.append(argv) or 0)
    assert land_pr.main(["1218", "--verify-only"]) == 0
    assert seen and seen[0][1:] == ["1218", "--verify-only"]


def test_mains_copy_does_not_hop_again(monkeypatch):
    """The loop guard: with the marker naming this file, main never re-executes."""
    def no_hop(*_a):
        raise AssertionError("main's copy re-executed itself")
    monkeypatch.setattr(land_pr, "run_python", no_hop)
    monkeypatch.setattr(land_pr, "run_git", Replay({}))
    gh, _ = _verify_recording("OPEN")
    monkeypatch.setattr(land_pr, "run_gh", gh)
    assert land_pr.main(["1218", "--verify-only"]) == 1


def test_a_pr_that_strips_check_7_is_still_judged_by_it(monkeypatch, tmp_path, capsys):
    """The revert-proof: the PR's checkout of land_pr.py drops the D4 checks; run from
    that checkout, main's copy (this file's real text) still refuses #1512's flip."""
    call = "    _check_adr_and_baseline(number, pr, rows, git)\n"
    real = SCRIPT.read_text(encoding="utf-8")
    assert real.count(call) == 1
    stripped_path = tmp_path / "checkout" / "land_pr.py"
    stripped_path.parent.mkdir()
    stripped_path.write_text(real.replace(call, ""), encoding="utf-8")
    pr_copy = _load_as(stripped_path, "land_pr_checkout")

    # The mutation is real: run as if it were main's copy, the stripped file lands the flip.
    gh, git = _d4(ROWS_1512)
    assert pr_copy.land(1218, gh, git, sleep=lambda _s: None) == 0

    def run_main_copy(argv, env):  # stands in for the subprocess, with the recorded seams
        main_copy = _load_as(Path(argv[0]), "land_pr_main_copy")
        main_gh, main_git = _d4(ROWS_1512)
        main_copy.run_gh, main_copy.run_git = main_gh, main_git
        monkeypatch.setenv(land_pr.MAIN_COPY_ENV, env[land_pr.MAIN_COPY_ENV])
        rc = main_copy.main(argv[1:])
        assert not _merged(main_gh)
        return rc

    monkeypatch.delenv(land_pr.MAIN_COPY_ENV)
    # Hermetic even with the hop reverted: the checkout's own seams are recorded too, so
    # an in-process run lands the flip offline (and the assertion below fails fast).
    local_gh, local_git = _d4(ROWS_1512)
    pr_copy.run_gh = local_gh
    pr_copy.run_git = Replay({**local_git.responses, "fetch origin main": "", SHOW_MAIN: real})
    pr_copy.run_python = run_main_copy
    assert pr_copy.main(["1218"]) == 1
    err = capsys.readouterr().err
    assert "running origin/main's scripts/land_pr.py" in err
    assert "check 7: architecture/decisions/0116-render-technologies.md sets Status Accepted" in err


def test_big_pr_file_list_never_calls_pr_diff(capsys):
    """#1775: `gh pr diff` is refused with HTTP 406 past 20000 lines (#1772). The
    file list must come from the paginated files endpoint, never from `pr diff`."""
    import subprocess

    gh, git = _recording(1218, PR_1218, SQUASH_1218, [f"src/f{i}.py" for i in range(250)])
    inner = gh.__call__

    def guarded(args):
        if args[:2] == ["pr", "diff"]:
            gh.calls.append(" ".join(args))
            raise subprocess.CalledProcessError(1, ["gh", *args], stderr="HTTP 406: diff exceeded the maximum number of lines (20000)")
        return inner(args)

    assert _run(1218, guarded, git) == 0
    assert not any(c.startswith("pr diff") for c in gh.calls)
    assert gh.calls.count(_files_call(1218)) == 1, "checks 5, 7 and 8 share one listing"
    assert "landed #1218" in capsys.readouterr().out


def test_rename_out_of_a_frozen_file_is_refused():
    """A rename lists the new name in `filename` and the old in `previous_filename`;
    check 5 must see both, or moving a file out of a freeze window slips past."""
    rows = [
        _row("src/apeGmsh/opensees/moved.py", "renamed", previous="src/apeGmsh/studio/old.py"),
        _row("src/apeGmsh/opensees/other.py"),
    ]
    gh, git = _recording(1218, PR_1218, SQUASH_1218, [], labels=FREEZE_STUDIO, rows=rows)
    with pytest.raises(land_pr.LandError, match=r"check 5: src/apeGmsh/studio/old\.py.*freeze:"):
        _run(1218, gh, git)
    assert not _merged(gh)


# One `gh api repos/{owner}/{repo}/pulls/N/files` page as GitHub returns it: the rename carries
# `previous_filename`, the binary file has no `patch`, and unread fields ride along.
FILES_PAGE = [
    {"sha": "a1", "filename": "src/apeGmsh/opensees/moved.py", "status": "renamed", "additions": 1,
     "deletions": 1, "changes": 2, "previous_filename": "src/apeGmsh/studio/old.py",
     "patch": "@@ -1 +1 @@\n-a\n+b"},
    {"sha": "b2", "filename": "docs/img/shot.png", "status": "added", "additions": 0, "deletions": 0,
     "changes": 0},
    {"sha": "c3", "filename": "README.md", "status": "modified", "additions": 1, "deletions": 0,
     "changes": 1, "patch": "@@ -1 +1,2 @@\n a\n+b"},
]
FILES_ROWS = [
    ["src/apeGmsh/opensees/moved.py", "renamed", "src/apeGmsh/studio/old.py", 2, "@@ -1 +1 @@\n-a\n+b"],
    ["docs/img/shot.png", "added", None, 0, None],
    ["README.md", "modified", None, 1, "@@ -1 +1,2 @@\n a\n+b"],
]


def _jq_filter(expression, page):
    """Apply a real jq expression to a JSON page: the `jq` binary, else the `jq` module."""
    import shutil
    import subprocess

    binary = shutil.which("jq")
    if binary:
        return subprocess.run([binary, "-r", expression], input=json.dumps(page), capture_output=True,
                              text=True, check=True).stdout
    try:
        import jq
    except ImportError:
        pytest.skip("neither the jq binary nor the jq module is available")
    return "".join(f"{row}\n" for row in jq.compile(expression).input_value(page).all())


def test_files_jq_run_for_real_yields_the_fields_the_checks_read():
    """`gh api --jq` is jq. The replays key on `land_pr.FILES_JQ` itself, so a broken
    expression (say `.previous_filename` turned into `null`) passed them (#1715)."""
    seen = []

    def gh(args):
        assert args[:3] == ["api", "repos/{owner}/{repo}/pulls/9/files", "--paginate"]
        seen.append(args[args.index("--jq") + 1])
        return _jq_filter(seen[-1], FILES_PAGE)

    assert land_pr._changed_files(9, gh) == FILES_ROWS
    assert seen == [land_pr.FILES_JQ]


# --- Check 9 (lesson #1788, #1855): a program PR stays inside its card's Owned list ---------
# #1812 (B, card #1801) was a whole-tree commit from a stale worktree: 52 files against 6
# owned. Squash-merged, it would have reverted #1761, #1796 and #1803.
OWNED_1812 = [
    "src/apeGmsh/opensees/_internal/compose.py",
    "src/apeGmsh/opensees/opensees_model.py",
    "tests/opensees/golden/roundtrip_oracle_ledger.txt",
    "tests/opensees/golden/test_roundtrip_oracle.py",
    "tests/opensees/h5/test_h5_replay_eq_and_fix_ndf.py",
    "changelog.d/k2a-roundtrip-oracle.md",
]
FOREIGN_1812 = [
    "src/apeGmsh/viewers/session/_select_all.py",  # #1796
    "src/apeGmsh/viewers/session/_realize.py",  # #1796
    "tests/viewers/test_select_all_stage_activation.py",  # #1796
    "internal_docs/program/prototypes/legacy.py",  # #1803 deleted it; the stale tree re-adds it
    "internal_docs/program/prototypes/clones.py",
    "internal_docs/program/prototypes/contract_cov.py",
    *(f"apeGmshViewer/src/contour/part{i:02d}.ts" for i in range(40)),  # #1761
]
CARD_1812 = "### Goal\nK2a.\n\n### Owned files\n" + "".join(f"- `{p}`\n" for p in OWNED_1812) + "\n### Verification\n- `pytest`\n"
PROGRAM_PR = {**PR_1218, "labels": [{"name": "program"}, {"name": "semantic"}], "body": "Slice: #1801\nClass: semantic\n"}


def _scope(files=None, *, card=CARD_1812, comments=(), pr=PROGRAM_PR, rows=None):
    files = OWNED_1812 if files is None else files
    cards = {1801: {"body": card, "comments": [{"body": c} for c in comments]}}
    # FOREIGN_1812 carries #1761's apeGmshViewer/ files, so check 6 needs app-tests green (#2864),
    # and app-capture too (V5). Both jobs report on every PR, so these check-9 replays carry a
    # green run of each.
    for lane in ("app-tests", "app-capture"):
        if not any(run.get("name") == lane for run in pr["statusCheckRollup"]):
            pr = {**pr, "statusCheckRollup": [*pr["statusCheckRollup"], *_rollup(names=(lane,))]}
    return _recording(1218, pr, SQUASH_1218, files, rows=rows, cards=cards)


def test_1812_stale_tree_is_refused_and_every_foreign_file_named():
    """Revert-proof: with `check_owned` removed from `check`, this PR merges."""
    assert len(OWNED_1812) == 6 and len(OWNED_1812 + FOREIGN_1812) == 52
    gh, git = _scope(OWNED_1812 + FOREIGN_1812)
    with pytest.raises(land_pr.LandError, match=r"check 9: #1218 changes 46 file\(s\) outside slice card #1801") as exc:
        _run(1218, gh, git)
    assert all(f"\n  {path}\n" in str(exc.value) for path in FOREIGN_1812)
    assert not any(f"\n  {path}\n" in str(exc.value) for path in OWNED_1812)
    assert not _merged(gh)


@pytest.mark.parametrize("files, card, comments", [
    pytest.param(OWNED_1812[:3], CARD_1812, (), id="within-owned"),
    pytest.param(["src/apeGmsh/opensees/emitter/verbs.py"],
                 "### Owned files\n- `src/apeGmsh/opensees/emitter/verbs.py::VERBS` (the embedded_rebar row)\n", (),
                 id="path-symbol"),
    pytest.param(["tests/viewers/golden_stills/a.png", "tests/fixtures/schema_corpus/x/opensees_2.29.h5"],
                 "### Owned files\n- `tests/viewers/golden_stills/`\n- `tests/fixtures/schema_corpus/**`\n", (),
                 id="directory-and-glob"),
    pytest.param(["internal_docs/program/board_notes.md"], CARD_1812,
                 ("**Card amendment (T):** also re-date a row in:\n- `internal_docs/program/board_notes.md`",),
                 id="bold-amendment"),
    pytest.param(["internal_docs/program/board_notes.md"], CARD_1812,
                 ("Card amendment (orchestrator): Owned files add:\n- `internal_docs/program/board_notes.md`",),
                 id="plain-amendment-1807"),
    pytest.param(["changelog.d/any-slug.md"], CARD_1812, (), id="changelog-fragment"),
    pytest.param(["internal_docs/program/prototypes/legacy.py", "internal_docs/program/prototypes/README.md"],
                 "### Owned files\n- `internal_docs/program/prototypes/contract_cov.py`, `legacy.py`, `clones.py`: delete.\n"
                 "- `internal_docs/program/prototypes/README.md`\n", (), id="sibling-list-1802"),
    pytest.param(["src/x.py", "docs/y.md"], "### Owned files\n- `src/x.py`\n\n### Allowed\n- `docs/y.md`\n", (),
                 id="allowed-section"),
    pytest.param(["tests/test_fork_token_ratchet.py"],
                 "**Maintainer ruling:** YES. Owned: `tests/test_fork_token_ratchet.py` (that one value).", (),
                 id="owned-label-1851"),
])
def test_files_inside_the_card_pass(files, card, comments, capsys):
    gh, git = _scope(files, card=card, comments=comments)
    assert _run(1218, gh, git, dry_run=True) == 0
    assert "check 9: #1218's" in capsys.readouterr().out


def test_rename_with_both_names_owned_passes():
    gh, git = _scope([], rows=[_row(OWNED_1812[1], "renamed", previous=OWNED_1812[0])])
    assert _run(1218, gh, git, dry_run=True) == 0


@pytest.mark.parametrize("new, old", [
    ("src/apeGmsh/opensees/unowned.py", OWNED_1812[0]),  # renamed INTO an unowned path
    (OWNED_1812[0], "src/apeGmsh/opensees/unowned.py"),  # renamed out of an unowned path
])
def test_rename_touching_an_unowned_path_is_refused(new, old):
    gh, git = _scope([], rows=[_row(new, "renamed", previous=old)])
    with pytest.raises(land_pr.LandError, match=r"check 9: .*1 file\(s\) outside(.|\n)*\n  src/apeGmsh/opensees/unowned\.py"):
        _run(1218, gh, git)


@pytest.mark.parametrize("files, card, pr, message", [
    pytest.param(OWNED_1812, CARD_1812, {**PROGRAM_PR, "body": "Class: semantic\n"},
                 r"check 9: .*no 'Slice: #<n>' line", id="no-slice-line"),
    pytest.param(OWNED_1812, "### Goal\nFix `src/x.py`.\n", PROGRAM_PR,
                 r"check 9: slice card #1801 has no '### Owned files'", id="no-owned-section"),
    pytest.param(OWNED_1812, "### Owned files\nDerived after Phase 1 and recorded on this issue.\n", PROGRAM_PR,
                 r"check 9: slice card #1801's Owned section names no backticked path", id="empty-owned-1801"),
    pytest.param(["src/apeGmsh/rebar/_geometry.py"], "### Owned files\n- `src/apeGmsh/rebar/__init__.py`\n\n"
                 "### Verification\n- `src/apeGmsh/rebar/_geometry.py` stays green\n", PROGRAM_PR,
                 r"check 9: (.|\n)*_geometry\.py", id="path-outside-the-section"),
    pytest.param(["src/apeGmsh/core/x.py"], "### Owned files\n- `*`\n- `**/*.py`\n- `src/apeGmsh/rebar/`\n", PROGRAM_PR,
                 r"check 9: (.|\n)*src/apeGmsh/core/x\.py", id="bare-globs-are-dropped"),
    pytest.param(["internal_docs/x.md"], CARD_1812, PROGRAM_PR, r"check 9: (.|\n)*internal_docs/x\.md",
                 id="not-a-changelog-fragment"),
])
def test_scope_refusals(files, card, pr, message):
    gh, git = _scope(files, card=card, pr=pr)
    with pytest.raises(land_pr.LandError, match=message):
        _run(1218, gh, git)
    assert not _merged(gh)


def test_comment_that_is_not_an_amendment_adds_nothing():
    gh, git = _scope(["src/extra.py"], comments=("Locks granted: `src/extra.py`.",))
    with pytest.raises(land_pr.LandError, match=r"check 9: (.|\n)*src/extra\.py"):
        _run(1218, gh, git)


def test_scope_ok_overrides_with_a_notice(capsys):
    pr = {**PROGRAM_PR, "labels": [*PROGRAM_PR["labels"], {"name": "scope-ok"}]}
    gh, git = _scope(OWNED_1812 + FOREIGN_1812, pr=pr)
    assert _run(1218, gh, git) == 0
    assert "check 9: OVERRIDDEN by the 'scope-ok' label" in capsys.readouterr().out


def test_non_program_pr_is_not_checked_and_says_so(capsys):
    gh, git = _scope(OWNED_1812 + FOREIGN_1812, pr=PR_1218)
    assert _run(1218, gh, git, dry_run=True) == 0
    assert "check 9: #1218 is not labelled 'program'" in capsys.readouterr().out
    assert not any(call.startswith("issue view") for call in gh.calls)


@pytest.mark.parametrize("body", ["Slice: #1741\nClass: semantic\n", "Slice: #2165\nAuthor-model: Sonnet\n"],
                         ids=["2002-shape", "2170-shape"])
@pytest.mark.parametrize("extra", [[], ["scope-ok"]], ids=["plain", "scope-ok-no-override"])
def test_slice_pr_without_program_label_is_refused(body, extra):
    """#2012 (2nd occurrence: #2002, #2170). Revert-proof: without the rule these merge."""
    pr = {**PR_1218, "labels": [{"name": n} for n in ("semantic", *extra)], "body": body}
    gh, git = _scope(OWNED_1812 + FOREIGN_1812, pr=pr)
    with pytest.raises(land_pr.LandError, match=r"check 9: #1218's body has a 'Slice: #<n>' line but it is not labelled 'program'(.|\n)*gh pr edit 1218 --add-label program"):
        _run(1218, gh, git, dry_run=True)


def test_red_main_revert_with_slice_line_keeps_the_skip(capsys):
    """#2041 shape: body `Slice: #2040`, labelled fixes-red-main, no program label."""
    pr = {**PR_1218, "labels": [{"name": "fixes-red-main"}], "body": "Slice: #2040\n"}
    gh, git = _scope(OWNED_1812 + FOREIGN_1812, pr=pr)
    land_pr.check_owned(1218, pr, land_pr._changed_files(1218, gh), gh, git)
    assert "check 9: #1218 is not labelled 'program'" in capsys.readouterr().out


@pytest.mark.parametrize("body,card", [("Slice: #1741\nClass: semantic\n", 1741), ("Slice: #2165\nClass: semantic\n", 2165)],
                         ids=["2002-shape", "2170-shape"])
def test_slice_pr_with_program_label_goes_on_to_the_owned_read(body, card, capsys):
    pr = {**PR_1218, "labels": [{"name": "program"}, {"name": "semantic"}], "body": body}
    cards = {card: {"body": CARD_1812, "comments": []}}
    gh, git = _recording(1218, pr, SQUASH_1218, OWNED_1812, cards=cards)
    assert _run(1218, gh, git, dry_run=True) == 0
    assert f"inside slice card #{card}'s Owned list" in capsys.readouterr().out


def test_owned_only_runs_check_9_alone_on_a_merged_pr(monkeypatch, capsys):
    gh = Replay({
        "pr view 1812 --json labels,body": json.dumps({"labels": PROGRAM_PR["labels"], "body": PROGRAM_PR["body"]}),
        _files_call(1812): "".join(_row(f) + "\n" for f in OWNED_1812 + FOREIGN_1812),
        "issue view 1801 --json body,comments": json.dumps({"body": CARD_1812, "comments": []}),
    })
    monkeypatch.setattr(land_pr, "run_gh", gh)
    monkeypatch.setattr(land_pr, "run_git", Replay({}))
    assert land_pr.main(["1812", "--owned-only"]) == 1
    assert "check 9: #1812 changes 46 file(s)" in capsys.readouterr().err
    assert not _merged(gh)


def test_owned_only_with_dry_run_is_refused(capsys):
    with pytest.raises(SystemExit) as exc:
        land_pr.main(["1218", "--owned-only", "--dry-run"])
    assert exc.value.code == 2
    assert "mutually exclusive" in capsys.readouterr().err


@pytest.mark.parametrize("line, paths", [
    ("- `.github/workflows/tests.yml`: `lock-tests`.", [".github/workflows/tests.yml"]),  # 1807
    ("- `changelog.d/<slug>.md`", []),  # a placeholder
    ("- `skills/apegmsh/references/rebar.md` (then `sync_skill.py`)",  # prose, not a list: no sibling
     ["skills/apegmsh/references/rebar.md", "sync_skill.py"]),
    ("- `tests/opensees/golden/cells/**` + `MANIFEST.json`",
     ["tests/opensees/golden/cells/**", "tests/opensees/golden/cells/MANIFEST.json"]),
    ("- `./AGENTS.md` and `scripts/land_pr.py::BASELINE`", ["AGENTS.md", "scripts/land_pr.py"]),
])
def test_line_paths(line, paths):
    assert land_pr._line_paths(line) == paths


@pytest.mark.parametrize("card", [
    # review of #1858, finding 1: a negated "not owned:" in a Stop line is not a label
    "### Owned files\n- `scripts/a.py`\n\n### Stop conditions\n- A file not owned: `src/apeGmsh/opensees/apesees.py`\n",
    "### Goal\nThe unowned: `src/apeGmsh/opensees/apesees.py` stays.\n\n### Owned files\n- `scripts/a.py`\n",
    # finding 2: a bold pseudo-heading ends the Owned section
    "### Owned files\n- `scripts/a.py`\n\n**Do not read:** `src/apeGmsh/opensees/apesees.py`\n",
    "### Owned files\n- `scripts/a.py`\n**Hub lock:**\n- `src/apeGmsh/opensees/apesees.py`\n",
    # the template's HTML guidance is not card text
    "### Owned files\n<!-- e.g. `src/apeGmsh/opensees/apesees.py` -->\n- `scripts/a.py`\n",
])
def test_paths_outside_a_real_owned_list_are_not_owned(card):
    assert land_pr._card_paths(card) == ["scripts/a.py"]


@pytest.mark.parametrize("line", [
    "- `scripts/a.py` (never touch `src/x.py`)",
    "- `src/apeGmsh/rebar/`, except `src/apeGmsh/rebar/detailing.py`",
    "- Do not edit `src/x.py`",
    "- `scripts/a.py`; `src/x.py` is not owned",
])
def test_negated_owned_line_fails_closed(line):
    gh, git = _scope(["scripts/a.py"], card=f"### Owned files\n{line}\n")
    with pytest.raises(land_pr.LandError, match=r"check 9: an Owned line negates.*ambiguous") as exc:
        _run(1218, gh, git)
    assert line.strip() in str(exc.value)
    assert not _merged(gh)


def test_negated_amendment_line_adds_no_path(capsys):
    amendment = "**Card amendment (T):** also edit:\n- `src/a.py`\nDo NOT touch `src/b.py`.\n"
    gh, git = _scope(["src/a.py"], comments=(amendment,))
    assert _run(1218, gh, git, dry_run=True) == 0
    assert "skipped a negated card-amendment line" in capsys.readouterr().out
    gh, git = _scope(["src/a.py", "src/b.py"], comments=(amendment,))
    with pytest.raises(land_pr.LandError, match=r"check 9: #1218 changes 1 file\(s\)(.|\n)*\n  src/b\.py"):
        _run(1218, gh, git)


def test_owned_label_mid_line_after_a_sentence_still_counts_1851():
    card = "**Maintainer ruling (2026-10-13): YES.** Lower it. Owned: `tests/x.py` (that one value)."
    assert land_pr._card_paths(card) == ["tests/x.py"]


# --- #1872 (follow-up to #1858): the amendment negation guard failed open ------------------
def _refused_b(amendment):
    """`src/b.py` is changed but must not be whitelisted; `src/a.py` stays owned."""
    gh, git = _scope(["src/a.py", "src/b.py"], comments=(amendment,))
    with pytest.raises(land_pr.LandError, match=r"check 9: #1218 changes 1 file\(s\)(.|\n)*\n  src/b\.py"):
        _run(1218, gh, git)
    assert not _merged(gh)


def test_negation_opening_a_multi_line_list_excludes_the_list_1872(capsys):
    """Revert-proof: with the lead-in's `excluding` state removed, `src/b.py` is owned."""
    amendment = "**Card amendment:** add:\n- `src/a.py`\nDo not touch:\n- `src/b.py`\n"
    _refused_b(amendment)
    assert "skipped a negated card-amendment line on #1801: '- `src/b.py`'" in capsys.readouterr().out
    gh, git = _scope(["src/a.py"], comments=(amendment,))  # the positive line still adds its path
    assert _run(1218, gh, git, dry_run=True) == 0


@pytest.mark.parametrize("amendment", [
    pytest.param("**Card amendment:** add:\n- `src/a.py`\n- Do not touch `src/b0.py` or these\n  - `src/b.py`\n",
                 id="sub-items"),
    pytest.param("**Card amendment:** add:\n- `src/a.py`\n- Do not touch:\n- `src/b.py`\n", id="bullet-ending-in-colon"),
    # review of #1883, F2 (a): an unmarked continuation line, at any indent, stays in the item
    pytest.param("**Card amendment:** add:\n- `src/a.py`\n- do not touch `src/b0.py`,\n`src/b.py`, `src/b3.py`\n",
                 id="unindented-continuation"),
    # F2 (b): a negated bullet naming no path is a lead-in for the sibling bullets after it
    pytest.param("**Card amendment:**\n- `src/a.py`\n- Do not touch the following\n- `src/b.py`\n",
                 id="pathless-bullet-lead-in"),
])
def test_a_negated_bullet_excludes_the_list_it_opens_1872(amendment):
    """Revert-proof, one rule per case: without the bullet's sub-item rule, the trailing-colon
    lead-in, the unmarked-continuation rule, or the pathless-bullet lead-in, `src/b.py` is owned."""
    _refused_b(amendment)


@pytest.mark.parametrize("gap", ["\n", "\n\n"])
def test_a_colon_lead_in_spans_blank_lines_to_its_list_1872(gap):
    """Review of #1883, F1: a blank line between "Do not touch:" and its list (23 of 355
    program issues use that layout) must not end the exclusion. Revert-proof: with the
    lead-in ending at a blank line, `src/b.py` is owned."""
    _refused_b(f"**Card amendment:** add:\n- `src/a.py`\n\nDo not touch:{gap}\n- `src/b.py`\n")


def test_a_negated_bullet_does_not_swallow_its_siblings_1872():
    """Amendments are often prose bullets naming a path (#1663, #1722): one negated bullet
    must not drop the paths its siblings add. Fails if a negated bullet excluded to the
    paragraph's end."""
    amendment = "**Card amendment:**\n- `src/a.py`\n- do not reformat `src/z.py`\n- `src/c.py`\n"
    gh, git = _scope(["src/a.py", "src/c.py"], comments=(amendment,))
    assert _run(1218, gh, git, dry_run=True) == 0


@pytest.mark.parametrize("tail", [
    pytest.param("\nAlso add:\n- `src/c.py`", id="blank-line"),
    pytest.param("### Also\n- `src/c.py`", id="heading"),
    pytest.param("**Also add:**\n- `src/c.py`", id="bold-label"),
])
def test_a_negated_list_ends_where_an_owned_section_does_1872(tail):
    """The list a negation opens ends at a blank line, a heading or a bold label, as in
    `_card_paths`; a positive line after it adds its path again (the card's stop condition)."""
    amendment = "**Card amendment:** add:\n- `src/a.py`\nDo not touch:\n- `src/b.py`\n" + tail
    gh, git = _scope(["src/a.py", "src/c.py"], comments=(amendment,))
    assert _run(1218, gh, git, dry_run=True) == 0


@pytest.mark.parametrize("line", [
    pytest.param("Don\u2019t touch `src/b.py`.", id="curly-apostrophe"),
    pytest.param("Do _not_ touch `src/b.py`.", id="underscore-emphasis"),
    pytest.param("It won't touch `src/b.py`.", id="won't"),
    pytest.param("Leave `src/b.py` alone.", id="leave-alone"),
    pytest.param("Avoid `src/b.py`.", id="avoid"),
    pytest.param("No changes to `src/b.py`.", id="no-changes-to"),
    pytest.param("It cannot touch `src/b.py`.", id="cannot"),
    pytest.param("Excluding `src/b.py`.", id="excluding"),
    # review of #1883, F4
    pytest.param("Keep `src/b.py` untouched.", id="untouched"),
    pytest.param("Editing `src/b.py` is forbidden.", id="forbidden"),
    pytest.param("`src/b.py` is out of scope.", id="out-of-scope"),
    pytest.param("`src/b.py` is removed from Owned.", id="removed-from-1856"),
    pytest.param("No `src/b.py`.", id="bare-no"),
    pytest.param("Neither `src/b.py` nor `src/b2.py`.", id="neither"),
])
def test_negation_vocabulary_adds_no_path_1872(line):
    """Revert-proof, one form per case: drop the form from `_NEGATION` and `src/b.py` is owned."""
    _refused_b(f"**Card amendment (T):** also edit:\n- `src/a.py`\n{line}\n")


@pytest.mark.parametrize("line", [
    "- `scripts/a.py` (don\u2019t touch `src/x.py`)",
    "- `scripts/a.py`; leave `src/x.py` alone",
])
def test_new_negation_vocabulary_refuses_an_owned_line_1872(line):
    with pytest.raises(land_pr.LandError, match=r"check 9: an Owned line negates"):
        land_pr._card_paths(f"### Owned files\n{line}\n")


def test_a_negation_word_inside_a_backticked_path_is_not_a_negation_1872():
    """Revert-proof: a letter boundary matches `not` in `not_found.py` (a word boundary did
    not), so without masking path spans this Owned line refuses and the amendment adds nothing."""
    card = "### Owned files\n- `src/x/not_found.py`, `test_never_twice.py`\n"
    assert land_pr._card_paths(card) == ["src/x/not_found.py", "src/x/test_never_twice.py"]
    gh, git = _scope(["tests/avoid-cannot.py"], comments=("**Card amendment:** add:\n- `tests/avoid-cannot.py`",))
    assert _run(1218, gh, git, dry_run=True) == 0


def test_a_negation_word_inside_a_quoted_code_string_is_not_a_negation_1857():
    """#1857's Owned line (open PR #1887) quotes `cannot join:` templates. Revert-proof:
    masking only path spans keeps `cannot` and refuses the card."""
    card = ("### Owned files\n- `apeGmshViewer/src/panels/windows/analysis.ts` (the note strings `JOIN_GAP`, "
            "`AMBIGUOUS`, the two `cannot join:` templates, and the file's header comment only)\n")
    assert land_pr._card_paths(card) == ["apeGmshViewer/src/panels/windows/analysis.ts"]


@pytest.mark.parametrize("line", [
    pytest.param("- `do not` touch `src/b.py`", id="ticked-do-not"),
    pytest.param("`never` `src/b.py`", id="ticked-never"),
])
def test_a_backticked_negation_phrase_still_negates_g1(line):
    """Review of #1883, G1. Revert-proof: masking every span hides the negation and
    `src/b.py` is owned."""
    _refused_b(f"**Card amendment (T):** also edit:\n- `src/a.py`\n{line}\n")


def test_a_backticked_negation_in_an_owned_line_refuses_g1():
    """Review of #1883, G1. Revert-proof: masking every span lets this Owned line own `b.py`."""
    with pytest.raises(land_pr.LandError, match=r"check 9: an Owned line negates"):
        land_pr._card_paths("### Owned files\n- `src/a.py` (`never` `src/b.py`)\n")


# --- #1891: residual forms of a backticked negation phrase (review of #1883) -----------------
@pytest.mark.parametrize("line", [
    pytest.param("`never ever` `src/b.py`", id="never-ever"),
    pytest.param("`never, ever` `src/b.py`", id="never-comma-ever"),
    pytest.param("`not ever` `src/b.py`", id="not-ever"),
    pytest.param("`absolutely not` `src/b.py`", id="absolutely-not"),
    pytest.param("`can not` `src/b.py`", id="can-not"),
    pytest.param("`not under any circumstances` `src/b.py`", id="under-any-circumstances"),
    pytest.param("It can not touch `src/b.py`.", id="bare-can-not"),
    pytest.param("- `do not edit b.py` `src/b.py`", id="span-names-a-dotted-path"),
    pytest.param("- `never touch src/b.py`, see `src/b.py`", id="span-names-a-slashed-path"),
    pytest.param("`do not touch b` `src/b.py`", id="extensionless-object"),
])
def test_a_residual_backticked_negation_adds_no_path_1891(line):
    """Revert-proof, one rule per case: without `ever`/`absolutely`/`can`/`under any
    circumstances` in `_FILLER`, without dropping path words from a multi-word span, or
    without the editing-verb object rule, the span is masked and `src/b.py` is owned.
    `bare-can-not` already negated on main (through `not`); it pins that."""
    _refused_b(f"**Card amendment (T):** also edit:\n- `src/a.py`\n{line}\n")


@pytest.mark.parametrize("line", [
    "- `src/a.py` (`never ever` `src/b.py`)",
    "- `src/a.py`; `do not edit src/b.py` `src/b.py`",
])
def test_a_residual_backticked_negation_in_an_owned_line_refuses_1891(line):
    with pytest.raises(land_pr.LandError, match=r"check 9: an Owned line negates"):
        land_pr._card_paths(f"### Owned files\n{line}\n")


def test_a_single_token_path_span_stays_data_1891():
    """A one-token span naming a path is a code reference, even when its symbol reads as a
    negation: `test_not_assembly`, and (decided in #1891) `src/b.py::never`. #1875's Owned
    line quotes `not-yet`, which stays masked. Pins the decision: a path-bearing span
    negates only when it has another word that is a negation phrase."""
    card = ("### Owned files\n- `src/x.py::test_not_assembly`, `src/b.py::never`\n"
            "- `apeGmshViewer/src/state/selectors.ts` (the `not-yet` branch only), "
            "`apeGmshViewer/src/state/types.ts` (only if a topology type changes)\n")
    assert land_pr._card_paths(card) == ["src/x.py", "src/b.py", "apeGmshViewer/src/state/selectors.ts",
                                         "apeGmshViewer/src/state/types.ts"]


@pytest.mark.parametrize("span", ["...", ", :", "do touch", "must edit these files", "b.py c.py", "src/a.py src/b.py",
                                  "see src/x.py::test_not_assembly", "the not-yet state", "cannot join:"])
def test_a_span_without_a_negation_phrase_does_not_negate_1891(span):
    """Seams: a span of only punctuation, filler or paths has no negation, and a negation
    followed by a word that is neither filler nor after an editing verb stays code."""
    assert not land_pr._quoted_negation(span)


@pytest.mark.parametrize("bom", ["pr", "card", "amendment"])
def test_a_bom_and_crlf_body_is_read_1891(bom):
    """#1887's body began with a UTF-8 BOM, so `Slice: #1857` missed the line-start match and
    check 9 refused. Every body here ends lines in CRLF; one carries the BOM. Revert-proof:
    without `_text`, the PR case finds no Slice line, the card case no Owned section, and the
    amendment case does not add `src/c.py`."""
    def mark(text, where):
        return ("\ufeff" if bom == where else "") + text.replace("\n", "\r\n")
    pr = {**PROGRAM_PR, "body": mark("Slice: #1801\nClass: semantic\n", "pr")}
    card = mark("### Owned files\n- `src/a.py`\n", "card")
    amendment = mark("**Card amendment (T):** add:\n- `src/c.py`\n", "amendment")
    gh, git = _scope(["src/a.py", "src/c.py"], card=card, comments=(amendment,), pr=pr)
    assert _run(1218, gh, git, dry_run=True) == 0


def _b_not_owned(card):
    gh, git = _scope(["src/a.py", "src/b.py"], card=card)
    with pytest.raises(land_pr.LandError, match=r"check 9: #1218 changes 1 file\(s\)(.|\n)*\n  src/b\.py"):
        _run(1218, gh, git)
    assert not _merged(gh)


def test_a_lone_cr_still_ends_a_line_1891():
    """Review of #1917, finding 1: deleting every CR joined `- a.py` and the bold label, so
    the Owned section stayed open and owned `b.py`. Fails on 7501d29e; main refuses it."""
    _b_not_owned("### Owned files\n- `src/a.py`\r**Read-only:** `src/b.py`\n")


@pytest.mark.parametrize("mark", [pytest.param("\ufeff", id="bom"), pytest.param("\u200b", id="zero-width-space")])
@pytest.mark.parametrize("end", [pytest.param("### Read-only\n- `src/b.py`\n", id="heading"),
                                 pytest.param("**Read-only:** `src/b.py`\n", id="bold-label")])
def test_an_invisible_mark_does_not_hide_the_end_of_an_owned_section_1891(mark, end):
    """Review of #1917, finding 3: a U+FEFF or U+200B before a heading or a bold label hid
    it, so the Owned section ran on and owned `b.py`. Revert-proof: stripping only a
    leading BOM owns `src/b.py`."""
    _b_not_owned(f"### Owned files\n- `src/a.py`\n{mark}{end}")


@pytest.mark.parametrize("line", [
    pytest.param("- `src/c.py`; Do\u200bnot touch `src/b.py`", id="zwsp-glued-not"),
    pytest.param("`do\u200bnot` `src/b.py`", id="zwsp-in-a-ticked-phrase"),
    pytest.param("- `src/c.py` x\ufeffnever `src/b.py`", id="bom-glued-never"),
])
def test_a_mid_line_invisible_mark_does_not_hide_an_owned_negation_1891(line):
    """Delta review of #1917: deleting a mid-line mark glued "Do" and "not" into "Donot",
    which `_NEGATION` cannot see, so the line owned `b.py`. Fails on 91c91fe9; main refuses."""
    gh, git = _scope(["src/c.py", "src/b.py"], card=f"### Owned files\n{line}\n")
    with pytest.raises(land_pr.LandError, match=r"check 9: an Owned line negates"):
        _run(1218, gh, git)
    assert not _merged(gh)


@pytest.mark.parametrize("line", [
    pytest.param("Do\u200bnot touch these:\n- `src/b.py`", id="zwsp-glued-not"),
    pytest.param("- all\u200bexcept these:\n- `src/b.py`", id="zwsp-glued-except"),
])
def test_a_mid_line_invisible_mark_does_not_hide_an_amendment_negation_1891(line):
    """Delta review of #1917, as above for a card amendment. Fails on 91c91fe9. The negated
    lead-in drops the bullet after it, so `src/b.py` is refused only while `_text` turns a
    mid-line mark into a space. Revert-proof: `_INVISIBLE.sub("", text)` glues "Donot" and
    "allexcept", the lead-in goes unseen, and `b.py` is owned. (An amendment never adds a
    mid-bullet path, so the old same-line shapes passed under that mutation, #3106.)"""
    _refused_b(f"**Card amendment (T):** also edit:\n- `src/a.py`\n{line}\n")


def test_a_bom_prefixed_body_still_holds_a_freeze_1891():
    """Review of #1917, finding 2: check 5 reads `Slice:` too. Revert-proof: without `_text`
    in `_check_freeze`, the BOM hides the line and the freeze refuses."""
    pr = {**PR_1218, "body": "\ufeff" + BODY_1702.replace("\n", "\r\n"), "labels": [{"name": "program"}]}
    gh, git = _recording(1218, pr, SQUASH_1218, [BUILD], labels=FREEZE_BUILD,
                         issues={1696: ["program", "slice", f"freeze:{BUILD}"]},
                         cards={1696: {"body": f"### Owned files\n- `{BUILD}`\n", "comments": []}})
    assert _run(1218, gh, git) == 0


def test_mispaired_backticks_do_not_hide_a_negation_1250():
    """A ``double`` run pairs the following ticks wrongly, so masking would swallow the
    prose "Never" (#1250's Owned line). Revert-proof: masking regardless of the pairing
    lets this line through."""
    line = ("- `scripts/a.py`: RST ``double`` docstrings get `(pinned)`. Never put a URL in single "
            "backticks: the `doc-path` rule reads `x/y.md`.")
    with pytest.raises(land_pr.LandError, match=r"check 9: an Owned line negates"):
        land_pr._card_paths(f"### Owned files\n{line}\n")


# --- #1939: an extensionless Owned name counts when it is a real file -------------------------------
# Card #1929 (F4-a) owned only `FORK_PIN`. Check 9 dropped every name with neither `/` nor `.`, so it
# refused #1930 as naming no path and T applied scope-ok. Recorded from `gh issue view 1929` and
# `gh pr view 1930` on 2026-10-14, trimmed to the fields the script reads.
CARD_1929 = (
    "**Link:** F4\n\n### Goal\nBump `FORK_PIN` to `ladruno-v20261014`. All four keys move together: tag, "
    "sha, repo, asset (`ladruno-opensees-linux-ladruno-v20261014.tar.gz`, verified on the release).\n\n"
    "### Owned files\n- `FORK_PIN`\n\n### Read-only context\n- `.github/workflows/live-fork.yml`\n"
    "- `tests/opensees/integration_ladruno/conftest.py`\n\n### Done when\n`FORK_PIN` on `main` names "
    "`ladruno-v20261014`.\n"
)
FILES_1930 = ["FORK_PIN", "changelog.d/f4a-fork-pin-20261014.md"]
#: #1930 as it stood, less the `scope-ok` label T applied, so check 9 reads the card.
PR_1930 = {"labels": [{"name": "program"}], "body": "Slice: #1929\nAuthor-model: claude-opus-5-5\n"}
LS_TREE = "ls-tree -r -z --name-only origin/main"
#: `git ls-tree -r -z --name-only origin/main`, trimmed. FORK_PIN and LICENSE are main's only
#: extensionless files (2026-10-14).
TREE = "\0".join(["FORK_PIN", "LICENSE", "README.md", "scripts/land_pr.py", "tests/test_land_pr.py"]) + "\0"


def _tree_real(listing=TREE):
    git = Replay({LS_TREE: listing})
    return land_pr._real_files(git), git


def test_card_1929_owns_fork_pin_without_an_override_1939(monkeypatch, capsys):
    """Revert-proof: main's parse drops `FORK_PIN`, so this refuses "names no backticked path"."""
    gh = Replay({
        "pr view 1930 --json labels,body": json.dumps(PR_1930),
        _files_call(1930): "".join(_row(f) + "\n" for f in FILES_1930),
        "issue view 1929 --json body,comments": json.dumps({"body": CARD_1929, "comments": []}),
    })
    monkeypatch.setattr(land_pr, "run_gh", gh)
    monkeypatch.setattr(land_pr, "run_git", Replay({LS_TREE: TREE}))
    assert land_pr.main(["1930", "--owned-only"]) == 0
    assert "check 9: #1930's 2 changed file(s) are inside slice card #1929's Owned list." in capsys.readouterr().out


def test_a_leading_extensionless_name_on_main_is_owned_and_main_is_read_once_1939():
    """T's ruling on #1944: the name opens its list item (trailing prose is fine) and is on main."""
    real, git = _tree_real()
    card = "### Owned files\n- `FORK_PIN` (all four keys)\n* `LICENSE`\n1. `scripts/land_pr.py`\n"
    assert land_pr._card_paths(card, real) == ["FORK_PIN", "LICENSE", "scripts/land_pr.py"]
    assert git.calls == [LS_TREE]


def test_a_prose_word_the_pr_adds_as_a_root_file_is_refused_1944_f1():
    """Review of #1944, F1: with a changed-files route, a PR that adds a root file `suite` made the
    prose word in this Owned line own it. Only origin/main counts now; main refuses this too."""
    gh, git = _scope(["scripts/a.py", "suite"], card="### Owned files\n- `scripts/a.py` (runs in the `suite` lane)\n")
    git.responses[LS_TREE] = TREE
    with pytest.raises(land_pr.LandError, match=r"check 9: #1218 changes 1 file\(s\)(.|\n)*\n  suite\n"):
        _run(1218, gh, git)
    assert not _merged(gh)


def test_a_leading_name_not_on_main_is_refused_even_when_the_pr_adds_it_1939():
    """A card that creates an extensionless file (a new `Makefile`) needs `scope-ok` (T's ruling)."""
    gh, git = _scope(["Makefile"], card="### Owned files\n- `Makefile`\n- `scripts/a.py`\n")
    git.responses[LS_TREE] = TREE
    with pytest.raises(land_pr.LandError, match=r"check 9: #1218 changes 1 file\(s\)(.|\n)*\n  Makefile\n"):
        _run(1218, gh, git)
    assert not _merged(gh)


@pytest.mark.parametrize("line, paths", [
    pytest.param("- `scripts/a.py` (runs in the `suite` lane; `foo`, `and`, `-`)", ["scripts/a.py"], id="prose-words"),
    pytest.param("- `scripts/a.py` (see `LICENSE`)", ["scripts/a.py"], id="real-file-in-prose"),
    pytest.param("- new `FORK_PIN`", [], id="mid-line-1497"),
    pytest.param("- `scripts/a.py`, `FORK_PIN`", ["scripts/a.py"], id="after-a-path"),
    pytest.param("Owned: `FORK_PIN`", [], id="label-not-a-list-item"),
    pytest.param("- `license`", [], id="case"),
    pytest.param("- `-`", [], id="lone-dash"),
])
def test_an_extensionless_name_that_does_not_open_a_list_item_owns_nothing_1939(line, paths):
    """Only the leading span of a list item may be an extensionless name; the case counts."""
    real, _git = _tree_real()
    assert land_pr._card_paths(f"### Owned files\n{line}\n", real) == paths


def test_a_lone_extensionless_glob_is_not_admitted_1944_f2():
    """Review of #1944, F2: `FORK*` must not reach `_owned`, where it would glob-match `FORK_PIN`.
    Revert-proof: without the `_GLOB` guard, a tree holding a file literally named `FORK*` admits it."""
    real, git = _tree_real("\0".join(["FORK*", "FORK_PIN", "README.md"]) + "\0")
    assert land_pr._card_paths("### Owned files\n- `FORK*`\n", real) == []
    assert git.calls == []


@pytest.mark.parametrize("listing", [
    pytest.param(None, id="git-error"),
    pytest.param("", id="empty-listing"),
])
def test_an_unreadable_tree_refuses_never_admits_1939(listing):
    def git(args):
        if listing is None:
            raise land_pr.subprocess.CalledProcessError(128, ["git", *args])
        return listing

    real = land_pr._real_files(git)
    with pytest.raises(land_pr.LandError, match=r"check 9: .*'FORK_PIN'"):
        land_pr._card_paths("### Owned files\n- `FORK_PIN`\n", real)


def test_an_unreadable_tree_refuses_check_9_end_to_end_1939():
    gh, recorded = _scope(["FORK_PIN"], card="### Owned files\n- `LICENSE`\n")

    def git(args):
        if args[0] == "ls-tree":
            raise land_pr.subprocess.CalledProcessError(128, ["git", *args])  # e.g. no origin/main ref
        return recorded(args)

    with pytest.raises(land_pr.LandError, match=r"check 9: could not list origin/main's files"):
        _run(1218, gh, git)
    assert not _merged(gh)


def test_extensionless_names_do_not_weaken_a_negation_1939():
    """An Owned line that negates still refuses. In an amendment, "- Do not touch `FORK_PIN`" keeps
    excluding the list after it, as it did when `FORK_PIN` was no path. Revert-proof: reading that
    bullet with `real` turns it into a one-item exclusion and admits `src/b.py`."""
    real, _git = _tree_real()
    with pytest.raises(land_pr.LandError, match=r"check 9: an Owned line negates"):
        land_pr._card_paths("### Owned files\n- `FORK_PIN` (never touch `scripts/a.py`)\n", real)
    amendment = "**Card amendment (T):** also edit:\n- `src/a.py`\n\n- Do not touch `FORK_PIN`\n- `src/b.py`\n"
    assert land_pr._amendment_paths(amendment, 1939, real) == ["src/a.py"]
    assert land_pr._amendment_paths("**Card amendment (T):** add\n- `FORK_PIN`\n", 1939, real) == ["FORK_PIN"]


# --- Lesson #1877: checks 10 (red main) and 11 (stale base) ---------------------------------------
# 3af31061 squash-merged #1698, whose required checks ran on 10-11 21:25Z on the merge ref
# `Merge b2540a96 into e6bd0b6d`. X4-a (#1819, 10-12) added the retirement-ledger row for the
# Linux xfail #1698 deletes, so the merge turned lock-tests red. #1858 (471432f3) and #1866
# then landed while main's run on 3af31061 was still in progress, and main stayed red.
# Recorded with `gh api` on 2026-10-13, trimmed to the fields the script reads.

HEAD_1698 = "b2540a96713010baf320df83f13a60232c67cb7e"
BASE_1698 = "e6bd0b6dc5eb378cf228dab65bef272fd9deecbd"
RUN_1698 = "38176278368"
JOBS_1698 = {  # statusCheckRollup detailsUrl job ids, run 38176278368
    "lock-tests": 114579297270, "emit-cost-gate": 114579297255, "static-gates": 114579297339,
    "suite": 114579297267, "live-stock": 114579297189,
}
PR_1698 = {
    "state": "OPEN", "isDraft": False, "baseRefName": "main",
    "headRefName": "prog/f3f-sanisand-flip-pin", "headRefOid": HEAD_1698, "mergeable": "MERGEABLE",
    "labels": [{"name": "program"}, {"name": "chain:F"}, {"name": "semantic"}],
    "body": "Slice: #1680\nAuthor-model: Opus 5.5\nClass: semantic\n",
    "statusCheckRollup": [
        {"__typename": "CheckRun", "name": name, "status": "COMPLETED", "conclusion": "SUCCESS",
         "startedAt": "2026-10-11T21:25:27Z",
         "detailsUrl": f"https://github.com/nmorabowen/apeGmsh/actions/runs/{RUN_1698}/job/{job}"}
        for name, job in JOBS_1698.items()
    ],
}
FILES_1698 = [
    "architecture/fork-divergence-roster.md",
    "changelog.d/f3f-sanisand-flip-pin.md",
    "tests/opensees/integration_ladruno/test_ladruno_sanisand_live.py",
]
CARD_1680 = "### Owned files\n" + "".join(f"- `{p}`\n" for p in FILES_1698) + "\n### The effect test\n"
#: Job 114579297270 (lock-tests), lines 105 and 124 of its log.
LOG_1698 = (
    "2026-10-11T21:25:32.2069551Z ##[group]Checking out the ref\n"
    f"2026-10-11T21:25:32.6027970Z HEAD is now at 54b621b Merge {HEAD_1698} into {BASE_1698}\n"
)
#: compare/e6bd0b6d...6f66fd23 (main's tip just before 3af31061): ahead_by, the tip's date.
BEHIND_1698 = (68, "2026-10-13T09:04:47Z")
SHA_3AF = "3af31061bd34d600f42f1a2d3eeaea20e14d6f9d"
SHA_471 = "471432f39b9096a0db0c8cf32b8885dfe8d2d812"
SHA_1ACF = "1acff395a9cf66b3bd3688f5c285a511aea44d34"
SHA_53F = "53f1c4b87f780be46fbc52550fd270f2f1bb28d5"
#: main's Tests push runs (newest first) at each landing, rebuilt from the recorded run list's
#: created_at/updated_at: 38428776331 on 3af31061 ran 16:13:51Z-16:30:16Z (failure),
#: 38429075356 on 471432f3 16:16:00Z-16:35:38Z (failure), 38429723003 on 1acff395
#: 16:20:42Z-16:42:00Z (failure); 38373760364 on 6f66fd23 had completed green at 09:24:56Z.
RUN_6F66 = _run_row(38373760364, MAIN_TIP)
RUN_53F1 = _run_row(38373316012, SHA_53F)
RUNS_AT_1858 = [_run_row(38428776331, SHA_3AF, "in_progress", None), RUN_6F66, RUN_53F1]  # 16:15:57Z
RUNS_AT_1866 = [  # 16:20:38Z
    _run_row(38429075356, SHA_471, "in_progress", None), _run_row(38428776331, SHA_3AF, "in_progress", None),
    RUN_6F66, RUN_53F1,
]
RUNS_RED_471 = [  # 16:36Z: 471432f3's run is the latest completed, and red
    _run_row(38429723003, SHA_1ACF, "in_progress", None), _run_row(38429075356, SHA_471, "completed", "failure"),
    _run_row(38428776331, SHA_3AF, "completed", "failure"), RUN_6F66,
]
#: The required jobs as they stood at each landing, from the recorded jobs' completed_at
#: (actions/runs/<id>/jobs, read 2026-11-12): run 38428776331 (3af31061) lock-tests failed at
#: 16:15:05Z, emit-cost-gate and static-gates passed at 16:15:17Z and 16:15:44Z, live-stock at
#: 16:18:23Z; run 38429075356 (471432f3) lock-tests failed at 16:17:14Z, static-gates and
#: emit-cost-gate passed at 16:17:22Z and 16:17:51Z. Suite ran past both landings.
_RUNNING = {"status": "in_progress", "conclusion": None}
_FAILED = {"conclusion": "failure"}
JOBS_AT_1858 = {38428776331: _job_rows(**{"lock-tests": _FAILED, "suite": _RUNNING, "live-stock": _RUNNING})}
JOBS_AT_1866 = {
    38428776331: _job_rows(**{"lock-tests": _FAILED, "suite": _RUNNING}),
    38429075356: _job_rows(**{"lock-tests": _FAILED, "suite": _RUNNING, "live-stock": _RUNNING}),
}
#: actions/runs/38429075356/jobs (471432f3), recorded: lock-tests and suite failed.
JOBS_471 = {"total": 8, "jobs": [
    {"name": name, "status": "completed", "conclusion": "failure" if name in ("lock-tests", "suite") else "success"}
    for name in ("lock-tests", "static-gates", "suite", "app-tests", "qt-window-tests", "live-stock",
                 "subprocess-tests", "emit-cost-gate")
]}


def _landed_pr(head, run, jobs, started, files, slice_no):
    """A PR as it stood at its landing: green required checks from one Actions run."""
    rollup = [
        {"__typename": "CheckRun", "name": name, "status": "COMPLETED", "conclusion": "SUCCESS", "startedAt": started,
         "detailsUrl": f"https://github.com/nmorabowen/apeGmsh/actions/runs/{run}/job/{job}"}
        for name, job in jobs.items()
    ]
    pr = {"state": "OPEN", "isDraft": False, "baseRefName": "main", "headRefName": f"pr-{slice_no}",
          "headRefOid": head, "mergeable": "MERGEABLE", "labels": [{"name": "program"}, {"name": "semantic"}],
          "body": f"Slice: #{slice_no}\n", "statusCheckRollup": rollup}
    card = {"body": "### Owned files\n" + "".join(f"- `{p}`\n" for p in files), "comments": []}
    return pr, files, {slice_no: card}


#: #1858 (squash 471432f3): checks in run 38368430040, merge ref `Merge a756c51e into a46fe539`.
HEAD_1858, BASE_1858 = "a756c51e4058da90b26749158157792ea745826f", "a46fe53964eb7088d6a02a8e0775ed0d5f177406"
PR_1858, FILES_1858, CARD_1858 = _landed_pr(
    HEAD_1858, 38368430040,
    {"lock-tests": 115199113581, "emit-cost-gate": 115199113454, "static-gates": 115199113732,
     "suite": 115199112987, "live-stock": 115199113353},
    "2026-10-13T08:19:07Z",
    ["AGENTS.md", "changelog.d/land-pr-owned-files.md", "internal_docs/program/slice_card.md",
     "scripts/land_pr.py", "tests/test_land_pr.py"],
    1855,
)
#: #1866 (squash 1acff395): checks in run 38369618270, merge ref `Merge 2da1057d into 686840f6`.
HEAD_1866, BASE_1866 = "2da1057d07edeb9f59a9d7d89c73bac44a92d0c8", "686840f602ee08383460732eb15a870c146d25ee"
PR_1866, FILES_1866, CARD_1866 = _landed_pr(
    HEAD_1866, 38369618270,
    {"lock-tests": 115203195794, "emit-cost-gate": 115203196012, "static-gates": 115203196086,
     "suite": 115203196122, "live-stock": 115203196098},
    "2026-10-13T08:30:00Z",
    ["changelog.d/2026-10-12-chunk-owned-nodes.md", "src/apeGmsh/opensees/_internal/build/ndf.py",
     "tests/opensees/unit/test_emit_owned_nodes.py"],
    1758,
)


def _1698(**kw):
    gh, git = _recording(1698, PR_1698, "unused", FILES_1698, cards={1680: {"body": CARD_1680, "comments": []}},
                         logs={_log_call(f"x/{JOBS_1698['lock-tests']}"): LOG_1698}, **kw)
    gh.responses[_behind_call(BASE_1698)] = json.dumps(list(BEHIND_1698))
    return gh, git


def test_1698_stale_base_is_refused_3af31061():
    """Replay (b): #1698 as it stood before 3af31061. Revert-proof: without
    `check_fresh_base` in `check`, this PR merges."""
    gh, git = _1698()
    with pytest.raises(land_pr.LandError, match=(
        r"check 11: #1698 touches tests/opensees/integration_ladruno/test_ladruno_sanisand_live\.py but its "
        r"required checks in run 38176278368 \(job 114579297270\) ran on base e6bd0b6dc5eb, 68 commit\(s\) "
        r"and 36 h behind main.*fresh merge ref"
    )):
        _run(1698, gh, git)
    assert not _merged(gh)
    assert sum("/logs" in c for c in gh.calls) == 1, "one log per workflow run, not per job"


#: main's commit order (newest first) at each landing, as `commits?sha=main` lists it.
ORDER_AT_1858 = (SHA_3AF, MAIN_TIP, SHA_53F)
ORDER_AT_1866 = (SHA_471, SHA_3AF, MAIN_TIP, SHA_53F)
ORDER_RED = (SHA_1ACF, SHA_471, SHA_3AF, MAIN_TIP)


def _landing(number, pr, files, cards, base, *, main, order, ancestry, behind, jobs=None):
    """A PR whose required checks ran on `base`, landing on main as `main`/`order` read."""
    job = pr["statusCheckRollup"][0]["detailsUrl"]
    gh, git = _recording(number, pr, "unused", files, cards=cards, main=main, main_order=order, jobs=jobs,
                         logs={_log_call(job): _checkout(pr["headRefOid"], base)})
    gh.responses[_ancestry_call(order[0], base)] = ancestry + "\n"
    gh.responses[_behind_call(base)] = json.dumps(list(behind))
    return gh, git


def test_1858_landing_on_an_in_progress_main_is_refused():
    """Replay: #1858 landed (16:15:57Z) while 3af31061's Tests run was in progress, on its real
    merge-ref base a46fe539, which lacks 3af31061; the latest completed run (6f66fd23) was green.
    Revert-proof: without the ancestry branch (or `check_main_green`), it merges; check 11
    passes it (9 commits, 8 h behind)."""
    gh, git = _landing(1858, PR_1858, FILES_1858, CARD_1858, BASE_1858, main=RUNS_AT_1858, order=ORDER_AT_1858,
                       ancestry="behind", behind=(9, "2026-10-13T16:13:47Z"), jobs=JOBS_AT_1858)
    with pytest.raises(land_pr.LandError, match=(
        r"check 10: main unverified at 3af31061bd34: its Tests run is in progress and #1858's required checks "
        r"in run 38368430040 \(job 115199113581\) ran on base a46fe53964eb, which does not contain it "
        r"\(compare: behind\)\. Merge main and re-run, or wait"
    )) as refused:
        _run(1858, gh, git)
    assert not _merged(gh)
    # The group rule (#2919) refuses it too: 3af31061's lock-tests had failed at 16:15:05Z.
    assert ("Group rule (#2919): G = 6f66fd238325 (green), 1 commit(s) in G..H, so this landing would be 2 of 3; "
            "refused: required job 'lock-tests' of the Tests run on 3af31061bd34 (38428776331) already reported "
            "failure") in str(refused.value)
    assert _group_call(MAIN_TIP, SHA_3AF) not in gh.calls


def test_1866_landing_on_an_in_progress_main_is_refused():
    """Replay: #1866 landed (16:20:38Z) while 471432f3's and 3af31061's runs were in progress,
    on base 686840f6. Revert-proof: without the ancestry branch, it merges."""
    gh, git = _landing(1866, PR_1866, FILES_1866, CARD_1866, BASE_1866, main=RUNS_AT_1866, order=ORDER_AT_1866,
                       ancestry="behind", behind=(8, "2026-10-13T16:15:56Z"), jobs=JOBS_AT_1866)
    with pytest.raises(land_pr.LandError, match=r"check 10: main unverified at 471432f39b90: .*686840f602ee") as refused:
        _run(1866, gh, git)
    assert not _merged(gh)
    assert ("3 of 3; refused: required job 'lock-tests' of the Tests run on 3af31061bd34 (38428776331) already "
            "reported failure") in str(refused.value)


@pytest.mark.parametrize("ancestry", ["identical", "ahead"])
def test_a_base_that_contains_the_in_progress_head_lands(ancestry, capsys):
    """The ruling's throughput clause: a PR that has just merged main lands while main's run
    is in progress. Revert-proof: without the ancestry branch (refusing every in-progress
    head), it is refused."""
    gh, git = _landing(1218, PR_1218, FILES_1218, None, SHA_3AF, main=RUNS_AT_1858, order=ORDER_AT_1858,
                       ancestry=ancestry, behind=(0, None))
    assert _run(1218, gh, git) == 0
    assert _ancestry_call(SHA_3AF, SHA_3AF) in gh.calls
    assert "check 10: main's Tests run on 3af31061bd34 is in progress; the latest completed one (6f66fd238325)" in (
        capsys.readouterr().out
    )


def test_a_src_only_pr_still_has_its_base_read_by_check_10():
    """Check 11 skips a PR outside tests/, but check 10 needs its base whenever H is in
    progress. Revert-proof: if check 10 skipped the base read, this merges."""
    gh, git = _recording(1097, PR_1097, SQUASH_1097, FILES_1097, main=RUNS_AT_1858, main_order=ORDER_AT_1858)
    gh.responses[_log_call(_job("lock-tests"))] = "no checkout line\n"
    with pytest.raises(land_pr.LandError, match=r"check 10: the base #1097's required checks ran on .*could not be read"):
        _run(1097, gh, git)


@pytest.mark.parametrize("number, pr, files", [(1218, PR_1218, FILES_1218), (1097, PR_1097, FILES_1097)])
def test_any_pr_is_refused_while_main_is_red_471432f3(number, pr, files):
    """Replay: at 16:36Z, 471432f3's run is main's latest completed one, and red; no PR lands,
    whatever its base. Revert-proof: without the red branch, both merge."""
    gh, git = _recording(number, pr, "unused", files, main=RUNS_RED_471, main_order=ORDER_RED,
                         jobs={38429075356: JOBS_471})
    with pytest.raises(land_pr.LandError, match=(
        r"check 10: main is red: required job 'lock-tests' of its latest completed Tests run \(38429075356, "
        r"on 471432f39b90\) is failure.*'fixes-red-main'"
    )):
        _run(number, gh, git)
    assert not _merged(gh)


def test_latest_completed_is_by_commit_order_not_by_listing():
    """Two runs created in the same second list in either order (01e7d4a7 and 9e44756b, 17:03:27Z).
    The latest completed run is the newest COMMIT's: here X, green, not Y, red. Revert-proof:
    taking the first completed run in the listing refuses this PR as red."""
    tip, x, y = "a" * 40, "b" * 40, "c" * 40
    runs = [_run_row(3, y, "completed", "failure"), _run_row(2, tip, "in_progress", None), _run_row(1, x)]
    gh, git = _landing(1218, PR_1218, FILES_1218, None, tip, main=runs, order=(tip, x, y),
                       ancestry="identical", behind=(0, None))
    assert _run(1218, gh, git) == 0


def test_timed_out_required_job_is_red():
    """Revert-proof: judging only `failure` as red sends this to the re-run message."""
    gh, git = _recording(1218, PR_1218, SQUASH_1218, jobs={38373760364: _job_rows(suite={"conclusion": "timed_out"})})
    with pytest.raises(land_pr.LandError, match=r"check 10: main is red: required job 'suite' .* is timed_out\."):
        _run(1218, gh, git)


@pytest.mark.parametrize("conclusion", ["cancelled", "skipped", None])
def test_a_cancelled_or_skipped_required_job_asks_for_a_rerun(conclusion):
    """Coordinator ruling on #1898: no verdict is not a red main, but it is no proof either.
    Revert-proof: without the re-run branch, these land; treating them as red changes the message."""
    gh, git = _recording(1218, PR_1218, SQUASH_1218,
                         jobs={38373760364: _job_rows(**{"live-stock": {"conclusion": conclusion}})})
    with pytest.raises(land_pr.LandError) as refused:
        _run(1218, gh, git)
    message = str(refused.value)
    assert message.startswith(f"check 10: main unverified at {MAIN_TIP[:12]}: required job 'live-stock'")
    assert f"is {conclusion}, which proves nothing. Re-run main's Tests on {MAIN_TIP[:12]} (gh run rerun 38373760364)" in message
    assert re.search(r"\bred\b", message) is None, "a cancelled or skipped job does not make main red"
    assert not _merged(gh)


@pytest.mark.parametrize("name", ["qt-window-tests", "app-tests", "subprocess-tests", "docs-check"])
def test_a_red_non_required_job_does_not_block(name, capsys):
    """Coordinator ruling on #1898: only the five required jobs judge main. The run's own
    conclusion is failure. Revert-proof: judging the run's conclusion, or every job, refuses."""
    jobs = _job_rows()
    jobs = {"total": jobs["total"] + 1, "jobs": [*jobs["jobs"], {"name": name, "status": "completed", "conclusion": "failure"}]}
    gh, git = _recording(1218, PR_1218, SQUASH_1218, main=[_run_row(38373760364, MAIN_TIP, "completed", "failure")],
                         jobs={38373760364: jobs})
    assert _run(1218, gh, git) == 0
    assert f"check 10: main's Tests run on its head {MAIN_TIP[:12]} is green." in capsys.readouterr().out


def test_a_slow_non_required_job_does_not_leave_main_unverified(capsys):
    """Reviewer add-on: "completed" means the five required jobs finished. H's run is still
    in_progress because qt-window-tests is; the five are green, so H is judged and the PR (whose
    base does NOT contain H) lands without the ancestry read. Revert-proof: defining completed
    by the run's status refuses it as "main unverified at H"."""
    tip = "e" * 40
    jobs = _job_rows(**{"qt-window-tests": {"status": "in_progress", "conclusion": None}})
    gh, git = _recording(1218, PR_1218, SQUASH_1218, main=[_run_row(7, tip, "in_progress", None), RUN_6F66],
                         main_order=(tip, MAIN_TIP), jobs={7: jobs})
    assert _run(1218, gh, git) == 0
    assert not any(call.startswith(f"api repos/{{owner}}/{{repo}}/compare/{tip}") for call in gh.calls)
    assert f"check 10: main's Tests run on its head {tip[:12]} is green." in capsys.readouterr().out


def test_a_required_job_still_running_keeps_the_head_in_progress():
    """The converse: one of the five still running is not completed, so the ancestry rule
    applies (base FRESH_BASE does not contain H here)."""
    tip = "e" * 40
    jobs = _job_rows(suite={"status": "in_progress", "conclusion": None})
    gh, git = _recording(1218, PR_1218, SQUASH_1218, main=[_run_row(7, tip, "in_progress", None), RUN_6F66],
                         main_order=(tip, MAIN_TIP), jobs={7: jobs})
    gh.responses[_ancestry_call(tip, FRESH_BASE)] = "behind\n"
    gh.responses[_group_call(MAIN_TIP, tip)] = _group_listing([tip], ["src/apeGmsh/studio/_api_index.json"])
    with pytest.raises(land_pr.LandError, match=(
        r"check 10: main unverified at eeeeeeeeeeee: its Tests run is in progress.*"
        r"refused: files overlap G\.\.H on src/apeGmsh/studio/_api_index\.json"
    )):
        _run(1218, gh, git)


def test_a_run_missing_a_required_job_is_not_completed():
    """Fail closed: a completed run that lacks `live-stock` (a renamed job, say) proves nothing;
    the walk finds no completed commit. Revert-proof: without the all-five test, it lands."""
    jobs = _job_rows()
    jobs = {"total": 5, "jobs": [job for job in jobs["jobs"] if job["name"] != "live-stock"]}
    gh, git = _recording(1218, PR_1218, SQUASH_1218, jobs={38373760364: jobs})
    with pytest.raises(land_pr.LandError, match=r"check 10: main unverified at 6f66fd238325: none of main's last 1"):
        _run(1218, gh, git)


def test_a_truncated_jobs_page_refuses():
    jobs = _job_rows()
    gh, git = _recording(1218, PR_1218, SQUASH_1218, jobs={38373760364: {**jobs, "total": 101}})
    with pytest.raises(land_pr.LandError, match=r"check 10: main unverified: .*jobs page is truncated"):
        _run(1218, gh, git)


def test_no_run_for_main_head_refuses():
    """H was pushed but its Tests run has not been created (or is off the page). Revert-proof:
    without the no-run branch, the PR is judged on 6f66fd23's green run and merges."""
    tip = "d" * 40
    gh, git = _landing(1218, PR_1218, FILES_1218, None, tip, main=[RUN_6F66], order=(tip, MAIN_TIP),
                       ancestry="identical", behind=(0, None))
    with pytest.raises(land_pr.LandError, match=r"check 10: main unverified at dddddddddddd: no Tests run on main's head"):
        _run(1218, gh, git)


def test_no_completed_run_refuses():
    """Revert-proof: without the no-completed branch, this raises a TypeError, not a refusal."""
    gh, git = _recording(1218, PR_1218, SQUASH_1218, main=[_run_row(1, MAIN_TIP, "in_progress", None)])
    with pytest.raises(land_pr.LandError, match=r"check 10: main unverified at 6f66fd238325: none of main's last 1"):
        _run(1218, gh, git)


@pytest.mark.parametrize("call, response, message", [
    pytest.param(MAIN_COMMITS_CALL, None, r"CalledProcessError", id="commits-call-fails"),
    pytest.param(MAIN_RUNS_CALL, None, r"CalledProcessError", id="runs-call-fails"),
    pytest.param(MAIN_COMMITS_CALL, '["main"]', r"main's commits read", id="commits-garbled"),
    pytest.param(MAIN_COMMITS_CALL, "[]", r"main's commits read", id="commits-empty"),
    pytest.param(MAIN_RUNS_CALL, '[{"id": 1}]', r"KeyError", id="runs-garbled"),
])
def test_a_failed_or_garbled_main_read_refuses(call, response, message):
    """Fail closed, one bounded read each, no retry. Revert-proof: without the try/except
    (or the sha validation), these raise a non-LandError or merge."""
    gh, git = _recording(1218, PR_1218, SQUASH_1218)
    if response is None:
        gh = Flaky(gh.responses, call, 99)
    else:
        gh.responses[call] = response
    with pytest.raises(land_pr.LandError, match=rf"check 10: main unverified: .*{message}"):
        _run(1218, gh, git)
    assert not _merged(gh)
    if response is None:
        assert gh.failed == 1


def test_a_failed_ancestry_read_refuses():
    gh, git = _landing(1218, PR_1218, FILES_1218, None, SHA_3AF, main=RUNS_AT_1858, order=ORDER_AT_1858,
                       ancestry="identical", behind=(0, None))
    gh = Flaky(gh.responses, _ancestry_call(SHA_3AF, SHA_3AF), 99)
    with pytest.raises(land_pr.LandError, match=r"check 10: main unverified at 3af31061bd34: compare with .*failed"):
        _run(1218, gh, git)


# == The group rule (#2919): up to three file-disjoint landings per verified main run ======
# The owner's ruling of 2026-11-12 on #2919. The replays reuse the 2026-10-13 sequence: G is
# 6f66fd23 (green), then 3af31061 (#1698), 471432f3 (#1858) and 1acff395 (#1866) landed on it.
# G..H below is what `compare/6f66fd23...<H>` returns today, recorded 2026-11-12. The accepted
# cases are a counterfactual on those SHAs and files: every required job of G..H still running,
# where in fact 3af31061's lock-tests had already failed (the #1858/#1866 replays above).
#: compare/6f66fd23...3af31061 and compare/6f66fd23...471432f3, recorded.
G_TO_3AF = _group_listing([SHA_3AF], FILES_1698)
G_TO_471 = _group_listing([SHA_3AF, SHA_471], [
    "AGENTS.md", "architecture/fork-divergence-roster.md", "changelog.d/f3f-sanisand-flip-pin.md",
    "changelog.d/land-pr-owned-files.md", "internal_docs/program/slice_card.md", "scripts/land_pr.py",
    "tests/opensees/integration_ladruno/test_ladruno_sanisand_live.py", "tests/test_land_pr.py",
])
ORDER_AT_4TH = (SHA_1ACF, SHA_471, SHA_3AF, MAIN_TIP)
RUNS_AT_4TH = [_run_row(38429723003, SHA_1ACF, "in_progress", None), *RUNS_AT_1866]


def _second():
    """#1858 landing on 3af31061, a group of 2 on G (6f66fd23)."""
    gh, git = _landing(1858, PR_1858, FILES_1858, CARD_1858, BASE_1858, main=RUNS_AT_1858, order=ORDER_AT_1858,
                       ancestry="behind", behind=(9, "2026-10-13T16:13:47Z"))
    gh.responses[_group_call(MAIN_TIP, SHA_3AF)] = G_TO_3AF
    return gh, git


def test_group_of_one_is_a_landing_on_the_verified_head(capsys):
    """Landing 1 on G: main's head is G and its run is green, so no G..H is read."""
    gh, git = _landing(1858, PR_1858, FILES_1858, CARD_1858, BASE_1858, main=[RUN_6F66, RUN_53F1],
                       order=(MAIN_TIP, SHA_53F), ancestry="behind", behind=(1, "2026-10-13T09:04:47Z"))
    assert _run(1858, gh, git) == 0
    assert f"check 10: main's Tests run on its head {MAIN_TIP[:12]} is green." in capsys.readouterr().out
    assert not any("/compare/" + MAIN_TIP in call for call in gh.calls)


def test_group_of_two_lands(capsys):
    """#1858 on 3af31061, base a46fe539 (without it), files disjoint from #1698's. Revert-proof:
    without the group rule, check 10 refuses it as in #1877."""
    gh, git = _second()
    assert _run(1858, gh, git) == 0
    assert _merged(gh)
    assert (
        "check 10: main's Tests run on 3af31061bd34 is in progress and #1858's checks ran on a base without it; "
        "admitted by the group rule (#2919): G = 6f66fd238325 (green), 1 commit(s) in G..H, so this landing "
        "would be 2 of 3; files: disjoint from G..H's 3."
    ) in capsys.readouterr().out


def test_group_of_three_lands(capsys):
    """#1866 on 471432f3: G..H is 3af31061 and 471432f3, and #1866's files are disjoint from both."""
    gh, git = _landing(1866, PR_1866, FILES_1866, CARD_1866, BASE_1866, main=RUNS_AT_1866, order=ORDER_AT_1866,
                       ancestry="behind", behind=(8, "2026-10-13T16:15:56Z"))
    gh.responses[_group_call(MAIN_TIP, SHA_471)] = G_TO_471
    assert _run(1866, gh, git) == 0
    assert "2 commit(s) in G..H, so this landing would be 3 of 3; files: disjoint from G..H's 8." in (
        capsys.readouterr().out
    )


def test_a_fourth_landing_on_g_is_refused():
    """1acff395 (#1866) is H, three commits sit in G..H: a src-only, disjoint PR is still refused,
    and G..H is not read. Revert-proof: with GROUP_MAX unchecked, the unrecorded read fails."""
    gh, git = _recording(1097, PR_1097, SQUASH_1097, FILES_1097, main=RUNS_AT_4TH, main_order=ORDER_AT_4TH)
    gh.responses[_ancestry_call(SHA_1ACF, FRESH_BASE)] = "behind\n"
    with pytest.raises(land_pr.LandError) as refused:
        _run(1097, gh, git)
    message = str(refused.value)
    assert message.startswith("check 10: main unverified at 1acff395a9cf: its Tests run is in progress")
    assert message.endswith(
        "Group rule (#2919): G = 6f66fd238325 (green), 3 commit(s) in G..H, so this landing would be 4 of 3; "
        "refused: the group on G is full; files: not read."
    )
    assert not any(call.startswith(f"api repos/{{owner}}/{{repo}}/compare/{MAIN_TIP}") for call in gh.calls)
    assert not _merged(gh)


@pytest.mark.parametrize("row, shared", [
    pytest.param(_row("scripts/land_pr.py"), "scripts/land_pr.py", id="edits-a-g-h-file"),
    pytest.param(_row("architecture/roster.md", "renamed", "architecture/fork-divergence-roster.md"),
                 "architecture/fork-divergence-roster.md", id="renames-a-g-h-file"),
])
def test_a_pr_that_overlaps_g_h_is_refused(row, shared):
    """At the third slot (G..H = 3af31061, 471432f3), a PR that edits or renames a file G..H
    changed is refused, naming it. Revert-proof: without the disjointness test, both merge."""
    pr = {**PR_1866, "labels": [], "body": ""}  # not a program PR, so check 9 reads no card
    gh, git = _landing(1866, pr, FILES_1866, None, BASE_1866, main=RUNS_AT_1866, order=ORDER_AT_1866,
                       ancestry="behind", behind=(8, "2026-10-13T16:15:56Z"))
    gh.responses[_files_call(1866)] = "".join(r + "\n" for r in (row, _row("changelog.d/x.md")))
    gh.responses[_group_call(MAIN_TIP, SHA_471)] = G_TO_471
    with pytest.raises(land_pr.LandError, match=(
        rf"would be 3 of 3; refused: files overlap G\.\.H on {re.escape(shared)}\.$"
    )):
        _run(1866, gh, git)
    assert not _merged(gh)


def test_a_red_g_refuses_before_the_group_rule():
    """G is 471432f3, red; H (1acff395) is in progress and the PR's base lacks it. The group rule
    is never consulted. Revert-proof: a group rule ahead of the red test would read G..H."""
    gh, git = _recording(1097, PR_1097, SQUASH_1097, FILES_1097, main=RUNS_RED_471, main_order=ORDER_RED,
                         jobs={38429075356: JOBS_471})
    gh.responses[_ancestry_call(SHA_1ACF, FRESH_BASE)] = "behind\n"
    with pytest.raises(land_pr.LandError, match=r"check 10: main is red: required job 'lock-tests'"):
        _run(1097, gh, git)
    assert not any(call.endswith(f"--jq {land_pr.GROUP_JQ}") for call in gh.calls)
    assert not _merged(gh)


@pytest.mark.parametrize("response, why", [
    pytest.param(None, "CalledProcessError", id="read-fails"),
    pytest.param('{"status": "ahead"}', "KeyError", id="garbled"),
    pytest.param(_group_listing([SHA_3AF], FILES_1698, status="diverged", behind=1), "compare reads diverged",
                 id="diverged"),
    pytest.param(_group_listing([SHA_3AF], FILES_1698, ahead=2), "ahead 2", id="ahead-disagrees-with-order"),
    pytest.param(_group_listing([SHA_471], FILES_1698), "commits ..471432f39b90..", id="other-commits"),
    pytest.param(_group_listing([SHA_3AF], []), "lists 0 file", id="no-files"),
    pytest.param(_group_listing([SHA_3AF], [f"f{i}.py" for i in range(300)]), "lists 300 file", id="capped"),
])
def test_an_unreadable_g_h_refuses(response, why):
    """Fail closed: a G..H that cannot be read, or disagrees with main's commit order, refuses.
    Revert-proof: without the try/except or the consistency test, these raise a non-LandError or merge."""
    gh, git = _second()
    if response is None:
        gh = Flaky(gh.responses, _group_call(MAIN_TIP, SHA_3AF), 99)
    else:
        gh.responses[_group_call(MAIN_TIP, SHA_3AF)] = response
    with pytest.raises(land_pr.LandError, match=(
        rf"check 10: main unverified at 3af31061bd34: G\.\.H \(6f66fd238325\.\.\.3af31061bd34\) could not be "
        rf"read \(.*{why}"
    )):
        _run(1858, gh, git)
    assert not _merged(gh)


class Moving(Replay):
    """main's commit list moves to `later` after its first read: a landing raced the checks."""

    def __init__(self, responses, later):
        super().__init__(responses)
        self.later = later

    def __call__(self, args):
        if " ".join(args) == MAIN_COMMITS_CALL and MAIN_COMMITS_CALL in self.calls:
            self.calls.append(MAIN_COMMITS_CALL)
            return json.dumps(list(self.later))
        return super().__call__(args)


def test_main_moving_after_a_group_admission_refuses_the_merge():
    """471432f3 lands between check 10 (which judged G..H = 3af31061) and #1858's merge: the
    picture is stale, so the merge is refused. Revert-proof: without `confirm_group_tip`, it merges."""
    gh, git = _second()
    gh = Moving(gh.responses, ORDER_AT_1866)
    with pytest.raises(land_pr.LandError, match=(
        r"check 10: main moved from 3af31061bd34 to 471432f39b90 after check 10 admitted #1858 by the group "
        r"rule, so its picture of G\.\.H is stale"
    )):
        _run(1858, gh, git)
    assert not _merged(gh)


def test_the_head_is_re_read_only_for_a_group_admission():
    """A group admission reads main's commits twice (check 10, then before the merge); a dry run and
    a landing on a green head read them once."""
    gh, git = _second()
    assert _run(1858, gh, git, dry_run=True) == 0
    assert gh.calls.count(MAIN_COMMITS_CALL) == 1
    gh, git = _second()
    assert _run(1858, gh, git) == 0
    assert gh.calls.count(MAIN_COMMITS_CALL) == 2
    gh, git = _recording(1218, PR_1218, SQUASH_1218)
    assert _run(1218, gh, git) == 0
    assert gh.calls.count(MAIN_COMMITS_CALL) == 1


def test_only_tests_yml_push_runs_are_read():
    """Review of #1898, point 1: deps-canary's scheduled `suite` (check suite 104084451041 on
    6f66fd23) must not count; only tests.yml's push runs do."""
    assert "/actions/workflows/tests.yml/runs?branch=main&event=push&" in land_pr.MAIN_RUNS


def test_fixes_red_main_label_admits_the_fix(capsys):
    """The named override: the fix (or the revert) lands on a red main. Revert-proof:
    without the override branch, it is refused as red."""
    pr = {**PR_1218, "labels": [{"name": land_pr.FIXES_RED_MAIN}]}
    gh, git = _recording(1218, pr, SQUASH_1218, main=RUNS_RED_471, main_order=ORDER_RED)
    assert _run(1218, gh, git) == 0
    assert MAIN_COMMITS_CALL not in gh.calls and MAIN_RUNS_CALL not in gh.calls
    assert "check 10: OVERRIDDEN by the 'fixes-red-main' label" in capsys.readouterr().out


def test_fixes_red_main_does_not_lift_check_11():
    """The override is check 10's alone: a stale base still refuses. Revert-proof: without
    `check_fresh_base`, it merges."""
    pr = {**PR_1218, "labels": [{"name": land_pr.FIXES_RED_MAIN}]}
    gh, git = _recording(1218, pr, SQUASH_1218, behind=(land_pr.STALE_COMMITS + 1, STARTED))
    with pytest.raises(land_pr.LandError, match=r"check 11: "):
        _run(1218, gh, git)


def test_green_main_and_fresh_base_land(capsys):
    """Revert-proof: without `check_main_green` or `check_fresh_base`, its line is not printed."""
    gh, git = _recording(1218, PR_1218, SQUASH_1218)
    assert _run(1218, gh, git) == 0
    out = capsys.readouterr().out
    assert f"check 10: main's Tests run on its head {MAIN_TIP[:12]} is green." in out
    assert f"check 11: run {RUN_ID} (job {JOB_IDS['lock-tests']}) ran on base ffffffffffff, 0 commit(s)" in out


@pytest.mark.parametrize("behind, refused", [
    pytest.param((land_pr.STALE_COMMITS, "2026-10-14T09:59:00Z"), False, id="N-commits-23h59"),
    pytest.param((land_pr.STALE_COMMITS + 1, "2026-10-13T10:30:00Z"), True, id="N+1-commits"),
    pytest.param((1, "2026-10-14T10:01:00Z"), True, id="1-commit-24h01"),
    pytest.param((0, None), False, id="current"),
])
def test_stale_base_limits(behind, refused, capsys):
    """N commits and 24 h, from the checks' start to main's tip. Revert-proof: without
    `check_fresh_base`, the refused cases merge and the others print no check-11 line."""
    gh, git = _recording(1218, PR_1218, SQUASH_1218, behind=behind)
    if refused:
        with pytest.raises(land_pr.LandError, match=r"check 11: .*limits: 10 commits, 24 h"):
            _run(1218, gh, git)
    else:
        assert _run(1218, gh, git) == 0
        assert f"ran on base ffffffffffff, {behind[0]} commit(s)" in capsys.readouterr().out


@pytest.mark.parametrize("path", ["internal_docs/program/retirement_ledger.toml", "tests/test_x.py"])
def test_a_ledger_or_tests_edit_on_a_stale_base_refuses(path):
    """The ledger is outside tests/ but is a BASELINE file. Revert-proof: without
    `check_fresh_base`, both merge."""
    pr = {**PR_1218, "labels": [{"name": land_pr.HUMAN_GATE}]}
    gh, git = _d4([_row(path)], pr=pr, behind=BEHIND_1698)
    with pytest.raises(land_pr.LandError, match=rf"check 11: #1218 touches {path} .*68 commit"):
        _run(1218, gh, git)


def test_a_pr_outside_tests_and_baseline_skips_check_11(capsys):
    """No log is read for a src-only PR on a stale base. Revert-proof: without
    `check_fresh_base`, the 'neither' line is not printed."""
    gh, git = _recording(1097, PR_1097, SQUASH_1097, FILES_1097, behind=BEHIND_1698)
    assert _run(1097, gh, git) == 0
    assert not any("/logs" in c for c in gh.calls)
    assert "check 11: #1097 touches neither tests/ nor a baseline file" in capsys.readouterr().out


@pytest.mark.parametrize("log", [
    pytest.param("2026-10-13T10:00:05Z HEAD is now at 54b621b Some other commit\n", id="no-checkout-line"),
    pytest.param(_checkout("0" * 40), id="another-head"),
    pytest.param("", id="empty-log"),
])
def test_an_unreadable_base_refuses(log):
    """Fail closed: a log that does not name this head's merge ref is not a fresh base.
    Revert-proof: without `check_fresh_base`, each merges."""
    gh, git = _recording(1218, PR_1218, SQUASH_1218)
    gh.responses[_log_call(_job("lock-tests"))] = log
    with pytest.raises(land_pr.LandError, match=r"check 11: the base #1218's required checks ran on .*could not be read"):
        _run(1218, gh, git)
    assert not _merged(gh)


ESC_LINE = "2026-10-13T10:00:04.0000000Z \x1b[36;1mgit checkout --progress\x1b[0m\n"


class LogGh(Replay):
    """A gh for the job-log read. `mode` is 'rejected' (2.96: unknown flag), 'needed' (2.97+: a
    flagless read of a body with ESC fails) or 'dead' (every log read fails). #2629."""

    def __init__(self, responses, mode):
        super().__init__(responses)
        self.mode = mode

    def __call__(self, args):
        key = " ".join(args)
        if "/logs" not in key:
            return super().__call__(args)
        flagged = "--allow-escape-sequences" in args
        if self.mode == "dead" or (self.mode == "rejected" and flagged):
            self.calls.append(key)
            raise land_pr.subprocess.CalledProcessError(1, ["gh", *args])
        out = super().__call__([a for a in args if a != "--allow-escape-sequences"])
        self.calls[-1] = key
        if self.mode == "needed" and not flagged and "\x1b" in out:
            raise land_pr.subprocess.CalledProcessError(1, ["gh", *args])
        return out


def _gh_with_escapes(mode):
    gh, git = _recording(1218, PR_1218, SQUASH_1218)
    for key, text in list(gh.responses.items()):
        if "/logs" in key:
            gh.responses[key] = ESC_LINE + text
    assert land_pr._CHECKOUT.search(ESC_LINE + _checkout("a" * 40))
    return LogGh(gh.responses, mode), git


@pytest.mark.parametrize("mode, flagged", [("rejected", False), ("needed", True)])
def test_check_11_reads_the_base_on_both_gh_behaviours(mode, flagged):
    """gh 2.96 rejects --allow-escape-sequences; gh 2.97+ needs it for a log with ESC bytes.
    Revert-proof: always-flag fails 'rejected'; never-flag fails 'needed'."""
    gh, git = _gh_with_escapes(mode)
    assert land_pr.land(1218, gh, git, sleep=lambda _s: None) == 0
    assert any("--allow-escape-sequences" in c for c in gh.calls) is flagged


def test_a_failed_log_read_refuses():
    """Both the flagless and the flagged read fail. Revert-proof: without `check_fresh_base`, it merges."""
    gh, git = _gh_with_escapes("dead")
    with pytest.raises(land_pr.LandError, match=r"check 11: .*could not be read \(CalledProcessError"):
        _run(1218, gh, git)
    assert not _merged(gh)


def test_a_required_status_context_cannot_prove_its_base():
    """A required check reported as a commit status names no Actions job. Revert-proof:
    without `check_fresh_base`, it merges."""
    rollup = [_context("lock-tests", "SUCCESS"), *_rollup(names=land_pr.REQUIRED_CHECKS[1:])]
    gh, git = _recording(1218, {**PR_1218, "statusCheckRollup": rollup}, SQUASH_1218)
    with pytest.raises(land_pr.LandError, match=r"check 11: required check 'lock-tests' names no Actions job"):
        _run(1218, gh, git)


def test_every_workflow_run_is_judged_the_stale_one_refuses():
    """A second run of the required checks (after a reopen, say) does not hide a stale one,
    as check 6 judges every run. Revert-proof: without `check_fresh_base`, it merges."""
    stale_run = "37000000001"
    rollup = [*_rollup(), *[dict(run, detailsUrl=_job(run["name"], stale_run)) for run in _rollup()]]
    gh, git = _recording(1218, {**PR_1218, "statusCheckRollup": rollup}, SQUASH_1218)
    gh.responses[_log_call(_job("lock-tests", stale_run))] = _checkout(PR_1218["headRefOid"], BASE_1698)
    gh.responses[_behind_call(BASE_1698)] = json.dumps(list(BEHIND_1698))
    with pytest.raises(land_pr.LandError, match=rf"check 11: .*run {stale_run} .*68 commit"):
        _run(1218, gh, git)


# --- #2145 (lesson #1985): --check-card prints the parsed Owned set and the skipped amendments ------
CARD_CHECK = "### Owned files\n- `scripts/a.py`\n\n### Done when\nok\n"
POSITIVE_AMENDMENT = {"body": "**Card amendment** also owns:\n- `scripts/b.py`"}
NEGATED_AMENDMENT = {"body": "**Card amendment** Do not touch:\n- `scripts/c.py`"}


def _card_gh(body, comments):
    return Replay({"issue view 2000 --json body,comments": json.dumps({"body": body, "comments": comments})})


def test_check_card_prints_owned_set_and_negated_amendment_with_its_word(monkeypatch, capsys):
    monkeypatch.setattr(land_pr, "run_gh", _card_gh(CARD_CHECK, [POSITIVE_AMENDMENT, NEGATED_AMENDMENT]))
    monkeypatch.setattr(land_pr, "run_git", Replay({LS_TREE: TREE}))
    assert land_pr.main(["--check-card", "2000"]) == 1  # a skipped amendment path is loud (#2326)
    out = capsys.readouterr().out
    assert "  scripts/a.py" in out and "  scripts/b.py" in out
    assert "  scripts/c.py" not in out
    assert "skipped (negation 'not'): - `scripts/c.py`" in out


def test_check_card_never_calls_pr_endpoints_or_merges(monkeypatch):
    gh = _card_gh(CARD_CHECK, [])
    monkeypatch.setattr(land_pr, "run_gh", gh)
    monkeypatch.setattr(land_pr, "run_git", Replay({LS_TREE: TREE}))
    assert land_pr.main(["--check-card", "2000"]) == 0
    assert gh.calls == ["issue view 2000 --json body,comments"]


def test_check_card_without_an_owned_section_exits_1(monkeypatch, capsys):
    monkeypatch.setattr(land_pr, "run_gh", _card_gh("### Goal\nnothing owned here\n", []))
    monkeypatch.setattr(land_pr, "run_git", Replay({LS_TREE: TREE}))
    assert land_pr.main(["--check-card", "2000"]) == 1
    assert "no '### Owned files' section" in capsys.readouterr().out


@pytest.mark.parametrize("extra", [["--dry-run"], ["--verify-only"], ["--owned-only"], ["1218"]])
def test_check_card_combined_with_a_mode_flag_is_a_usage_error(extra, capsys):
    with pytest.raises(SystemExit) as exc:
        land_pr.main(["--check-card", "2000", *extra])
    assert exc.value.code == 2
    assert "--check-card" in capsys.readouterr().err


# --- #2057: a cp1252 console must not crash the gate on non-ASCII card text ---------------------
def test_check_card_survives_a_cp1252_stdout_with_a_sigma_2057(monkeypatch):
    import io

    sigma = {"body": "**Card amendment** Do not touch:\n- `scripts/c.py`, sigma σ."}
    monkeypatch.setattr(land_pr, "run_gh", _card_gh(CARD_CHECK, [sigma]))
    monkeypatch.setattr(land_pr, "run_git", Replay({LS_TREE: TREE}))
    raw = io.BytesIO()
    wrapper = io.TextIOWrapper(raw, encoding="cp1252", newline="")
    monkeypatch.setattr(sys, "stdout", wrapper)
    assert land_pr.main(["--check-card", "2000"]) == 1  # the skipped amendment line exits 1 (#2326)
    wrapper.flush()
    assert b"sigma ?" in raw.getvalue()


@pytest.mark.parametrize(
    "current,want", [(None, ":replace"), ("utf-8", "utf-8:replace"), ("cp1252:strict", "cp1252:replace")]
)
def test_the_child_gets_a_replace_error_handler_2057(current, want):
    assert land_pr._safe_io_encoding(current) == want


# --- #2176 (lesson #2143): check 12, a FORK_PIN change needs a green live-fork dispatch run -----------
#: #2138's real changed-file list shape: FORK_PIN among source, test and doc files. Its head had no
#: live-fork workflow_dispatch run, and the fork lane went red that night (#2143).
FILES_2138 = ["FORK_PIN", "src/apeGmsh/opensees/apesees.py", "tests/opensees/unit/test_ladruno_membrane.py",
              "docs/concepts/backend-capabilities.md"]
HEAD_2138 = "faf13bc214672fdf212907b6054bbc1477ceed7d"


def _fork_run(head, status="completed", conclusion="success"):
    return {"databaseId": 41, "status": status, "conclusion": conclusion, "headSha": head,
            "url": "https://github.com/nmorabowen/apeGmsh/actions/runs/41"}


def _pin_call(head):
    return ("run list --workflow live-fork.yml --event workflow_dispatch --commit "
            f"{head} --json {land_pr.LIVE_FORK_RUNS_JSON}")


def _green_fork_run(gh, pr):
    """Record a green live-fork dispatch on `pr`'s head, for a PR check 12 applies to."""
    gh.responses[_pin_call(pr["headRefOid"])] = json.dumps([_fork_run(pr["headRefOid"])])


def _pin_pr(files=FILES_2138, runs=(), pr=PR_1218):
    pr = {**pr, "headRefOid": HEAD_2138}
    gh, git = _recording(1218, pr, SQUASH_1218, files=files)
    gh.responses[_pin_call(HEAD_2138)] = json.dumps(list(runs))
    return gh, git


def test_2138_shape_without_a_dispatch_run_is_refused_naming_the_command():
    """Revert-proof: with check_fork_pin removed from `check`, this merges."""
    gh, git = _pin_pr(runs=[])
    with pytest.raises(land_pr.LandError, match=r"check 12: .*no live-fork workflow_dispatch run.*workflow run live-fork\.yml --ref "):
        _run(1218, gh, git)
    assert not _merged(gh)


@pytest.mark.parametrize("run, message", [
    (_fork_run(HEAD_2138, status="in_progress", conclusion=None), r"is in_progress, not completed"),
    (_fork_run(HEAD_2138, conclusion="failure"), r"concluded failure .*actions/runs/41"),
    (_fork_run("0" * 40), r"no live-fork workflow_dispatch run"),  # green, but on another sha
])
def test_fork_pin_refuses_unfinished_failed_or_foreign_runs(run, message):
    gh, git = _pin_pr(runs=[run])
    with pytest.raises(land_pr.LandError, match=rf"check 12: .*{message}"):
        _run(1218, gh, git)


def test_fork_pin_with_a_green_dispatch_on_the_head_lands(capsys):
    gh, git = _pin_pr(runs=[_fork_run(HEAD_2138)])
    assert _run(1218, gh, git, dry_run=True) == 0
    assert "check 12: FORK_PIN changed; live-fork dispatch run" in capsys.readouterr().out


@pytest.mark.parametrize("labels", [["scope-ok"], ["human-gate"], ["program", "scope-ok", "human-gate"]])
def test_no_label_overrides_check_12(labels):
    pr = {**PR_1218, "labels": [{"name": n} for n in labels]}
    gh, git = _pin_pr(runs=[], pr=pr)
    with pytest.raises(land_pr.LandError, match="check 12"):
        _run(1218, gh, git)


def test_a_pr_without_fork_pin_makes_no_run_list_call():
    gh, git = _recording(1218, PR_1218, SQUASH_1218)
    assert _run(1218, gh, git, dry_run=True) == 0
    assert not any(call.startswith("run list") for call in gh.calls)


def _numbered(run, run_id):
    return {**run, "databaseId": run_id}


@pytest.mark.parametrize("runs, outcome", [
    ([_numbered(_fork_run(HEAD_2138, conclusion="failure"), 40), _numbered(_fork_run(HEAD_2138), 41)], None),
    ([_numbered(_fork_run(HEAD_2138, conclusion="cancelled"), 40), _numbered(_fork_run(HEAD_2138), 41)], None),
    ([_numbered(_fork_run(HEAD_2138), 41), _numbered(_fork_run(HEAD_2138, conclusion="failure"), 40)], None),
    ([_numbered(_fork_run(HEAD_2138), 40), _numbered(_fork_run(HEAD_2138, conclusion="failure"), 41)],
     r"newest .*concluded failure .*gh run rerun 41.*workflow run live-fork\.yml --ref "),
    ([_numbered(_fork_run(HEAD_2138), 40), _numbered(_fork_run(HEAD_2138, status="in_progress", conclusion=None), 41)],
     r"newest .*is in_progress"),
])
def test_only_the_newest_dispatch_run_is_judged(runs, outcome):
    gh, git = _pin_pr(runs=runs)
    if outcome is None:
        assert _run(1218, gh, git, dry_run=True) == 0
    else:
        with pytest.raises(land_pr.LandError, match=rf"check 12: the {outcome}"):
            _run(1218, gh, git)


@pytest.mark.parametrize("row", [
    json.dumps(["tools/PIN", "renamed", "FORK_PIN", 0, None]),
    json.dumps(["FORK_PIN", "removed", None, 1, "@@ -1 +0,0 @@\n-abc"]),
], ids=["renamed-away", "deleted"])
def test_fork_pin_renamed_or_deleted_with_no_run_is_refused(row):
    gh, git = _recording(1218, {**PR_1218, "headRefOid": HEAD_2138}, SQUASH_1218, rows=[row])
    gh.responses[_pin_call(HEAD_2138)] = "[]"
    with pytest.raises(land_pr.LandError, match="check 12"):
        _run(1218, gh, git)


# --- #3023 (#2889 -> #2907): check 12 also covers fork-only tests and src -------------------------
#: #2889's shape: a fork-marked test the stock lanes skip. It merged green and left live-fork red.
MARKED = "import pytest\n\n\n@pytest.mark.ladruno_fork\ndef test_fork_only():\n    pass\n"
MODULE_MARKED = "import pytest\n\npytestmark = [pytest.mark.live, pytest.mark.ladruno_fork]\n"
#: tests/conftest.py names the marker without applying it.
NAMES_ONLY = 'def pytest_runtest_setup(item):\n    if item.get_closest_marker("ladruno_fork") is None:\n        return\n'
FORK_TEST = "tests/opensees/integration/test_md_stage_ladruno_at_pin.py"


def _fork_pr(rows, shows=None, base_shows=None, runs=None, pr=PR_1218):
    pr = {**pr, "headRefOid": HEAD_2138}
    gh, git = _recording(1218, pr, SQUASH_1218, rows=rows, shows=shows)
    git.responses.update({f"show origin/main:{p}": text for p, text in (base_shows or {}).items()})
    if runs is not None:
        gh.responses[_pin_call(HEAD_2138)] = json.dumps(list(runs))
    return gh, git


@pytest.mark.parametrize("rows, shows, base_shows", [
    pytest.param([_row(FORK_TEST)], {FORK_TEST: MARKED}, None, id="marked-test-2889"),
    pytest.param([_row("tests/a/test_m.py")], {"tests/a/test_m.py": MODULE_MARKED}, None, id="module-pytestmark"),
    pytest.param([_row(FORK_TEST, "removed")], None, {FORK_TEST: MARKED}, id="deleted-marked"),
    pytest.param([_row("tests/b/test_new.py", "renamed", FORK_TEST)], None, {FORK_TEST: MARKED}, id="renamed-away"),
    pytest.param([_row(FORK_TEST, "renamed", "tests/b/test_old.py")], {FORK_TEST: MARKED}, None, id="renamed-to"),
    pytest.param([_row("tests/opensees/integration_ladruno/conftest.py")], None, None, id="integration-ladruno"),
    pytest.param([_row("tests/opensees/integration_ladruno/data/deck.tcl")], None, None, id="integration-ladruno-data"),
    pytest.param([_row("tests/x/test_a.py", "renamed", "tests/opensees/integration_ladruno/test_a.py")], None, None,
                 id="renamed-out-of-integration-ladruno"),
    pytest.param([_row("src/apeGmsh/opensees/LadrunoBrick.py")], None, None, id="src-ladruno-any-case"),
    pytest.param([_row("src/apeGmsh/results/readers/_ladruno.py", "removed")], None, None, id="src-ladruno-deleted"),
])
def test_a_fork_only_change_without_a_dispatch_run_is_refused_3023(rows, shows, base_shows):
    """Revert-proof: with `_fork_only` returning [] (main's check 12), every case merges."""
    gh, git = _fork_pr(rows, shows, base_shows, runs=[])
    with pytest.raises(land_pr.LandError, match=(
        r"check 12: #1218 changes fork-only files \(.+\) but no live-fork workflow_dispatch run .*"
        r"#2889 -> #2907.*`gh workflow run live-fork\.yml --ref "
    )):
        _run(1218, gh, git)
    assert not _merged(gh)


def test_the_refusal_names_the_triggering_files_3023():
    rows = [_row("docs/a.md"), _row(FORK_TEST), _row("src/apeGmsh/x/ladruno_io.py"), _row("tests/a/test_s.py")]
    gh, git = _fork_pr(rows, {FORK_TEST: MARKED}, runs=[])
    with pytest.raises(land_pr.LandError) as exc:
        _run(1218, gh, git)
    assert f"fork-only files ({FORK_TEST}, src/apeGmsh/x/ladruno_io.py)" in str(exc.value)


@pytest.mark.parametrize("run, message", [
    (_fork_run(HEAD_2138, status="queued", conclusion=None), r"is queued, not completed.*workflow run live-fork"),
    (_fork_run(HEAD_2138, conclusion="failure"), r"concluded failure .*fork-only files .*gh run rerun 41"),
    (_fork_run("0" * 40), r"no live-fork workflow_dispatch run"),  # green on an older head only
])
def test_a_fork_only_change_refuses_unfinished_failed_or_older_head_runs_3023(run, message):
    gh, git = _fork_pr([_row(FORK_TEST)], {FORK_TEST: MARKED}, runs=[run])
    with pytest.raises(land_pr.LandError, match=rf"check 12: .*{message}"):
        _run(1218, gh, git)


def test_a_fork_only_change_with_a_green_dispatch_on_the_head_lands_3023(capsys):
    gh, git = _fork_pr([_row(FORK_TEST)], {FORK_TEST: MARKED}, runs=[_fork_run(HEAD_2138)])
    assert _run(1218, gh, git, dry_run=True) == 0
    assert f"check 12: fork-only files ({FORK_TEST}) changed; live-fork dispatch run" in capsys.readouterr().out


@pytest.mark.parametrize("labels", [["fixes-red-main"], ["scope-ok", "human-gate", "fixes-red-main"]])
def test_no_label_overrides_the_fork_only_trigger_3023(labels):
    pr = {**PR_1218, "labels": [{"name": n} for n in labels]}
    gh, git = _fork_pr([_row("src/apeGmsh/opensees/ladruno/x.py")], runs=[], pr=pr)
    with pytest.raises(land_pr.LandError, match="check 12: #1218 changes fork-only files"):
        _run(1218, gh, git)


@pytest.mark.parametrize("rows, shows", [
    pytest.param([_row("docs/a.md"), _row("README.md")], None, id="docs-only"),
    pytest.param([_row("tests/a/test_s.py"), _row("docs/a.md")], None, id="stock-test"),
    pytest.param([_row("tests/conftest.py")], {"tests/conftest.py": NAMES_ONLY}, id="names-the-marker-only"),
    pytest.param([_row("tests/fixtures/ladruno_deck.h5")], None, id="non-py-test-asset"),
    pytest.param([_row("docs/ladruno.md"), _row("scripts/ladruno_tool.py")], None, id="ladruno-outside-src"),
])
def test_a_pr_with_no_fork_only_file_needs_no_dispatch_3023(rows, shows, capsys):
    gh, git = _fork_pr(rows, shows)
    assert _run(1218, gh, git, dry_run=True) == 0
    assert "does not change FORK_PIN; no live-fork dispatch is required." in capsys.readouterr().out
    assert not any(call.startswith("run list") for call in gh.calls)


def test_an_unreadable_test_file_refuses_3023():
    """A read that fails refuses rather than letting the file count as unmarked."""
    gh, git = _fork_pr([_row("tests/a/test_s.py")])

    def git_fails_on_show(args):
        if args[0] == "show":
            raise land_pr.subprocess.CalledProcessError(128, ["git", *args])
        return git(args)

    with pytest.raises(land_pr.LandError, match=r"check 12: tests/a/test_s\.py could not be read .*refusing"):
        _run(1218, gh, git_fails_on_show)


# --- #3105: check 12 reads the marker from the AST, so strings and comments stop counting ----------
#: #3102's shape: the marker only inside a string literal and a docstring (as in MARKED above).
STRING_ONLY = (
    'import pytest\n\nSRC = "@pytest.mark.ladruno_fork"\n\n\n'
    'def test_names_it():\n    """Checks ``pytest.mark.ladruno_fork`` in a fixture."""\n    assert SRC\n'
)
COMMENT_ONLY = "import pytest\n\n\n# @pytest.mark.ladruno_fork lives in the fork suite\ndef test_stock():\n    pass\n"
MULTILINE_PYTESTMARK = "import pytest\n\npytestmark = [\n    pytest.mark.live,\n    pytest.mark.ladruno_fork,\n]\n"
PARAM_MARKED = (
    "import pytest\n\n\n@pytest.mark.parametrize('x', [1, pytest.param(2, marks=pytest.mark.ladruno_fork)])\n"
    "def test_x(x):\n    pass\n"
)
FROM_IMPORT_MARK = "from pytest import mark\n\n\n@mark.ladruno_fork\ndef test_fork():\n    pass\n"
ALIASED = "import pytest\n\nFORK = pytest.mark.ladruno_fork\n\n\n@FORK\ndef test_fork():\n    pass\n"
UNPARSEABLE = "import pytest\n\n\ndef test_broken(:\n    pass\n"
MARK_PROBE = "tests/a/test_m.py"


@pytest.mark.parametrize("rows, shows, base_shows", [
    pytest.param([_row(MARK_PROBE)], {MARK_PROBE: MULTILINE_PYTESTMARK}, None, id="pytestmark-over-lines"),
    pytest.param([_row(MARK_PROBE)], {MARK_PROBE: PARAM_MARKED}, None, id="pytest-param-marks"),
    pytest.param([_row(MARK_PROBE)], {MARK_PROBE: FROM_IMPORT_MARK}, None, id="from-pytest-import-mark"),
    pytest.param([_row(MARK_PROBE)], {MARK_PROBE: ALIASED}, None, id="aliased-mark"),
    pytest.param([_row(MARK_PROBE)], {MARK_PROBE: "\ufeff" + MARKED}, None, id="leading-bom"),
    pytest.param([_row("tests/b/test_new.py", "renamed", MARK_PROBE)], None, {MARK_PROBE: ALIASED}, id="renamed-away-reads-main"),
])
def test_a_marker_the_code_applies_is_fork_only_3105(rows, shows, base_shows):
    gh, git = _fork_pr(rows, shows, base_shows, runs=[])
    with pytest.raises(land_pr.LandError, match=rf"check 12: #1218 changes fork-only files \({MARK_PROBE}\) but no live-fork"):
        _run(1218, gh, git)
    assert not _merged(gh)


@pytest.mark.parametrize("rows, shows, base_shows", [
    pytest.param([_row(MARK_PROBE)], {MARK_PROBE: STRING_ONLY}, None, id="string-and-docstring"),
    pytest.param([_row(MARK_PROBE)], {MARK_PROBE: COMMENT_ONLY}, None, id="comment"),
    pytest.param([_row(MARK_PROBE, "removed")], None, {MARK_PROBE: STRING_ONLY}, id="deleted-string-only"),
    pytest.param([_row("tests/test_land_pr.py")], {"tests/test_land_pr.py": Path(__file__).read_text(encoding="utf-8")},
                 None, id="this-file-3102"),
])
def test_a_marker_only_in_strings_or_comments_is_not_fork_only_3105(rows, shows, base_shows, capsys):
    """Revert-proof: with main's `FORK_MARK.search(text)` text match, every case asks for a dispatch."""
    gh, git = _fork_pr(rows, shows, base_shows)
    assert _run(1218, gh, git, dry_run=True) == 0
    assert "does not change FORK_PIN; no live-fork dispatch is required." in capsys.readouterr().out
    assert not any(call.startswith("run list") for call in gh.calls)


@pytest.mark.parametrize("rows, shows, base_shows, rev", [
    pytest.param([_row(MARK_PROBE)], {MARK_PROBE: UNPARSEABLE}, None, HEAD_2138[:12], id="at-head"),
    pytest.param([_row(MARK_PROBE, "removed")], None, {MARK_PROBE: UNPARSEABLE}, "origin/main", id="deleted-at-main"),
    pytest.param([_row(MARK_PROBE)], {MARK_PROBE: "x = 1\x00\n"}, None, HEAD_2138[:12], id="null-byte"),
])
def test_a_test_file_that_does_not_parse_refuses_3105(rows, shows, base_shows, rev):
    """Fail closed: a file whose marker cannot be read is not treated as stock."""
    gh, git = _fork_pr(rows, shows, base_shows)
    with pytest.raises(land_pr.LandError, match=rf"check 12: {re.escape(MARK_PROBE)} does not parse at {re.escape(rev)} .*refusing"):
        _run(1218, gh, git)
    assert not any(call.startswith("run list") for call in gh.calls)


# --- #2326: check 9 scopes a negation to its own line -------------------------------------

AMENDMENT_2410 = (
    "**Card amendment (2026-10-21, after the builder's diagnosis).** The rows are written but never "
    "read globally, and `_replay_into` has no MP slot. `emitter/h5.py` is not needed. "
    "These paths join Owned:\n\n"
    "- `src/apeGmsh/opensees/_internal/compose.py`\n"
    "- `tests/opensees/h5/test_replay_skipped_streams.py`\n"
)
def test_a_negation_in_the_introducing_paragraph_negates_the_list_2410(capsys):
    # fail closed (review of #2554, F2): the list is not added; --check-card names the lines
    assert land_pr._amendment_paths(AMENDMENT_2410, 2410) == []
    assert "skipped a negated card-amendment line" in capsys.readouterr().out


@pytest.mark.parametrize("amendment", [
    "**Card amendment:** Do not edit the frozen files. They are:\n- `src/a.py`\n",
    "**Card amendment:** Do not edit e.g. the frozen files:\n- `src/a.py`\n",
    "**Card amendment:** Do not edit the frozen files, cf. the ADR.\nThey are:\n\n- `src/a.py`\n",
    "**Card amendment:** Do not edit the following (the frozen set):\n- `src/a.py`\n",
])
def test_a_negated_introduction_never_adds_the_list_2554(amendment):
    assert land_pr._amendment_paths(amendment, 1) == []


@pytest.mark.parametrize("line", [
    "- `src/apeGmsh/results/`, but not *.h5 fixtures",
    "- `src/apeGmsh/rebar/`, except `_frozen`",
    "- Do not edit the following (`src/x.py`)",
    "- Do not touch `FORK_PIN`",
    "- A split note: no `nodal_resisting_*` here.",
])
def test_any_negated_owned_line_refuses_with_an_actionable_message_2554(line):
    with pytest.raises(land_pr.LandError, match=r"Prose belongs outside the '### Owned files' section.*#2326") as exc:
        land_pr._card_paths("### Owned files\n- `scripts/a.py`\n" + line + "\n")
    assert line.strip() in str(exc.value)


def test_an_owned_path_with_a_space_is_read_2339():
    card = "### Owned files\n- `examples/EOS Examples/run one.py`\n- `scripts/a.py`\n"
    assert land_pr._card_paths(card) == ["examples/EOS Examples/run one.py", "scripts/a.py"]


def test_check_card_exits_1_when_an_amendment_path_is_skipped_2412(monkeypatch, capsys):
    skipped = {"body": "**Card amendment (T):** also edit:\n- `scripts/b.py`\nnever touch:\n- `scripts/c.py`\n"}
    monkeypatch.setattr(land_pr, "run_gh", _card_gh(CARD_CHECK, [skipped]))
    monkeypatch.setattr(land_pr, "run_git", Replay({LS_TREE: TREE}))
    assert land_pr.main(["--check-card", "2000"]) == 1
    assert "skipped (negation 'never')" in capsys.readouterr().out


# VH0 (#2864): a PR that changes a path the `app-tests` lane checks (its filter's pathspec
# list, land_pr.APP_PATHS) needs that lane green on its head. The filter skips the checks on
# every other PR, so the lane stays out of REQUIRED_CHECKS there. Most app paths are the
# app-capture lane's too (V5), so the green rollup carries both lanes.
APP_ROLLUP = _rollup(names=(*land_pr.REQUIRED_CHECKS, "app-tests", "app-capture"))
VIEWER_ROWS = {
    "modified": [_row("apeGmshViewer/src/renderer/contour.ts"), _row("src/apeGmsh/results/_x.py")],
    "deleted": [_row("apeGmshViewer/fixtures/deform_2d.results.h5", status="removed", patch=None)],
    "renamed-out": [_row("examples/demo_generate_vtu.py", status="renamed",
                         previous="apeGmshViewer/demo_generate_vtu.py", patch=None)],
    "renamed-in": [_row("apeGmshViewer/src/moved.ts", status="renamed", previous="src/moved.ts", patch=None)],
    # The filter's other pathspecs (review of #2874): the workflow and the pairing oracle's
    # test, fixture and stamp_provenance (#2129), which only this lane runs.
    "workflow": [_row(".github/workflows/tests.yml")],
    "oracle-test": [_row("tests/test_app_ladruno_pairing_oracle.py")],
    "oracle-fixture": [_row("tests/fixtures/ladruno/truss2d.ladruno", patch=None)],
    "provenance": [_row("src/apeGmsh/results/readers/_ladruno_provenance.py")],
    "provenance-deleted": [_row("src/apeGmsh/results/readers/_ladruno_provenance.py", status="removed", patch=None)],
    # The paths the viewer's tests read from outside apeGmshViewer/ (#2995); `*.ladruno` is a wildcard.
    "schemas": [_row("architecture/schemas/examples/variants.valid.json")],
    "fixtures-mpm": [_row("tests/fixtures/mpm/particle_set_v1.h5", patch=None)],
    "fixtures-user-results": [_row("tests/fixtures/user_results/conformance.json")],
    "ladruno-anywhere": [_row("deep/a/b/x.ladruno", patch=None)],
    "ladruno-at-root": [_row("x.ladruno", patch=None)],
    "fingerprint-test": [_row("tests/results/user/test_user_fingerprint.py")],
    "example-script": [_row("examples/shoebuckle_arch.py")],
}


@pytest.mark.parametrize("kind", sorted(VIEWER_ROWS))
def test_an_app_lane_pr_without_app_tests_is_refused_2864(kind):
    """The replay of the gap: the five required checks green, `app-tests` absent. A rename
    out of apeGmshViewer/ (the 67902f8e5 shape) and a deletion (209005c49) count too."""
    gh, git = _recording(1218, PR_1218, SQUASH_1218, rows=VIEWER_ROWS[kind])
    with pytest.raises(land_pr.LandError, match=r"check 6: required check 'app-tests' has not reported.*lane checks.*#2864"):
        _run(1218, gh, git, dry_run=True)
    assert not _merged(gh)


@pytest.mark.parametrize("kind", sorted(VIEWER_ROWS))
@pytest.mark.parametrize("seen", [
    {"conclusion": "FAILURE"},
    {"conclusion": "SKIPPED"},
    {"status": "IN_PROGRESS", "conclusion": None},
], ids=["failure", "skipped", "pending"])
def test_an_app_lane_pr_with_app_tests_not_green_is_refused_2864(seen, kind):
    rollup = _rollup(names=(*land_pr.REQUIRED_CHECKS, "app-tests"), **{"app-tests": seen})
    gh, git = _recording(1218, {**PR_1218, "statusCheckRollup": rollup}, SQUASH_1218, rows=VIEWER_ROWS[kind])
    with pytest.raises(land_pr.LandError, match=r"check 6: required check 'app-tests' is \w+ on"):
        _run(1218, gh, git, dry_run=True)


def test_a_failed_app_tests_run_before_a_green_rerun_refuses_2864():
    history = [*_rollup(names=("app-tests",), **{"app-tests": {"conclusion": "FAILURE"}}), *APP_ROLLUP]
    gh, git = _recording(1218, {**PR_1218, "statusCheckRollup": history}, SQUASH_1218, rows=VIEWER_ROWS["modified"])
    with pytest.raises(land_pr.LandError, match=r"check 6: required check 'app-tests' is FAILURE"):
        _run(1218, gh, git, dry_run=True)


@pytest.mark.parametrize("kind", sorted(VIEWER_ROWS))
def test_an_app_lane_pr_with_app_tests_green_passes_2864(kind, capsys):
    gh, git = _recording(1218, {**PR_1218, "statusCheckRollup": APP_ROLLUP}, SQUASH_1218, rows=VIEWER_ROWS[kind])
    _green_fork_run(gh, PR_1218)  # the provenance rows are a src/ ladruno path: check 12 (#3023)
    assert _run(1218, gh, git, dry_run=True) == 0
    assert "'app-tests' is required too" in capsys.readouterr().out


@pytest.mark.parametrize("files", [
    FILES_1218,
    # Names that only start like a pathspec, or sit beside one, are not matched by it.
    ["apeGmshViewerNotes.md", "docs/apeGmshViewer.md", "src/apeGmsh/viewers/apeGmshViewer/x.py",
     ".github/workflows/tests.yml.bak", ".github/workflows/live-fork.yml",
     "tests/fixtures/ladrunoish/other.py", "src/apeGmsh/results/readers/_ladruno.py",
     "x.ladruno.bak", "deep/a/b/x.ladruno.bak", "architecture/schemas_notes.md"],
])
def test_a_pr_outside_the_app_lane_with_no_app_tests_run_passes_2864(files, capsys):
    gh, git = _recording(1218, PR_1218, SQUASH_1218, files)
    _green_fork_run(gh, PR_1218)  # `src/.../_ladruno.py` is fork-only to check 12 (#3023)
    assert not any(run["name"] == "app-tests" for run in PR_1218["statusCheckRollup"])
    assert _run(1218, gh, git, dry_run=True) == 0
    assert "app-tests" not in capsys.readouterr().out


#: The app-tests filter step: `changed=$(git diff --name-only "$range" -- <pathspecs>)`.
_FILTER_DIFF = re.compile(r'changed=\$\(git diff --name-only "\$range" --((?:[^)\\]|\\\n)*)\)')


def _app_job(workflow: str, job: str = land_pr.APP_CHECK) -> str:
    block = re.search(rf"^  {re.escape(job)}:\n((?:    .*\n|\s*\n)*)", workflow, re.MULTILINE)
    assert block is not None, f"tests.yml has no {job!r} job"
    return block.group(1)


def _filter_pathspecs(workflow: str, job: str = land_pr.APP_CHECK) -> tuple[str, ...]:
    """The pathspec list of a lane filter's `git diff`, in order (continuations joined)."""
    found = _FILTER_DIFF.findall(_app_job(workflow, job))
    assert len(found) == 1, f"expected one filter `git diff` in the {job} job, found {len(found)}"
    return tuple(shlex.split(found[0].replace("\\\n", " ")))


def _workflow() -> str:
    return (SCRIPT.parents[1] / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8")


@pytest.mark.parametrize("job", [land_pr.APP_CHECK, land_pr.CAPTURE_CHECK])
def test_app_check_names_the_tests_yml_job_2864(job):
    """The shared namespace: the rollup names a job by its key unless it sets `name:`, and a
    job-level `if:` or `needs:` could skip it whole. Either would make check 6 wait on a name
    that never reports green, so each lane's job is its key with none of them."""
    keys = re.findall(r"^    (\w[\w-]*):", _app_job(_workflow(), job), re.MULTILINE)
    assert "runs-on" in keys and not {"name", "if", "needs"} & set(keys), keys


def test_app_paths_equal_the_filter_pathspecs_2864():
    """land_pr requires app-tests for exactly the paths the lane's filter runs its checks on
    (review of #2874): a pathspec added to tests.yml without APP_PATHS fails here."""
    assert _filter_pathspecs(_workflow()) == land_pr.APP_PATHS


def test_capture_paths_equal_the_filter_pathspecs_v5():
    """The same equality for the app-capture lane (V5): CAPTURE_PATHS is its filter's list."""
    assert _filter_pathspecs(_workflow(), land_pr.CAPTURE_CHECK) == land_pr.CAPTURE_PATHS


# V5: the app-capture lane joins check 6 the way app-tests did (#2864). A path only it
# checks (its tests, the Python stills path) needs it and not app-tests.
CAPTURE_ROWS = {
    "capture-test": [_row("tests/app_capture/test_app_golden_stills.py")],
    "capture-golden": [_row("tests/app_capture/goldens/contour.png", patch=None)],
    "agent-view": [_row("src/apeGmsh/agent_view.py")],
    "stills-path": [_row("src/apeGmsh/results/_app_stills.py")],
    "app-source": [_row("apeGmshViewer/src/renderer/contour.ts")],
}


@pytest.mark.parametrize("kind", sorted(CAPTURE_ROWS))
def test_a_capture_lane_pr_without_app_capture_is_refused_v5(kind):
    rollup = _rollup(names=(*land_pr.REQUIRED_CHECKS, "app-tests"))
    gh, git = _recording(1218, {**PR_1218, "statusCheckRollup": rollup}, SQUASH_1218, rows=CAPTURE_ROWS[kind])
    with pytest.raises(land_pr.LandError, match=r"check 6: required check 'app-capture' has not reported.*app-capture lane checks"):
        _run(1218, gh, git, dry_run=True)
    assert not _merged(gh)


@pytest.mark.parametrize("kind", sorted(CAPTURE_ROWS))
def test_a_capture_lane_pr_with_app_capture_failed_is_refused_v5(kind):
    rollup = _rollup(names=(*land_pr.REQUIRED_CHECKS, "app-tests", "app-capture"),
                     **{"app-capture": {"conclusion": "FAILURE"}})
    gh, git = _recording(1218, {**PR_1218, "statusCheckRollup": rollup}, SQUASH_1218, rows=CAPTURE_ROWS[kind])
    with pytest.raises(land_pr.LandError, match=r"check 6: required check 'app-capture' is FAILURE"):
        _run(1218, gh, git, dry_run=True)


@pytest.mark.parametrize("kind", sorted(CAPTURE_ROWS))
def test_a_capture_lane_pr_with_app_capture_green_passes_v5(kind, capsys):
    gh, git = _recording(1218, {**PR_1218, "statusCheckRollup": APP_ROLLUP}, SQUASH_1218, rows=CAPTURE_ROWS[kind])
    assert _run(1218, gh, git, dry_run=True) == 0
    out = capsys.readouterr().out
    assert "'app-capture' is required too" in out
    assert ("'app-tests' is required too" in out) is (kind == "app-source")


@pytest.mark.parametrize("name,hit", [
    ("deep/a/b/x.ladruno", True), ("x.ladruno", True), ("tests/fixtures/new_dir/y.ladruno", True),
    ("x.ladruno.bak", False), ("deep/a/b/x.ladruno.bak", False), ("x.ladrunoish", False),
])
def test_the_wildcard_pathspec_matches_like_git_2995(name, hit):
    """`'*.ladruno'` (the viewer's contour golden scans every tracked .ladruno) is a git wildcard
    pathspec: it matches in any directory and only a name that ends in `.ladruno`."""
    assert land_pr._app_path(name) is hit


def test_the_pathspec_parser_sees_a_grown_filter_2864():
    """The equality above is not vacuous: one more pathspec in the filter is read, and differs."""
    grown = _workflow().replace(
        "src/apeGmsh/results/readers/_ladruno_provenance.py)",
        "src/apeGmsh/results/readers/_ladruno_provenance.py \\\n            src/apeGmsh/extra.py)",
    )
    assert grown != _workflow()
    assert _filter_pathspecs(grown) == (*land_pr.APP_PATHS, "src/apeGmsh/extra.py")


# Review of #2920 (prog-reviewer-opus at bace06cb): the group rule must read the state of every
# run in G..H, not only its jobs' reds. P1-P5 are the reviewer's probes; each merged at bace06cb.
def _second_with(main, jobs):
    """#1858 landing on 3af31061 (G = 6f66fd23), with 3af31061's run and jobs as given."""
    gh, git = _landing(1858, PR_1858, FILES_1858, CARD_1858, BASE_1858, main=main, order=ORDER_AT_1858,
                       ancestry="behind", behind=(9, "2026-10-13T16:13:47Z"), jobs=jobs)
    gh.responses[_group_call(MAIN_TIP, SHA_3AF)] = G_TO_3AF
    return gh, git


def _without(name):
    rows = _job_rows()
    return {"total": len(rows["jobs"]) - 1, "jobs": [job for job in rows["jobs"] if job["name"] != name]}


@pytest.mark.parametrize("run, jobs, why", [
    pytest.param(_run_row(38428776331, SHA_3AF, "completed", "startup_failure"), {"total": 0, "jobs": []},
                 r"is completed \(startup_failure\) without all five required jobs green", id="P1-startup-failure"),
    pytest.param(_run_row(38428776331, SHA_3AF, "completed", "failure"), _without("suite"),
                 r"is completed \(failure\) without all five", id="P2-failure-suite-missing"),
    pytest.param(_run_row(38428776331, SHA_3AF, "queued", None),
                 _job_rows(**{"lock-tests": {"status": "queued", "conclusion": None}}),
                 r"is queued with jobs already completed, which is a re-run", id="P3-rerun-of-failed-jobs"),
    pytest.param(_run_row(38428776331, SHA_3AF, "in_progress", None),
                 _job_rows(**{"lock-tests": {"conclusion": "cancelled"}, "suite": {"status": "in_progress", "conclusion": None}}),
                 r"required job 'lock-tests' of the Tests run on 3af31061bd34 \(38428776331\) already reported cancelled",
                 id="P4-cancelled-required-job"),
    pytest.param(_run_row(38428776331, SHA_3AF, "completed", "success"), _without("live-stock"),
                 r"is completed \(success\) without all five", id="P5-success-live-stock-missing"),
    pytest.param(_run_row(38428776331, SHA_3AF, "in_progress", None, attempt=2), None,
                 r"is on attempt 2, and a re-run can hide an earlier attempt's failure", id="second-attempt"),
    pytest.param(_run_row(38428776331, SHA_3AF, "in_progress", None, attempt=None), None,
                 r"is on attempt None", id="attempt-unread"),
    *[pytest.param(_run_row(38428776331, SHA_3AF, "in_progress", None),
                   _job_rows(**{"lock-tests": {"conclusion": c}, "suite": {"status": "in_progress", "conclusion": None}}),
                   rf"'lock-tests' .*already reported {c}, not success", id=f"job-{c}")
      for c in ("skipped", "neutral", "timed_out", "action_required")],
])
def test_a_g_h_run_that_is_not_a_first_attempt_still_running_refuses(run, jobs, why):
    """Only a first-attempt run, queued or in progress, with no required job finished other
    than green, lets G..H count as pending. Revert-proof: at bace06cb each of these merges."""
    gh, git = _second_with([run, RUN_6F66, RUN_53F1], {run["id"]: jobs} if jobs else None)
    with pytest.raises(land_pr.LandError, match=rf"Group rule \(#2919\): .*2 of 3; refused: .*{why}") as refused:
        _run(1858, gh, git)
    state = "ended without all five required jobs green" if run["status"] == "completed" else "is in progress"
    assert f"at 3af31061bd34: its Tests run {state} and #1858" in str(refused.value)
    assert _group_call(MAIN_TIP, SHA_3AF) not in gh.calls
    assert not _merged(gh)


def test_a_queued_first_attempt_with_nothing_finished_lands():
    """The converse of P3: H's run just queued, no job has started. Revert-proof: refusing every
    queued run (or admitting only in_progress) refuses it."""
    run = _run_row(38428776331, SHA_3AF, "queued", None)
    gh, git = _second_with([run, RUN_6F66, RUN_53F1], {run["id"]: _job_rows("queued", None)})
    assert _run(1858, gh, git) == 0


def test_a_rename_in_g_h_counts_its_old_name():
    """G..H renamed `old.py` to `new.py`; a PR that edits `old.py` overlaps it. Revert-proof:
    comparing only G..H's new names admits it."""
    pr = {**PR_1858, "labels": [], "body": ""}
    gh, git = _landing(1858, pr, FILES_1858, None, BASE_1858, main=RUNS_AT_1858, order=ORDER_AT_1858,
                       ancestry="behind", behind=(9, "2026-10-13T16:13:47Z"))
    gh.responses[_files_call(1858)] = _row("src/apeGmsh/old.py") + "\n"
    gh.responses[_group_call(MAIN_TIP, SHA_3AF)] = _group_listing([SHA_3AF], [("src/apeGmsh/new.py", "src/apeGmsh/old.py")])
    with pytest.raises(land_pr.LandError, match=r"refused: files overlap G\.\.H on src/apeGmsh/old\.py\.$"):
        _run(1858, gh, git)
    assert not _merged(gh)


# --- #3025: an amendment adds only the path that opens a list item -----------------------------
def _amend(text, real=None):
    ignored = []
    added = land_pr._amendment_paths("**Card amendment (T):**" + text, 3025, real, None, ignored)
    return added, ignored


@pytest.mark.parametrize("text, added, ignored", [
    pytest.param("\nReason: `a.py` stays read-only.\n- `b.py`\n", ["b.py"], [("a.py", "prose path")],
                 id="prose-path-is-not-owned"),
    pytest.param("\n- `b.py` (not a hub; do not split)\n", ["b.py"], [], id="negation-in-trailing-prose"),
    pytest.param("\n- Do not touch `c.py`\n", [], [("c.py", "prose path")], id="negated-bullet"),
    pytest.param("\n- `a.py` (owned). Do not touch these:\n  - `b.py`\n  - `c.py`\n", ["a.py"],
                 [("b.py", 'dropped by negated lead-in "not"'), ("c.py", 'dropped by negated lead-in "not"')],
                 id="path-opening-lead-in-with-colon"),
    pytest.param("\n- `a.py` (never touch the helpers below)\n  - `b.py`\n- `c.py`\n", ["a.py", "c.py"],
                 [("b.py", 'dropped by negated lead-in "never"')], id="negated-opening-drops-sub-items"),
    pytest.param("\n- `a.py` (do not split): https://example.com/x\n  - `b.py`\n- `c.py`\n", ["a.py", "c.py"],
                 [("b.py", 'dropped by negated lead-in "not"')], id="negated-opening-url-drops-sub-items"),
    pytest.param("\n- `a.py`, but never the following:\n- `b.py`\n", ["a.py"],
                 [("b.py", 'dropped by negated lead-in "never"')], id="path-opening-lead-in-never"),
    pytest.param("\nDo not touch the following:\n- `d.py`\n- `e.py`\n", [],
                 [("d.py", 'dropped by negated lead-in "not"'), ("e.py", 'dropped by negated lead-in "not"')],
                 id="negated-lead-in-list"),
    pytest.param("\n1. `f.py`\n* `g.py::sym`\n", ["f.py", "g.py"], [], id="numbered-and-star-and-symbol"),
    pytest.param("\n- `h.py`\n  - `i.py` (never edit)\n", ["h.py", "i.py"], [], id="indented-sub-bullet"),
    pytest.param("\n- `j.py`, see also `k.py`\n", ["j.py"], [("k.py", "prose path")], id="mid-bullet-path"),
    pytest.param("\n- add `l.py`\n", [], [("l.py", "prose path")], id="lead-in-word-before-path"),
])
def test_amendment_adds_only_path_opening_bullets_3025(text, added, ignored):
    assert _amend(text.replace("\n", chr(10)))[0] == added
    assert _amend(text.replace("\n", chr(10)))[1] == ignored


def test_a_comment_that_is_not_an_amendment_still_adds_nothing_3025():
    gh, git = _scope(["src/a.py"], comments=("Maintainer ruling:\n- `src/a.py`".replace("\n", chr(10)),))
    with pytest.raises(land_pr.LandError, match="outside slice card"):
        _run(1218, gh, git, dry_run=True)


def test_check_card_lists_paths_added_and_ignored_per_amendment_3025(monkeypatch, capsys):
    amendment = {"body": "**Card amendment (T):** reads `scripts/a.py`.\n- `scripts/b.py` (not a hub)".replace("\n", chr(10))}
    monkeypatch.setattr(land_pr, "run_gh", _card_gh(CARD_CHECK, [amendment]))
    monkeypatch.setattr(land_pr, "run_git", Replay({LS_TREE: TREE}))
    assert land_pr.main(["--check-card", "2000"]) == 0
    out = capsys.readouterr().out
    assert "amendment 1 adds 1 path(s):" in out
    assert "  added scripts/b.py" in out
    assert "  ignored scripts/a.py (prose path)" in out


def test_check_card_exits_0_when_every_skipped_line_is_prose_3025(monkeypatch, capsys):
    prose = {"body": "**Card amendment (T):** also edit:\n- `scripts/b.py`\n\nDo not read `scripts/c.py` or `scripts/d.py`.\n\n- `scripts/e.py`\n".replace("\n", chr(10))}
    monkeypatch.setattr(land_pr, "run_gh", _card_gh(CARD_CHECK, [prose]))
    monkeypatch.setattr(land_pr, "run_git", Replay({LS_TREE: TREE}))
    assert land_pr.main(["--check-card", "2000"]) == 0
    out = capsys.readouterr().out
    assert "  ignored scripts/c.py (prose path)" in out and "  ignored scripts/d.py (prose path)" in out
    assert "  added scripts/e.py" in out
    assert "may hold paths" not in out and "dropped by a negation" not in out



# --- check 13 (ADR 0145 D8): the render contract's ratchets only go down without the label ------------
RATCHET = land_pr.RATCHET_FILE
MERGED_TREE = "b" * 40
MERGE_CALL = f"merge-tree --write-tree origin/main {PR_1218['headRefOid']}"
BASELINE_ON_DISK = SCRIPT.parents[1] / RATCHET


def _baseline(**over):
    """A baseline of the committed file's shape; `over` replaces a top-level key, or a moduleState or
    layerExemptions list."""
    state = {"let": ["a:x"], "mutable": ["a:y"], "weak": ["a:w"], "memo": ["a:m"]}
    exempt = {"staysUndeformed": ["ghost"], "turnsWithChord": ["lineDiagram/a:position"], "slicesMovedSolid": ["caps"],
              "notAMeshOverlay": ["entities"], "notMadeByTheRegistry": ["ArrowLayer", "BuildingCamera"]}
    for group in (state, exempt):
        group.update({k: over.pop(k) for k in list(over) if k in group})
    doc = {"comment": "c", "kernelImporters": 14, "positionsImporters": 1, "known": 1, "requestRender": 11,
           "idle": {"f.h5": 2}, "moduleState": state, "layerExemptions": exempt,
           "allocates": ["R1 scrub: caps allocated", "R2 scale: caps allocated"],
           "orderByHistory": ["lines,surfaces", "nodes,lines"]}
    return json.dumps({**doc, **over})


def _ratchet_pr(head, base=None, *, labels=(), row=None):
    """#1218 landing `head`'s baseline file on a main that holds `base`'s: `head` is what the merge of the two
    holds (None: git cannot show it)."""
    lanes = (*land_pr.REQUIRED_CHECKS, land_pr.APP_CHECK, land_pr.CAPTURE_CHECK)  # the file is the app's
    pr = {**PR_1218, "labels": [{"name": name} for name in labels], "statusCheckRollup": _rollup(names=lanes)}
    gh, git = _recording(1218, pr, SQUASH_1218, rows=[row or _row(RATCHET)])
    git.responses[MERGE_CALL] = MERGED_TREE + "\n"
    sides = {"origin/main": _baseline() if base is None else base, MERGED_TREE: head}
    for rev, text in sides.items():
        if text is not None:
            git.responses[f"show {rev}:{RATCHET}"] = text

    def show(args, replay=git):
        if args[0] == "show" and " ".join(args) not in replay.responses:
            raise subprocess.CalledProcessError(128, ["git", *args])
        return replay(args)

    return gh, show


@pytest.mark.parametrize("head", [
    pytest.param(_baseline(), id="unchanged-values"),
    pytest.param(_baseline(comment="reworded"), id="comment"),
    pytest.param(_baseline(kernelImporters=13, positionsImporters=0, known=0, requestRender=9), id="counts-lowered"),
    pytest.param(_baseline(idle={"f.h5": 0}), id="idle-lowered"),
    pytest.param(_baseline(idle={}), id="idle-removed"),
    pytest.param(_baseline(idle={"f.h5": 2, "new.h5": 0}), id="idle-new-fixture-at-zero"),
    pytest.param(_baseline(let=[], mutable=[], memo=[]), id="names-removed"),
    pytest.param(_baseline(weak=["a:w", "a:other"]), id="weak-grows"),
    pytest.param(_baseline(staysUndeformed=[], turnsWithChord=[], slicesMovedSolid=[], notAMeshOverlay=[],
                           notMadeByTheRegistry=["BuildingCamera"]), id="layer-exemptions-shrink"),
    pytest.param(_baseline(allocates=["R2 scale: caps allocated"]), id="allocates-shrinks"),
    pytest.param(_baseline(orderByHistory=["nodes,lines"]), id="orderByHistory-shrinks"),
    pytest.param(_baseline(notMadeByTheRegistry=["BuildingCamera", "ArrowLayer"]), id="names-reordered"),
])
def test_a_ratchet_that_does_not_rise_lands_without_a_label(head, capsys):
    gh, git = _ratchet_pr(head)
    assert _run(1218, gh, git) == 0
    assert _merged(gh)
    assert "check 13: " in capsys.readouterr().out


RAISES = {
    "kernelImporters": (_baseline(kernelImporters=15), r"kernelImporters 14 -> 15"),
    "positionsImporters": (_baseline(positionsImporters=2), r"positionsImporters 1 -> 2"),
    "known": (_baseline(known=2), r"known 1 -> 2"),
    "requestRender": (_baseline(requestRender=12), r"requestRender 11 -> 12"),
    "idle": (_baseline(idle={"f.h5": 3}), r"idle\.f\.h5 2 -> 3"),
    "idle-new-fixture": (_baseline(idle={"f.h5": 2, "new.h5": 1}), r"idle\.new\.h5 0 -> 1"),
    "let": (_baseline(let=["a:x", "a:z"]), r"moduleState\.let gains a:z"),
    "mutable": (_baseline(mutable=["a:z"]), r"moduleState\.mutable gains a:z"),  # swapped: the same length
    "memo": (_baseline(memo=["a:m", "a:z"]), r"moduleState\.memo gains a:z"),
    "staysUndeformed": (_baseline(staysUndeformed=["ghost", "nodes"]), r"layerExemptions\.staysUndeformed gains nodes"),
    "turnsWithChord": (_baseline(turnsWithChord=["lineDiagram/a:position", "loads/a:position"]),
                       r"layerExemptions\.turnsWithChord gains loads/a:position"),
    "slicesMovedSolid": (_baseline(slicesMovedSolid=["caps", "gauss"]), r"layerExemptions\.slicesMovedSolid gains gauss"),
    "notAMeshOverlay": (_baseline(notAMeshOverlay=["entities", "loads"]),
                        r"layerExemptions\.notAMeshOverlay gains loads"),
    "notMadeByTheRegistry": (_baseline(notMadeByTheRegistry=["ArrowLayer", "BuildingCamera", "NewLayer"]),
                             r"layerExemptions\.notMadeByTheRegistry gains NewLayer"),
    "allocates": (_baseline(allocates=["R1 scrub: caps allocated", "R1 scrub: loads allocated", "R2 scale: caps allocated"]),
                  r"allocates gains R1 scrub: loads allocated"),
    "orderByHistory": (_baseline(orderByHistory=["lines,surfaces", "nodes,lines", "nodes,gauss"]),
                       r"orderByHistory gains nodes,gauss"),
    # One out, one in: the same length.
    "staysUndeformed-swapped": (_baseline(staysUndeformed=["nodes"]), r"layerExemptions\.staysUndeformed gains nodes"),
    "turnsWithChord-swapped": (_baseline(turnsWithChord=["lineDiagram/b:position"]),
                               r"layerExemptions\.turnsWithChord gains lineDiagram/b:position"),
    "slicesMovedSolid-swapped": (_baseline(slicesMovedSolid=["gauss"]), r"layerExemptions\.slicesMovedSolid gains gauss"),
    "notAMeshOverlay-swapped": (_baseline(notAMeshOverlay=["loads"]), r"layerExemptions\.notAMeshOverlay gains loads"),
    "notMadeByTheRegistry-swapped": (_baseline(notMadeByTheRegistry=["ArrowLayer", "NewLayer"]),
                                     r"layerExemptions\.notMadeByTheRegistry gains NewLayer"),
    "allocates-swapped": (_baseline(allocates=["R1 scrub: caps allocated", "R1 scrub: loads allocated"]),
                          r"allocates gains R1 scrub: loads allocated"),
    "orderByHistory-swapped": (_baseline(orderByHistory=["lines,surfaces", "nodes,gauss"]),
                               r"orderByHistory gains nodes,gauss"),
    "exemption-moved": (_baseline(slicesMovedSolid=[], staysUndeformed=["ghost", "caps"]),
                        r"layerExemptions\.staysUndeformed gains caps"),
    "weak-to-mutable": (_baseline(weak=[], mutable=["a:y", "a:w"]), r"moduleState\.mutable gains a:w"),
}


@pytest.mark.parametrize("head, message", RAISES.values(), ids=RAISES)
def test_a_raised_ratchet_is_refused(head, message):
    """Revert-proof: with check 13's comparison removed, every case merges."""
    gh, git = _ratchet_pr(head, labels=["ratchet-ok"])
    assert _run(1218, gh, git) == 0
    gh, git = _ratchet_pr(head)
    with pytest.raises(land_pr.LandError, match=rf"check 13: #1218 raises .*{message}.*'ratchet-ok' label"):
        _run(1218, gh, git)
    assert not _merged(gh)


def _without(key):
    doc = json.loads(_baseline())
    del doc[key]
    return json.dumps(doc)


UNREADABLE = {
    "not-json": "{",
    "not-an-object": "[]",
    "count-gone": _without("known"),
    "moduleState-gone": _without("moduleState"),
    "unknown-key": _baseline(newRatchet=3),
    "layerExemptions-gone": _without("layerExemptions"),
    "allocates-gone": _without("allocates"),
    "orderByHistory-gone": _without("orderByHistory"),
    "unknown-exemption": _baseline(layerExemptions={**json.loads(_baseline())["layerExemptions"], "drawsNothing": []}),
    "exemption-gone": _baseline(layerExemptions={"staysUndeformed": ["ghost"]}),
    "layerExemptions-is-a-list": _baseline(layerExemptions=["ghost"]),
    "allocates-is-an-object": _baseline(allocates={"R1 scrub: caps allocated": "why"}),
    "count-is-a-string": _baseline(known="1"),
    "count-is-a-bool": _baseline(known=True),
    "count-is-negative": _baseline(known=-1),
    "idle-is-a-list": _baseline(idle=[]),
    "names-not-a-list": _baseline(memo="a:m"),
    "weak-not-a-list": _baseline(weak=None),
    "absent": None,
    "idle-pin-is-a-string": _baseline(idle={"f.h5": "2"}),
    "idle-pin-is-a-bool": _baseline(idle={"f.h5": True}),
    "idle-pin-is-negative": _baseline(idle={"f.h5": -1}),
    "name-is-not-a-string": _baseline(memo=["a:m", 3]),
    "nested-too-deep": "[" * 100_000,
}


@pytest.mark.parametrize("side", ["merged", "main"])
@pytest.mark.parametrize("text", UNREADABLE.values(), ids=UNREADABLE)
def test_a_missing_or_unparseable_baseline_is_refused(text, side):
    gh, git = _ratchet_pr(text) if side == "merged" else _ratchet_pr(_baseline(), base=text if text is not None else "")
    where = "in the merge of" if side == "merged" else "on origin/main"
    with pytest.raises(land_pr.LandError, match=rf"check 13: .*missing or unparseable {where}.*Merge origin/main into"):
        _run(1218, gh, git)
    assert not _merged(gh)


@pytest.mark.parametrize("row", [
    pytest.param(_row(RATCHET, "removed"), id="deleted"),
    pytest.param(_row("apeGmshViewer/scripts/other.json", "renamed", RATCHET), id="renamed-away"),
])
def test_deleting_or_renaming_the_baseline_is_refused(row):
    gh, git = _ratchet_pr(None, row=row)
    with pytest.raises(land_pr.LandError, match=r"check 13: .*missing or unparseable"):
        _run(1218, gh, git)
    assert not _merged(gh)


def test_a_merge_that_cannot_be_computed_is_refused():
    gh, git = _ratchet_pr(_baseline())

    def conflict(args):
        if args[0] == "merge-tree":
            raise subprocess.CalledProcessError(1, ["git", *args])
        return git(args)

    with pytest.raises(land_pr.LandError, match=r"check 13: .*could not be merged.*Merge origin/main into"):
        _run(1218, gh, conflict)
    assert not _merged(gh)


def test_the_ratchet_label_admits_a_raise_and_no_other_label_does(capsys):
    raised = _baseline(known=2)
    gh, git = _ratchet_pr(raised, labels=["ratchet-ok"])
    assert _run(1218, gh, git) == 0
    assert "check 13: OVERRIDDEN by the 'ratchet-ok' label" in capsys.readouterr().out
    gh, git = _ratchet_pr(raised, labels=["human-gate", "scope-ok", "fixes-red-main"])
    with pytest.raises(land_pr.LandError, match=r"check 13: "):
        _run(1218, gh, git)


def test_check_13_reads_the_committed_baseline():
    """A new ratchet key in the file must join check 13's tuples, or every PR that touches the file refuses."""
    counts, names = land_pr._ratchets(BASELINE_ON_DISK.read_text(encoding="utf-8"))
    assert set(land_pr.RATCHET_COUNTS) <= set(counts)
    assert set(names) == set(land_pr.RATCHET_NAMES)


# The merge itself, on a real repository: `Replay` cannot say what git would put on main.
def _file(**over):
    """`_baseline` laid out one entry a line, as the committed file is, so git merges it line by line."""
    return json.dumps(json.loads(_baseline(**over)), indent=2) + "\n"


def _repo(tmp_path, base, main, head):
    """origin/main at `main` and a branch at `head`, both from `base`. Returns (git runner, head sha)."""

    def git(args):
        cmd = ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t.invalid",
               "-c", "core.autocrlf=false", "-c", "commit.gpgsign=false", *args]
        return subprocess.run(cmd, check=True, capture_output=True, encoding="utf-8").stdout

    def commit(text):
        path = tmp_path / RATCHET
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode())
        git(["add", "-A"])
        git(["commit", "-q", "--allow-empty", "-m", "c"])
        return git(["rev-parse", "HEAD"]).strip()

    git(["init", "-q"])
    root = commit(base)
    git(["update-ref", "refs/remotes/origin/main", commit(main)])
    git(["checkout", "-q", "--detach", root])
    return git, commit(head)


def _judge(tmp_path, base, main, head):
    git, sha = _repo(tmp_path, base, main, head)
    land_pr.check_ratchets(7, {"labels": [], "headRefOid": sha}, [json.loads(_row(RATCHET))], git)


def _with_key(text, key):
    return json.dumps({**json.loads(text), key: 0}, indent=2) + "\n"


ABC = ["a:a", "a:b", "a:c", "a:d", "a:e"]


def test_a_raise_that_already_reached_main_is_not_the_prs(tmp_path):
    """Stacked: A raised requestRender with the label and landed; B was cut from A and never merged main."""
    _judge(tmp_path, _file(), _file(requestRender=12), _file(requestRender=12, comment="B"))


def test_a_ratchet_main_has_since_added_does_not_refuse_an_older_branch(tmp_path, monkeypatch):
    monkeypatch.setattr(land_pr, "RATCHET_COUNTS", (*land_pr.RATCHET_COUNTS, "newOne"))
    _judge(tmp_path, _file(), _with_key(_file(), "newOne"), _file(comment="older branch"))


def test_a_lowering_on_main_after_the_branch_point_is_not_a_raise(tmp_path):
    _judge(tmp_path, _file(), _file(requestRender=9), _file(mutable=["a:y"], comment="edited far away"))


@pytest.mark.parametrize("base, main, head, message", [
    pytest.param(_file(), _file(), _file(requestRender=12), r"requestRender 11 -> 12", id="count"),
    pytest.param(_file(), _file(known=0), _file(let=["a:x", "a:z"]), r"raises .*moduleState\.let gains a:z",
                 id="name-beside-a-lowering"),
    # git merges these cleanly and brings the name back, though head holds nothing its base did not.
    pytest.param(_file(mutable=ABC), _file(mutable=ABC[1:]), _file(mutable=[*ABC[1:], ABC[0]]),
                 r"raises .*moduleState\.mutable gains a:a", id="reorder-resurrects-a-removed-name"),
    pytest.param(_file(), _file(requestRender=9), _file(requestRender=12), r"could not be merged",
                 id="raise-over-a-lowering-conflicts"),
    pytest.param(_file(), _file(requestRender=9), _file(requestRender=10), r"could not be merged",
                 id="two-lowerings-conflict"),
    pytest.param(_file(), "{\n", _file(), r"unparseable on origin/main|could not be merged", id="main-unreadable"),
    pytest.param(_file(), _file(), _with_key(_file(), "newOne"), r"unparseable in the merge", id="pr-adds-a-key"),
])
def test_a_real_raise_is_refused_on_a_real_merge(tmp_path, base, main, head, message):
    with pytest.raises(land_pr.LandError, match=rf"check 13: .*{message}"):
        _judge(tmp_path, base, main, head)
