"""Reader tests for the Ladruno Monitor sink (``read_monitor`` / ``tail_monitor``).

Fork-free against the committed ``monitor.h5`` fixture (a real fork-built
sink: 2 nodes x 2 dofs disp, 12 frames). A ``@pytest.mark.live`` parity test
runs a monitored analysis on the fork build and checks the sink against
``ops.nodeDisp``.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import threading
from pathlib import Path

import numpy as np
import pytest

import apeGmsh.results.monitor as _monitor_module
from apeGmsh.results import MonitorData, read_monitor, tail_monitor

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "ladruno"
MONITOR = FIXTURES / "monitor.h5"
LADRUNO = FIXTURES / "truss2d.ladruno"  # a .ladruno, NOT a monitor sink

_COLS = (
    "node2.disp.dof1", "node2.disp.dof2",
    "node3.disp.dof1", "node3.disp.dof2",
)


def test_read_monitor_basic() -> None:
    m = read_monitor(MONITOR)
    assert isinstance(m, MonitorData)
    assert m.columns == _COLS
    assert m.n_frames == 12
    assert m.step.tolist() == list(range(12))
    assert m.frames.shape == (12, 4)
    # node 2/3 dof2 (transverse) stay zero; node 3 dof1 grows.
    np.testing.assert_allclose(m.channel("node2.disp.dof2"), 0.0)
    assert m.channel("node3.disp.dof1")[-1] > m.channel("node3.disp.dof1")[0]


def test_channel_unknown_raises() -> None:
    m = read_monitor(MONITOR)
    with pytest.raises(KeyError, match="not in monitor sink"):
        m.channel("node9.disp.dof1")


def test_to_dataframe_time_and_step_index() -> None:
    m = read_monitor(MONITOR)
    df_t = m.to_dataframe()  # default index="time"
    assert list(df_t.columns) == list(_COLS)
    assert df_t.index.name == "time"
    assert len(df_t) == 12
    df_s = m.to_dataframe(index="step")
    assert df_s.index.name == "step"
    assert df_s.index.tolist() == list(range(12))


def test_to_dataframe_bad_index_raises() -> None:
    with pytest.raises(ValueError, match="index must be 'time' or 'step'"):
        read_monitor(MONITOR).to_dataframe(index="frame")


def test_read_monitor_rejects_non_monitor() -> None:
    with pytest.raises(ValueError, match="not a Ladruno monitor sink"):
        read_monitor(LADRUNO)


def test_tail_drains_completed_file() -> None:
    # On a finished sink, tail yields every frame then stops at the timeout.
    got = list(tail_monitor(MONITOR, timeout=0.2, poll=0.02))
    assert len(got) == 12
    steps = [g[0] for g in got]
    assert steps == list(range(12))
    # frame rows match the at-rest read.
    m = read_monitor(MONITOR)
    np.testing.assert_allclose(got[-1][2], m.frames[-1])


def test_tail_start_offset() -> None:
    got = list(tail_monitor(MONITOR, start=10, timeout=0.2, poll=0.02))
    assert [g[0] for g in got] == [10, 11]


def _write_swmr_monitor(path: Path, ready: threading.Event,
                        n: int = 6) -> None:
    """Write a valid SWMR monitor sink incrementally (test writer)."""
    import h5py

    with h5py.File(path, "w", libver="latest") as f:
        f.attrs["FORMAT"] = "ladruno-monitor"
        f.attrs["FORMAT_VERSION"] = 1
        f.attrs["GENERATOR"] = "Ladruno"
        f.create_dataset(
            "COLUMNS", data=np.array(["node1.disp.dof1"], dtype="S32"),
        )
        step = f.create_dataset("STEP", shape=(0,), maxshape=(None,),
                                dtype="i4", chunks=(8,))
        tvec = f.create_dataset("TIME", shape=(0,), maxshape=(None,),
                                dtype="f8", chunks=(8,))
        frames = f.create_dataset("FRAMES", shape=(0, 1), maxshape=(None, 1),
                                  dtype="f8", chunks=(8, 1))
        f.swmr_mode = True
        ready.set()
        import time as _t
        for k in range(n):
            step.resize((k + 1,))
            step[k] = k
            tvec.resize((k + 1,))
            tvec[k] = 0.01 * (k + 1)
            frames.resize((k + 1, 1))
            frames[k, 0] = float(k) * 2.0
            for ds in (step, tvec, frames):
                ds.flush()
            _t.sleep(0.03)


def test_tail_follows_growing_file(tmp_path: Path) -> None:
    # A writer thread streams frames into a SWMR sink; tail collects them
    # live (proves the refresh/wait-for-new-frame path, not just drain).
    path = tmp_path / "live.h5"
    ready = threading.Event()
    writer = threading.Thread(
        target=_write_swmr_monitor, args=(path, ready, 6),
    )
    writer.start()
    try:
        ready.wait(timeout=5.0)
        got = list(tail_monitor(path, timeout=1.0, poll=0.02))
    finally:
        writer.join(timeout=5.0)
    assert [g[0] for g in got] == list(range(6))
    np.testing.assert_allclose([g[2][0] for g in got],
                               [0.0, 2.0, 4.0, 6.0, 8.0, 10.0])


def _write_swmr_monitor_skewed(path: Path, ready: threading.Event,
                               n: int = 4, stall: float = 0.25) -> None:
    """Like :func:`_write_swmr_monitor`, but STALLS mid-frame.

    Appending one frame is three separate operations — STEP, TIME, then
    FRAMES — and SWMR gives no atomicity across them. This writer flushes
    STEP and TIME, waits ``stall`` seconds, and only then appends FRAMES,
    which holds the reader inside that window for long enough to make the
    skew certain instead of load-dependent.
    """
    import h5py
    import time as _t

    with h5py.File(path, "w", libver="latest") as f:
        f.attrs["FORMAT"] = "ladruno-monitor"
        f.attrs["FORMAT_VERSION"] = 1
        f.attrs["GENERATOR"] = "Ladruno"
        f.create_dataset(
            "COLUMNS", data=np.array(["node1.disp.dof1"], dtype="S32"),
        )
        step = f.create_dataset("STEP", shape=(0,), maxshape=(None,),
                                dtype="i4", chunks=(8,))
        tvec = f.create_dataset("TIME", shape=(0,), maxshape=(None,),
                                dtype="f8", chunks=(8,))
        frames = f.create_dataset("FRAMES", shape=(0, 1), maxshape=(None, 1),
                                  dtype="f8", chunks=(8, 1))
        f.swmr_mode = True
        ready.set()
        for k in range(n):
            step.resize((k + 1,))
            step[k] = k
            tvec.resize((k + 1,))
            tvec[k] = 0.01 * (k + 1)
            step.flush()
            tvec.flush()
            _t.sleep(stall)          # reader refreshes inside the window
            frames.resize((k + 1, 1))
            frames[k, 0] = float(k) * 2.0
            frames.flush()
            _t.sleep(0.05)


def test_tail_survives_a_half_appended_frame(tmp_path: Path) -> None:
    """A STEP longer than FRAMES must not raise, and must not lose a frame.

    ``tail_monitor`` used to take its frame count from ``STEP`` alone and
    slice ``FRAMES`` to it; h5py clips an over-long slice, so the yield
    loop walked off the end of ``rows`` with an ``IndexError`` — out of
    the one function whose entire purpose is reading a file another
    process is still writing. It surfaced as a rare failure of
    ``test_tail_follows_growing_file`` under full-suite load, where the
    writer thread happened to be descheduled between the two appends.

    The stalling writer makes that window deterministic. Every frame must
    still arrive, in order, exactly once — deferred to the next poll, not
    skipped.
    """
    path = tmp_path / "skewed.h5"
    ready = threading.Event()
    writer = threading.Thread(
        target=_write_swmr_monitor_skewed, args=(path, ready, 4),
    )
    writer.start()
    try:
        ready.wait(timeout=5.0)
        got = list(tail_monitor(path, timeout=1.0, poll=0.02))
    finally:
        writer.join(timeout=10.0)

    assert [g[0] for g in got] == list(range(4))
    np.testing.assert_allclose([g[2][0] for g in got], [0.0, 2.0, 4.0, 6.0])


# The two halves of the cross-process test below. Each runs in its own
# interpreter, so neither h5py nor any file lock touches the pytest process.
_PROC_WRITER = textwrap.dedent('''
    import sys, time
    from pathlib import Path
    import numpy as np, h5py

    path, go, n = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    with h5py.File(path, "w", libver="latest") as f:
        f.attrs["FORMAT"] = "ladruno-monitor"
        f.attrs["FORMAT_VERSION"] = 1
        f.attrs["GENERATOR"] = "Ladruno"
        f.create_dataset(
            "COLUMNS", data=np.array(["node1.disp.dof1"], dtype="S32"))
        step = f.create_dataset("STEP", shape=(0,), maxshape=(None,),
                                dtype="i4", chunks=(8,))
        tvec = f.create_dataset("TIME", shape=(0,), maxshape=(None,),
                                dtype="f8", chunks=(8,))
        frames = f.create_dataset("FRAMES", shape=(0, 1), maxshape=(None, 1),
                                  dtype="f8", chunks=(8, 1))
        f.swmr_mode = True

        def append(k):
            # The fork's order: FRAMES, then TIME, then STEP, each flushed.
            frames.resize((k + 1, 1))
            frames[k, 0] = 2.0 * k
            frames.flush()
            tvec.resize((k + 1,))
            tvec[k] = 0.01 * (k + 1)
            tvec.flush()
            step.resize((k + 1,))
            step[k] = k
            step.flush()

        append(0)
        print("ready", flush=True)
        deadline = time.monotonic() + 60.0
        while not go.exists():
            if time.monotonic() > deadline:
                sys.exit("writer: the reader never signalled 'go'")
            time.sleep(0.01)
        for k in range(1, n):
            append(k)
            time.sleep(0.02)
''')

_PROC_READER = textwrap.dedent('''
    import json, sys
    from pathlib import Path
    from apeGmsh.results.monitor import tail_monitor

    path, go, n = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    gen = tail_monitor(path, timeout=10.0, poll=0.02)
    got = [next(gen)]   # the file is open now, holding one frame
    go.touch()          # and only now does the writer append the rest
    for s, t, row in gen:
        got.append((s, t, row))
        if len(got) == n:
            break
    gen.close()
    print(json.dumps([[s, t, row.tolist()] for s, t, row in got]))
''')


def _child_env(locking: "str | None") -> dict:
    """The children's environment: this worktree's ``src`` first on the
    path, and ``HDF5_USE_FILE_LOCKING`` set to ``locking``, or absent."""
    src = Path(_monitor_module.__file__).resolve().parents[2]
    env = dict(os.environ)
    env.pop("HDF5_USE_FILE_LOCKING", None)
    if locking is not None:
        env["HDF5_USE_FILE_LOCKING"] = locking
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(src), env.get("PYTHONPATH")) if p
    )
    return env


def _follow_a_writer_in_another_process(tmp_path: Path, env: dict) -> None:
    """Run ``_PROC_WRITER`` and ``_PROC_READER`` in two interpreters under
    ``env``; both must exit cleanly and the reader must get every frame."""
    n = 6
    path, go = tmp_path / "live.h5", tmp_path / "go"
    writer = subprocess.Popen(
        [sys.executable, "-c", _PROC_WRITER, str(path), str(go), str(n)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
    )
    try:
        line = writer.stdout.readline().strip()
        assert line == "ready", (
            f"writer did not start: {line!r}\n{writer.stderr.read()}"
        )
        reader = subprocess.run(
            [sys.executable, "-c", _PROC_READER, str(path), str(go), str(n)],
            capture_output=True, text=True, env=env, timeout=120,
        )
        _, writer_err = writer.communicate(timeout=60)
        assert writer.returncode == 0, (
            f"the writer died (rc {writer.returncode}) while the reader "
            f"tailed its file:\n{writer_err}"
        )
        assert reader.returncode == 0, reader.stderr
    finally:
        if writer.poll() is None:
            writer.kill()
            writer.communicate()

    got = json.loads(reader.stdout)
    assert [g[0] for g in got] == list(range(n))
    np.testing.assert_allclose([g[1] for g in got],
                               [0.01 * (k + 1) for k in range(n)])
    np.testing.assert_allclose([g[2][0] for g in got],
                               [2.0 * k for k in range(n)])


def test_tail_follows_a_writer_in_another_process(tmp_path: Path) -> None:
    """A reader in another process sees every frame appended after it opened.

    ``tail_monitor`` refreshed each dataset through its low-level id
    (``ds.id.refresh()``). For a file opened read-only, h5py caches the
    shape, and the dataspace its slice reader selects against, on the
    high-level ``Dataset``; only ``Dataset.refresh()`` clears that cache.
    The loop therefore kept the extent it saw at open, and a reader
    tailing a live solver yielded the frames already on disk and then
    nothing more.

    The two writer-thread tests above could not see this: a reader that
    opens a file its own process is writing shares the writer's
    read-write handle, so h5py caches nothing. Here the writer is a
    separate process, as the solver is. It writes frame 0 and waits; the
    reader opens the file, takes frame 0, and only then tells the writer
    to append frames 1..5, so the frames that must arrive are exactly the
    ones appended after the reader opened.

    Both children run with ``HDF5_USE_FILE_LOCKING=FALSE`` so that this
    test isolates the refresh; the test below drops it.
    """
    _follow_a_writer_in_another_process(tmp_path, _child_env("FALSE"))


def test_tail_leaves_the_writer_alive_without_the_locking_env_var(
    tmp_path: Path,
) -> None:
    """A tailing reader must not kill the process writing the file.

    ``tail_monitor`` opened the sink with HDF5 file locking on, and HDF5
    holds a SWMR reader's lock for as long as the file is open. On
    Windows that lock is mandatory: the writer's next flush failed with
    ``file write failed ... errno = 13, 'Permission denied'`` and the
    writer process died, so a viewer tailing a live run killed the run's
    monitor output. The old docstring's remedy, setting
    ``HDF5_USE_FILE_LOCKING=FALSE``, works only before HDF5 initialises,
    which a viewer or notebook that has already imported h5py cannot do.

    Here neither child has the variable, as neither a solver nor a viewer
    does by default. The test fails on Windows without the fix. On Linux
    HDF5 locks with ``flock()``, which is advisory and never blocks a
    write, so it passes there with or without the fix.
    """
    _follow_a_writer_in_another_process(tmp_path, _child_env(None))


@pytest.mark.parametrize(
    ("h5py_version", "hdf5_version", "expected"),
    [
        ((3, 4, 0), (1, 14, 6), {}),      # h5py has no locking= before 3.5
        ((3, 15, 1), (1, 10, 6), {}),
        ((3, 15, 1), (1, 10, 7), {"locking": False}),
        ((3, 15, 1), (1, 12, 0), {}),     # 1.12.0 predates the property
        ((3, 15, 1), (1, 12, 1), {"locking": False}),
        ((3, 15, 1), (1, 14, 6), {"locking": False}),
    ],
)
def test_locking_is_turned_off_only_where_h5py_and_hdf5_accept_it(
    monkeypatch: pytest.MonkeyPatch, h5py_version, hdf5_version, expected,
) -> None:
    """On an older stack ``tail_monitor`` opens as it always did, rather
    than passing a keyword h5py rejects or a property HDF5 lacks."""
    import h5py

    monkeypatch.setattr(h5py.version, "version_tuple", h5py_version)
    monkeypatch.setattr(h5py.version, "hdf5_version_tuple", hdf5_version)
    assert _monitor_module._no_file_locking() == expected


def test_tail_open_error_other_than_a_locking_mismatch_propagates(
    tmp_path: Path,
) -> None:
    with pytest.raises(OSError):
        next(tail_monitor(tmp_path / "missing.h5"))


# ---------------------------------------------------------------------------
# Live parity — run a monitored analysis and check the sink vs ops.nodeDisp
# ---------------------------------------------------------------------------

@pytest.mark.ladruno_fork
def test_monitor_live_parity(tmp_path: Path) -> None:
    # The Monitor recorder is fork-only, and openseespy by name is the stock
    # binding beside a fork build, so take the module the bridge resolves.
    from apeGmsh.opensees.emitter.live import get_ops

    ops = get_ops()
    sink = str(tmp_path / "mon.h5")
    try:
        ops.wipe()
        ops.model("basic", "-ndm", 2, "-ndf", 2)
        for i, x in enumerate([0.0, 1.0, 2.0], start=1):
            ops.node(i, x, 0.0)
        ops.fix(1, 1, 1)
        ops.fix(2, 0, 1)
        ops.fix(3, 0, 1)
        ops.uniaxialMaterial("Elastic", 1, 1000.0)
        ops.element("Truss", 1, 1, 2, 1.0, 1)
        ops.element("Truss", 2, 2, 3, 1.0, 1)
        ops.mass(2, 1.0, 1.0)
        ops.mass(3, 1.0, 1.0)
        ops.recorder("Monitor", "-node", 3, "-dof", 1, "-resp", "disp",
                     "-sink", sink, "-every", 1)
    except Exception:
        pytest.skip("running build has no 'Monitor' recorder (needs the fork)")
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(3, 10.0, 0.0)
    ops.constraints("Plain")
    ops.numberer("Plain")
    ops.system("BandGen")
    ops.test("NormDispIncr", 1e-10, 25)
    ops.algorithm("Newton")
    ops.integrator("Newmark", 0.5, 0.25)
    ops.analysis("Transient")
    live = []
    for _ in range(10):
        ops.analyze(1, 0.02)
        live.append(ops.nodeDisp(3, 1))
    ops.wipe()

    m = read_monitor(sink)
    assert m.columns == ("node3.disp.dof1",)
    np.testing.assert_allclose(m.channel("node3.disp.dof1"), live, atol=1e-9)
