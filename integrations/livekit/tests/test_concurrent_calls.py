"""Concurrent callers must overlap speech, report failure and clean up owned workers."""

from __future__ import annotations

import asyncio
import io
import json
import os
import sys
import textwrap
import time
import urllib.error

import pytest
from speech_test_support import AudioTimeline, latency_summary, overlap, wait_for_callers
from test_reliability_runner import arguments, runner


def barrier_environment(monkeypatch, folder):
    monkeypatch.setenv("VOICEBOX_TEST_BARRIER", str(folder))
    monkeypatch.setenv("VOICEBOX_TEST_CALLER", "1")
    monkeypatch.delenv("VOICEBOX_TEST_BARRIER_TIMEOUT", raising=False)


@pytest.mark.asyncio
async def test_barrier_waits_for_release_and_does_not_reuse_markers(tmp_path, monkeypatch):
    barrier_environment(monkeypatch, tmp_path)
    task = asyncio.create_task(wait_for_callers(1))
    await asyncio.sleep(0.04)
    assert not task.done()
    assert json.loads((tmp_path / "1.ready").read_text())["pid"] == os.getpid()
    with pytest.raises(FileExistsError):
        await wait_for_callers(1)
    release = time.monotonic() + 0.05
    (tmp_path / "release.json").write_text(json.dumps({"start_monotonic": release}))
    await task
    assert time.monotonic() >= release


@pytest.mark.asyncio
async def test_barrier_timeout_and_cancellation_remove_only_own_marker(tmp_path, monkeypatch):
    barrier_environment(monkeypatch, tmp_path)
    (tmp_path / "2.ready").write_text("other caller")
    with pytest.raises(TimeoutError):
        await wait_for_callers(0.03)
    assert not (tmp_path / "1.ready").exists()
    task = asyncio.create_task(wait_for_callers(1))
    await asyncio.sleep(0.03)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not (tmp_path / "1.ready").exists()
    assert (tmp_path / "2.ready").read_text() == "other caller"


@pytest.mark.asyncio
async def test_barrier_rejects_unbounded_release(tmp_path, monkeypatch):
    barrier_environment(monkeypatch, tmp_path)
    (tmp_path / "release.json").write_text(
        json.dumps({"start_monotonic": time.monotonic() + 10000})
    )
    with pytest.raises(ValueError, match="release"):
        await wait_for_callers(0.1)
    assert not (tmp_path / "1.ready").exists()


def test_overlap_counts_distinct_callers_and_requires_positive_duration():
    assert overlap({"1": [[0, 2], [1, 3]], "2": [[1, 2]]}) == {
        "peak_callers": 2,
        "overlap_s": 1,
        "seconds_by_callers": {"1": 2, "2": 1},
    }
    assert overlap({"1": [[0, 2]], "2": [[2, 3]]})["peak_callers"] == 1
    assert overlap({"1": [], "2": []})["overlap_s"] == 0
    with pytest.raises(ValueError, match="interval"):
        overlap({"1": [[1, float("inf")]]})


def test_timeline_merges_pcm_frames_but_keeps_quiet_gaps(tmp_path):
    timeline = AudioTimeline()
    timeline.add("caller", 10, 0.02)
    timeline.add("caller", 10.021, 0.02)
    timeline.add("caller", 11, 0.02)
    timeline.save(tmp_path / "load.json")
    report = json.loads((tmp_path / "load.json").read_text())
    assert report["clock"] == "host_monotonic"
    assert len(report["audio"]["caller"]) == 2
    assert report["audio"]["caller"][0] == pytest.approx([10, 10.041])
    assert not report["audio"]["bot"]
    assert latency_summary([4, 1, 2, 3]) == {"count": 4, "p50_s": 2, "p95_s": 4, "max_s": 4}


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX termination")
def test_pcm_checkpoint_survives_unhandled_process_termination(tmp_path):
    output = tmp_path / "load.json"
    source = textwrap.dedent(
        """
        import pathlib, sys, time
        from speech_test_support import AudioTimeline
        timeline = AudioTimeline(pathlib.Path(sys.argv[1]))
        while True:
            timeline.add('caller', time.monotonic(), 0.02)
            time.sleep(0.02)
        """
    )
    with (tmp_path / "child.log").open("w") as log, pytest.raises(runner.subprocess.TimeoutExpired):
        runner.execute(
            [sys.executable, "-c", source, str(output)],
            env=dict(os.environ, PYTHONPATH=str(runner.ROOT / "integrations")),
            log=log,
            timeout=1.3,
        )
    data = json.loads(output.read_text())
    assert data["finished"] - data["started"] >= 1
    assert data["audio"]["caller"]
    assert overlap({"1": data["audio"]["caller"]})["peak_callers"] == 1


def dummy_commands(mode):
    source = textwrap.dedent(
        """
        import asyncio, json, os, pathlib, signal, sys, time
        from speech_test_support import wait_for_callers
        folder = pathlib.Path(os.environ['VOICEBOX_TEST_BARRIER']).parent
        caller = os.environ['VOICEBOX_TEST_CALLER']
        def stop(*args):
            (folder / (caller + '.stopped')).write_text('cleaned')
            raise SystemExit(0)
        signal.signal(signal.SIGTERM, stop)
        mode = sys.argv[1]
        if mode == 'not_ready':
            time.sleep(30)
        time.sleep(0.1 * int(caller))
        asyncio.run(wait_for_callers())
        (folder / (caller + '.started')).write_text(str(time.monotonic()))
        if mode == 'failure':
            if caller == '1':
                raise SystemExit(7)
            time.sleep(30)
        if mode == 'timeout':
            time.sleep(30)
        time.sleep(0.1)
        """
    )
    return [[sys.executable, "-c", source, mode] for _ in range(2)]


def execute_dummy(tmp_path, mode, timeout=5, barrier_timeout=3):
    return runner.execute_callers(
        dummy_commands(mode),
        env=dict(os.environ, PYTHONPATH=str(runner.ROOT / "integrations")),
        folder=tmp_path,
        timeout=timeout,
        barrier_timeout=barrier_timeout,
    )


def test_real_processes_rendezvous_before_starting_together(tmp_path):
    result = execute_dummy(tmp_path, "success")
    assert result == {"exit_codes": [0, 0], "error": None, "barrier_released": True}
    starts = [float((tmp_path / f"{number}.started").read_text()) for number in (1, 2)]
    assert max(starts) - min(starts) < 0.1
    with pytest.raises(FileExistsError):
        execute_dummy(tmp_path, "success")


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX termination")
@pytest.mark.parametrize("mode", ["failure", "timeout", "not_ready"])
def test_failed_or_stalled_cohort_stops_all_owned_processes(tmp_path, mode):
    result = execute_dummy(tmp_path, mode, timeout=1, barrier_timeout=0.8)
    assert result["error"]
    assert all(code is not None for code in result["exit_codes"])
    assert (tmp_path / "2.stopped").read_text() == "cleaned"
    if mode == "failure":
        assert result["exit_codes"][0] == 7
    else:
        assert (tmp_path / "1.stopped").read_text() == "cleaned"


def test_failed_caller_does_not_count_as_capacity_or_successful_latency(tmp_path):
    for number in (1, 2):
        folder = tmp_path / f"caller-{number}"
        folder.mkdir()
        (folder / "summary.json").write_text(
            json.dumps(
                {
                    "pass": number == 1,
                    "error": "transport failed" if number == 2 else None,
                    "turns": [
                        {
                            "initial_reply_latency_s": number,
                            "reply_latency_s": number,
                            "barge_stop_s": number / 10,
                        }
                    ],
                }
            )
        )
        (folder / "load.json").write_text(
            json.dumps(
                {
                    "clock": "host_monotonic",
                    "started": 0,
                    "finished": 5,
                    "audio": {"caller": [[1, 2]], "bot": [[3, 4]]},
                }
            )
        )
    evidence = runner.concurrent_evidence(
        tmp_path, "pipecat", {"exit_codes": [0, 1], "error": "failed"}, 2
    )
    assert evidence["successful_callers"] == evidence["failed_callers"] == 1
    assert evidence["error_rate"] == 0.5
    assert evidence["caller_audio"]["overlap_s"] == 1
    assert evidence["call_lifetimes"]["overlap_s"] == 5
    assert evidence["latency"]["reply"]["count"] == 1
    assert evidence["latency"]["reply"]["max_s"] == 1
    assert evidence["completed_interruptions"] == 1
    assert evidence["callers"][1]["errors"] == ["transport failed"]


def test_unique_livekit_ports_and_names_without_secrets_in_arguments(tmp_path):
    args = arguments(tmp_path)
    commands = [
        runner.driver_command(args, "livekit", sys.executable, tmp_path / str(n), "owned", n)
        for n in range(1, 5)
    ]
    assert [cmd[cmd.index("--port-base") + 1] for cmd in commands] == [
        "7980",
        "7983",
        "7986",
        "7989",
    ]
    assert len({cmd[cmd.index("--container") + 1] for cmd in commands}) == 4
    assert len({cmd[cmd.index("--out-dir") + 1] for cmd in commands}) == 4


def test_existing_evidence_cannot_be_overwritten(tmp_path, monkeypatch):
    (tmp_path / "summary.json").write_text("prior evidence")
    monkeypatch.setattr(runner.subprocess, "check_output", lambda *a, **kw: pytest.fail("docker"))
    with pytest.raises(FileExistsError, match="never overwritten"):
        runner.run(arguments(tmp_path))
    assert (tmp_path / "summary.json").read_text() == "prior evidence"


def test_reconnect_counts_each_concurrent_call(tmp_path):
    for number in (1, 2):
        folder = tmp_path / f"caller-{number}"
        folder.mkdir()
        (folder / "summary.json").write_text('{"turns": [{}, {}]}')
    before = {"accepted": 3, "idle_closed": 1}
    assert runner.reconnect_evidence(tmp_path, before, {"accepted": 7, "idle_closed": 3}, 2)[
        "checked"
    ]
    with pytest.raises(RuntimeError, match="did not reconnect"):
        runner.reconnect_evidence(tmp_path, before, {"accepted": 6, "idle_closed": 3}, 2)


@pytest.mark.parametrize(
    ("status", "body", "classification"),
    [
        (429, b"queue is full", "queue_rejection"),
        (429, b"quota exceeded", "unexpected_http_error"),
        (503, b"queue is full", "unexpected_http_error"),
    ],
)
def test_overload_probe_distinguishes_queue_admission_from_other_errors(
    monkeypatch, status, body, classification
):
    monkeypatch.setattr(runner, "request", lambda *a, **kw: {"key": "probe"})

    def reject(*args, **kwargs):
        raise urllib.error.HTTPError(
            "http://local", status, "rejected", {"Retry-After": "5"}, io.BytesIO(body)
        )

    monkeypatch.setattr(runner.urllib.request, "urlopen", reject)
    result = runner.overload_probe("http://local", "admin")
    assert result["classification"] == classification
    assert result["pass"] == (classification == "queue_rejection")


def test_overload_probe_reports_transport_error_separately(monkeypatch):
    monkeypatch.setattr(runner, "request", lambda *a, **kw: {"key": "probe"})

    def disconnect(*args, **kwargs):
        raise OSError("connection reset")

    monkeypatch.setattr(runner.urllib.request, "urlopen", disconnect)
    result = runner.overload_probe("http://local", "admin")
    assert result["classification"] == "transport_error"
    assert not result["pass"]


def test_queue_rejection_and_transport_counters_are_reported_separately():
    deltas = runner.counter_delta(
        {},
        {
            'voicebox_speech_errors_total{code="queue_full"}': 2,
            'voicebox_websocket_closed_total{kind="speech",reason="idle_timeout"}': 4,
            'voicebox_rate_limited_total{dimension="websocket_events"}': 1,
        },
    )
    report = runner.rejection_summary(deltas)
    assert report["speech_queue_full"] == 2
    assert report["http_429"] == 0
    assert len(report["rate_limits"]) == len(report["websocket_close_reasons"]) == 1
