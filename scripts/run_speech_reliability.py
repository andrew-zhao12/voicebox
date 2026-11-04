"""Run model-backed voice-agent checks against an isolated, disposable Voicebox container.

Uses separately installed LiveKit/Pipecat interpreters; never changes a host server.
The container is restarted between passes to exercise recovery with persisted keys.
"""

import argparse
import json
import os
import secrets
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from contextlib import ExitStack
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "integrations"))
from speech_test_support import latency_summary, overlap  # noqa: E402 -- standalone runner


def request(url, *, key=None, data=None):
    """Make a bounded local request without putting credentials in command arguments."""
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, headers=headers, data=json.dumps(data).encode() if data else None)
    with urllib.request.urlopen(req, timeout=10) as response:
        body = response.read()
    return json.loads(body) if body else None


def ready(url, timeout):
    """Wait for explicit model preloads after boot or an owned-container restart."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            request(url + "/health/ready")
            return
        except (OSError, urllib.error.HTTPError):
            time.sleep(1)
    raise RuntimeError("Voicebox did not become ready within the model preload timeout")


def read_metrics(url, key):
    req = urllib.request.Request(url + "/metrics", headers={"Authorization": "Bearer " + key})
    with urllib.request.urlopen(req, timeout=10) as response:
        lines = response.read().decode().splitlines()
    values = {}
    for line in lines:
        parts = line.split()
        if len(parts) == 2 and not parts[0].startswith("#"):
            values[parts[0]] = float(parts[1])
    return values


def speech_connections(url, key):
    values = read_metrics(url, key)
    return {
        "accepted": values.get('voicebox_websocket_accepted_total{kind="speech"}', 0),
        "idle_closed": values.get('voicebox_websocket_closed_total{kind="speech",reason="idle_timeout"}', 0),
    }


def reconnect_evidence(folder, before, after, callers=1):
    """A successful same-call turn after server idle closure proves a fresh connection."""
    folders = [folder] if callers == 1 else [folder / f"caller-{number}" for number in range(1, callers + 1)]
    counts_per_call = [len(json.loads((path / "summary.json").read_text())["turns"]) for path in folders]
    turns = sum(counts_per_call)
    expected_closes = sum(max(0, count - 1) for count in counts_per_call)
    counts = {name: after[name] - before[name] for name in before}
    if expected_closes and (counts["idle_closed"] < expected_closes or counts["accepted"] < turns):
        raise RuntimeError(f"Pipecat did not reconnect across {turns} turns: {counts}")
    return {**counts, "turns": turns, "checked": expected_closes > 0}


def wait_idle(url, key, timeout=30):
    """Require queue/session gauges to return to zero after each disconnected call."""
    wanted = {
        "voicebox_queue_pending_jobs",
        "voicebox_queue_running_jobs",
        "voicebox_realtime_sessions",
        "voicebox_websocket_sessions",
        "voicebox_speech_pending_flushes",
    }
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        values = {name: value for name, value in read_metrics(url, key).items() if name.split("{", 1)[0] in wanted}
        found = {name.split("{", 1)[0] for name in values}
        if not wanted <= found:
            raise RuntimeError("Required Voicebox queue/session metrics are missing")
        if all(value == 0 for value in values.values()):
            return values
        time.sleep(0.5)
    raise RuntimeError(f"Call leaked active work after disconnect: {values}")


def execute(command, *, env, log, timeout):
    """Terminate a timed-out/interrupted driver gracefully so it cleans up its own workers."""
    process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        return process.wait(timeout=timeout)
    finally:
        if process.poll() is None:
            if hasattr(os, "killpg"):
                os.killpg(process.pid, signal.SIGTERM)
            else:
                process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                if hasattr(os, "killpg"):
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
                process.wait(timeout=5)


def stop_callers(processes):
    """Signal all owned process groups before waiting, bounding cleanup for the whole cohort."""
    alive = [process for process in processes if process.poll() is None]
    for process in processes:
        try:
            if hasattr(os, "killpg"):
                os.killpg(process.pid, signal.SIGTERM)
            elif process in alive:
                process.terminate()
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 30
    for process in alive:
        try:
            process.wait(timeout=max(0.01, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            try:
                if hasattr(os, "killpg"):
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
            except ProcessLookupError:
                pass
            process.wait(timeout=5)


def execute_callers(commands, *, env, folder, timeout, barrier_timeout):
    """Run bounded independent callers and release them only after every greeting ends."""
    barrier = folder / "barrier"
    barrier.mkdir(parents=True, exist_ok=False)
    processes = []
    error = None
    released = False
    started = time.monotonic()
    with ExitStack() as files:
        try:
            for number, command in enumerate(commands, 1):
                child_env = dict(
                    env,
                    VOICEBOX_TEST_BARRIER=str(barrier),
                    VOICEBOX_TEST_CALLER=str(number),
                    VOICEBOX_TEST_BARRIER_TIMEOUT=str(barrier_timeout),
                )
                log = files.enter_context((folder / f"caller-{number}.log").open("x"))
                processes.append(
                    subprocess.Popen(
                        command, cwd=ROOT, env=child_env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
                    )
                )
            while True:
                codes = [process.poll() for process in processes]
                if any(code is not None and code != 0 for code in codes):
                    error = "A caller failed; remaining callers were stopped"
                    break
                if not released:
                    if any(code is not None for code in codes):
                        error = "A caller exited before the synchronized conversation began"
                        break
                    if all((barrier / f"{number}.ready").exists() for number in range(1, len(processes) + 1)):
                        release = barrier / "release.tmp"
                        release.write_text(json.dumps({"start_monotonic": time.monotonic() + 0.25}))
                        release.replace(barrier / "release.json")
                        released = True
                    elif time.monotonic() - started >= barrier_timeout:
                        error = "Timed out waiting for every caller's greeting"
                        break
                if all(code is not None for code in codes):
                    break
                if time.monotonic() - started >= timeout:
                    error = "Concurrent callers exceeded the run timeout"
                    break
                time.sleep(0.05)
        except Exception as exc:
            error = f"Caller launch failed: {type(exc).__name__}: {exc}"
        finally:
            stop_callers(processes)
    return {"exit_codes": [process.returncode for process in processes], "error": error, "barrier_released": released}


def driver_command(args, integration, python, folder, name, caller=0):
    """Give each caller its own worker, ports, room namespace and artifact directory."""
    session_timeout = max(900, int(args.duration) + args.turns * 240 + 180)
    if integration == "livekit":
        command = [
            python,
            "integrations/livekit/e2e/run_e2e.py",
            "--tts-transport",
            args.tts,
            "--container",
            name + "-livekit" + (f"-{caller}" if caller else ""),
            "--port-base",
            str(args.livekit_port + max(0, caller - 1) * 3),
            "--session-timeout",
            str(session_timeout),
        ]
    else:
        command = [python, "integrations/pipecat/e2e.py", "--tts", args.tts, "--timeout", "120"]
    return [
        *command,
        "--llm",
        "echo",
        "--turns",
        str(args.turns),
        "--duration",
        str(args.duration),
        "--idle-between",
        "18",
        "--barge-in",
        "--max-reply-latency",
        str(args.max_reply_latency),
        "--out-dir",
        str(folder),
    ]


def counter_delta(before, after):
    """Keep shared-server rejection signals separate from individual transport/test failures."""
    families = (
        "voicebox_rate_limited_total",
        "voicebox_speech_errors_total",
        "voicebox_websocket_closed_total",
        "voicebox_generations_total",
        "voicebox_http_requests_total",
    )
    return {
        name: value - before.get(name, 0)
        for name, value in after.items()
        if name.split("{", 1)[0] in families and value > before.get(name, 0)
    }


def rejection_summary(deltas):
    """Expose queue, quota and transport signals without attributing global counts to a caller."""
    return {
        "http_429": sum(
            value
            for name, value in deltas.items()
            if name.startswith("voicebox_http_requests_total{") and 'status="429"' in name
        ),
        "http_503": sum(
            value
            for name, value in deltas.items()
            if name.startswith("voicebox_http_requests_total{") and 'status="503"' in name
        ),
        "speech_queue_full": sum(
            value
            for name, value in deltas.items()
            if name.startswith("voicebox_speech_errors_total{") and 'code="queue_full"' in name
        ),
        "rate_limits": {
            name: value for name, value in deltas.items() if name.startswith("voicebox_rate_limited_total{")
        },
        "websocket_close_reasons": {
            name: value for name, value in deltas.items() if name.startswith("voicebox_websocket_closed_total{")
        },
    }


def concurrent_evidence(folder, integration, execution, callers):
    """Report genuine PCM overlap and native per-caller outcomes, including partial failures."""
    input_audio, output_audio, connected = {}, {}, {}
    latencies = {"reply": [], "followup": [], "interruption_stop": []}
    outcomes = []
    for number in range(1, callers + 1):
        path = folder / f"caller-{number}"
        observed = {name: [] for name in latencies}
        entry = {"caller": number, "exit_code": None, "passed": False, "errors": []}
        if len(execution["exit_codes"]) >= number:
            entry["exit_code"] = execution["exit_codes"][number - 1]
        try:
            report = json.loads((path / "summary.json").read_text())
            if integration == "livekit":
                entry["passed"] = bool(report) and all(session["pass"] for session in report)
                entry["errors"] = [failure for session in report for failure in session["failures"]]
                for session in report:
                    for field, value in session["timings"].items():
                        if value is None:
                            continue
                        if field.endswith("barge_stop_s"):
                            observed["interruption_stop"].append(value)
                        elif field == "barge_end_to_reply_s" or field.endswith("barge_reply_s"):
                            observed["followup"].append(value)
                        elif field == "user_end_to_reply_s" or (
                            field.startswith("turn_") and field.endswith("reply_s")
                        ):
                            observed["reply"].append(value)
            else:
                entry["passed"] = report["pass"]
                entry["errors"] = [report["error"]] if report.get("error") else []
                for turn in report.get("turns", []):
                    observed["reply"].append(turn["initial_reply_latency_s"])
                    observed["followup"].append(turn["reply_latency_s"])
                    observed["interruption_stop"].append(turn["barge_stop_s"])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            entry["passed"] = False
            entry["errors"].append(f"Missing or invalid caller report: {exc}")
        input_audio[str(number)], output_audio[str(number)], connected[str(number)] = [], [], []
        try:
            for timeline_path in path.glob("**/load.json"):
                timeline = json.loads(timeline_path.read_text())
                if timeline.get("clock") != "host_monotonic":
                    raise ValueError("Caller timeline does not use the local monotonic clock")
                overlap(timeline["audio"])
                input_audio[str(number)].extend(timeline["audio"]["caller"])
                output_audio[str(number)].extend(timeline["audio"]["bot"])
                connected[str(number)].append([timeline["started"], timeline["finished"]])
            if not connected[str(number)]:
                raise ValueError("Missing caller audio timeline")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            entry["passed"] = False
            entry["errors"].append(f"Missing or invalid audio timeline: {exc}")
        entry["passed"] = entry["passed"] and entry["exit_code"] == 0
        entry["latency_samples"] = observed
        if entry["passed"]:
            for name, values in observed.items():
                latencies[name].extend(values)
        outcomes.append(entry)
    return {
        **execution,
        "requested_callers": callers,
        "successful_callers": sum(entry["passed"] for entry in outcomes),
        "failed_callers": sum(not entry["passed"] for entry in outcomes),
        "error_rate": sum(not entry["passed"] for entry in outcomes) / callers,
        "callers": outcomes,
        "caller_audio": overlap(input_audio),
        "bot_audio": overlap(output_audio),
        "call_lifetimes": overlap(connected),
        "latency": {name: latency_summary(values) for name, values in latencies.items()},
        "completed_interruptions": len(latencies["interruption_stop"]),
    }


def overload_probe(url, admin):
    """Exercise controlled queue admission refusal, separately from successful call capacity."""
    key = request(
        url + "/auth/keys",
        key=admin,
        data={"id": "overload-probe", "role": "client", "limits": {"max_pending_jobs": 0}},
    )["key"]
    started = time.monotonic()
    probe = urllib.request.Request(
        url + "/v1/audio/speech",
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
        data=json.dumps(
            {"model": "tts-1", "voice": "af_heart", "input": "A queue rejection probe.", "response_format": "pcm"}
        ).encode(),
    )
    try:
        with urllib.request.urlopen(probe, timeout=10) as response:
            return {
                "pass": False,
                "classification": "queue_admission_unexpectedly_succeeded",
                "status": response.status,
            }
    except urllib.error.HTTPError as exc:
        body = exc.read(8192).decode(errors="replace")
        retry_after = exc.headers.get("Retry-After")
        expected = exc.code == 429 and "queue is full" in body.lower() and retry_after is not None
        return {
            "pass": expected,
            "classification": "queue_rejection" if expected else "unexpected_http_error",
            "status": exc.code,
            "retry_after": retry_after,
            "elapsed_s": round(time.monotonic() - started, 3),
            "body": body,
        }
    except OSError as exc:
        return {
            "pass": False,
            "classification": "transport_error",
            "error": str(exc),
            "elapsed_s": round(time.monotonic() - started, 3),
        }


def stop_on_signal(signum, _frame):
    raise SystemExit(128 + signum)


def run(args):
    """Return nonzero for any failed conversation; remove only this run's container."""
    out = Path(args.out_dir or tempfile.mkdtemp(prefix="voicebox-reliability-")).resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Use a new or empty output directory; existing evidence is never overwritten")
    out.mkdir(parents=True, exist_ok=True)
    name = "voicebox-reliability-" + secrets.token_hex(6)
    admin = secrets.token_urlsafe(32)
    environment = out / ".container-env"
    environment.touch(mode=0o600, exist_ok=False)
    environment.write_text(
        f"VOICEBOX_API_KEY={admin}\nVOICEBOX_PRELOAD_MODELS=kokoro,whisper-base\n"
        "VOICEBOX_REALTIME_IDLE_S=15\nVOICEBOX_SPEECH_IDLE_S=10\n"
        "VOICEBOX_LOG_FORMAT=json\nVOICEBOX_REPLICA_THREADS=2\n"
    )
    container_id = None
    results = []
    try:
        container_id = subprocess.check_output(
            [
                "docker",
                "run",
                "-d",
                "--name",
                name,
                "-p",
                "127.0.0.1::17493",
                "--env-file",
                str(environment),
                args.image,
            ],
            text=True,
        ).strip()
        address = subprocess.check_output(["docker", "port", container_id, "17493/tcp"], text=True).strip()
        url = "http://" + address
        ready(url, args.ready_timeout)
        key = request(
            url + "/auth/keys",
            key=admin,
            data={
                "id": "reliability",
                "role": "client",
                "limits": {
                    "requests": 10000,
                    "inference": 10000,
                    "tts_chars": 1000000,
                    "max_pending_jobs": 32,
                    "max_realtime_sessions": 16,
                    "websocket_events": 12000 * args.callers,
                },
            },
        )["key"]
        env = dict(os.environ, VOICEBOX_URL=url, VOICEBOX_CLIENT_KEY=key, VOICEBOX_ADMIN_KEY=admin)
        for field in ("VOICEBOX_TEST_BARRIER", "VOICEBOX_TEST_CALLER", "VOICEBOX_TEST_BARRIER_TIMEOUT"):
            env.pop(field, None)
        # External account credentials cannot accidentally turn the CI smoke into paid traffic.
        env.pop("VOICEBOX_TTS_TIMEOUT", None)
        for number in range(1, args.rounds + 1):
            if number > 1:
                subprocess.run(["docker", "restart", "-t", "45", container_id], check=True, stdout=subprocess.DEVNULL)
                # Docker can assign a new ephemeral host port on restart (notably Desktop).
                address = subprocess.check_output(["docker", "port", container_id, "17493/tcp"], text=True).strip()
                url = "http://" + address
                env["VOICEBOX_URL"] = url
                ready(url, args.ready_timeout)
            for integration, python in [("livekit", args.livekit_python), ("pipecat", args.pipecat_python)]:
                folder = out / f"{integration}-{number}"
                session_timeout = max(900, int(args.duration) + args.turns * 240 + 180)
                print(f"{integration} pass {number}: {folder}", flush=True)
                before = (
                    speech_connections(url, admin) if integration == "pipecat" and args.tts == "websocket" else None
                )
                result = {"integration": integration, "round": number}
                if args.callers == 1:
                    command = driver_command(args, integration, python, folder, name)
                    with (out / f"{integration}-{number}.log").open("x") as log:
                        exit_code = execute(command, env=env, log=log, timeout=args.duration + session_timeout + 60)
                else:
                    metrics_before = read_metrics(url, admin)
                    commands = [
                        driver_command(args, integration, python, folder / f"caller-{caller}", name, caller)
                        for caller in range(1, args.callers + 1)
                    ]
                    execution = execute_callers(
                        commands,
                        env=env,
                        folder=folder,
                        timeout=args.duration + session_timeout + 60,
                        barrier_timeout=args.barrier_timeout,
                    )
                    evidence = concurrent_evidence(folder, integration, execution, args.callers)
                    evidence["server_counter_deltas"] = counter_delta(metrics_before, read_metrics(url, admin))
                    evidence["rejections"] = rejection_summary(evidence["server_counter_deltas"])
                    enough_overlap = evidence["caller_audio"]["seconds_by_callers"].get(str(args.callers), 0) >= 0.5
                    evidence["overlap_verified"] = enough_overlap
                    exit_code = int(
                        bool(execution["error"]) or evidence["successful_callers"] != args.callers or not enough_overlap
                    )
                    result["concurrent"] = evidence
                    (folder / "concurrent.json").write_text(json.dumps(evidence, indent=2) + "\n")
                result["exit_code"] = exit_code
                results.append(result)
                (out / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
                if exit_code and args.callers == 1:
                    raise RuntimeError(f"{integration} failed; inspect {folder} and its log")
                try:
                    result["idle_gauges"] = wait_idle(url, admin)
                    if before is not None and not exit_code:
                        result["idle_reconnect"] = reconnect_evidence(
                            folder, before, speech_connections(url, admin), args.callers
                        )
                except Exception as exc:
                    result["error"] = str(exc)
                    raise
                finally:
                    (out / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
                if exit_code:
                    raise RuntimeError(f"{integration} concurrent calls failed; inspect {folder}")
        if args.probe_overload:
            probe = overload_probe(url, admin)
            probe["idle_gauges"] = wait_idle(url, admin)
            (out / "overload-probe.json").write_text(json.dumps(probe, indent=2) + "\n")
            if not probe["pass"]:
                raise RuntimeError("Controlled queue overload probe failed")
        return 0
    finally:
        environment.unlink(missing_ok=True)
        if container_id:
            with (out / "voicebox.log").open("w") as log:
                subprocess.run(["docker", "logs", container_id], stdout=log, stderr=subprocess.STDOUT, check=False)
            subprocess.run(["docker", "rm", "-f", container_id], stdout=subprocess.DEVNULL, check=False)
        print(f"Artifacts: {out}", flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, help="local CPU image built from this checkout")
    parser.add_argument("--livekit-python", required=True)
    parser.add_argument("--pipecat-python", required=True)
    parser.add_argument("--tts", choices=["http", "websocket"], default="websocket")
    parser.add_argument("--rounds", type=int, default=2, help="restart the owned server between rounds")
    parser.add_argument("--turns", type=int, default=3)
    parser.add_argument("--callers", type=int, default=1, help="simultaneous callers per integration, 1..4")
    parser.add_argument(
        "--barrier-timeout", type=float, default=180, help="maximum startup/greeting wait for all callers"
    )
    parser.add_argument("--probe-overload", action="store_true", help="separately verify a controlled queue rejection")
    parser.add_argument("--duration", type=float, default=180, help="minimum seconds per integration/pass")
    parser.add_argument("--ready-timeout", type=float, default=900)
    parser.add_argument("--max-reply-latency", type=float, default=30, help="CPU CI allowance, not an SLO")
    parser.add_argument("--livekit-port", type=int, default=7980)
    parser.add_argument("--out-dir")
    args = parser.parse_args(argv)
    if not 1 <= args.rounds <= 10 or not 1 <= args.turns <= 100 or not 0 <= args.duration <= 3600:
        parser.error("rounds 1..10, turns 1..100, duration 0..3600 required")
    if not 0 < args.ready_timeout <= 3600 or not 0 < args.max_reply_latency <= 120:
        parser.error("ready-timeout must be 0..3600 and max-reply-latency 0..120 (exclusive of zero)")
    if not 1 <= args.callers <= 4 or not 0 < args.barrier_timeout <= 600:
        parser.error("callers must be 1..4 and barrier-timeout 0..600 (exclusive of zero)")
    if not 1024 <= args.livekit_port <= 65532 - (args.callers - 1) * 3:
        parser.error("livekit-port must leave three consecutive ports for each caller below 65535")
    return args


if __name__ == "__main__":
    for signal_name in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, signal_name):
            signal.signal(getattr(signal, signal_name), stop_on_signal)
    raise SystemExit(run(parse_args()))
