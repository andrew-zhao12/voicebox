"""Regression gates reject incompatible or incomplete evidence instead of giving false passes."""

import copy
import json

import pytest
from scripts import speech_benchmark as benchmark, speech_benchmark_compare as comparison


@pytest.fixture
def thresholds():
    return {
        "wer_max": 0.2,
        "wer_increase_max": 0.02,
        "cer_max": 0.2,
        "cer_increase_max": 0.02,
        "error_rate_max": 0,
        "error_rate_increase_max": 0,
        "minimum_requests_per_group": 3,
        "latency_s_p95_ratio_max": 1.2,
        "first_audio_s_p95_ratio_max": 1.2,
        "rtf_p95_ratio_max": 1.2,
        "audio_per_wall_x_ratio_min": 0.9,
        "successful_requests_per_s_ratio_min": 0.9,
    }


def rebuild(report):
    report["summaries"] = [
        benchmark.summarize([row for row in report["requests"] if row["kind"] == kind], 6, 1) for kind in ("stt", "tts")
    ]


@pytest.fixture
def report():
    audio = {
        "id": "human",
        "source": "real",
        "text": "The quick fox.",
        "sha256": "1" * 64,
        "path": "/old/host/human.wav",
        "bytes": 32044,
        "audio_s": 1.0,
        "sample_rate": 16000,
        "channels": 1,
    }
    tts = {"id": "speech", "source": "synthetic", "text": "A reply.", "model": "kokoro", "voice": "af_heart"}
    rows = []
    for kind, model, case in (("stt", "whisper-base", audio), ("tts", "kokoro", tts)):
        for repeat in range(3):
            row = benchmark.new_row(kind, model, case, 1, repeat)
            row.update(
                ok=True,
                status=200,
                latency_s=1.0,
                rtf=1.0,
                audio_s=1.0,
                audio_per_wall_x=1.0,
                first_audio_s=0.1 if kind == "tts" else None,
                audio_bytes=48000 if kind == "tts" else 0,
            )
            if kind == "stt":
                row.update(transcript=case["text"], **benchmark.accuracy(case["text"], case["text"]))
            rows.append(row)
    result = {
        "schema_version": 1,
        "manifest": {"name": "test corpus", "sha256": "2" * 64, "audio": [audio], "tts": [tts]},
        "settings": {
            "stt_models": ["whisper-base"],
            "concurrency": [1],
            "repeats": 3,
            "warmup": 0,
            "timeout": 120,
            "sample_interval": 0.5,
            "cancel_after": 0,
            "cancel_observe": 15,
        },
        "definitions": {key: key for key in ("normalization", "latency_s", "first_audio_s", "rtf", "capacity")},
        "client": {"python": "3.12", "platform": "test", "httpx": "0.28"},
        "comparison_metadata": {
            "inference": {
                "model_revisions": {"whisper-base": "revision1", "kokoro": "revision1"},
                "runtime": {"stt": "pytorch float32"},
                "speech_settings": {},
                "voices": {"af_heart": "revision1"},
            },
            "measurement": {
                "hardware": "same CPU",
                "replica": "single worker",
                "network": "loopback",
                "limits": "unlimited",
            },
        },
        "requests": rows,
        "warmups": [],
    }
    rebuild(result)
    return result


def test_equal_reports_pass_even_when_fixture_paths_move(report, thresholds):
    candidate = copy.deepcopy(report)
    candidate["manifest"]["audio"][0]["path"] = "/new/host/human.wav"
    result = comparison.compare(report, candidate, thresholds)
    assert result["pass"]
    assert len(result["checks"]) == 17


@pytest.mark.parametrize("regression", ["wer", "latency", "first_audio", "errors", "capacity"])
def test_quality_latency_and_errors_have_explicit_failures(report, thresholds, regression):
    candidate = copy.deepcopy(report)
    row = candidate["requests"][0 if regression in {"wer", "errors"} else -1]
    if regression == "wer":
        row.update(transcript="The slow fox.", **benchmark.accuracy("The quick fox.", "The slow fox."))
    elif regression == "latency":
        row["latency_s"] = row["rtf"] = 1.5
    elif regression == "first_audio":
        row["first_audio_s"] = 0.5
    elif regression == "errors":
        row.update(ok=False, status=429, error="HTTP 429")
    rebuild(candidate)
    if regression == "capacity":
        for summary in candidate["summaries"]:
            summary["wall_s"] *= 2
            summary["audio_per_wall_x"] /= 2
            summary["successful_requests_per_s"] /= 2
    result = comparison.compare(report, candidate, thresholds)
    assert not result["pass"]
    assert any(not check["pass"] for check in result["checks"])


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        ("settings", "repeats", 4),
        ("settings", "timeout", 60),
        ("definitions", "normalization", "different normalization"),
        ("client", "httpx", "changed"),
        ("manifest", "sha256", "3" * 64),
    ],
)
def test_incompatible_reports_fail_closed(report, thresholds, section, field, value):
    candidate = copy.deepcopy(report)
    candidate[section][field] = value
    with pytest.raises(ValueError, match=r"incompatible|coverage"):
        comparison.compare(report, candidate, thresholds)


def test_hardware_requires_explicit_quality_only_mode(report, thresholds):
    candidate = copy.deepcopy(report)
    candidate["comparison_metadata"]["measurement"]["hardware"] = "another CPU"
    with pytest.raises(ValueError, match="measurement"):
        comparison.compare(report, candidate, thresholds)
    for value in (report, candidate):
        del value["comparison_metadata"]["measurement"]
    assert comparison.compare(report, candidate, thresholds, quality_only=True)["pass"]
    with pytest.raises(ValueError, match="measurement"):
        comparison.compare(report, candidate, thresholds)
    candidate["comparison_metadata"]["inference"]["runtime"] = {"stt": "other precision"}
    with pytest.raises(ValueError, match="inference"):
        comparison.compare(report, candidate, thresholds, quality_only=True)


@pytest.mark.parametrize("field", ["hardware", "replica", "network", "limits"])
@pytest.mark.parametrize("value", [None, True, False, 1, [], ["unspecified"], {}, " \t"])
def test_timing_metadata_requires_descriptions(report, thresholds, field, value):
    report["comparison_metadata"]["measurement"][field] = value
    with pytest.raises(ValueError, match=f"measurement.{field}"):
        comparison.compare(report, report, thresholds)
    assert comparison.compare(report, report, thresholds, quality_only=True)["pass"]


def test_timing_metadata_accepts_structured_descriptions(report, thresholds):
    report["comparison_metadata"]["measurement"]["hardware"] = {"cpu": "same CPU", "gpu": False}
    assert comparison.compare(report, report, thresholds)["pass"]


@pytest.mark.parametrize(
    "problem",
    [
        "missing_metric",
        "nan",
        "inf",
        "bool",
        "missing_row",
        "duplicate_row",
        "missing_group",
        "duplicate_group",
        "forged_summary",
        "no_successes",
        "missing_metadata",
        "missing_warmup",
    ],
)
def test_invalid_evidence_cannot_pass(report, thresholds, problem):
    candidate = copy.deepcopy(report)
    if problem == "missing_metric":
        del candidate["requests"][0]["latency_s"]
    elif problem in {"nan", "inf", "bool"}:
        candidate["requests"][0]["latency_s"] = {"nan": float("nan"), "inf": float("inf"), "bool": True}[problem]
    elif problem == "missing_row":
        candidate["requests"].pop()
    elif problem == "duplicate_row":
        candidate["requests"].append(candidate["requests"][0])
    elif problem == "missing_group":
        candidate["summaries"].pop()
    elif problem == "duplicate_group":
        candidate["summaries"].append(candidate["summaries"][0])
    elif problem == "forged_summary":
        candidate["summaries"][0]["wer"] = 0.01
    elif problem == "missing_metadata":
        del candidate["comparison_metadata"]
    elif problem == "missing_warmup":
        candidate["settings"]["warmup"] = 1
    else:
        for row in candidate["requests"]:
            row["ok"] = False
        rebuild(candidate)
    with pytest.raises(ValueError, match=r"finite|compliant|coverage|summary|disagrees|successful|metadata"):
        comparison.compare(report, candidate, thresholds)


@pytest.mark.parametrize("bad", [None, {}, {"unknown": 1}, {"wer_max": float("nan")}, {"error_rate_max": -1}])
def test_invalid_thresholds_fail_closed(report, thresholds, bad):
    value = None if bad is None else thresholds | bad if bad else bad
    with pytest.raises(ValueError, match=r"thresholds|finite|nonnegative"):
        comparison.compare(report, report, value)


def test_cli_status_json_and_no_overwrite(tmp_path, report, thresholds, capsys):
    paths = [tmp_path / name for name in ("baseline.json", "candidate.json", "thresholds.json")]
    for path, value in zip(paths, (report, report, thresholds), strict=True):
        path.write_text(json.dumps(value))
    output = tmp_path / "comparison.json"
    args = [str(paths[0]), str(paths[1]), "--thresholds", str(paths[2]), "--json-output", str(output)]
    assert comparison.main(args) == 0
    assert json.loads(output.read_text())["pass"]
    original = output.read_bytes()
    assert comparison.main(args) == 2
    assert output.read_bytes() == original
    report["requests"][-1]["latency_s"] = report["requests"][-1]["rtf"] = 5
    rebuild(report)
    paths[1].write_text(json.dumps(report))
    assert comparison.main(args[:-2]) == 1
    assert "REGRESSION" in capsys.readouterr().out
    paths[1].write_text('{"schema_version":1,"schema_version":1}')
    assert comparison.main(args[:-2]) == 2


def test_json_loader_rejects_nonfinite_duplicates_and_large_files(tmp_path):
    path = tmp_path / "bad.json"
    for data in ('{"n":NaN}', '{"n":Infinity}', '{"n":1,"n":2}'):
        path.write_text(data)
        with pytest.raises(ValueError, match=r"nonfinite|duplicate"):
            comparison.load_json(path)
    path.write_text("{}" * 30)
    with pytest.raises(ValueError, match="exceeds"):
        comparison.load_json(path, max_bytes=10)


@pytest.mark.parametrize("row", [[], "bad row", None, 7])
def test_malformed_warmup_rows_return_invalid_status(tmp_path, report, thresholds, row, capsys):
    report["warmups"] = [row]
    baseline, candidate, policy = (tmp_path / name for name in ("baseline", "candidate", "policy"))
    for path, data in ((baseline, report), (candidate, report), (policy, thresholds)):
        path.write_text(json.dumps(data))
    assert comparison.main([str(baseline), str(candidate), "--thresholds", str(policy)]) == 2
    assert "warmup request must be an object" in capsys.readouterr().out


def test_finite_inputs_cannot_produce_nonfinite_ratio_evidence(report, thresholds):
    candidate = copy.deepcopy(report)
    for value, wall in ((report, 1e200), (candidate, 1e-200)):
        for summary in value["summaries"]:
            summary["wall_s"] = wall
            summary["audio_per_wall_x"] = summary["audio_s"] / wall
            summary["successful_requests_per_s"] = summary["successes"] / wall
    with pytest.raises(ValueError, match=r"computed .*nonfinite"):
        comparison.compare(report, candidate, thresholds)


@pytest.mark.parametrize("transcript", ["Entirely wrong answer", "", None])
def test_stale_accuracy_cannot_hide_changed_or_missing_transcript(report, thresholds, transcript):
    candidate = copy.deepcopy(report)
    for row in candidate["requests"]:
        if row["kind"] == "stt":
            if transcript is None:
                row.pop("transcript")
            else:
                row["transcript"] = transcript
    with pytest.raises(ValueError, match="transcript"):
        comparison.compare(report, candidate, thresholds)


def test_empty_transcript_is_valid_evidence_when_errors_match(report, thresholds):
    candidate = copy.deepcopy(report)
    for row in candidate["requests"]:
        if row["kind"] == "stt":
            row.update(transcript="", **benchmark.accuracy("The quick fox.", ""))
    rebuild(candidate)
    result = comparison.compare(report, candidate, thresholds)
    assert not result["pass"]
    assert next(check for check in result["checks"] if check["metric"] == "wer")["candidate"] == 1


@pytest.mark.parametrize("rows", ["requests", "warmups"])
@pytest.mark.parametrize("audio_bytes", [None, 0, -2, 47999, 48000.0, True, 24000])
def test_tts_pcm_evidence_is_required_for_successful_rows(tmp_path, report, thresholds, rows, audio_bytes, capsys):
    report["settings"]["warmup"] = 1
    report["warmups"] = [copy.deepcopy(row) for row in report["requests"] if row["repetition"] == 0]
    candidate = copy.deepcopy(report)
    row = next(row for row in candidate[rows] if row["kind"] == "tts")
    if audio_bytes is None:
        del row["audio_bytes"]
    else:
        row["audio_bytes"] = audio_bytes
    baseline, changed, policy = (tmp_path / name for name in ("baseline.json", "candidate.json", "thresholds.json"))
    for path, value in ((baseline, report), (changed, candidate), (policy, thresholds)):
        path.write_text(json.dumps(value))
    assert comparison.main([str(baseline), str(changed), "--thresholds", str(policy)]) == 2
    error = "TTS audio_s" if audio_bytes == 24000 else "TTS audio_bytes"
    assert error in capsys.readouterr().out


@pytest.mark.parametrize("field", ["reference_words", "reference_chars", "audio_s"])
def test_stt_reference_counts_and_duration_come_from_manifest(report, thresholds, field):
    candidate = copy.deepcopy(report)
    for row in candidate["requests"]:
        if row["kind"] == "stt":
            row[field] *= 2
            row["rtf"] = row["latency_s"] / row["audio_s"]
    rebuild(candidate)
    with pytest.raises(ValueError, match=r"transcript|STT audio_s"):
        comparison.compare(report, candidate, thresholds)


@pytest.mark.parametrize("field", ["repeats", "warmup"])
def test_impossible_workload_is_rejected_before_expanding_coverage(report, thresholds, monkeypatch, field):
    report["settings"][field] = 10**100

    def unexpected_expansion(*args, **kwargs):
        pytest.fail("coverage expansion occurred before declared counts were checked")

    monkeypatch.setattr(comparison, "Counter", unexpected_expansion)
    with pytest.raises(ValueError, match="coverage"):
        comparison.compare(report, report, thresholds)


@pytest.mark.parametrize("metric", ["latency_s_p95", "rtf_p95", "successful_requests_per_s", "audio_per_wall_x"])
def test_zero_denominator_with_tiny_observations_returns_invalid_status(tmp_path, report, thresholds, metric, capsys):
    for row in report["requests"]:
        row["latency_s"] = row["rtf"] = 1e-13
        if row["kind"] == "tts":
            row["first_audio_s"] = 1e-14
    rebuild(report)
    for summary in report["summaries"]:
        summary[metric] = 0
    baseline, candidate, policy = (tmp_path / name for name in ("baseline", "candidate", "policy"))
    for path, data in ((baseline, report), (candidate, report), (policy, thresholds)):
        path.write_text(json.dumps(data))
    assert comparison.main([str(baseline), str(candidate), "--thresholds", str(policy)]) == 2
    assert "INVALID" in capsys.readouterr().out


def test_consistent_tiny_positive_metrics_remain_valid(report, thresholds):
    for row in report["requests"]:
        row["latency_s"] = row["rtf"] = 1e-13
        if row["kind"] == "tts":
            row["first_audio_s"] = 1e-14
    rebuild(report)
    assert comparison.compare(report, report, thresholds)["pass"]
