#!/usr/bin/env python3
"""Compare compatible speech benchmark reports with explicit regression thresholds."""

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

if __package__:
    from .speech_benchmark_metrics import accuracy, normalized, pcm_duration
else:
    from speech_benchmark_metrics import accuracy, normalized, pcm_duration

GROUP_FIELDS = ("kind", "model", "source", "voice", "concurrency")
QUALITY_LIMITS = ("wer_max", "wer_increase_max", "cer_max", "cer_increase_max")
ERROR_LIMITS = ("error_rate_max", "error_rate_increase_max")
LATENCY_METRICS = ("latency_s_p95", "first_audio_s_p95", "rtf_p95")
CAPACITY_METRICS = ("audio_per_wall_x", "successful_requests_per_s")
SETTINGS = (
    "stt_models",
    "concurrency",
    "repeats",
    "warmup",
    "timeout",
    "sample_interval",
    "cancel_after",
    "cancel_observe",
)


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _constant(value):
    raise ValueError(f"nonfinite JSON value: {value}")


def load_json(path: Path, *, max_bytes=64 * 1024**2):
    """Read bounded JSON, rejecting ambiguous duplicate keys and nonfinite numbers."""
    with path.open("rb") as source:
        data = source.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(f"JSON file exceeds {max_bytes} bytes: {path}")
    return json.loads(data, object_pairs_hook=_pairs, parse_constant=_constant)


def _number(value, label, *, positive=False, integer=False):
    try:
        finite = isinstance(value, (int, float)) and math.isfinite(value)
    except OverflowError:
        finite = False
    if isinstance(value, bool) or not finite:
        raise ValueError(f"{label} must be finite numeric data")
    if value < 0 or (positive and value == 0) or (integer and not isinstance(value, int)):
        raise ValueError(f"{label} must be {'positive' if positive else 'nonnegative'}{' integer' if integer else ''}")
    return value


def _text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be nonempty text")
    return value


def _object(value, label):
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def _same(actual, expected, label):
    if isinstance(expected, (float, int)) and not isinstance(expected, bool):
        _number(actual, label, integer=isinstance(expected, int))
        equal = actual == expected if isinstance(expected, int) else math.isclose(actual, expected, rel_tol=1e-9)
    else:
        equal = actual == expected
    if not equal:
        raise ValueError(f"{label} disagrees with request rows or workload")


def validate_metadata(value, *, quality_only=False):
    """Require declared inference identity and, for timing gates, measurement conditions."""
    value = _object(value, "comparison_metadata")
    inference = _object(value.get("inference"), "comparison_metadata.inference")
    revisions = _object(inference.get("model_revisions"), "inference.model_revisions")
    if not revisions:
        raise ValueError("inference.model_revisions must identify the evaluated models")
    for model, revision in revisions.items():
        _text(model, "model id")
        _text(revision, "model revision")
    for name in ("runtime", "speech_settings", "voices"):
        _object(inference.get(name), f"inference.{name}")
    if not inference["runtime"]:
        raise ValueError("inference.runtime must identify backend/precision settings")
    for field in ("runtime", "voices"):
        for name, description in inference[field].items():
            _text(name, f"inference.{field} key")
            _text(description, f"inference.{field}.{name}")
    if not quality_only:
        measurement = _object(value.get("measurement"), "comparison_metadata.measurement")
        for name in ("hardware", "replica", "network", "limits"):
            description = measurement.get(name)
            if not (
                (isinstance(description, str) and description.strip())
                or (isinstance(description, dict) and description)
            ):
                raise ValueError(f"measurement.{name} must be nonblank text or a nonempty descriptive object")
    # Also reject nonfinite values when this helper receives a Python object directly.
    json.dumps(value, allow_nan=False)
    return value


def _manifest(value):
    value = _object(value, "manifest")
    _text(value.get("name"), "manifest.name")
    if not re.fullmatch(r"[0-9a-f]{64}", value.get("sha256", "")):
        raise ValueError("manifest.sha256 must be a SHA-256 digest")
    portable = {"name": value["name"], "sha256": value["sha256"]}
    for kind in ("audio", "tts"):
        cases = value.get(kind)
        if not isinstance(cases, list):
            raise ValueError(f"manifest.{kind} must be an array")
        ids = set()
        portable[kind] = []
        for case in cases:
            _object(case, "manifest case")
            case_id = _text(case.get("id"), "case.id")
            if case_id in ids:
                raise ValueError(f"duplicate {kind} case id: {case_id}")
            ids.add(case_id)
            _text(case.get("text"), "case.text")
            if not normalized(case["text"]):
                raise ValueError("case.text must contain words or numbers")
            if case.get("source") not in {"real", "synthetic"}:
                raise ValueError("case.source must be real or synthetic")
            if kind == "audio":
                if not re.fullmatch(r"[0-9a-f]{64}", case.get("sha256", "")):
                    raise ValueError("audio case needs its SHA-256 digest")
                for field in ("audio_s", "sample_rate", "channels", "bytes"):
                    _number(case.get(field), f"case.{field}", positive=True)
            else:
                _text(case.get("model"), "case.model")
                _text(case.get("voice"), "case.voice")
            portable[kind].append({key: val for key, val in case.items() if key != "path"})
    if not portable["audio"] and not portable["tts"]:
        raise ValueError("empty corpus")
    return portable


def validate_report(report, *, quality_only=False):
    """Check complete workload coverage and summaries against finite per-request evidence."""
    _object(report, "report")
    if type(report.get("schema_version")) is not int or report["schema_version"] != 1:
        raise ValueError("unsupported report schema_version")
    json.dumps(report, allow_nan=False)
    manifest = _manifest(report.get("manifest"))
    metadata = validate_metadata(report.get("comparison_metadata"), quality_only=quality_only)
    settings = _object(report.get("settings"), "settings")
    if any(key not in settings for key in SETTINGS):
        raise ValueError("report is missing workload settings")
    for name in ("repeats", "warmup"):
        _number(settings[name], name, positive=name == "repeats", integer=True)
    for name in ("timeout", "sample_interval", "cancel_observe", "cancel_after"):
        _number(settings[name], name, positive=name != "cancel_after")
    for name in ("stt_models", "concurrency"):
        values = settings[name]
        if not isinstance(values, list) or not values or len(set(values)) != len(values):
            raise ValueError(f"{name} must be a nonempty unique list")
        for value in values:
            _text(value, name) if name == "stt_models" else _number(value, name, positive=True, integer=True)
    definitions = _object(report.get("definitions"), "definitions")
    for name in ("normalization", "latency_s", "first_audio_s", "rtf", "capacity"):
        _text(definitions.get(name), f"definitions.{name}")
    client = _object(report.get("client"), "client")
    for name in ("python", "platform", "httpx"):
        _text(client.get(name), f"client.{name}")

    rows = report.get("requests")
    summaries = report.get("summaries")
    warmups = report.get("warmups")
    if not isinstance(rows, list) or not rows or not isinstance(summaries, list) or not isinstance(warmups, list):
        raise ValueError("report needs requests, summaries and warmups arrays")
    expected_count = (
        len(settings["concurrency"])
        * (len(settings["stt_models"]) * len(manifest["audio"]) + len(manifest["tts"]))
        * settings["repeats"]
    )
    if len(rows) != expected_count:
        raise ValueError("incomplete or duplicate request coverage")
    expected = {}
    for concurrency in settings["concurrency"]:
        for model in settings["stt_models"]:
            for source in ("real", "synthetic"):
                cases = [case for case in manifest["audio"] if case["source"] == source]
                if cases:
                    expected[("stt", model, source, None, concurrency)] = cases
        for case in manifest["tts"]:
            key = ("tts", case["model"], case["source"], case["voice"], concurrency)
            expected.setdefault(key, []).append(case)
    models = {key[1] for key in expected}
    if not models <= metadata["inference"]["model_revisions"].keys():
        raise ValueError("model_revisions must cover every measured model ID")
    voices = {key[3] for key in expected if key[0] == "tts"}
    if not voices <= metadata["inference"]["voices"].keys():
        raise ValueError("inference.voices must identify every measured preset/profile revision")
    for row in warmups:
        _object(row, "warmup request")
        if row.get("ok") is True:
            _same(row.get("status"), 200, "warmup status")
            _number(row.get("latency_s"), "warmup latency_s", positive=True)
            if row.get("kind") == "tts":
                _same(row.get("audio_s"), pcm_duration(row.get("audio_bytes")), "warmup TTS audio_s")
    if any(row.get("ok") is not True for row in warmups):
        raise ValueError("failed warmups cannot form a comparable report")
    warmup_groups = {key[:4]: cases for key, cases in expected.items()}
    if len(warmups) != len(warmup_groups) * settings["warmup"]:
        raise ValueError("incomplete or duplicate warmup coverage")
    warmup_expected = Counter(
        (*key, cases[index % len(cases)]["id"], index)
        for key, cases in warmup_groups.items()
        for index in range(settings["warmup"])
    )
    warmup_actual = Counter(
        (*(row.get(field) for field in GROUP_FIELDS[:4]), row.get("case_id"), row.get("repetition")) for row in warmups
    )
    if warmup_actual != warmup_expected:
        raise ValueError("incomplete or duplicate warmup coverage")
    audio_cases = {case["id"]: case for case in manifest["audio"]}
    grouped = defaultdict(list)
    for row in rows:
        _object(row, "request")
        key = tuple(row.get(field) for field in GROUP_FIELDS)
        if key not in expected:
            raise ValueError("unexpected request group")
        _number(row.get("repetition"), "repetition", integer=True)
        _number(row.get("latency_s"), "latency_s", positive=True)
        status = _number(row.get("status"), "status", integer=True)
        if status > 599 or not isinstance(row.get("ok"), bool):
            raise ValueError("invalid request status/ok")
        if row["ok"]:
            _same(status, 200, "successful status")
            duration = _number(row.get("audio_s"), "audio_s", positive=True)
            _number(row.get("rtf"), "rtf", positive=True)
            _same(row.get("rtf"), row["latency_s"] / duration, "rtf")
            if key[0] == "tts":
                _same(duration, pcm_duration(row.get("audio_bytes")), "TTS audio_s")
                _number(row.get("first_audio_s"), "first_audio_s", positive=True)
                if row["first_audio_s"] > row["latency_s"]:
                    raise ValueError("first audio occurs after response completion")
            else:
                case = audio_cases.get(row.get("case_id"))
                if case is None or case["source"] != key[2]:
                    raise ValueError("unknown STT case or source")
                if not isinstance(row.get("transcript"), str):
                    raise ValueError("successful STT request needs its transcript")
                _same(duration, float(case["audio_s"]), "STT audio_s")
                for field, value in accuracy(case["text"], row["transcript"]).items():
                    _same(row.get(field), value, f"transcript {field}")
        grouped[key].append(row)
    indexed = {}
    for summary in summaries:
        _object(summary, "summary")
        key = tuple(summary.get(field) for field in GROUP_FIELDS)
        if key in indexed or key not in expected:
            raise ValueError("duplicate or unexpected summary group")
        group = grouped[key]
        if len(group) != len(expected[key]) * settings["repeats"]:
            raise ValueError("incomplete or duplicate request coverage")
        coverage = Counter((row.get("case_id"), row["repetition"]) for row in group)
        wanted = Counter((case["id"], repeat) for case in expected[key] for repeat in range(settings["repeats"]))
        if coverage != wanted:
            raise ValueError("incomplete or duplicate request coverage")
        good = [row for row in group if row["ok"]]
        if not good:
            raise ValueError("no successful observations for a required group")
        for field, value in (("requests", len(group)), ("successes", len(good)), ("errors", len(group) - len(good))):
            _same(summary.get(field), value, field)
        wall = _number(summary.get("wall_s"), "wall_s", positive=True)
        for metric in CAPACITY_METRICS:
            _number(summary.get(metric), metric, positive=True)
        _same(summary.get("successful_requests_per_s"), len(good) / wall, "successful_requests_per_s")
        _same(summary.get("audio_per_wall_x"), sum(row["audio_s"] for row in good) / wall, "audio_per_wall_x")
        for metric in LATENCY_METRICS:
            field = metric.removesuffix("_p95")
            if field == "first_audio_s" and key[0] == "stt":
                continue
            _number(summary.get(metric), metric, positive=True)
            values = sorted(row[field] for row in good)
            _same(summary.get(metric), values[math.ceil(len(values) * 0.95) - 1], metric)
        if key[0] == "stt":
            for rate, errors, size in (
                ("wer", "word_errors", "reference_words"),
                ("cer", "char_errors", "reference_chars"),
            ):
                _same(summary.get(rate), sum(row[errors] for row in good) / sum(row[size] for row in good), rate)
        indexed[key] = summary
    if set(indexed) != set(expected):
        raise ValueError("missing summary groups")
    return manifest, metadata, indexed


def compare(baseline, candidate, thresholds, *, quality_only=False):
    """Return explicit gate evidence; incompatible inputs raise ValueError rather than pass."""
    thresholds = _object(thresholds, "thresholds")
    required = {*QUALITY_LIMITS, *ERROR_LIMITS, "minimum_requests_per_group"}
    allowed = (
        required
        | {metric + "_ratio_max" for metric in LATENCY_METRICS}
        | {metric + "_ratio_min" for metric in CAPACITY_METRICS}
    )
    if not quality_only:
        required = allowed
    if not required <= thresholds.keys() or thresholds.keys() - allowed:
        raise ValueError("thresholds must explicitly specify every required gate and no unknown keys")
    for name, value in thresholds.items():
        _number(
            value,
            name,
            positive=name.endswith(("ratio_max", "ratio_min")) or name.startswith("minimum"),
            integer=name.startswith("minimum"),
        )
        if name in ERROR_LIMITS and value > 1:
            raise ValueError(f"{name} must be between zero and one")
    old_manifest, old_metadata, old = validate_report(baseline, quality_only=quality_only)
    new_manifest, new_metadata, new = validate_report(candidate, quality_only=quality_only)
    compatible = {
        "corpus": (old_manifest, new_manifest),
        "inference metadata": (old_metadata["inference"], new_metadata["inference"]),
        "workload settings": (baseline["settings"], candidate["settings"]),
        "metric definitions": (baseline["definitions"], candidate["definitions"]),
    }
    if not quality_only:
        compatible["measurement metadata"] = (old_metadata["measurement"], new_metadata["measurement"])
        compatible["measurement client"] = (baseline["client"], candidate["client"])
    for label, (left, right) in compatible.items():
        if left != right:
            raise ValueError(f"incompatible {label}")
    if old.keys() != new.keys():
        raise ValueError("incompatible summary groups")
    checks = []

    def gate(key, metric, value, limit, before, after, *, minimum=False):
        if not math.isfinite(value):
            raise ValueError(f"computed {metric} is nonfinite")
        checks.append(
            {
                "group": dict(zip(GROUP_FIELDS, key, strict=True)),
                "metric": metric,
                "baseline": before,
                "candidate": after,
                "value": value,
                "limit": limit,
                "operator": ">=" if minimum else "<=",
                "pass": value >= limit if minimum else value <= limit,
            }
        )

    for key, previous in old.items():
        current = new[key]
        if previous["requests"] < thresholds["minimum_requests_per_group"]:
            raise ValueError("insufficient requests for configured minimum_requests_per_group")
        before, after = previous["errors"] / previous["requests"], current["errors"] / current["requests"]
        gate(key, "error_rate", after, thresholds["error_rate_max"], before, after)
        gate(key, "error_rate_increase", after - before, thresholds["error_rate_increase_max"], before, after)
        if key[0] == "stt":
            for metric in ("wer", "cer"):
                before, after = previous[metric], current[metric]
                gate(key, metric, after, thresholds[metric + "_max"], before, after)
                gate(key, metric + "_increase", after - before, thresholds[metric + "_increase_max"], before, after)
        if not quality_only:
            for metric in LATENCY_METRICS:
                if key[0] == "stt" and metric == "first_audio_s_p95":
                    continue
                before, after = previous[metric], current[metric]
                gate(key, metric + "_ratio", after / before, thresholds[metric + "_ratio_max"], before, after)
            for metric in CAPACITY_METRICS:
                before, after = previous[metric], current[metric]
                gate(
                    key,
                    metric + "_ratio",
                    after / before,
                    thresholds[metric + "_ratio_min"],
                    before,
                    after,
                    minimum=True,
                )
    return {
        "schema_version": 1,
        "mode": "quality-only" if quality_only else "quality-and-latency",
        "pass": all(check["pass"] for check in checks),
        "thresholds": thresholds,
        "checks": checks,
    }


def main(argv=None):
    """Write readable comparison evidence and return 0 pass, 1 regression, or 2 invalid."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--thresholds", type=Path, required=True)
    parser.add_argument(
        "--quality-only", action="store_true", help="skip timing gates and hardware/client compatibility"
    )
    parser.add_argument("--json-output", type=Path, help="new JSON evidence file; refuses overwrite")
    args = parser.parse_args(argv)
    try:
        result = compare(
            load_json(args.baseline),
            load_json(args.candidate),
            load_json(args.thresholds),
            quality_only=args.quality_only,
        )
        status = 0 if result["pass"] else 1
    except (ValueError, TypeError, KeyError, OSError, OverflowError, RecursionError) as exc:
        result, status = {"schema_version": 1, "pass": False, "error": str(exc)}, 2
    if args.json_output:
        try:
            with args.json_output.open("x", encoding="utf-8") as target:
                target.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
        except OSError as exc:
            print(f"INVALID: cannot write comparison evidence: {exc}", file=sys.stderr)
            return 2
    print("PASS" if status == 0 else "REGRESSION" if status == 1 else "INVALID")
    if "error" in result:
        print(result["error"])
    for check in result.get("checks", []):
        group = check["group"]
        print(
            f"{'PASS' if check['pass'] else 'FAIL'} {group['kind']}/{group['model']}/{group['source']}/{group['voice']} c={group['concurrency']} {check['metric']}: {check['value']:.6g} {check['operator']} {check['limit']:.6g}"
        )
    return status


if __name__ == "__main__":
    sys.exit(main())
