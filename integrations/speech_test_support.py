"""Shared, dependency-free synchronization and audio evidence for local speech tests."""

from __future__ import annotations

import asyncio
import json
import math
import os
import time
from pathlib import Path

BARRIER_ENV = "VOICEBOX_TEST_BARRIER"
CALLER_ENV = "VOICEBOX_TEST_CALLER"


async def wait_for_callers(timeout: float = 120) -> None:
    """Rendezvous after greeting playback; only the owning runner releases the group."""
    location = os.getenv(BARRIER_ENV)
    if not location:
        return
    timeout = float(os.getenv("VOICEBOX_TEST_BARRIER_TIMEOUT", str(timeout)))
    if not 0 < timeout <= 600:
        raise ValueError(
            "Caller barrier timeout must be positive and at most 600 seconds"
        )
    caller = os.environ[CALLER_ENV]
    if not caller.isdigit() or not 1 <= int(caller) <= 4:
        raise ValueError("Invalid synchronized caller id")
    folder = Path(location)
    marker = folder / f"{caller}.ready"
    with marker.open("x") as handle:
        json.dump({"pid": os.getpid(), "ready_monotonic": time.monotonic()}, handle)
    deadline = time.monotonic() + timeout
    try:
        while not (folder / "release.json").exists():
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    "Other callers did not finish their greetings before the barrier timeout"
                )
            await asyncio.sleep(0.02)
        release = json.loads((folder / "release.json").read_text())["start_monotonic"]
        if (
            not isinstance(release, (float, int))
            or not math.isfinite(release)
            or release > deadline
        ):
            raise ValueError("Invalid caller barrier release")
        await asyncio.sleep(max(0, release - time.monotonic()))
    except (Exception, asyncio.CancelledError):
        marker.unlink(missing_ok=True)
        raise


class AudioTimeline:
    """Merge adjacent audible PCM frames using the common local monotonic clock."""

    def __init__(self, path: Path | None = None) -> None:
        self.started = time.monotonic()
        self.intervals: dict[str, list[list[float]]] = {"caller": [], "bot": []}
        self.path = path
        self.next_checkpoint = self.started + 1
        if path:
            self.save(path)

    def add(self, source: str, start: float, duration: float) -> None:
        """Record a frame that crossed the harness's audible RMS threshold."""
        spans = self.intervals[source]
        end = start + duration
        if spans and start <= spans[-1][1] + 0.005:
            spans[-1][1] = max(spans[-1][1], end)
        else:
            spans.append([start, end])
        if self.path and time.monotonic() >= self.next_checkpoint:
            self.save(self.path)

    def save(self, path: Path) -> None:
        """Retain partial evidence even when the call fails or is cancelled."""
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(
                {
                    "clock": "host_monotonic",
                    "started": self.started,
                    "finished": time.monotonic(),
                    "audio": self.intervals,
                },
                indent=2,
            )
            + "\n"
        )
        temporary.replace(path)
        self.next_checkpoint = time.monotonic() + 1


def overlap(intervals: dict[str, list[list[float]]]) -> dict:
    """Count distinct callers with overlapping activity, never double-counting one caller."""
    events = []
    for caller, spans in intervals.items():
        for start, end in spans:
            if not all(math.isfinite(value) for value in (start, end)) or end <= start:
                raise ValueError("Invalid recorded audio interval")
            events.extend([(start, caller, 1), (end, caller, -1)])
    active: dict[str, int] = {}
    durations: dict[int, float] = {}
    peak = 0
    events.sort()
    previous = events[0][0] if events else 0
    for timestamp, caller, change in events:
        count = sum(value > 0 for value in active.values())
        if timestamp > previous:
            durations[count] = durations.get(count, 0) + timestamp - previous
            peak = max(peak, count)
        active[caller] = active.get(caller, 0) + change
        previous = timestamp
    return {
        "peak_callers": peak,
        "overlap_s": round(
            sum(value for count, value in durations.items() if count >= 2), 3
        ),
        "seconds_by_callers": {
            str(count): round(value, 3) for count, value in sorted(durations.items())
        },
    }


def latency_summary(values: list[float]) -> dict:
    """Nearest-rank percentiles of successful observed turns, with their sample count."""
    ordered = sorted(values)
    if not ordered:
        return {"count": 0, "p50_s": None, "p95_s": None, "max_s": None}
    return {
        "count": len(ordered),
        "p50_s": round(ordered[math.ceil(len(ordered) * 0.5) - 1], 3),
        "p95_s": round(ordered[math.ceil(len(ordered) * 0.95) - 1], 3),
        "max_s": round(ordered[-1], 3),
    }
