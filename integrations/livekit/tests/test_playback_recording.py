"""SDK playback completion must survive chunk pauses and reject unrelated turn events."""

from __future__ import annotations

import asyncio
import json
import time

import numpy as np
import pytest
from livekit import rtc
from participant import PlaybackLog, Recorder, recorded_reply


def completed(start, end, *, room="ours", interrupted=False):
    return (
        json.dumps(
            {
                "room": room,
                "e2e": {
                    "event": "item",
                    "role": "assistant",
                    "interrupted": interrupted,
                    "metrics": {"started_speaking_at": start, "stopped_speaking_at": end},
                },
            }
        )
        + "\n"
    )


def test_playback_log_keeps_partial_writes_and_ignores_other_rooms_and_interruptions(tmp_path):
    path = tmp_path / "worker.log"
    log = PlaybackLog(path, "ours", 100)
    assert log.after(1) is None
    path.write_text(
        completed(101, 102, room="other")
        + completed(101, 103, interrupted=True)
        + completed(104, 110)[:30]
    )
    assert log.after(1) is None
    with path.open("a") as output:
        output.write(completed(104, 110)[30:])
    assert log.after(1) == (4, 10)
    assert log.after(11) is None


@pytest.mark.asyncio
async def test_recording_waits_beyond_quiet_tail_for_completed_audible_reply(tmp_path):
    path = tmp_path / "worker.log"
    wall_zero = time.time()
    recorder = Recorder(time.monotonic(), 500)
    log = PlaybackLog(path, "ours", wall_zero)
    samples = np.full(480, 1000, dtype=np.int16)
    frame = rtc.AudioFrame(samples.tobytes(), 48000, 1, 480)
    recorder.push(frame)  # an old tail followed by a gap longer than the quiet threshold
    finished = asyncio.Event()

    async def response():
        await asyncio.sleep(0.15)
        started = recorder.now()
        recorder.push(frame)
        await asyncio.sleep(0.02)
        recorder.push(frame)
        end = recorder.now()
        path.write_text(completed(wall_zero + started - 0.02, wall_zero + end))
        finished.set()

    task = asyncio.create_task(response())
    start, end = await recorded_reply(recorder, log, 0, 0.04, 1)
    await task
    assert finished.is_set()
    assert start >= 0.13
    assert end >= 0.17
    assert recorder.loud_between(0, start) > 0  # earlier audio remains visible in evidence


@pytest.mark.asyncio
async def test_missing_sdk_completion_cannot_pass_from_audio_alone(tmp_path):
    recorder = Recorder(time.monotonic(), 500)
    log = PlaybackLog(tmp_path / "worker.log", "ours", time.time())
    samples = np.full(480, 1000, dtype=np.int16)
    recorder.push(rtc.AudioFrame(samples.tobytes(), 48000, 1, 480))
    with pytest.raises(RuntimeError, match="SDK did not finish"):
        await recorded_reply(recorder, log, 0, 0.01, 0.05)
