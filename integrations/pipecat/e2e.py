"""Run bot.py with a scripted WebRTC caller: python e2e.py --stt realtime|batch.

Needs the integration requirements and a running Voicebox with Kokoro and Whisper.
No browser, Docker, microphone, or paid LLM is needed. The caller sends a synthesized
utterance over WebRTC and transcribes the bot's recorded greeting and replies.
--turns/--duration repeat on the same call; --barge-in interrupts each cycle.
Echo is the default; --llm configured uses the normal conversational provider.
Artifacts go to --out-dir (a new temporary directory by default).
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
from fractions import Fraction
from pathlib import Path

import aiohttp
import numpy as np
from aiortc import AudioStreamTrack, RTCConfiguration, RTCPeerConnection, RTCSessionDescription
from aiortc.mediastreams import MediaStreamError
from av import AudioFrame, AudioResampler

from bot import GREETING, Settings
from services import SAMPLE_RATE
from smoke import wav_bytes, word_error_rate

sys.path.append(str(Path(__file__).resolve().parents[1]))
from speech_test_support import AudioTimeline, wait_for_callers

HERE = Path(__file__).resolve().parent
USER_LINE = "Hi there. Could you tell me what the weather is like today?"
BARGE_LINE = "Sorry to interrupt. What time is it in Tokyo right now?"
ECHO_TAIL = " ".join(
    "This is a deliberately long answer with several extra sentences so the caller can "
    "interrupt while speech is still playing and the next turn can start cleanly."
    for _ in range(12)
)
FRAME_SAMPLES = SAMPLE_RATE // 50


class Microphone(AudioStreamTrack):
    """A paced microphone that sends silence until the caller starts its utterance."""

    def __init__(self, pcm: bytes = b"", timeline: AudioTimeline | None = None):
        super().__init__()
        self.pcm = pcm
        self.offset = 0
        self.speaking = False
        self.done = asyncio.Event()
        self.pts = 0
        self.started: float | None = None
        self.speech_end = 0.0
        self.timeline = timeline

    def play(self, pcm: bytes) -> None:
        """Start another utterance on the same paced microphone track."""
        if self.speaking and not self.done.is_set():
            raise RuntimeError("The caller is already speaking")
        if not pcm or len(pcm) % 2:
            raise ValueError("Caller audio must contain complete PCM16 samples")
        self.pcm, self.offset = pcm, 0
        self.done.clear()
        self.speaking = True

    async def recv(self) -> AudioFrame:
        if self.started is None:
            self.started = time.monotonic()
        await asyncio.sleep(max(0, self.started + self.pts / SAMPLE_RATE - time.monotonic()))
        audio = b""
        if self.speaking and self.offset < len(self.pcm):
            audio = self.pcm[self.offset : self.offset + FRAME_SAMPLES * 2]
            if self.timeline:
                samples = np.frombuffer(audio, dtype="<i2").astype(np.float32)
                if np.sqrt(np.mean(samples**2)) > 500:
                    self.timeline.add("caller", time.monotonic(), len(audio) / 2 / SAMPLE_RATE)
            self.offset += len(audio)
            if self.offset == len(self.pcm):
                self.speech_end = time.monotonic() + len(audio) / 2 / SAMPLE_RATE
                self.done.set()
        frame = AudioFrame(format="s16", layout="mono", samples=FRAME_SAMPLES)
        frame.planes[0].update(audio.ljust(FRAME_SAMPLES * 2, b"\0"))
        frame.sample_rate = SAMPLE_RATE
        frame.pts = self.pts
        frame.time_base = Fraction(1, SAMPLE_RATE)
        self.pts += FRAME_SAMPLES
        return frame


class Recording:
    """Collect received audio and detect audible starts and quiet tails."""

    def __init__(self, timeline: AudioTimeline | None = None):
        self.chunks: list[bytes] = []
        self.loud: list[tuple[int, float]] = []
        self.timeline = timeline

    async def receive(self, track):
        resampler = AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
        try:
            while True:
                frame = await track.recv()
                for mono in resampler.resample(frame):
                    pcm = mono.to_ndarray().reshape(-1)
                    if np.sqrt(np.mean(pcm.astype(np.float32) ** 2)) > 500:
                        observed = time.monotonic()
                        self.loud.append((len(self.chunks), observed))
                        if self.timeline:
                            self.timeline.add("bot", observed, pcm.size / SAMPLE_RATE)
                    self.chunks.append(pcm.astype("<i2").tobytes())
        except MediaStreamError:
            return

    async def wait_audible(self, after: int, timeout: float) -> float:
        async with asyncio.timeout(timeout):
            while not any(index >= after for index, _ in self.loud):
                await asyncio.sleep(0.02)
        return next(at for index, at in self.loud if index >= after)

    async def wait_stop(self, after: float, timeout: float) -> tuple[float, int]:
        """Detect the first 350ms quiet gap after the caller interrupts."""
        async with asyncio.timeout(timeout):
            while not self.loud or time.monotonic() - max(after, self.loud[-1][1]) < 0.35:
                await asyncio.sleep(0.01)
        return max(after, self.loud[-1][1]), len(self.chunks)

    async def wait_quiet(self, after: int, timeout: float) -> float:
        """Require audible speech after *after*, then 1.5 seconds of silence."""
        async with asyncio.timeout(timeout):
            while not (
                self.loud
                and self.loud[-1][0] >= after
                and time.monotonic() - self.loud[-1][1] >= 1.5
            ):
                await asyncio.sleep(0.02)
        return next(at for index, at in self.loud if index >= after)

    def save(self, path: Path, start: int, end: int | None = None):
        path.write_bytes(wav_bytes(b"".join(self.chunks[start:end])))


async def keep_alive(channel):
    """SmallWebRTC uses application pings to detect a disconnected caller."""
    while True:
        if channel.readyState == "open":
            channel.send(f"ping {time.time()}")
        await asyncio.sleep(1)


async def conversation(url: str, audio: dict[str, bytes], out: Path, args) -> dict:
    """Exercise repeated turns on one WebRTC connection; keep recording memory bounded."""
    peer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
    timeline = AudioTimeline(out / "load.json") if os.getenv("VOICEBOX_TEST_BARRIER") else None
    mic = Microphone(timeline=timeline)
    recording = Recording(timeline)
    tasks: list[asyncio.Task] = []
    peer.addTrack(mic)
    channel = peer.createDataChannel("chat")
    result = {"turns": []}

    @peer.on("track")
    def on_track(track):
        if track.kind == "audio":
            tasks.append(asyncio.create_task(recording.receive(track)))

    try:
        await peer.setLocalDescription(await peer.createOffer())
        async with aiohttp.ClientSession() as http:
            async with http.post(
                f"{url}/api/offer",
                json={"sdp": peer.localDescription.sdp, "type": peer.localDescription.type},
            ) as response:
                response.raise_for_status()
                answer = await response.json()
        await peer.setRemoteDescription(RTCSessionDescription(answer["sdp"], answer["type"]))
        tasks.append(asyncio.create_task(keep_alive(channel)))
        await recording.wait_quiet(0, args.timeout)
        recording.save(out / "greeting.wav", 0)
        await wait_for_callers(args.timeout)
        started = time.monotonic()
        while len(result["turns"]) < args.turns or time.monotonic() - started < args.duration:
            if result["turns"]:
                await asyncio.sleep(args.idle_between)
            recording.chunks.clear()
            recording.loud.clear()
            number = len(result["turns"]) + 1
            turn = {"turn": number, "interrupted": args.barge_in}
            mic.play(audio["user"])
            await asyncio.wait_for(mic.done.wait(), args.timeout)
            if args.barge_in:
                initial_reply = await recording.wait_audible(0, args.timeout)
                turn["initial_reply_latency_s"] = round(initial_reply - mic.speech_end, 3)
                if not 0 < turn["initial_reply_latency_s"] <= args.max_reply_latency:
                    raise RuntimeError(
                        f"Initial reply latency outside (0, {args.max_reply_latency}]s"
                    )
                await asyncio.sleep(args.barge_after)
                if not recording.loud or time.monotonic() - recording.loud[-1][1] > 0.2:
                    raise RuntimeError(
                        "Reply ended before barge-in; interruption was not exercised"
                    )
                barge_start = time.monotonic()
                mic.play(audio["barge"])
                stopped, reply_after = await recording.wait_stop(barge_start, args.timeout)
                turn["barge_stop_s"] = round(stopped - barge_start, 3)
                if turn["barge_stop_s"] > args.max_stop:
                    raise RuntimeError(f"Barge-in stop latency exceeds {args.max_stop}s")
                recording.save(out / f"interrupted-{number}.wav", 0, reply_after)
                await asyncio.wait_for(mic.done.wait(), args.timeout)
                overlap = [at for _, at in recording.loud if stopped + 0.35 < at < mic.speech_end]
                if overlap:
                    raise RuntimeError("Bot resumed speaking while the interrupting caller spoke")
            else:
                reply_after = 0
            reply_start = await recording.wait_quiet(reply_after, args.timeout)
            filename = "reply.wav" if number == 1 else f"reply-{number}.wav"
            recording.save(out / filename, reply_after)
            turn["file"] = filename
            turn["reply_latency_s"] = round(reply_start - mic.speech_end, 3)
            if not 0 < turn["reply_latency_s"] <= args.max_reply_latency:
                raise RuntimeError(f"Reply latency outside (0, {args.max_reply_latency}]s")
            result["turns"].append(turn)
            # Preserve completed-turn evidence if a later turn fails or the run is interrupted.
            (out / "conversation.json").write_text(json.dumps(result, indent=2) + "\n")
            if timeline:
                timeline.save(out / "load.json")
        result["reply_latency_s"] = result["turns"][0]["reply_latency_s"]
        result["conversation_s"] = round(time.monotonic() - started, 3)
        return result
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        mic.stop()
        await peer.close()
        if timeline:
            timeline.save(out / "load.json")


async def wait_ready(proc: subprocess.Popen, url: str, timeout: float):
    async with asyncio.timeout(timeout), aiohttp.ClientSession() as http:
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"bot.py exited with status {proc.returncode}; see bot.log")
            try:
                async with http.get(f"{url}/openapi.json") as response:
                    if response.status == 200:
                        return
            except aiohttp.ClientError:
                pass
            await asyncio.sleep(0.1)


def stop_worker(proc: subprocess.Popen):
    """Only stop the process group started by this check."""
    if proc.poll() is not None:
        return
    if hasattr(os, "killpg"):
        os.killpg(proc.pid, signal.SIGTERM)
    else:
        proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        if hasattr(os, "killpg"):
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
        proc.wait(timeout=5)


async def check(args) -> dict:
    if args.tts:
        os.environ["VOICEBOX_TTS_TRANSPORT"] = args.tts
    os.environ["VOICEBOX_LLM"] = "echo" if args.llm == "echo" else "openai"
    settings = Settings.from_env(require_llm=args.llm == "configured")
    out = Path(args.out_dir or tempfile.mkdtemp(prefix="voicebox-pipecat-e2e-")).resolve()
    out.mkdir(parents=True, exist_ok=True)
    print(f"Artifacts: {out}", flush=True)
    result = {"stt": args.stt, "tts": settings.tts_transport, "llm": args.llm, "pass": False}
    headers = {"Authorization": f"Bearer {settings.voicebox_key}"}
    proc = None
    try:
        async with aiohttp.ClientSession(
            headers=headers, timeout=aiohttp.ClientTimeout(total=args.timeout)
        ) as http:
            audio = {}
            for name, text in [("user", USER_LINE), ("barge", BARGE_LINE)]:
                if name == "barge" and not args.barge_in:
                    continue
                async with http.post(
                    f"{settings.voicebox_url}/audio/speech",
                    json={
                        "model": settings.tts_model,
                        "voice": "am_adam",
                        "input": text,
                        "response_format": "pcm",
                    },
                ) as response:
                    response.raise_for_status()
                    pcm = await response.read()
                if not pcm or len(pcm) % 2:
                    raise RuntimeError("Voicebox returned invalid caller audio")
                audio[name] = pcm
                (out / f"{name}.wav").write_bytes(wav_bytes(pcm))
            # The runner cannot inherit a bound socket; choose an unused local port immediately
            # before launch and fail if the child cannot bind it.
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                port = probe.getsockname()[1]
            url = f"http://127.0.0.1:{port}"
            env = dict(
                os.environ,
                VOICEBOX_LLM="echo" if args.llm == "echo" else "openai",
                VOICEBOX_ECHO_TAIL=ECHO_TAIL if args.barge_in and args.llm == "echo" else "",
                VOICEBOX_STT_REALTIME="1" if args.stt == "realtime" else "0",
                VOICEBOX_TTS_TRANSPORT=settings.tts_transport,
            )
            with (out / "bot.log").open("w") as log:
                proc = subprocess.Popen(
                    [
                        sys.executable,
                        "bot.py",
                        "-t",
                        "webrtc",
                        "--host",
                        "127.0.0.1",
                        "--port",
                        str(port),
                    ],
                    cwd=HERE,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                try:
                    await wait_ready(proc, url, args.timeout)
                    result.update(await conversation(url, audio, out, args))
                finally:
                    await asyncio.to_thread(stop_worker, proc)
            checks = [("greeting.wav", GREETING)]
            expected_reply = f"You said: {BARGE_LINE if args.barge_in else USER_LINE}"
            checks.extend(
                (turn["file"], expected_reply if args.llm == "echo" else None)
                for turn in result["turns"]
            )
            for filename, expected in checks:
                form = aiohttp.FormData()
                form.add_field("model", settings.stt_model)
                form.add_field("language", settings.language)
                form.add_field(
                    "file",
                    (out / filename).read_bytes(),
                    filename=filename,
                    content_type="audio/wav",
                )
                async with http.post(
                    f"{settings.voicebox_url}/audio/transcriptions", data=form
                ) as response:
                    response.raise_for_status()
                    transcript = (await response.json())["text"].strip()
                evidence = {"transcript": transcript}
                result[Path(filename).stem] = evidence
                if expected is not None:
                    wer = word_error_rate(expected, transcript)
                    evidence["wer"] = round(wer, 3)
                    if wer > args.max_wer:
                        raise RuntimeError(f"{filename} WER {wer:.2f} exceeds {args.max_wer:.2f}")
                elif not transcript:
                    raise RuntimeError(f"{filename} contains no intelligible reply")
            result["pass"] = True
    except Exception as exc:
        result["error"] = str(exc) or type(exc).__name__
    finally:
        (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    return result


async def main(args) -> int:
    task = asyncio.current_task()
    loop = asyncio.get_running_loop()
    with contextlib.suppress(NotImplementedError):
        loop.add_signal_handler(signal.SIGTERM, task.cancel)
    return 0 if (await check(args))["pass"] else 1


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stt", choices=["batch", "realtime"], default="realtime")
    parser.add_argument("--tts", choices=["http", "websocket"], help="Override TTS transport")
    parser.add_argument(
        "--llm",
        choices=["echo", "configured"],
        default="echo",
        help="configured uses LLM_* settings; checks audible replies, not echo WER",
    )
    parser.add_argument("--turns", type=int, default=1, help="minimum completed reply cycles")
    parser.add_argument("--duration", type=float, default=0, help="minimum conversation seconds")
    parser.add_argument(
        "--idle-between", type=float, default=0, help="quiet seconds between cycles"
    )
    parser.add_argument(
        "--barge-in", action="store_true", help="interrupt every cycle's first reply"
    )
    parser.add_argument("--barge-after", type=float, default=0.8)
    parser.add_argument("--max-stop", type=float, default=1.5)
    parser.add_argument("--timeout", type=float, default=90, help="per-stage progress timeout")
    parser.add_argument("--max-wer", type=float, default=0.25)
    parser.add_argument("--max-reply-latency", type=float, default=5)
    parser.add_argument("--out-dir")
    args = parser.parse_args(argv)
    if not 1 <= args.turns <= 1000 or not 0 <= args.duration <= 3600:
        parser.error("turns must be 1..1000 and duration 0..3600 seconds")
    if not 0 <= args.idle_between <= 300:
        parser.error("idle-between must be 0..300 seconds")
    if not all(
        0 < n <= 300
        for n in [args.timeout, args.max_reply_latency, args.max_stop, args.barge_after]
    ):
        parser.error("timeouts and latency bounds must be positive and at most 300 seconds")
    return args


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main(parse_args())))
    except (KeyboardInterrupt, asyncio.CancelledError):
        sys.exit(130)
