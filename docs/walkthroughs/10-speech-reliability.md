# Speech conversation reliability

The fast integration suites use local protocol peers and no speech models. This
runbook adds real speech on repeated turns, interruption cycles, idle gaps and
server restarts. The scripts preserve existing servers and containers; use a
scratch Voicebox instance and a dedicated client key when running directly.

## Repeated conversations on a running server

Install each integration's requirements in its own environment. Set
`VOICEBOX_URL` and `VOICEBOX_CLIENT_KEY`; LiveKit can also use
`VOICEBOX_ADMIN_KEY` to verify server-side cancellation counters. Preload
`kokoro,whisper-base` and wait for `/health/ready`.

```bash
# Three interruption cycles (six caller utterances) in the same LiveKit room.
/tmp/livekit/bin/python integrations/livekit/e2e/run_e2e.py \
  --tts-transport websocket --turns 3 --barge-in --idle-between 18 \
  --container voicebox-reliability-livekit --port-base 7980 --out-dir /tmp/lk-reliability

# Three interruption cycles on the same Pipecat WebRTC connection.
VOICEBOX_TTS_TIMEOUT=10 /tmp/pipecat/bin/python integrations/pipecat/e2e.py \
  --tts websocket --turns 3 --barge-in --idle-between 18 --out-dir /tmp/pc-reliability
```

Pipecat's short TTS progress timeout closes an idle speech socket between turns,
then reconnects when fresh text arrives. It still fails pending speech that makes
no progress. The continuous microphone sends silence while idle, so a quiet gap
alone does **not** prove STT socket reconnection. Server-free protocol tests cover
transport failure, no replay, pending-phrase backpressure and stalled playback.

Every cycle verifies an audible reply, caller-to-reply latency and (in echo mode)
its transcript. Barge-in requires speech to still be audible when interruption
starts, measures the time until silence, rejects resumed speech over the caller,
and checks the follow-up reply. Recordings and completed-turn progress are written
as the call runs; recorder memory is released between cycles.

`--turns` is the minimum number of reply cycles. Pipecat `--duration 1800` keeps
one conversation going for at least 30 minutes; it finishes the current cycle
before stopping. LiveKit `--duration 1800` runs rooms on the same worker until at
least 30 minutes have elapsed; `--turns` controls each room's length. For one long
LiveKit room, use `--turns 60 --idle-between 18 --session-timeout 3600`. Its per-room
hard timeout is independent of the minimum soak duration. Increase latency bounds
only to reflect the hardware under test, and retain the measured values.

## Isolated Docker runs and server restart

Build a CPU image from the checkout. The orchestrator starts it on an automatically
assigned loopback port, creates an ephemeral client key, runs both integrations,
then restarts **its own container** and repeats. Existing services are untouched.
The CPU image downloads Kokoro and Whisper Base on first preload; allow time and
disk space for those weights.

```bash
docker build --build-arg PYTORCH_VARIANT=cpu -t voicebox:reliability .
python3 scripts/run_speech_reliability.py --image voicebox:reliability \
  --livekit-python /tmp/livekit/bin/python --pipecat-python /tmp/pipecat/bin/python \
  --rounds 2 --turns 3 --duration 180 --out-dir /tmp/voicebox-reliability
```

A restart occurs **between calls**, checking readiness and persisted credentials
before new calls. The runner resolves the published port again because Docker
can assign a different ephemeral port after restart. It does not claim transparent
recovery of an interrupted in-flight response. The adapters deliberately report
partial transport failures without replaying text. Timeout and termination cleanup
stop only owned driver process groups and containers. Temporary credential files
are removed; reports, synthetic WAVs and diagnostic logs remain for review.
After each integration pass, the runner requires pending/running queue jobs, realtime/open
WebSocket sessions and pending speech flushes to return to zero. These checks
catch work left behind after the participant and worker disconnect.
The owned server closes idle speech sockets after 10 seconds while preserving the
120-second client allowance for pending synthesis. With multiple Pipecat turns,
the report requires server idle closures and fresh accepted connections across
the 18-second quiet gaps; one-turn passes explicitly skip this check.

`.github/workflows/speech-reliability.yml` provides manual and weekly CPU runs,
separate from PR CI. It builds the checkout's server, installs separate SDK
environments, and retains artifacts for seven days. It needs no paid LLM key.
The default 30-second CPU reply allowance is a failure bound, not a latency SLO.

## Simultaneous callers

Use `--callers 2` (up to four) to exercise overlapping conversations against the
same owned backend. The default remains one caller. Each integration runs its
callers together, then the next integration starts; `--rounds 2` retains the
server restart and all zero-gauge cleanup checks.

```bash
python3 scripts/run_speech_reliability.py --image voicebox:reliability \
  --livekit-python /tmp/livekit/bin/python --pipecat-python /tmp/pipecat/bin/python \
  --callers 2 --rounds 2 --turns 2 --duration 0 --probe-overload \
  --out-dir /tmp/voicebox-concurrent
```

Every caller uses separate processes, rooms and recordings. LiveKit assigns three
loopback ports per caller, starting at `--livekit-port` (7980 by default). Occupied
ports cause failure without stopping the existing service. The runner requires a
new or empty output directory. A fresh, bounded barrier waits for every greeting
to finish and releases the first utterances together; `--barrier-timeout` defaults
to 180 seconds. Later turns proceed at their natural conversation pace. A failed
caller stops the remaining owned callers and preserves their partial reports.
Audible timelines checkpoint atomically at most once per second while speech
arrives, and at each completed turn, so abrupt termination retains observed audio.

Each integration's `concurrent.json` reports per-caller success/errors, completed
interruptions, successful-turn reply/follow-up/stop latency counts and nearest-rank
p50/p95/max. The caller `load.json` files record audible microphone and received
bot PCM intervals (int16 RMS above 500) on the shared host monotonic clock. A pass
requires at least 0.5 seconds with **all requested callers sending audible speech
together**, as well as every caller's usual transcript, latency and interruption
checks. Process lifetimes alone cannot satisfy this condition. The report also
includes bot-audio overlap; backend inference can still serialize work while
multiple conversations are active.

Server metric deltas report queue rejection, quota refusal and WebSocket close
reasons separately from caller failures. They describe the whole group; a shared
cancellation counter cannot establish which caller interrupted. LiveKit retains
its recorded silence/overlap and SDK interruption assertions for each caller.
Pipecat idle-reconnect counts cover every successful caller's turns. The dedicated
load key explicitly allows 12,000 WebSocket events/minute per requested caller,
with the normal shared-key limiter enabled.

`--probe-overload` separately creates a key with zero pending-job admission and
requires HTTP 429 queue refusal plus `Retry-After`. This controlled rejection is
reported in `overload-probe.json`; it never counts as successful call capacity or
a transport failure. Weekly/manual CI enables this probe, and manual runs expose
the caller count. A two-call run is a functional concurrency check, not a capacity
limit or production percentile estimate. Increase callers and duration on the
intended hardware and retain failures alongside successful latency samples.

The LiveKit example disables the SDK's automatic false-interruption resumption.
Under CPU contention, a genuine STT final can arrive after its default two-second
timer; resuming then briefly replays the old answer. An accidental VAD interruption
now stops that answer too, so the caller may need to ask it to continue. The harness
logs any resumption and fails if one occurs. It also waits for the SDK's completed
playback event before closing a recorded reply, retaining audio-based first-speech
latency and stop checks. A synthesis pause or short audio tail cannot stand in for
the whole reply, and missing completion fails within the reply timeout.

## Using an actual conversational LLM

Both harnesses accept `--llm configured`. Configure the usual `LLM_BASE_URL`,
`LLM_MODEL` and `LLM_API_KEY` (or `OPENAI_API_KEY`) before invoking it. This mode
uses the normal chat provider and verifies intelligible audio and timing, while
retaining the deterministic greeting check. It skips echo-specific reply WER:
a valid conversational answer need not repeat the caller. Recorded replies still
need a task-specific quality review. Long answers are required to exercise
`--barge-in`; a reply ending before the interruption is an explicit test failure.

Echo remains the default regardless of external credentials. The Docker/CI
orchestrator always selects echo to avoid accidental external model calls.

## Local evidence

On Apple Silicon with Kokoro and MLX Whisper Base, three repeated interruption
cycles passed on each integration using the new harnesses:

| Integration | Same-call duration | Stop latency range | Follow-up latency range | Transcript WER |
|---|---|---|---|---|
| LiveKit 1.8.10 | 92.6 s including greeting | 0.717–0.718 s | 1.357–1.719 s | 0 |
| Pipecat 1.15.0 | 83.4 s after greeting | 0.857–0.879 s | 0.931–0.952 s | 0 |

LiveKit metrics recorded three cancellations and no abandoned stream. Pipecat
used a 10-second speech timeout and 18-second idle gaps. These are synthetic
functional checks, not representative speech-quality or production-capacity
measurements. No external LLM credentials were available for an actual-model run.

The Linux CPU checks also caught idle transcription caused by Pipecat's integer
SoXR resampler adding one-LSB dither to digital silence. The Voicebox realtime
adapter now uses float filtering with explicit PCM rounding, preserving stream
tails and quiet speech while keeping silence exact. Real resampler regressions
cover zero input, one-LSB speech, several packet sizes, flush and reset behavior.

A final run on 2026-11-03 against a Docker Linux ARM64 CPU backend (Kokoro and
PyTorch Whisper Base), with SDK clients on macOS, passed two cycles per integration before and
after restarting the owned server: eight interruption cycles and sixteen caller
utterances in total. Every greeting and follow-up transcript had WER 0.

| Integration | Per-pass call duration | Stop latency range | Follow-up latency range |
|---|---|---|---|
| LiveKit 1.8.10 | 65.8–66.5 s including greeting | 0.709–0.758 s | 3.538–4.150 s |
| Pipecat 1.15.0 | 53.2–53.3 s after greeting | 0.841–0.899 s | 1.410–1.932 s |

Both Pipecat passes recorded one server idle closure and two accepted speech
connections. All pending/running job, realtime session, open WebSocket and pending
flush gauges returned to zero after each of the four passes. Restart reused the
persisted client key through Docker's reassigned host port. The runner exited 0,
removed its containers and temporary credentials, and left the host server and
unrelated containers untouched. Artifacts for this run are in
`/tmp/voicebox-reliability-current`'s referenced directory under
`docker-reliability-restart/` (summary, recordings and logs).

The CPU run also exercises delayed transcription fragments across short VAD
pauses. Realtime pipelines must pair the adapter with
`VoiceboxSpeechTimeoutUserTurnStopStrategy(stt)`, as documented in the Pipecat
README: the turn stays open until every local commit finishes, preserving late
words without a fixed extra delay. These functional measurements use each
harness's audio/VAD timing conventions; they are not a cross-framework benchmark.

### Simultaneous CPU calls, 2026-11-04

The two-caller command above passed against `voicebox:concurrency-20261104`
(Linux ARM64 CPU, Kokoro and PyTorch Whisper Base; LiveKit 1.8.10 and Pipecat
1.15.0 clients on macOS). Two turns per caller and two rounds produced eight
successful calls, sixteen interruption cycles and thirty-two caller utterances.
Every checked greeting and follow-up transcript had WER 0; LiveKit's recorded
user-turn transcripts also had WER 0.

| Pass | Callers passed | Overlapping caller PCM | Max initial reply | Max follow-up reply | Max interruption stop |
|---|---|---|---|---|---|
| LiveKit 1 | 2/2 | 2.269 s | 6.950 s | 3.616 s | 0.720 s |
| Pipecat 1 | 2/2 | 2.301 s | 4.855 s | 3.291 s | 0.900 s |
| LiveKit 2, after restart | 2/2 | 2.053 s | 6.532 s | 4.704 s | 0.712 s |
| Pipecat 2, after restart | 2/2 | 2.372 s | 4.796 s | 3.353 s | 0.879 s |

Each row contains four samples for each latency measure. All four groups returned
their queue, realtime session, WebSocket and pending-flush gauges to zero. Each
Pipecat pass recorded six accepted speech connections and four server idle
closures. The calls produced no queue refusals, quota refusals or reported
transport failures. The separate zero-admission probe returned HTTP 429 with
`Retry-After: 5` in 3 ms and left all gauges at zero. These small synthetic samples
establish functional overlap and recovery, not production capacity or an SLO.

An earlier two-caller trial exposed the LiveKit edge case described above. Its
worker state changes and installed SDK code showed the default false-interruption
timer resuming the old answer just before a delayed final transcript arrived. The
recorder then treated that 50 ms fragment and two seconds of quiet as the entire
follow-up, before the actual reply began about three seconds later. That trial
failed the unchanged WER assertion and stopped the other caller. Its artifacts
remain at `/tmp/voicebox-concurrency-20261104.N3o8HS/run`.

The corrected run recorded no false-interruption resumptions or stray audible
frames between the caller's barge-in ending and the actual follow-up. It exited
0 and removed its owned backend, LiveKit containers and temporary credential
file. Unrelated containers and the host server were preserved. Reports, atomic
audio timelines, WAV recordings and logs are retained at
`/tmp/voicebox-concurrency-20261104.4VTzCy/run`, with the runner log in its parent
directory. The final server-free SDK suites passed 104 LiveKit tests and 61
Pipecat tests, including synchronization, failed-cohort cleanup, interrupted
timeline preservation and delayed-playback recording regressions.
