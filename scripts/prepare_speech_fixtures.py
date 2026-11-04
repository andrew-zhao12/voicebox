#!/usr/bin/env python3
"""Prepare bounded, attributed English human-speech fixtures from pinned Mini LibriSpeech."""

import argparse
import array
import hashlib
import io
import json
import math
import random
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
import wave
from pathlib import Path, PurePosixPath

SOURCE_FILE = Path(__file__).resolve().parents[1] / "examples/speech-benchmarks/mini-librispeech.source.json"
MAX_ARCHIVE_BYTES = 150 * 1024**2
MAX_EXPANDED_BYTES = 256 * 1024**2
MAX_MEMBER_BYTES = 4 * 1024**2
MAX_MEMBERS = 5000
RATE = 16000
MAX_DECODE_SECONDS = 31


def verify_archive(path, source):
    """Verify both the pinned SHA-256 and publisher's MD5 before reading tar members."""
    digest, publisher = hashlib.sha256(), hashlib.md5(usedforsecurity=False)
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_ARCHIVE_BYTES:
                raise ValueError("archive exceeds download size bound")
            digest.update(chunk)
            publisher.update(chunk)
    if (size, digest.hexdigest(), publisher.hexdigest()) != (
        source["archive_bytes"],
        source["archive_sha256"],
        source["publisher_md5"],
    ):
        raise ValueError("archive size/checksum does not match the pinned publisher resource")


def download_archive(path, source):
    """Download only the pinned resource with bounded bytes, socket time and total time."""
    started, total = time.monotonic(), 0
    with urllib.request.urlopen(source["archive_url"], timeout=30) as response, path.open("xb") as output:
        while chunk := response.read(1024 * 1024):
            total += len(chunk)
            if total > MAX_ARCHIVE_BYTES or time.monotonic() - started > 300:
                raise ValueError("archive download exceeded byte/time bound")
            output.write(chunk)
    verify_archive(path, source)


def inspect_archive(archive):
    """Index safe regular members without extracting paths or following links."""
    indexed, total = {}, 0
    for member in archive:
        path = PurePosixPath(member.name)
        if path.is_absolute() or ".." in path.parts or "\\" in member.name:
            raise ValueError("archive contains an unsafe path")
        if not member.isdir() and not member.isfile():
            raise ValueError("archive contains a link or special file")
        if member.size < 0 or member.size > MAX_MEMBER_BYTES or member.name in indexed:
            raise ValueError("archive contains an oversized or duplicate member")
        indexed[member.name] = member
        total += member.size
        if total > MAX_EXPANDED_BYTES or len(indexed) > MAX_MEMBERS:
            raise ValueError("expanded archive exceeds byte/member bound")
    return indexed


def _ffmpeg(ffmpeg, audio, options):
    result = subprocess.run(
        [ffmpeg, "-v", "error", "-nostdin", *options], input=audio, capture_output=True, timeout=30, check=False
    )
    if result.returncode or len(result.stdout) > MAX_DECODE_SECONDS * RATE * 2:
        raise ValueError("audio conversion failed or exceeded its output bound")
    return result.stdout


def decode_flac(ffmpeg, audio):
    """Decode enough PCM to select complete short clips; long clips are rejected, never cropped."""
    return _ffmpeg(
        ffmpeg,
        audio,
        ["-i", "pipe:0", "-t", str(MAX_DECODE_SECONDS), "-ac", "1", "-ar", str(RATE), "-f", "s16le", "pipe:1"],
    )


def telephone_pcm(ffmpeg, audio):
    """Create a labeled 8 kHz band-limited G.711 mu-law encode/decode derivative."""
    encoded = _ffmpeg(
        ffmpeg,
        audio,
        [
            "-f",
            "s16le",
            "-ar",
            str(RATE),
            "-ac",
            "1",
            "-i",
            "pipe:0",
            "-t",
            "12",
            "-af",
            "aresample=8000:dither_method=none",
            "-ar",
            "8000",
            "-f",
            "mulaw",
            "pipe:1",
        ],
    )
    return _ffmpeg(
        ffmpeg, encoded, ["-f", "mulaw", "-ar", "8000", "-ac", "1", "-i", "pipe:0", "-t", "12", "-f", "s16le", "pipe:1"]
    )


def noisy_pcm(audio, *, seed, snr_db=12):
    """Add deterministic synthetic white noise at a declared whole-clip target SNR."""
    samples = array.array("h")
    samples.frombytes(audio)
    if sys.byteorder != "little":
        samples.byteswap()
    power = math.fsum(value * value for value in samples) / len(samples)
    if power == 0:
        raise ValueError("cannot derive noise level from a silent recording")
    randomizer = random.Random(seed)
    noise = [randomizer.getrandbits(16) - 32768 for _ in samples]
    noise_power = math.fsum(value * value for value in noise) / len(noise)
    scale = math.sqrt(power / noise_power) / (10 ** (snr_db / 20))
    mixed = [round(value + scale * added) for value, added in zip(samples, noise, strict=True)]
    clipped = sum(value < -32768 or value > 32767 for value in mixed)
    result = array.array("h", (min(32767, max(-32768, value)) for value in mixed))
    if sys.byteorder != "little":
        result.byteswap()
    return result.tobytes(), clipped


def wav_bytes(pcm, rate):
    """Write deterministic mono PCM16 WAV bytes without metadata timestamps."""
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(pcm)
    return output.getvalue()


def select_clips(archive, members, *, ffmpeg, speakers, clips_per_speaker):
    """Select sorted publisher utterances from distinct speakers with exact supplied references."""
    candidates = {}
    for name in sorted(members):
        if not name.endswith(".trans.txt"):
            continue
        with archive.extractfile(members[name]) as handle:
            transcript = handle.read(MAX_MEMBER_BYTES + 1).decode("utf-8")
        for line in transcript.splitlines():
            case_id, separator, text = line.partition(" ")
            if not separator or not re.fullmatch(r"\d+-\d+-\d+", case_id):
                raise ValueError("invalid publisher transcript line")
            if not 8 <= len(text.split()) <= 40:
                continue
            audio_path = str(PurePosixPath(name).parent / (case_id + ".flac"))
            if audio_path not in members:
                raise ValueError("publisher transcript is missing its audio")
            candidates.setdefault(case_id.split("-")[0], []).append((case_id, text, audio_path))
    selected = []
    for speaker in sorted(candidates, key=int):
        clips = []
        for case_id, text, path in sorted(candidates[speaker]):
            with archive.extractfile(members[path]) as handle:
                flac = handle.read(MAX_MEMBER_BYTES + 1)
            pcm = decode_flac(ffmpeg, flac)
            if len(pcm) % 2 or not 3 <= len(pcm) / 2 / RATE <= 12:
                continue
            clips.append(
                {
                    "id": case_id,
                    "text": text,
                    "speaker_id": speaker,
                    "member": path,
                    "source_flac_sha256": hashlib.sha256(flac).hexdigest(),
                    "pcm": pcm,
                }
            )
            if len(clips) == clips_per_speaker:
                break
        if len(clips) == clips_per_speaker:
            selected.extend(clips)
        if len(selected) == speakers * clips_per_speaker:
            return selected
    raise ValueError("archive does not contain enough eligible speakers/clips")


def prepare(archive_path, output, *, speakers=6, clips_per_speaker=2, ffmpeg="ffmpeg"):
    """Produce separate clean/derived manifests, attribution and checksums in a new directory."""
    source = json.loads(SOURCE_FILE.read_text())
    verify_archive(archive_path, source)
    binary = shutil.which(ffmpeg)
    if not binary:
        raise ValueError("ffmpeg is required for lossless FLAC decode and phone derivation")
    version = subprocess.run(
        [binary, "-version"], capture_output=True, text=True, timeout=10, check=True
    ).stdout.splitlines()[0]
    with tarfile.open(archive_path, "r:gz") as archive:
        members = inspect_archive(archive)
        clips = select_clips(archive, members, ffmpeg=binary, speakers=speakers, clips_per_speaker=clips_per_speaker)
    output.mkdir(parents=True, exist_ok=False)
    (output / "audio").mkdir()
    manifests = {
        condition: {"schema_version": 1, "name": f"mini-librispeech-{condition}-v1", "audio": [], "tts": []}
        for condition in ("clean", "derived-phone", "derived-white-noise")
    }
    checksums = {}
    for clip in clips:
        case_id, pcm = clip["id"], clip["pcm"]
        seed = int(hashlib.sha256(("voicebox-noise-v1/" + case_id).encode()).hexdigest()[:16], 16)
        noise, clipped = noisy_pcm(pcm, seed=seed)
        variants = [
            ("clean", pcm, RATE, {"operation": "lossless FLAC decode to PCM16"}),
            (
                "derived-phone",
                telephone_pcm(binary, pcm),
                8000,
                {"operation": "band-limited 8kHz resample, G.711 mu-law encode/decode", "dither": "none"},
            ),
            (
                "derived-white-noise",
                noise,
                RATE,
                {
                    "operation": "synthetic uniform white noise",
                    "seed": seed,
                    "target_snr_db": 12,
                    "snr_scope": "whole clip including silence, before clipping",
                    "clipped_samples": clipped,
                },
            ),
        ]
        for condition, audio, rate, transform in variants:
            relative = f"audio/{case_id}-{condition}.wav"
            data = wav_bytes(audio, rate)
            (output / relative).write_bytes(data)
            checksums[relative] = hashlib.sha256(data).hexdigest()
            manifests[condition]["audio"].append(
                {
                    "id": case_id,
                    "path": relative,
                    "source": "real",
                    "language": "en",
                    "text": clip["text"],
                    "speaker_id": clip["speaker_id"],
                    "condition": condition,
                    "provenance": {
                        "dataset": source["dataset"],
                        "archive_sha256": source["archive_sha256"],
                        "member": clip["member"],
                        "source_flac_sha256": clip["source_flac_sha256"],
                        "transform": transform,
                        "ffmpeg": version,
                    },
                }
            )
    for condition, manifest in manifests.items():
        filename = f"{condition}.json"
        data = (json.dumps(manifest, indent=2) + "\n").encode()
        (output / filename).write_bytes(data)
        checksums[filename] = hashlib.sha256(data).hexdigest()
    provenance = {
        **source,
        "selection": {
            "algorithm": "v1: numeric speaker order, lexical utterance order; 8..40 words, complete3..12s clips",
            "speakers": speakers,
            "clips_per_speaker": clips_per_speaker,
        },
        "ffmpeg": version,
    }
    (output / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2) + "\n")
    (output / "ATTRIBUTION.txt").write_text(
        f"{source['attribution']}\n{source['publisher_page']}\nLicense: {source['license']} {source['license_url']}\n"
        "Changes: selection and lossless WAV conversion; separately labeled phone-bandwidth and synthetic-noise derivatives.\n"
        f"{source['scope']}\n"
    )
    (output / "SHA256SUMS").write_text("".join(f"{digest}  {name}\n" for name, digest in sorted(checksums.items())))
    return manifests


def main(argv=None):
    """Download optionally, verify, prepare a small corpus, and retain no archive by default."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, required=True, help="new fixture directory, outside the repository recommended"
    )
    parser.add_argument("--archive", type=Path, help="reuse a locally downloaded, checksum-verified publisher archive")
    parser.add_argument("--speakers", type=int, default=6)
    parser.add_argument("--clips-per-speaker", type=int, default=2)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args(argv)
    if not 2 <= args.speakers <= 12 or not 1 <= args.clips_per_speaker <= 4:
        parser.error("speakers must be 2..12 and clips-per-speaker 1..4")
    if args.output.exists():
        parser.error("output already exists; refusing to overwrite fixtures")
    if not shutil.which(args.ffmpeg):
        parser.error("ffmpeg is required; install it before downloading the fixture archive")
    try:
        with tempfile.TemporaryDirectory(prefix="voicebox-public-speech-") as temporary:
            archive = args.archive or Path(temporary) / "dev-clean-2.tar.gz"
            if not args.archive:
                download_archive(archive, json.loads(SOURCE_FILE.read_text()))
            manifests = prepare(
                archive,
                args.output,
                speakers=args.speakers,
                clips_per_speaker=args.clips_per_speaker,
                ffmpeg=args.ffmpeg,
            )
    except (ValueError, OSError, tarfile.TarError, subprocess.SubprocessError) as exc:
        print(f"Fixture preparation failed: {exc}", file=sys.stderr)
        return 1
    print(
        f"Prepared {len(manifests['clean']['audio'])} English clips from {args.speakers} speakers in {args.output.resolve()}"
    )
    print(
        "Clean and derived phone/noise manifests are separate; these are not multilingual or real-world-noise coverage."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
