"""Bounded public-corpus preparation, provenance and deterministic derivative checks."""

import hashlib
import io
import json
import tarfile
import wave
from types import SimpleNamespace

import pytest
from scripts import prepare_speech_fixtures as fixtures, speech_benchmark as benchmark


def tar_bytes(entries):
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w:gz") as archive:
        for name, content, kind in entries:
            member = tarfile.TarInfo(name)
            member.type = kind
            member.size = len(content) if kind == tarfile.REGTYPE else 0
            member.linkname = "target" if kind in {tarfile.SYMTYPE, tarfile.LNKTYPE} else ""
            archive.addfile(member, io.BytesIO(content) if member.isfile() else None)
    return output.getvalue()


def source_for(data):
    return {
        "archive_bytes": len(data),
        "archive_sha256": hashlib.sha256(data).hexdigest(),
        "publisher_md5": hashlib.md5(data, usedforsecurity=False).hexdigest(),
    }


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("../escape", tarfile.REGTYPE),
        ("/absolute", tarfile.REGTYPE),
        ("folder\\escape", tarfile.REGTYPE),
        ("link", tarfile.SYMTYPE),
        ("hardlink", tarfile.LNKTYPE),
        ("device", tarfile.CHRTYPE),
    ],
)
def test_archive_paths_links_and_special_files_rejected(name, kind):
    data = tar_bytes([(name, b"test", kind)])
    with tarfile.open(fileobj=io.BytesIO(data)) as archive, pytest.raises(ValueError, match=r"unsafe|link|special"):
        fixtures.inspect_archive(archive)


def test_archive_member_and_expanded_bounds(monkeypatch):
    data = tar_bytes([("one", b"1234", tarfile.REGTYPE), ("two", b"5678", tarfile.REGTYPE)])
    for name, limit in (("MAX_MEMBER_BYTES", 3), ("MAX_MEMBERS", 1), ("MAX_EXPANDED_BYTES", 7)):
        with monkeypatch.context() as patch:
            patch.setattr(fixtures, name, limit)
            with tarfile.open(fileobj=io.BytesIO(data)) as archive, pytest.raises(ValueError, match=r"oversized|bound"):
                fixtures.inspect_archive(archive)


def test_checksum_is_checked_before_archive_read(tmp_path):
    data = b"publisher archive"
    path = tmp_path / "archive.tar.gz"
    path.write_bytes(data)
    fixtures.verify_archive(path, source_for(data))
    with pytest.raises(ValueError, match="checksum"):
        fixtures.verify_archive(path, source_for(b"different archive"))


def test_download_rejects_excess_bytes(tmp_path, monkeypatch):
    monkeypatch.setattr(fixtures, "MAX_ARCHIVE_BYTES", 4)
    monkeypatch.setattr(fixtures.urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(b"12345"))
    with pytest.raises(ValueError, match="bound"):
        fixtures.download_archive(tmp_path / "download", {"archive_url": "https://example.test/archive"})


def test_noise_is_deterministic_and_labeled_separately():
    pcm = b"\0\x10\0\xf0" * 2400
    first, clipped = fixtures.noisy_pcm(pcm, seed=11)
    assert (first, clipped) == fixtures.noisy_pcm(pcm, seed=11)
    assert first != pcm
    assert first != fixtures.noisy_pcm(pcm, seed=12)[0]
    assert len(first) == len(pcm)
    with pytest.raises(ValueError, match="silent"):
        fixtures.noisy_pcm(bytes(3200), seed=11)


def test_preparation_preserves_publisher_words_speakers_and_reproducible_manifests(tmp_path, monkeypatch):
    entries, texts = [], {}
    for speaker in ("2", "10"):
        case_id = f"{speaker}-1-0000"
        text = f"THE PUBLISHER SUPPLIED THESE EXACT WORDS FOR SPEAKER {speaker}"
        texts[case_id] = text
        prefix = f"LibriSpeech/dev-clean-2/{speaker}/1"
        entries.extend(
            [
                (f"{prefix}/{speaker}-1.trans.txt", f"{case_id} {text}\n".encode(), tarfile.REGTYPE),
                (f"{prefix}/{case_id}.flac", b"fake decoder input", tarfile.REGTYPE),
            ]
        )
    data = tar_bytes(entries)
    archive = tmp_path / "archive.tar.gz"
    archive.write_bytes(data)
    source = {
        **source_for(data),
        "dataset": "UNIT TEST STUB",
        "attribution": "Test data",
        "publisher_page": "https://example.test",
        "license": "test",
        "license_url": "https://example.test/license",
        "scope": "test only",
    }
    source_file = tmp_path / "source.json"
    source_file.write_text(json.dumps(source))
    monkeypatch.setattr(fixtures, "SOURCE_FILE", source_file)
    monkeypatch.setattr(fixtures.shutil, "which", lambda _: "test-ffmpeg")
    monkeypatch.setattr(fixtures.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout="ffmpeg test version\n"))
    monkeypatch.setattr(fixtures, "decode_flac", lambda *a: b"\1\0" * (16000 * 3))
    monkeypatch.setattr(fixtures, "telephone_pcm", lambda *a: b"\1\0" * (8000 * 3))
    outputs = [tmp_path / "first", tmp_path / "second"]
    for output in outputs:
        manifests = fixtures.prepare(archive, output, speakers=2, clips_per_speaker=1)
        assert set(manifests) == {"clean", "derived-phone", "derived-white-noise"}
        for condition, manifest in manifests.items():
            validated = benchmark.load_manifest(output / f"{condition}.json")
            assert [case["speaker_id"] for case in validated["audio"]] == ["2", "10"]
            for case in manifest["audio"]:
                assert case["text"] == texts[case["id"]]
                assert case["source"] == "real"
                assert case["condition"] == condition
                assert case["provenance"]["archive_sha256"] == source["archive_sha256"]
            with wave.open(str(output / manifest["audio"][0]["path"])) as audio:
                assert audio.getframerate() == (8000 if condition == "derived-phone" else 16000)
    assert (outputs[0] / "SHA256SUMS").read_bytes() == (outputs[1] / "SHA256SUMS").read_bytes()
    with pytest.raises(FileExistsError):
        fixtures.prepare(archive, outputs[0], speakers=2, clips_per_speaker=1)
