# Speech benchmark fixtures and gates

`manifest.example.json` is a template for your own audio. The optional public
fixture preparation uses [Mini LibriSpeech SLR31](https://www.openslr.org/31/),
which OpenSLR publishes for regression testing under CC BY 4.0. Its parent
[LibriSpeech corpus](https://www.openslr.org/12/) contains English audiobook speech
derived from LibriVox. This selection does not establish conversational,
multilingual, demographic or production accuracy coverage.

## Prepare public human speech

Install FFmpeg, then run with Python 3.12; no model, NumPy or speech package is
needed by the preparation script:

```sh
python3 scripts/prepare_speech_fixtures.py --output /tmp/voicebox-english
```

The optional download is 126,046,265 bytes. The command pins the archive URL,
SHA-256 and the [publisher's MD5](https://openslr.trmal.net/resources/31/md5sum.txt)
in `mini-librispeech.source.json`. Downloads have a 150 MiB limit, a five-minute
budget and a 30-second socket timeout. The archive index is limited to 5,000
members, 4 MiB per member and 256 MiB expanded. No archive paths are extracted;
absolute/traversal paths, links, special files and duplicate names are rejected.

To reuse the same archive without downloading it again:

```sh
python3 scripts/prepare_speech_fixtures.py \
  --archive /path/to/dev-clean-2.tar.gz --output /tmp/voicebox-english-repeat
```

The default selects two complete clips from each of six distinct speaker IDs,
using numeric speaker order and lexical utterance order. Eligible clips contain
8–40 publisher-reference words and last 3–12 seconds; longer clips are rejected,
not cropped with an unchanged transcript. `--speakers` permits 2–12 speakers and
`--clips-per-speaker` permits 1–4 clips. These are bounds on a small fixture, not a
random or balanced sample. Speaker IDs are retained; no accent/gender labels are
inferred.

Three separate benchmark manifests are created:

| Manifest | Audio | Meaning |
|---|---|---|
| `clean.json` | Original 16 kHz speech decoded losslessly to PCM16 WAV | Publisher human recordings |
| `derived-phone.json` | Band-limited resampling to 8 kHz and G.711 mu-law encode/decode | Controlled telephone-bandwidth derivative; no SIP/network/channel simulation |
| `derived-white-noise.json` | Deterministic synthetic uniform white noise, target whole-clip SNR 12 dB | Controlled noise derivative; not recorded environmental noise |

All variants retain `source: "real"` because the underlying voice is human;
`condition` and transformation provenance distinguish the derivatives. They do
not add speakers or independent utterances. Run manifests separately so their
accuracy is not pooled. Reference words come directly from publisher transcript
files. The fixture contains English read speech only, not domain-specific names,
disfluencies or multilingual coverage.

Each manifest records the source member, source FLAC SHA-256, speaker ID,
transformation parameters and FFmpeg version. `SHA256SUMS` covers WAVs and
manifests. `PROVENANCE.json` records the selection and archive checksums;
`ATTRIBUTION.txt` supplies credit, links, license and modifications. Keep these
files when sharing the fixture, as required by [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Audio is never committed to this repository. Output directories must be new.

Repeated preparation with the same archive, options and FFmpeg version produces
identical WAV/manifest checksums. FFmpeg versions may change derived resampling,
so retain generated hashes and compare only identical prepared fixtures.

The default selection was prepared twice on 2026-11-04 using the repository's CPU
container and produced identical checksums: 12 clips from speaker IDs 84, 174, 251,
777, 1272 and 1462, totaling 86.4 seconds in each condition. All 36 WAVs total about
6.9 MB and pass the benchmark's WAV/hash validation.

The three manifests also completed paired Whisper Base CPU benchmarks on that
date: 72 measured requests and six warmups succeeded. The paired runs used the
same image/model and produced identical transcripts within each condition. WER
was 6.19% clean, 7.52% derived phone and 12.39% derived white noise. Each pair passed
the unchanged example quality-only and full comparison gates. This checks a small
fixture and comparison workflow; it does not establish broader accuracy or a
latency SLO. [Walkthrough 08](../../docs/walkthroughs/08-speech-benchmarks.md#9-recorded-human-fixture-validation)
records the runtime, measured timings and limitations.

## Regression gates

Copy and fill in `comparison-metadata.example.json` before benchmarking. Record
actual model/preset/profile revisions, runtime/precision and effective speech
defaults. Replace its `null` placeholders with descriptive strings; the untouched
template is deliberately invalid. Remove unused model/runtime/voice entries.
Timing/capacity comparisons also require hardware, replica settings,
network path and effective API limits as nonblank descriptions or nonempty objects.
These fields are operator declarations;
the benchmark does not inspect hidden server configuration. Empty speech settings
mean an explicitly verified absence of defaults, not an unknown configuration.
Never put credentials in these files or reports. Put the candidate application
commit/image in the report's `--server-label`; it is deliberately not a stable
comparison field.

`thresholds.example.json` is an illustrative policy, not an accuracy or latency
SLO. Adjust it for the use case and measured variability before adopting it. WER
and CER increases are absolute rate differences (`0.02` is two percentage points).
Latency/RTF ratios are candidate divided by baseline and have upper bounds;
throughput ratios have lower bounds. The default error policy allows no failed
requests. Small samples do not establish reliable percentiles or confidence
intervals.

See [walkthrough 08](../../docs/walkthroughs/08-speech-benchmarks.md) for benchmark
and comparison commands, exit statuses and compatibility requirements.
