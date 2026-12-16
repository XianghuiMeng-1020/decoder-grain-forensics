# When Noise Agreement Is Not Camera Evidence: Decoder-Synthesized Grain in AV1 Video Forensics

**Decoder Grain Forensics**

AV1 film grain can be synthesized by the decoder from metadata carried in the bitstream. Decoding one bitstream twice, once with film grain disabled and once with film grain enabled, changes the noise available to a fingerprint estimator. Agreement that follows this intervention is evidence about the decoder. It is not, by itself, evidence about the camera. Fingerprint agreement can also arise from the recorded content, from shared encoding, or from the estimator. The experiments separate those cases rather than treating every match as decoder grain.

![Same-bitstream grain intervention and temporal-origin crossings](assets/figures/overview.svg)

## Mechanism

A source recording is canonicalized and encoded once. The same bitstream is decoded with film grain off (`B`) and film grain on (`G`). `N` is the decoded dataset representation. It is not a raw sensor image, and it is not `B`.

Correlation surfaces on that identical bitstream obey

`C(G, G) = C(B, B) + C(B, G−B) + C(G−B, B) + C(G−B, G−B)`.

The identity is checked on the full surface. Scores are reported at a fixed location, at a common location, and at independently selected peaks. PCE values are not added together.

A centered fingerprint is then scored against a primary grain template and a registered bank of schedule and phase controls. Support requires the primary score to be at least 0.05 and strictly greater than every registered control. The value 0.05 is a threshold on the primary score, not a margin.

Spatial-origin checks ask where in the frame that agreement is measured. Temporal-origin checks ask whether it follows the decoder's grain schedule when the same frames are shown under two schedule windows. A fixed-location score projection and a template-subspace ablation are separate diagnostics. They are not general fingerprint-restoration or pair-attribution methods.

## Registered findings

On the temporal-origin cohort, matched content with different grain schedules reverses the supported template hypothesis for 11 of 12 recordings at full-frame center and at the common-origin crop. `FV_D40_R1` is the recording without that support.

Different-device joint crossings at full-frame center, fixed zero displacement, and diagnostic PCE threshold 100:

| Comparison | Joint crossings |
| --- | ---: |
| L128 with L128 | 24/30 |
| L128 with R0 | 0/30 |
| R0 with R0 | 23/30 |
| R0 with L128 | 0/30 |

The same pattern holds for the common-origin crop in the reference table: matched windows cross, and the crossed schedule does not. Both registered signed joint-component contrasts agree on all 30 different-device pairs.

Across the independent-device grain-on fingerprints, conditional template support is 31/32. Grain-off support is 0/32. Native support is 0/32. The unsupported grain-on fingerprint is `FV_D34_R1` at the common-origin crop.

The diagnostic PCE threshold is not a calibrated false-positive rate for a population of cameras. Template support does not identify a camera, and absence of support is not an unconditional detector of a missing camera.

Numerical replay of the stored arrays also reproduces the fixed-location projection: 2560 defined scores, 128 unavailable empirical-donor scores, and 256 negative-control rows. On the genuine fixed-center pairs the median absolute error falls by 24.15 percent (5 of 8 pairs). On the genuine common-origin pairs the median absolute error rises by 20.46 percent. The template-subspace replay matches 864 primary fixed-denominator rows, 38880 wrong-schedule rows, 38880 phase-control rows, and 2592 empirical-availability rows. Among the 52 genuine fixed-center joint crossings, 39 are category T1 and 13 are T3. Among the 57 genuine common-origin joint crossings, 24 are T1, 31 are T3, and 2 are T5.

## Environments

Three environments are distinct.

**Historical reference environment.** The registered numerical stack is Python 3.13 with `numpy==2.3.5`, `scipy==1.17.0`, `PyWavelets==1.8.0`, `scikit-learn==1.6.1`, and `tqdm==4.67.1`. Media runs used FFmpeg and FFprobe. Temporal-origin bitstreams were encoded with SVT-AV1 4.3.0. Earlier registered bitstreams use SVT-AV1 4.0.1. Encoder-generalization controls use libaom 3.12.1. The grain decoder used in those runs was built on macOS against dav1d 1.5.5. Fingerprint extraction uses the vendored PRNU implementation.

**Numerical replay.** Python 3.13 and the pinned packages are sufficient. Replay reads the arrays and tables stored in this repository. It does not encode video and does not establish that another operating system reproduces the historical bitstreams.

**Full-media reproduction.** Replay dependencies plus FFmpeg, FFprobe, the encoder version that registered the bitstream, and a grain decoder built with `scripts/build_grain_library.sh`. `scripts/build_svt_av1_4_0_1.sh` builds SVT-AV1 4.0.1 into `toolchain/svt-av1/4.0.1` and checks its version string. It does not replace a system 4.3.0 encoder. `scripts/build_libaom_3_12_1.sh` keeps the tracked macOS libaom 3.12.1 binaries when they run, and otherwise builds that same release into `toolchain/libaom/3.12.1-local`. A newer system `aomenc` or SVT-AV1 is not a substitute. Compiling these tags on Linux is supported by the scripts. That compilation was not used to claim cross-platform reproduction of the registered bitstreams.

## Installation

```bash
git clone https://github.com/XianghuiMeng-1020/decoder-grain-forensics.git
cd decoder-grain-forensics
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -U pip
python -m pip install -e ".[dev]"
sh scripts/setup_environment.sh
```

`scripts/setup_environment.sh` prints the tools it can find. It does not download a different encoder and present it as 4.3.0 or 4.0.1.

Before a media run that synthesizes grain, build the decoder on a machine with dav1d headers:

```bash
sh scripts/build_grain_library.sh
```

## Data

Source recordings are not in this repository. FloreView is CC BY-SA 4.0. VISION and VideoACID keep their own dataset terms and are not redistributed here.

The default download is the twelve temporal-origin FloreView recordings:

```bash
python scripts/download_data.py --data-root data/sources
```

`python scripts/download_data.py --dataset VideoACID --data-root data/sources` selects `data/manifests/registered_sources.csv` and keeps the eight official device archives. It does not fall back to the FloreView-only manifest. After the archives match their registered size and SHA-256, recovery checks every member size and SHA-256. The manifest contains 232 recording paths. `--extract` writes those members under the requested directory and refuses a path that leaves it:

```bash
python scripts/recover_videoacid.py --archive-dir data/sources
python scripts/recover_videoacid.py --archive-dir data/sources --extract /path/to/output
```

`--download` fetches a missing archive from the registered URL. The extracted recordings are not committed.

The twelve registered VISION inputs are requested by:

```bash
python research/R0/scripts/download_sources.py
```

The script checks the registered file name and byte count. The six flat recordings are also checked against their registered SHA-256. A file that fails those checks is not replaced with a different recording.

`data/manifests/registered_sources.csv` lists the broader FloreView, VISION, and VideoACID source records. `data/manifests/tracked_copies.csv` records four historical paths that are already stored under their tracked names:

```bash
python scripts/restore_tracked_copies.py
python scripts/restore_tracked_copies.py --output-root /path/to/restored
```

Prepare the temporal-origin cohort only after the twelve FloreView files match the manifest. Without `--execute`, preparation only checks files:

```bash
python scripts/prepare_data.py --data-root data/sources
python scripts/prepare_templates.py
python scripts/prepare_data.py --execute --data-root data/sources --output-root outputs/media
```

`prepare_data.py` copies the registered color range, crop, rotation, stored size, pixel format, and recording role from `research/R8B/results/canonical_input_manifest.csv`. A directory of files that have already been checked can be supplied with `--cache-root`. Lines beginning with `staged` or `present` come from that cache. They are not counted as public downloads.

## Numerical replay

Numerical replay recomputes scores from the stored arrays and templates. It writes under `outputs/` and does not replace `research/**/results`.

```bash
python scripts/verify_results.py
python scripts/run_experiments.py --all --output-root outputs/replay
pytest
```

`verify_results.py` writes `outputs/verify_results.json`. `--all` runs the numerical route for every family and writes `outputs/replay/family_report.json`. It does not encode video. The manual workflow `.github/workflows/reproduction.yml` runs those two commands; routine tests do not download datasets or repeat the spatial search.

One family at a time:

```bash
python scripts/run_experiments.py --family mechanism --replay
python scripts/run_experiments.py --family spatial_origin --replay
python scripts/run_experiments.py --family encoder_generalization --replay
python scripts/run_experiments.py --family independent_devices --replay
python scripts/run_experiments.py --family temporal_origin --replay
python scripts/run_experiments.py --family score_projection --replay
python scripts/run_experiments.py --family template_ablation --replay
```

| Family | Numerical route | Full-media route |
| --- | --- | --- |
| mechanism | Synthetic mechanism tests, excluding the VISION file test | `--execute` runs `research/R0/tests/test_correctness.py` and exits if a VISION input is missing or a test is skipped |
| spatial_origin | Registered signed-shift roundtrip for the full-frame and common-origin geometry | Preserved in `research/R6B1`. Not relaunched, because that runner writes the reference tree |
| encoder_generalization | Registered libaom 3.12.1 identity | Preserved in `research/R6CD`. A newer libaom is not used |
| independent_devices | Conditional template support on the stored fingerprints | Preserved in `research/R6E`. Not relaunched into the reference tree |
| temporal_origin | Stored temporal tables | `--execute` encodes, extracts fingerprints, scores, builds contrasts, compares them with the reference tables, and writes the comparison beside the new scores |
| score_projection | Fixed-location projection | No separate media command |
| template_ablation | Template-subspace diagnostic | No separate media command |

`--replay` and `--execute` are different. Passing both is rejected.

## Full-media reproduction

Temporal-origin media needs the canonical JSON from `prepare_data.py --execute`. Encoding continues from checkpoints already present in the output directory. After fingerprints are written, the same output directory receives hypothesis scores, pair tables, temporal contrasts, reversal rows, a reference comparison, and `verification.json`. Reference tables under `research/R8B/results` are only read.

```bash
python scripts/run_experiments.py --check-config
python scripts/run_experiments.py --family temporal_origin --execute --output-root outputs/media
```

Expected new files include:

```text
outputs/media/results/canonical_recordings.json
outputs/media/results/observed_hypothesis_scores.csv
outputs/media/results/temporal_origin_contrasts.csv
outputs/media/results/matched_content_reversal.csv
outputs/media/results/reference_comparison.json
outputs/media/results/verification.json
outputs/verify_results.json
outputs/replay/family_report.json
```

`scripts/make_overview.py` redraws the overview figure. `scripts/reproduce_results.py` runs the numerical replay and prints the media commands.

The other families' preserved media runners live under `research/`. Their large intermediate frame caches are not stored in Git. A command in this README does not by itself mean that every historical media workflow has been rerun on a new machine.

## Repository layout

```text
configs/          registered dataset, codec, and experiment values
src/decoder_grain_forensics/   workspace setup, projection, and ablation
research/         preserved implementations, templates, fingerprints, reference tables
scripts/          download, recovery, preparation, replay, and builds
data/manifests/   source URLs, checksums, and VideoACID member records
tests/            interface and numerical convention tests
assets/figures/   overview figure
toolchain/libaom/3.12.1/   registered macOS libaom 3.12.1 binaries
```

Public commands locate templates and reference tables from the repository root. Set `--output-root` or `DGF_OUTPUT` for new media. `--output` remains an alias. `DGF_ROOT` overrides the repository root when the tree is relocated.

The correlation, PCE, template score, projection, and subspace functions are importable after `decoder_grain_forensics.configure()`. The support threshold, control bank, encoder profile, and frame windows are registered values. Changing them creates a new experiment; it does not reproduce the tables in this repository.

## Citation

See `CITATION.cff`. This is a software citation. It is not a claim that a paper has been published.

## License and third-party notices

Copyright is retained by the author. The project license is All Rights Reserved. See `LICENSE`. No open-source license has been selected for this repository, and this README does not grant one.

The vendored PRNU implementation in `research/R2A/third_party/prnu-python` is MIT and remains under that license. See `NOTICE`. FloreView, VISION, and VideoACID recordings are not covered by the software license.
