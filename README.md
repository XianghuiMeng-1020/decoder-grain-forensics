# When Noise Agreement Is Not Camera Evidence: Decoder-Synthesized Grain in AV1 Video Forensics

**Decoder Grain Forensics**

AV1 film grain can be synthesized by the decoder from metadata in a bitstream. Two decodes of the same bitstream, one with grain enabled and one with grain disabled, can produce different noise fingerprints. Agreement between those fingerprints is evidence about the decoder, not by itself evidence about the camera.

This repository contains the implementations, registered configurations, template arrays, reference results, and replay entrypoints for that study.

![Same-bitstream grain intervention and temporal-origin crossings](assets/figures/overview.svg)

## What the software does

**Decoder-induced shared forensic evidence.** A source recording is canonicalized and encoded once. The same bitstream is decoded with film grain off (`B`) and film grain on (`G`). `N` is the decoded original dataset representation. It is not a raw sensor image, and it is not `B`.

**Counterfactual attribution.** Correlation surfaces are decomposed on that identical bitstream:

`C(G, G) = C(B, B) + C(B, G−B) + C(G−B, B) + C(G−B, G−B)`

The identity is checked on the full surface. Scores are reported at a fixed location, at a common location, and at independently selected peaks. PCE values are not added together.

**Conditional codec-structure verification.** A centered fingerprint is scored against a primary grain template and a registered bank of schedule and phase controls. Support requires the primary score to be at least 0.05 and strictly greater than every registered control. The value 0.05 is a threshold on the primary score, not a margin.

Spatial-origin and temporal-origin experiments test when that agreement follows the decoder's grain schedule. A fixed-location score projection and a template-subspace ablation are included as further investigations. They are not general fingerprint-restoration or pair-attribution methods.

## Findings carried by the reference tables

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

## Installation

The numerical reference environment is Python 3.13 with `numpy==2.3.5`, `scipy==1.17.0`, `PyWavelets==1.8.0`, `scikit-learn==1.6.1`, and `tqdm==4.67.1`. The vendored PRNU package imports the last two when a fingerprint is extracted. Media reproduction also needs FFmpeg, FFprobe, and dav1d when the grain decoder is built. The temporal-origin media commands use SVT-AV1 4.3.0. The earlier registered encoder is SVT-AV1 4.0.1. `scripts/build_svt_av1_4_0_1.sh` builds that tag into `toolchain/svt-av1/4.0.1` and checks its version string. It does not replace a system 4.3.0 encoder, and 4.3.0 is not a substitute for bitstreams registered under 4.0.1. The registered libaom 3.12.1 executable and library are in `toolchain/libaom/3.12.1`. `bin/aomenc` reports `AOMedia Project AV1 Encoder 3.12.1`. A newer system `aomenc` is not a substitute for that binary.

```bash
git clone https://github.com/XianghuiMeng-1020/decoder-grain-forensics.git
cd decoder-grain-forensics
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -U pip
python -m pip install -e ".[dev]"
sh scripts/setup_environment.sh
```

`scripts/setup_environment.sh` prints the tools it can find. It does not download a different encoder and present it as 4.3.0.

## Data

Source recordings are not in this repository. `data/manifests/floreview_sources.csv` lists the twelve temporal-origin FloreView files. `data/manifests/registered_sources.csv` also lists the other registered FloreView files, the VISION files, and the eight VideoACID device archives, each with a direct URL, size, and SHA-256. FloreView is CC BY-SA 4.0. VISION and VideoACID keep their own dataset terms and are not redistributed here.

Four historical paths are stored under their tracked names. `data/manifests/tracked_copies.csv` records the path, size, and SHA-256. This checks the tracked bytes and can write them back under the historical names:

```bash
python scripts/restore_tracked_copies.py
python scripts/restore_tracked_copies.py --output-root /path/to/restored
```

The twelve registered VISION inputs are downloaded by the acquisition script. It checks the registered file name and byte count. The six flat recordings are also checked against their registered SHA-256:

```bash
python research/R0/scripts/download_sources.py
```

```bash
python scripts/download_data.py --data-root data/sources
python scripts/prepare_data.py --data-root data/sources
python scripts/prepare_templates.py
```

`download_data.py` acquires the official files. It resumes a partial download, skips a file that already matches the registered checksum, and stops when a download has the wrong size or digest. It does not read a local cache. `--dataset VideoACID` keeps the eight device archives. `scripts/recover_videoacid.py --archive-dir DIR` then checks each archive and the 232 recording checksums in `data/manifests/videoacid_members.csv`. Those recordings are not stored in this repository.

A directory of files that have already been checked against the manifest can be supplied separately:

```bash
python scripts/prepare_data.py --data-root data/sources --cache-root /path/to/verified-sources
```

Lines beginning with `staged` or `present` come from that cache. They are not counted as public downloads. A file whose checksum does not match the manifest is left in place and reported.

`prepare_data.py` copies the registered color range, crop, rotation, stored size, pixel format, and recording role from `research/R8B/results/canonical_input_manifest.csv`. It checks that every recording has those fields before canonicalization. The command only checks the files until you pass `--execute`:

```bash
python scripts/prepare_data.py --execute --data-root data/sources --output-root outputs/media
```

## Replay and reproduction

Numerical replay recomputes temporal-origin correlations, PCE, conditional scores, support decisions, and contrasts from the stored arrays. It recomputes the fixed-location projection from the native and grain-on fingerprints and the registered templates: 2560 defined scores, 128 unavailable empirical-donor scores, and 256 negative-control rows. On the genuine fixed-center pairs the median absolute error falls by 24.15 percent (5 of 8 pairs). On the genuine common-origin pairs the median absolute error rises by 20.46 percent. The template-subspace replay scores the same stored fingerprints and templates. It matches 864 primary fixed-denominator rows, 38880 wrong-schedule rows, 38880 phase-control rows, and 2592 empirical-availability rows. Among the 52 genuine fixed-center joint crossings, 39 are category T1 and 13 are T3. Among the 57 genuine common-origin joint crossings, 24 are T1, 31 are T3, and 2 are T5.

```bash
python scripts/verify_results.py
python scripts/make_overview.py
pytest
```

`verify_results.py` writes `outputs/verify_results.json`. It does not replace the reference tables.

End-to-end media reproduction encodes the canonical inputs and decodes each bitstream twice:

```bash
python scripts/run_experiments.py --check-config
python scripts/run_experiments.py --family temporal_origin --execute --output-root outputs/media
```

`--family temporal_origin --execute` requires the canonical JSON written by `prepare_data.py --execute`. That JSON carries the registered range mode into fingerprint extraction. Other families remain executable from the preserved modules under `research/` together with their manifests. Their large intermediate frame caches are not stored in Git. `scripts/reproduce_results.py` runs the numerical replay and prints the media commands. The commands above do not by themselves establish that every historical media workflow has been rerun.

Build the grain decoder on a machine with dav1d headers before a media run:

```bash
sh scripts/build_grain_library.sh
```

## Repository structure

```text
configs/          registered dataset, codec, and experiment values
src/decoder_grain_forensics/   workspace setup, media configuration, projection, and ablation
research/         preserved implementations, templates, fingerprints, reference tables
scripts/          download, preparation, replay, and figure generation
data/manifests/   source URLs and checksums
tests/            numerical convention tests
assets/figures/   overview figure
```

The directories inside `research/` keep the layout the implementations use to locate templates and reference tables. Public commands do not require editing those paths. Set `--output-root` or the environment variable `DGF_OUTPUT` for new media. `--output` remains an alias. `DGF_ROOT` overrides the repository root when the tree is relocated.

## Extending the implementation

The correlation, PCE, template score, projection, and subspace functions are importable after `decoder_grain_forensics.configure()`. A new experiment can call those functions on arrays it computes, write into a separate output directory, and leave `research/**/results` unchanged. The support threshold, control bank, encoder profile, and frame windows are registered values. Changing them creates a new experiment; it does not reproduce the tables in this repository.

## Citation

See `CITATION.cff`. This is a software citation. It is not a claim that a paper has been published.

## License

Project license: all rights reserved until the author selects a license. See `LICENSE`.

The vendored PRNU implementation in `research/R2A/third_party/prnu-python` is MIT and remains under that license. See `NOTICE`. FloreView recordings are not covered by the software license.
