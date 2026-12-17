# CODIX

**Adaptive distance models for lossless DNA compression and local sequence characterization.**

CODIX combines finite-context models (CM), substitution-tolerant context models (TCM), and adaptive recurrence-distance models (DM1–DM3). It supports conventional and neural probability mixing, causal local information profiles, and lossless range coding.

## Build and use

Requirements: Linux, a C11 compiler, GNU Make, libm and pthreads. The fixed-configuration launcher requires Python 3.11 or later; the benchmark also needs GNU `time` and the Python packages in `requirements.txt`. For example, on Debian/Ubuntu:

```bash
sudo apt install build-essential python3-venv time
make
./CODIX --help
```

Compress using the paper's neural CMDIS configuration (DM1 + DM3), or choose its conventional CMDIS configuration (DM1 + DM2 + DM3):

```bash
./codix-paper sequence.seq -o sequence.cd
./CODIX -d -o reconstructed.seq sequence.cd
cmp sequence.seq reconstructed.seq

./codix-paper sequence.seq --mixing conventional -o conventional.cd
```

The `codix-paper` launcher selects fixed configurations; it does not search for parameters. `--configuration` accepts `CM`, `CMDM1`, `CMDM1CR`, `CMDIS`, or `CMDISCR`; `--mixing` accepts `conventional` or `neural` (default). The `CM` setting is the appropriate context-only baseline; the neural suffix `NN` is implicit when selecting neural mixing. The launcher defaults to the main paper settings even for small files; use `--phase short` to explicitly reproduce the separate short-record settings.

The native codec `./CODIX` is also directly usable with arbitrary explicit model flags. Its inherited numeric levels (`./CODIX --show-levels`) are general-purpose presets, **not** the configurations used for the main paper results. The codec preserves input bytes. The scientific benchmark operates on normalized, uppercase ACGT streams, not raw FASTA files.

### Fixed main-experiment configurations

Both mixing schemes use the same five context predictors:

```bash
CM=(-cm 1:4:0.90 -cm 4:12:0.93 -cm 8:32:0.96 -tcm 4:12:0.90:1 -tcm 8:32:0.92:2)
CACHE=(--hash-cache-mb 128 --hash-cache-ways 4)

./CODIX -lr 0 "${CACHE[@]}" "${CM[@]}" \
    -dm1 64:0.01:0.98:0.95 -dm2 256:0.01:0.95:0.95 -dm3 64:0.01:0.8:0.95 \
    -o conventional.cd sequence.seq

./CODIX -lr 0.03 --nn-mode bayes -hs 40 -hs2 0 --nn-features full --lr-mode constant \
    "${CACHE[@]}" "${CM[@]}" \
    -dm1 256:0.1:0.995:0.8 -dm3 1024:0.05:0.9:0.98 \
    -o neural.cd sequence.seq
```

| Model | Conventional `(D, alpha, eta, gamma)` | Neural `(D, alpha, eta, gamma)` |
| --- | --- | --- |
| DM1 | `64:0.01:0.98:0.95` | `256:0.1:0.995:0.8` |
| DM2 | `256:0.01:0.95:0.95` | — |
| DM3 | `64:0.01:0.8:0.95` | `1024:0.05:0.9:0.98` |

| Configuration | Conventional | Neural |
| --- | --- | --- |
| CM / CMNN | CM + TCM | CM + TCM |
| CMDM1 / CMDM1NN | CM + TCM + DM1 | CM + TCM + DM1 |
| CMDM1CR / CMDM1CRNN | Same, CR only | Same, CR only |
| CMDIS / CMDISNN | CM + TCM + DM1 + DM2 + DM3 | CM + TCM + DM1 + DM3 |
| CMDISCR / CMDISCRNN | Same, CR only | Same, CR only |

CM syntax: `-cm C:D:G[:I]`; TCM: `-tcm C:D:G:S[:I]`; DM: `-dm1 D:A:M:G` (also `-dm2`, `-dm3`). C is context order; D is the context smoothing denominator or distance histogram limit; G is outer forgetting; S is the number of tolerated substitutions; I is orientation (0 regular, 1 both, 2 reverse-complement only); A is EWMA adaptation and M internal forgetting. `--dm-specialists 4` restricts the distance models to conditional recurrence (CR); the default uses all three specialists. `-lr 0` disables neural mixing, retaining conventional adaptive importance mixing. The shared cache budget is not a total-process RAM limit.

### Local characterization

Generate a causal information profile using the original three-order conventional configuration retained for the paper's separate local analysis:

```bash
./codix-paper sequence.seq --mixing conventional --phase short \
    --profile profile.tsv --profile-window 100 -o profiled.cd
```

The local analysis uses the fixed initial tuple `256:0.1:0.95:0.9` for each of DM1, DM2 and DM3. Profile coordinates are zero-based, half-open. `ALL` is the predictive information in bits/base for each window. Differential profiles use independent CM, DIS and CMDIS runs, not family rows from the same mixed run. The scientific procedure is implemented in `benchmark/patterns.py`.

## Reproduce the paper

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
make

# Recalculate the article's compression statistics and Figure 1 offline.
python benchmark/report.py
python tests/check_reference.py

# Re-execute the reported compression and local-characterization benchmarks.
./Run.sh
```

The main benchmark evaluates **22 complete DNA sequences (167,908,646 normalized bases)**, with 220 compression/decompression round trips and 176 comparisons against matched baselines. The separate short-record analysis evaluates the 35 records below 100 kb using the initial fixed tuples. All 57 distinct sequences are covered; the 350 additional round trips reproduce the reported short-record analysis. The initial parameter settings for the 22 longer records are not rerun or archived here because their individual results are not reported in the final paper. Local characterization reproduces synthetic recurrence/disruption tests and the yeast chromosome IV annotation analysis. No parameter-search scripts, unrelated benchmarks, or old main-experiment result tables are included.

Run individual components:

```bash
# Download and verify the versioned reference sequences.
python benchmark/run.py download

# Main compression benchmark (both mixers), then its report.
python benchmark/run.py compression --subset main
python benchmark/report.py --work work --subset main

# Short-record side-information analysis, then complete compression report.
python benchmark/run.py compression --subset short
python benchmark/report.py --work work

# Regenerate synthetic recurrence/disruption scores and Figure 2 offline.
python benchmark/run.py synthetic

# Include the annotated yeast chromosome IV analysis (downloads required).
python benchmark/run.py profiles
```

To reuse existing normalized reference files, add `--dataset-dir /path/to/sequence/files` to `run.py compression` (filenames must match `benchmark/dataset.tsv`). Lengths and SHA-256 hashes are verified. No sequence is truncated. `--mixing conventional` or `--mixing neural` selects one mixer; a report requires both. `--work PATH` selects a new output directory. Verified checkpoints are reused when an interrupted run is restarted with the same settings. Set `NCBI_EMAIL` and optionally `NCBI_API_KEY` for NCBI access. The biological references are downloaded rather than redistributed.

See [the reproducibility protocol](docs/REPRODUCIBILITY.md) and [validation record](docs/VALIDATION.md) for precise outputs, provenance and limitations.

## Main results

| Metric | Conventional | Neural |
| --- | ---: | ---: |
| Positive comparisons against matched baseline | 57/88 | 45/88 |
| Sequences improved by at least one configuration | 20/22 | 15/22 |
| Nematode chromosomes improved by CMDIS | 10/10 | 10/10 |
| Aggregate CMDIS gain | +0.310% | +0.153% |
| CMDIS compressed bytes | 38,941,265 | 38,160,702 |
| Context-only compressed bytes | 39,062,278 | 38,219,238 |

Overall, 21/22 sequences benefit from at least one distance-augmented configuration. CMDISNN produces the lowest aggregate compressed size, saving 2.308% relative to conventional CM. Gains relative to CM and CMNN should not be conflated, since the baselines differ.

![Paper Figure 1: matched-baseline and common-CM gains](benchmark/reference/Gains.png)

The archived measurements reproduce both panels offline. Local characterization achieves AP 0.740 and AUROC 0.722 on held-out synthetic recurrence windows; AP 0.374 and AUROC 0.679 for synthetic disruptions; and the manuscript reports AUROC 0.694 for annotated yeast repeats.

## Repository layout

```text
src/CODIX.c                 Complete C codec
codix-paper                 Fixed-configuration launcher
benchmark/configurations.py Fixed experimental parameters
benchmark/dataset.tsv        Reference accessions, lengths and SHA-256 hashes
benchmark/run.py             Dataset acquisition and experiment entry point
benchmark/experiments.py     Encoding, decoding, profiles and checkpoints
benchmark/report.py          Numerical analysis and Figure 1
benchmark/patterns.py        Local recurrence/disruption/repeat analysis
benchmark/profile_figure.py  Figure 2
benchmark/reference/         Paper-specific measurements, metrics and figures
docs/                        Reproducibility and validation documentation
tests/                       Offline functional and reference checks
.github/workflows/           Continuous integration
```

## Citation

Cite the accompanying manuscript, *Distance Models for Adaptive Lossless DNA Compression*, (Publication details are pending). See `CITATION.cff` for software citation metadata.


## License

GNU GPL-3.0-or-later.
