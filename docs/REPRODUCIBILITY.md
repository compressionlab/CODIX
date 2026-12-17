# Reproducibility protocol

This artifact corresponds to the final manuscript *Distance Models for Adaptive Lossless DNA Compression*, prepared for PCS 2027. The parameter configurations are fixed in `benchmark/configurations.py`. No new parameter search is required or invoked by the benchmark.

## Experiment scope

| Component | Input | Fixed parameter configuration | Round trips |
| --- | --- | --- | ---: |
| Main compression | 22 complete DNA records, ≥100 kb and <30 million original bases | Mixer-specific tuples below | 220 |
| Short-record analysis | 35 complete records, <100 kb | Initial tuple for all three distance orders, both mixers | 350 |
| Synthetic recurrence/disruption | Eight deterministic synthetic sequences | Initial tuple, conventional mixing | 48 profile/decoding runs |
| Annotated yeast | NC_001136.10, UCSC sacCer3 chrIV simpleRepeat | Initial tuple, conventional mixing | 6 profile/decoding runs |

The paper's preliminary screen involved 57 nucleotide records; this release retains the 35 short-record outcomes used in the header-cost analysis, plus the 22 final main-record outcomes, rather than duplicating the earlier main-record measurements. The primary comparison has 88 distance-augmented comparisons per mixer (176 total). Every encoding configuration is evaluated once. All compression gains include the actual archive header; decoding is checked byte-for-byte. The short-record and local experiments are deliberately not silently updated to the newer mixer-specific settings.

## Data acquisition and normalization

`benchmark/dataset.tsv` lists the 57 accession versions, normalized lengths, sequence categories and expected SHA-256 digests. It identifies exactly the complete records of the paper. NCBI ESummary determines original record length and EFetch retrieves every base (in chunks for large records); input is never cropped to meet the size threshold. FASTA headers and whitespace are removed, letters uppercased, and non-ACGT IUPAC symbols removed. The normalized bytes, length and digest must match the manifest before compression. The optional `--dataset-dir` supplies pre-existing normalized files, with the same length and digest checks. Losslessness refers to these normalized input bytes. The chromosome IV reference and annotations used for local evaluation are retrieved separately, with equality of NCBI/UCSC chromosome sequence and coordinate consistency verified before calculating labels.

## Main fixed model settings

The shared context configuration is `-cm 1:4:0.90 -cm 4:12:0.93 -cm 8:32:0.96 -tcm 4:12:0.90:1 -tcm 8:32:0.92:2`; the shared cache settings are `--hash-cache-mb 128 --hash-cache-ways 4`.

| Mixing | DM1 | DM2 | DM3 |
| --- | --- | --- | --- |
| Conventional | `64:0.01:0.98:0.95` | `256:0.01:0.95:0.95` | `64:0.01:0.8:0.95` |
| Neural | `256:0.1:0.995:0.8` | Not used | `1024:0.05:0.9:0.98` |

The tuple order is `(D, alpha, eta, gamma)`. Conventional mixing uses `-lr 0`. Neural mixing uses `-lr 0.03 --nn-mode bayes -hs 40 -hs2 0 --nn-features full --lr-mode constant`. In both cases CM contains no DM; CMDM1 adds DM1; CMDM1CR restricts DM1 to CR; CMDIS adds all selected distance orders; CMDISCR restricts the selected distance orders to CR. CR-only runs use `--dm-specialists 4`. Neural mode names use suffix `NN`. Short records use the initial tuple `256:0.1:0.95:0.9` for all three orders in both mixers, with the same CM/TCM and neural settings. Local profiles use that initial tuple with conventional mixing.

## Execution and outputs

Build with `make`; install the pinned Python dependencies into a virtual environment. `./Run.sh` runs both compression phases and the local analysis, then generates the full compression report. Individual components and offline reporting are documented in the README. A new run records binary hash, build flags (when available), CPU, RAM, platform, Python version, fixed options and script hashes in `provenance.json`. Timing uses monotonic wall-clock time, with GNU `time` recording peak RSS in MiB. The runner is sequential. It retains verified measurement checkpoints and valid encoded/decoded stages keyed by executable, normalized input digest, options and repetition, and reuses them on restart. A failed round trip is never reported as successful. Use a new work directory if binaries, settings or host environment change.

| File | Meaning |
| --- | --- |
| `work/conventional/AllResults.tsv`, `work/neural/AllResults.tsv` | Newly measured sizes, rates, times, RSS, archive/input hashes, commands and verification |
| `benchmark/reference/conventional.tsv`, `neural.tsv` | Archived final main results and original short-record results, labeled by phase |
| `benchmark/reference/Main_summary.tsv` | Final main results grouped by configuration |
| `benchmark/reference/Measurements.tsv` | Per-record matched/common gains and resource overheads for both phases |
| `work/report/Measurements.tsv`, `Main_summary.tsv`, `Summary.json` | Recomputed statistics |
| `work/report/Reference_check.tsv` | New vs archived compressed byte counts; stream hashes compared only when archived hashes exist |
| `work/report/Gains_matched.tsv`, `Gains_common_CM.tsv`, `Gains.pdf`, `Gains.png` | Main Figure 1 inputs and output |
| `work/local/PatternMetrics.tsv`, `Synthetic_windows.tsv`, `Anomaly_windows.tsv`, `Real_windows.tsv`, `Profiles/`, `Profiles.pdf` | New local analysis results |
| `work/synthetic-only/` | Offline local synthetic/disruption outputs |

The archived main result files are imported from the final conventional and neural result tables supplied by the experimenter (110 successful round trips each). Earlier conventional measurements with the neural parameter set are not included. Historical-result comparison fields and machine-specific paths have been removed. The input digests reside in the dataset manifest; the supplied main-result tables did not contain archive hashes. For the original short-record conventional results, archive sizes are recovered from the archived rates and input lengths by rounding to the nearest byte, and only relative resource overheads are available. Missing absolute timings/RSS or stream hashes are left blank rather than inferred. Short-record neural archive hashes and recorded times are preserved.

Matched gain = 100 × (1 − augmented bytes / matching context-only bytes). Common-CM gain uses conventional CM for the neural configurations. Aggregate gain uses sums of compressed bytes. Header-adjusted short-record savings subtract 29 bytes for DM1, or 87 bytes for the three-order combination; these are payload estimates, not actual smaller archive sizes. The main heatmap scales are ±0.5% and ±4%; color saturates, labels do not. In the first panel, labels 123 and 13 indicate the conventional and neural order combinations, respectively.

## Local characterization

The deterministic generator uses 6,000-base blocks, tuning seeds 41–43, held-out seeds 101–105, windows of 100 bases, and two initial adaptation windows excluded per block. Matched controls preserve word counts through the implanted motif length. Independent runs provide information profiles for CM, DM1, DM2, DM3, DIS and CMDIS. Positive differential scores denote predictive advantages, not exact savings in a compressed archive. Thresholds maximize F1 on tuning seeds, then are fixed for held-out evaluation. Disruptions are scored separately. AP and AUROC are threshold-independent. For yeast, positives overlap UCSC sacCer3 simpleRepeat intervals by at least 50%; negatives have no overlap; intermediate windows are excluded.

The original synthetic profile figure, reported metrics and the regenerated exact synthetic window tables are archived in `benchmark/reference/`. The underlying annotated-yeast raw windows were not supplied with the artifact. The complete real-data code and retrieval/coordinate checks are included; the published yeast metrics are retained explicitly as manuscript-reported values, not newly verified results.

## Interpretation and limitations

Both the archived final main comparison and the new-run report use the same fixed mixer-specific configurations for every sequence. Comparisons isolate distance-model contributions against their matching context-only baselines; direct comparison between mixers also changes the selected orders and tuples. The paper's parameters were fixed before the complete-record benchmark, but independent validation on unrelated records is outside the scope of this artifact. Absolute times/RSS can vary with platform and compiler; floating-point differences can also affect encoded sizes. Exact input digests are enforced, while archive-size and available archive-hash differences are reported, not concealed. See `VALIDATION.md` for checks actually performed during release packaging.
