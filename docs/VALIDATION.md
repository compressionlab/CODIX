# Release validation

This file records the checks performed during final packaging, not claims of a new complete biological benchmark.

## Performed

- Compiled the CODIX 1.1.0 C implementation (GPL-3.0-or-later) with GCC 14.2.0, `-O3 -std=c11 -Wall -Wextra -pedantic -DNDEBUG`, `-lm -pthread`. The codec source and archive format are unchanged from the previous CODIX release; the new settings are explicitly supplied by the launcher and benchmark.
- Executed `make test`: all 10 final main configurations and 10 initial short-record configurations passed the offline round-trip checks (two context-only runs reused their identical verified checkpoints), plus checkpoint reuse and local profile generation.
- Imported exactly 110 final conventional and 110 final neural measurements. All 220 supplied records are marked PASS, match the reference sequence lengths, and their recorded command-line parameters match `benchmark/configurations.py`. The original short-record result tables contain 350 successful measurements, including reconstructed baseline byte counts for the conventional data.
- Executed `python benchmark/report.py` and `python tests/check_reference.py`. The maximum absolute discrepancies between recalculated and archived manuscript heatmap matrices are 4.96e-9 and 4.81e-9 percentage points, respectively (rounding). The regenerated Figure 1 PNG is byte-identical to the manuscript figure. Verified the 57/88 and 45/88 positive comparisons, 20/22 and 15/22 positive records, 21/22 union-positive records, savings of 121,013 and 58,536 bytes, and short-record net/header-adjusted counts.
- Executed `python benchmark/run.py synthetic` on all eight seeds. The regenerated synthetic and anomaly window tables and exact metric table are byte-identical to the archived versions. Held-out recurrence: AP 0.7400849, AUROC 0.7215386, F1 0.6679278, IoU 0.5014201 (4,000 windows). Disruptions: AP 0.3738915, AUROC 0.6794203, F1 0.4072398, IoU 0.2556818.
- The fixed-configuration launcher passed two independent round trips (neural CMDIS and conventional CMDISCR). The offline integration test passed both benchmark phases, both mixers, provenance, verified local input, and checkpoint restart. The 570 archived commands passed the phase-specific configuration checks. Both regenerated figure PDFs render pixel-identically to the archived paper figures at 120 dpi.
- Report/profile environment: Python 3.13.5, NumPy 2.3.5, Matplotlib 3.10.8, pandas 2.2.3.
