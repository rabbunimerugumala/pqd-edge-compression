# Analysis scripts

Run from this folder. Every script imports `common.py`, which loads the signal generator, the data sets and the TFLite evaluation code directly from the main notebook (`nb.py`). The first run regenerates the data (cached in `PQD_paper/data/`). The released models are read from `../models/`.

| Script | Output | Paper |
|---|---|---|
| `eval_all.py` | `eval_all.csv`: every TFLite model on all 11 test sets (clean, 50–10 dB in 5 dB steps, 49.5–50.5 Hz at 30 dB) | Table 4, Fig. 6, Table S4 |
| `stats.py` | `stats.csv`, `ci95.csv`: paired differences over five seeds, 95% CI, d_z, two-sided paired t-test, Holm correction | Table S3 |
| `ablate.py` | `ablation.csv`: quantization ablations for both networks (FP16 and dynamic-range weights, calibration size 100–3000, per-tensor weights, and an operator-retention sweep) | Table 7, Table S8 |
| `retain.py` | `retention.csv`: operations of 1D-CCANet-3 kept in FP32 inside an otherwise INT8 model | Fig. 10b, Table S9 |
| `bnpre.py` | `bnpre_all.csv`: 1D-CCANet-3 with BN moved before the attention product (foldable) | Table 7, Fig. 10d |

`stats.py` needs only `eval_all.csv`; re-running it reproduces `stats.csv` and `ci95.csv` exactly.
