# Extended-noise protocol (training at 10–50 dB)

Identical to the main experiment except that training and validation SNR are drawn from U(10, 50) dB (plus 10% clean signals), and the models are also tested at 15 and 5 dB. Data and model seeds are the same as in the main protocol.

- `PQD_extended_noise_retraining.ipynb`: the notebook (run on Kaggle, 2 × T4).
- `results/`: per-seed results, summaries (`summary_by_snr.csv`, `Table_main.csv`), confusion matrices and per-class F1.
- `models/`: the trained models of this protocol.

Used in Section 4.5, Fig. 9 and Table S7 of the paper.
