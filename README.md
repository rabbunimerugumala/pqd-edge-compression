# Quantization versus pruning of compact 1D-CNNs for resource-constrained power quality disturbance classification under noise

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE) ![Python 3.13](https://img.shields.io/badge/Python-3.13-informational) ![TensorFlow 2.21](https://img.shields.io/badge/TensorFlow-2.21-orange) ![TFLite Micro](https://img.shields.io/badge/TFLite%20Micro-ESP--NN-green) ![ESP32-S3](https://img.shields.io/badge/Hardware-ESP32--S3-red)

Code, trained models, results and microcontroller measurements for the manuscript of the same title by **Rabbuni Merugumala** (Seshadri Rao Gudlavalleru Engineering College, India).

The study compares five compression routes on two compact 1D-CNNs (a plain 1D-CNN and 1D-CCANet-3) for 16 power quality disturbance classes:

- post-training quantization (PTQ)
- quantization-aware training (QAT)
- structured filter pruning (SP)
- unstructured magnitude pruning (UP)
- structured pruning combined with QAT (SP+QAT)

Every variant is evaluated as a deployable TensorFlow Lite model:
- from clean signals down to 10 dB and under grid-frequency deviation;
- over five training seeds, with paired statistics;
- under a second protocol trained down to 10 dB;
- measured on an ESP32-S3 microcontroller for all five seeds.

## Graphical abstract

![Graphical abstract](figures/Graphical_Abstract.png)

## Abstract

On-device classification in power quality monitors requires classifiers of a few tens of kilobytes, yet power quality disturbance (PQD) studies rarely compare compression methods, test compressed models under noise or measure them on a microcontroller. This paper compares post-training quantization (PTQ), quantization-aware training (QAT), structured and unstructured pruning, and pruning combined with QAT on a plain 1D-CNN (10,080 parameters) and the attention-based 1D-CCANet-3 (18,465 parameters), trained on 16 synthetic disturbance classes based on IEEE Std 1159 models and evaluated as TensorFlow Lite models from clean signals to 10 dB over five seeds. At similar storage, 8-bit quantization retained more accuracy than pruning, and the gap widened as the signal-to-noise ratio fell; QAT reduced the plain CNN from 43.1 to 17.8 KB for a loss of 0.68 points of clean macro-F1. Feature-based random forests matched the CNN on clean signals only at megabyte sizes and degraded faster below 20 dB. Retraining with noise down to 10 dB raised the plain CNN's macro-F1 at 10 dB from 28.8% to 75.1% without changing this ranking. On an ESP32-S3 microcontroller, the INT8 CNN ran in 7.6 ms instead of 120.3 ms with 15.3 instead of 52.5 KB of tensor memory, for all five seeds. PTQ reduced the macro-F1 of 1D-CCANet-3 from 95.97% to 42.50% because the batch normalization (BN) layer after the attention product cannot be folded and multiplies the activation rounding error by its gain; QAT restored 93.80%, and a foldable BN placement reduced the PTQ loss to 1.47 points.

**Keywords:** power quality disturbance; model compression; quantization-aware training; network pruning; microcontroller; convolutional neural network

## Repository structure

| Path | Contents |
|---|---|
| `PQD_compression_full_experiment.ipynb` | Main experiment (training noise 20–50 dB): signal generator, models, training, compression, TFLite conversion, evaluation, summary tables |
| `results/` | Outputs of the main experiment used in the paper: per-seed results, summaries, confusion matrices, per-class F1, run configuration and software versions |
| `models/` | All 100 trained models of the main experiment: `.keras` FP32 baselines and `.tflite` files for every variant and seed (42–46) |
| `extended_noise/` | Second protocol trained at 10–50 dB: notebook, results and models (Section 4.5, Fig. 9, Table S7) |
| `analysis/` | Re-evaluation on 11 test sets, paired tests with Holm correction and 95% CIs, quantization ablations, operator retention and BN-placement experiment, with their CSV outputs |
| `esp32s3/` | ESP-IDF project (TFLite Micro + ESP-NN) that produced Table 8 and Fig. 11, with the serial logs and CSV files of the seed-42 and five-seed runs |
| `figures/` | All figures of the paper (PNG and PDF), the scripts and data that generate them, and the captions |

## Where each result comes from

| Paper item | Source |
|---|---|
| Table 4 (macro-F1 of all variants), Fig. 6, Table S4 | `analysis/eval_all.csv` (from `analysis/eval_all.py`) |
| Table 5 (size and complexity), Fig. 7 | `results/summary_by_snr.csv`, `results/Table_main.csv` |
| Table S3 (paired differences, Holm) | `analysis/stats.csv`, `analysis/ci95.csv` (from `analysis/stats.py`) |
| Fig. 8, Tables S5–S6 (confusion, per-class F1) | `results/cm20_*.npz`, `results/perclass_f1_20dB.csv` |
| Fig. 9, Table S7 (extended noise) | `extended_noise/results/` |
| Table 7, Fig. 10 (PTQ diagnosis, BN placement) | `analysis/ablation.csv`, `analysis/retention.csv`, `analysis/bnpre_all.csv`, `figures/data/ccanet_*` |
| Table S8 (quantization ablations) | `analysis/ablation.csv` |
| Table 8, Fig. 11 (ESP32-S3) | `esp32s3/results_multiseed.csv`, `esp32s3/log_multiseed.txt`, `esp32s3/multiseed_summary.csv` |

## Dataset

The dataset is not stored. It is regenerated exactly from the generator in the notebook and the fixed seeds.

- **Classes:** 16 disturbance classes (10 single, 6 combined). The models and parameter ranges follow Machlev et al., *Electric Power Systems Research* 195 (2021) 107152, based on IEEE Std 1159-2019.
- **Signals:** 50 Hz, 3.2 kHz sampling, 640 samples (10 cycles), random initial phase. Amplitude is in per unit of the nominal peak voltage.
- **Training and validation:** 4,000 and 500 signals per class. Additive white Gaussian noise with SNR ~ U(20, 50) dB, or U(10, 50) dB in the extended protocol, plus 10% clean signals.
- **Test sets:** 300 signals per class at clean, 50–10 dB, and 49.5–50.5 Hz at 30 dB. The extended protocol adds 15 and 5 dB.
- **Seeds:** data seeds 2026 (train), 2027 (validation), 2028+ (test); model seeds 42–46.

## Reproducing the results

1. **Main experiment.** Run `PQD_compression_full_experiment.ipynb` on Kaggle (2 × T4 GPU, Internet on) or on a local GPU. A full run takes about 3–4 h. Outputs go to `PQD_paper/{results,figures,models}`.
2. **Extended-noise protocol.** Run `extended_noise/PQD_extended_noise_retraining.ipynb` the same way.
3. **Analysis.** From `analysis/`:
   ```
   python eval_all.py    # 11 test sets
   python stats.py       # paired tests and CIs
   python ablate.py      # quantization ablations
   python retain.py      # operator retention
   python bnpre.py       # BN-placement experiment
   ```
   These scripts load the generator and evaluation code directly from the notebook (`analysis/nb.py`), so they use exactly the same code as the experiment.
4. **Figures.** From the repository root, run the scripts in `figures/scripts/` (see `figures/README.md`).
5. **Microcontroller.** See `esp32s3/README.md`. Build with ESP-IDF 5.5. The project runs the released `.tflite` files and prints one result line per model.

**Software:** Python 3.13, TensorFlow 2.21, tf-keras 2.21, TensorFlow Model Optimization 0.8.1 (`results/environment.json`). On-device: ESP-IDF 5.5.6, esp-tflite-micro 1.4.3, ESP-NN 1.5.0.

**Note on reproducibility.** GPU training in TensorFlow is not bit-exact, so a new training run gives slightly different numbers per seed. The paper reports the means and standard deviations over five seeds, and all files in `results/` and `models/` are the exact run analysed in the paper. Re-evaluating the released `.tflite` files reproduces the reported test results exactly.

## Main results (macro-F1, mean of five seeds, main protocol)

| Model | Variant | Clean | 20 dB | TFLite size | ESP32-S3 latency |
|---|---|---|---|---|---|
| Plain 1D-CNN | FP32 | 99.06% | 91.24% | 43.05 KB | 120.33 ms |
| Plain 1D-CNN | QAT-INT8 | 98.38% | 90.40% | 17.82 KB | 7.64 ms |
| Plain 1D-CNN | SP-50+QAT | 94.32% | 85.48% | 9.36 KB | 3.84 ms |
| 1D-CCANet-3 | FP32 | 95.97% | 85.29% | 78.65 KB | 46.89 ms |
| 1D-CCANet-3 | PTQ-INT8 | 42.50% | 38.85% | 26.66 KB | 6.01 ms |
| 1D-CCANet-3 | QAT-INT8 | 93.80% | 84.20% | 26.96 KB | 5.92 ms |

PTQ fails for 1D-CCANet-3 because the batch normalization layer that follows the attention product cannot be folded into a convolution. Its per-channel gain (up to 53) multiplies the INT8 rounding error of the product. The paper analyses this in Section 4.6.

## Figures

Full captions are in [`figures/README.md`](figures/README.md); vector PDFs are in `figures/`.

**Fig. 1. Overview of the study**

![Fig. 1](figures/Fig01_overview.png)

**Fig. 2. The 16 disturbance classes, clean and at 20 dB**

![Fig. 2](figures/Fig02_waveforms.png)

**Fig. 3. Noise levels in time and frequency, and the SNR protocols**

![Fig. 3](figures/Fig03_noise.png)

**Fig. 4. Both networks drawn with their real activations; the non-foldable BN in 1D-CCANet-3**

![Fig. 4](figures/Fig04_architectures.png)

**Fig. 5. Quantization and pruning on the real weights, and stored size**

![Fig. 5](figures/Fig05_compression.png)

**Fig. 6. Macro-F1 against test SNR (training 20–50 dB)**

![Fig. 6](figures/Fig06_f1_vs_snr.png)

**Fig. 7. Macro-F1 against file size, Pareto front and measured ESP32-S3 latency**

![Fig. 7](figures/Fig07_size_vs_f1.png)

**Fig. 8. Confusion matrices at 20 dB (five seeds)**

![Fig. 8](figures/Fig08_confusion.png)

**Fig. 9. Effect of training down to 10 dB**

![Fig. 9](figures/Fig09_extended_noise.png)

**Fig. 10. Why PTQ fails for 1D-CCANet-3**

![Fig. 10](figures/Fig10_ptq_diagnosis.png)

**Fig. 11. On-device measurement on the ESP32-S3 (five seeds)**

![Fig. 11](figures/Fig11_esp32s3.png)

## Citation

If you use this code, please cite the paper (the full reference will be added after publication) and the generator of Machlev et al. (2021). Citation metadata is in `CITATION.cff`.

## License

Code: MIT License (see `LICENSE`).

## Contact

Rabbuni Merugumala, Department of Electrical and Electronics Engineering, Seshadri Rao Gudlavalleru Engineering College, Gudlavalleru, India. rabbuni144@gmail.com · ORCID [0009-0003-5671-7457](https://orcid.org/0009-0003-5671-7457)
