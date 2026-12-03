# Figures

All figures of the paper, as PNG (600 dpi) and vector PDF, with the scripts and data that produce them.

Regenerate everything from the repository root:

```
python figures/scripts/figs_data.py      # Figs 2, 3, 6–11
python figures/scripts/figs_visual.py    # Figs 1, 4, 5
python figures/scripts/ga.py             # graphical abstract
```

`extract.py`, `diag.py` and `diag2.py` recompute the model-internal data in `figures/data/` (activations, weights, PTQ errors, BN gains) from the released models. Re-running the figure scripts reproduces the committed PNG files pixel for pixel.

| Figure | File | Script → function |
|---|---|---|
| 1 | `Fig01_overview` | `figs_visual.py → fig1` |
| 2 | `Fig02_waveforms` | `figs_data.py → fig2` |
| 3 | `Fig03_noise` | `figs_data.py → fig3` |
| 4 | `Fig04_architectures` | `figs_visual.py → fig4` |
| 5 | `Fig05_compression` | `figs_visual.py → fig5` |
| 6 | `Fig06_f1_vs_snr` | `figs_data.py → fig6` |
| 7 | `Fig07_size_vs_f1` | `figs_data.py → fig9` |
| 8 | `Fig08_confusion` | `figs_data.py → fig8` |
| 9 | `Fig09_extended_noise` | `figs_data.py → fig7` |
| 10 | `Fig10_ptq_diagnosis` | `figs_data.py → fig10` |
| 11 | `Fig11_esp32s3` | `figs_data.py → fig11` |

## Captions

**Fig. 1.** Overview of the study. (1) Sixteen synthetic disturbance classes generated from IEEE 1159-based models, with additive white Gaussian noise and frequency deviation; (2) the two compact networks, shown here with the feature maps of the trained plain 1D-CNN (seed 42) for one test signal; (3) the compression routes, shown on the real Conv2 weights of the plain 1D-CNN in FP32, as INT8 codes, after 50% structured pruning and after 75% unstructured pruning; (4) deployment of the TFLite files on the ESP32-S3 board used in this work, with the measured median latency of three plain 1D-CNN variants; (5) evaluation, illustrated by the measured macro-F1 against SNR and against file size. All panels are drawn from the experiment data.

**Fig. 2.** One generated example of each class (C0–C15) over the 200 ms window, without noise (black) and with 20 dB additive white Gaussian noise (light blue). Amplitudes in per unit (p.u.) of the nominal peak voltage.

**Fig. 3.** Noise conditions. (a) The C10 example of Fig. 2 at the tested SNRs; (b) Hann-windowed amplitude spectra of the same signal, clean and at 20 and 10 dB, with the fundamental and odd harmonics marked; (c) training SNR ranges of the main protocol (20–50 dB) and of the extended protocol (10–50 dB), each with 10% clean signals, and the fixed test conditions of each protocol.

**Fig. 4.** Architectures of (a) the plain 1D-CNN and (b) 1D-CCANet-3, drawn with the activations of the trained seed-42 FP32 models for one C10 (sag with harmonics) test signal at 20 dB. Each heat map shows channels (vertical) against time (horizontal) and is scaled to its own maximum; labels give kernel size, number of filters and output shape. In (a) every BN folds into the preceding convolution (Eq. (6)). In (b) the BN after the attention product f·a stays a separate per-channel scaling whose gains g_c (orange bars, maximum 53.3 for this seed) multiply the INT8 rounding error of the product (Eq. (12)). Both models assign this signal to C10.

**Fig. 5.** Compression mechanisms shown on the trained seed-42 plain 1D-CNN. (a) Symmetric per-filter INT8 weights of Conv2 (QAT model): every weight is r = S·q with Z = 0; three filters with the smallest, median and largest scale are shown. (b) Asymmetric per-tensor INT8 representation of the input signal (PTQ model, S = 0.0166 p.u., Z = 2), 4 ms zoom. (c) L1 norms of all filters of the FP32 model sorted per layer and the filters kept at 50% and 75% structured pruning; this ranking is the first step of the iterative procedure, which re-ranks after each fine-tuning step. (d) Magnitudes of the 2,560 Conv2 weights before and after 75% unstructured pruning (zeros in cream). (e) TFLite file size and gzip size of selected variants (mean of five seeds): unstructured sparsity reduces only the compressed size.

**Fig. 6.** Macro-F1 against test SNR for (a) the plain 1D-CNN and (b) 1D-CCANet-3 trained on 20–50 dB (main protocol). Lines: mean of five seeds; bands: ± one standard deviation; grey area: training SNR range. Solid and dashed lines distinguish the two settings of each compression family.

**Fig. 7.** Macro-F1 at 20 dB against TFLite file size for (a) the plain 1D-CNN and (b) 1D-CCANet-3 (mean ± standard deviation, five seeds). Dashed line: Pareto front of the stored sizes. Where a variant was measured on the ESP32-S3, its median ESP32-S3 latency is printed below its name (seed 42; the five seeds differed by at most 13 µs). UP variants have the FP32 file size because they are stored dense.

**Fig. 8.** Confusion matrices at 20 dB, summed over five seeds (1,440 signals per class) and normalised by row (%); entries below 5% are not printed and the colour scale is common to all panels: (a)–(c) plain 1D-CNN FP32, QAT-INT8 and SP-50; (d)–(f) 1D-CCANet-3 FP32, PTQ-INT8 and QAT-INT8. Class codes as in Fig. 2.

**Fig. 9.** Effect of extending the training SNR range from 20–50 dB to 10–50 dB. (a), (b) Macro-F1 against test SNR for four variants of each network: dotted lines, main protocol; solid lines, extended protocol (mean ± standard deviation, five seeds); orange area, SNRs added to training. (c) Change in mean macro-F1 (extended minus main, percentage points) for all variants at the seven test conditions common to both protocols; f-dev: 49.5–50.5 Hz at 30 dB.

**Fig. 10.** Diagnosis of PTQ in 1D-CCANet-3. (a) Quantization error ρ_l of Eq. (17) for each operation, evaluated on 320 clean test signals: grey bars, each operation recomputed in FP32 from its own dequantized INT8 inputs (mean of five seeds, whiskers: range); dots, the same for seed 42; orange bars, error accumulated through the complete INT8 network for seed 42. Dotted line: rounding alone (1/√12). (b) Clean macro-F1 with selected operations kept in FP32 (dot: mean; ticks: individual seeds). (c) Maximum BN gain g_c of each seed against its PTQ macro-F1. (d) Clean macro-F1 of FP32 and PTQ models per seed with BN after the attention product (original) and directly after the third convolution (foldable).

**Fig. 11.** On-device measurement. (a) The ESP32-S3-N16R8 board used (photograph by the author). (b) Median latency of 100 interpreter calls, averaged over the TFLite models of the five seeds, with the speed-up relative to the FP32 model of the same network; hatched bars run FP32 kernels. (c) Model size in flash and tensor arena used in SRAM, with the mean percentage of the 160 test signals (20 dB) on which device and host predictions agreed (five seeds).
