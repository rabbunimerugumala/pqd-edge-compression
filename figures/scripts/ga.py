"""Graphical abstract (13 cm x 5 cm at 600 dpi), drawn from the experiment data. Run from the repository root."""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import *
import gen, matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from PIL import Image
EVAL = pd.read_csv("analysis/eval_all.csv"); EXT = pd.read_csv("extended_noise/results/summary_by_snr.csv")
BP = pd.read_csv("analysis/bnpre_all.csv"); A = np.load("figures/data/activations_C10_20dB_s42.npz")
fig = plt.figure(figsize=(130*MM, 50*MM))
H = 0.965
def head(x, n, t): fig.text(x, H, f"{n}", fontsize=7, fontweight="bold", color="white", va="top", ha="center",
                            bbox=dict(boxstyle="circle,pad=0.18", fc="#0072B2", ec="none")); fig.text(x+0.018, H, t, fontsize=6.8, fontweight="bold", va="top")
def arrow(x0, x1, y=0.55): fig.patches.append(FancyArrowPatch((x0, y), (x1, y), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=7, lw=1.0, color="#9a9a9a"))
# 1 data and models
head(0.012, 1, "Noisy PQD signals")
ax = fig.add_axes([0.005, 0.40, 0.205, 0.43]); ax.plot(gen.t*1e3, A["cnn_xn"], color="#f0a070", lw=0.5); ax.plot(gen.t*1e3, A["cnn_x"], color=INK, lw=0.55); ax.axis("off")
fig.text(0.012, 0.33, "16 IEEE 1159 classes\nclean to 5 dB, 5 seeds\nplain 1D-CNN, 1D-CCANet-3", fontsize=5.6, va="top", color="#333", linespacing=1.25)
# 2 quantization vs pruning under noise
head(0.245, 2, "QAT beats pruning")
ax = fig.add_axes([0.29, 0.25, 0.19, 0.56])
order = ["clean", "40dB", "30dB", "20dB", "15dB", "10dB"]
for v, col, lab in [("fp32", "#222222", "FP32 43 KB"), ("qat_int8", "#0072B2", "QAT 18 KB"), ("sp50", "#D55E00", "SP-50 15 KB")]:
    m = EVAL[(EVAL.arch == "cnn") & (EVAL.variant == v)].groupby("snr").macro_f1.mean().loc[order]*100
    ax.plot(range(6), m, color=col, lw=1.0, marker="o", ms=1.6, label=lab)
e = EXT[(EXT.arch == "cnn") & (EXT.variant == "qat_int8")].set_index("snr").macro_f1_mean.loc[order]*100
ax.plot(range(6), e, color="#0072B2", lw=0.9, ls=":", label="QAT, trained to 10 dB")
ax.set_xticks(range(6)); ax.set_xticklabels(["cl.", "40", "30", "20", "15", "10"], fontsize=5.2); ax.set_xlabel("SNR (dB)", fontsize=5.4, labelpad=0.5)
ax.set_ylim(0, 102); ax.set_yticks([0, 50, 100]); ax.tick_params(labelsize=5.2, length=1.5, pad=1); ax.set_ylabel("Macro-F1 (%)", fontsize=5.4, labelpad=0.5)
ax.legend(fontsize=4.7, loc="lower left", handlelength=1.4, borderaxespad=0.1, labelspacing=0.25)
# 3 why PTQ fails
head(0.51, 3, "Why PTQ fails")
ax = fig.add_axes([0.585, 0.25, 0.125, 0.46])
f = lambda v: EVAL[(EVAL.arch == "ccanet") & (EVAL.variant == v) & (EVAL.snr == "clean")].macro_f1.mean()*100
vals = [f("fp32"), f("ptq_int8"), f("qat_int8"), BP[BP.variant == "ptq_int8"].f1_clean.mean()*100]
labs = ["FP32", "PTQ", "QAT", "PTQ, BN\nfoldable"]; cols = ["#222222", "#D55E00", "#0072B2", "#009E73"]
ax.barh(range(4)[::-1], vals, color=cols, height=0.62)
for i, v in enumerate(vals): ax.text(v + 2, 3 - i, f"{v:.0f}", va="center", fontsize=5.2)
ax.set_yticks(range(4)[::-1]); ax.set_yticklabels(labs, fontsize=5.0, linespacing=0.9); ax.set_xlim(0, 118); ax.set_xticks([0, 50, 100])
ax.tick_params(labelsize=5.0, length=1.5, pad=1); ax.set_xlabel("1D-CCANet-3, clean F1 (%)", fontsize=5.2, labelpad=0.5)
fig.text(0.512, 0.875, "BN after attention cannot be folded:\nrounding error × BN gain (up to 53)", fontsize=5.0, va="top", color="#a3470e", linespacing=1.2)
# 4 microcontroller
head(0.765, 4, "Measured on ESP32-S3")
ax = fig.add_axes([0.755, 0.42, 0.24, 0.42]); ax.imshow(Image.open("figures/data/esp32s3_board_photo.jpg")); ax.axis("off")
fig.text(0.765, 0.36, "INT8 7.6 ms vs FP32 120.3 ms", fontsize=6.0, fontweight="bold", color="#0072B2", va="top")
fig.text(0.765, 0.25, "15.8× faster · 15 KB RAM\nsame for all 5 seeds", fontsize=5.4, va="top", color="#333", linespacing=1.25)
arrow(0.205, 0.235); arrow(0.483, 0.508); arrow(0.722, 0.752)
fig.text(0.5, 0.015, "8-bit QAT keeps accuracy at 41% of the size, pruning loses robustness in noise, and post-attention BN must be foldable for PTQ.",
         ha="center", fontsize=5.3, style="italic", color="#333")
out = "figures/Graphical_Abstract"
fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=600); fig.savefig(out + ".tif", dpi=600, pil_kwargs={"compression": "tiff_lzw"})  # TIFF for journal upload (git-ignored)
print(Image.open(out + ".png").size, [round(x, 2) for x in vals])
