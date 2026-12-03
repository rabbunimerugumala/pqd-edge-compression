"""Illustrative figures drawn from real model internals (Figs 1, 4, 5). Run from the repository root: python figures/scripts/<script>.py"""
import sys, json, numpy as np, pandas as pd
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import *
import gen
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from PIL import Image

A = np.load("figures/data/activations_C10_20dB_s42.npz")
W = np.load("figures/data/cnn_s42_weights.npz")
AQ = json.load(open("figures/data/cnn_ptq_s42_act_quant.json"))
S_MAIN = pd.read_csv("results/summary_by_snr.csv")
EVAL = pd.read_csv("analysis/eval_all.csv")
ESP = pd.read_csv("esp32s3/results_espnn.csv").set_index("name")
ACT = "viridis"

def arrow(fig, p0, p1, color="#9a9a9a", lw=0.8):
    fig.patches.append(FancyArrowPatch(p0, p1, transform=fig.transFigure, arrowstyle="-|>", mutation_scale=7, lw=lw, color=color))

def heat(ax, M, cmap=ACT, vmax=None):
    """M: (length, channels) feature map -> channels on y, time on x."""
    ax.imshow(M.T, aspect="auto", cmap=cmap, vmin=0, vmax=vmax if vmax else max(M.max(), 1e-6), interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(True); s.set_linewidth(0.4); s.set_color("#666")

# ------------------------------------------------------------------ Fig 4 architectures with real activations
def fig4():
    fig = plt.figure(figsize=(DOUBLE, 100*MM))
    def row(y0, items, title, letter):
        fig.text(0.005, y0 + 0.40, f"({letter})", fontsize=8, fontweight="bold", va="bottom")
        fig.text(0.04, y0 + 0.40, title, fontsize=7.5, va="bottom")
        axes = []
        for (x, w, h, kind, data, top, bottom, col) in items:
            h = h*1.15; ax = fig.add_axes([x, y0 + 0.20 - h/2, w, h]); axes.append(ax)
            if kind == "wave":
                ax.plot(data, color=INK, lw=0.45); ax.axis("off"); ax.set_xlim(0, len(data))
            elif kind == "heat":
                heat(ax, data)
            elif kind == "vec":
                ax.imshow(data[:, None].T if data.ndim == 1 else data, aspect="auto", cmap=col or ACT, interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([])
                for s in ax.spines.values(): s.set_visible(True); s.set_linewidth(0.4); s.set_color("#666")
            elif kind == "bars":
                vals, hl = data
                cols = [("#D55E00" if i == hl else "#bdbdbd") for i in range(len(vals))] if col is None else col
                ax.bar(range(len(vals)), vals, color=cols, width=0.8); ax.set_xticks([]); ax.set_yticks([])
                for s in ["left", "top", "right"]: ax.spines[s].set_visible(False)
                ax.spines["bottom"].set_linewidth(0.4)
            fig.text(x + w/2, y0 + 0.20 + h/2 + 0.012, top, ha="center", va="bottom", fontsize=6, fontweight="bold")
            fig.text(x + w/2, y0 + 0.20 - h/2 - 0.012, bottom, ha="center", va="top", fontsize=5.6, color="#444", linespacing=1.15)
        for a, b in zip(axes[:-1], axes[1:]):
            pa = a.get_position(); pb = b.get_position()
            arrow(fig, (pa.x1 + 0.004, y0 + 0.20), (pb.x0 - 0.004, y0 + 0.20))
        return axes
    xn = A["cnn_xn"]
    pc = A["cnn_prob"]; pa_ = A["cca_prob"]
    # (a) plain CNN
    items = [(0.02, 0.105, 0.13, "wave", xn, "Input", "640 × 1\nC10, 20 dB", None),
             (0.155, 0.17, 0.085, "heat", A["cnn_c1"], "Conv1", "kernel 7, 16 filters\nBN folded · ReLU\n640 × 16 → pool/4", None),
             (0.36, 0.105, 0.12, "heat", A["cnn_c2"], "Conv2", "kernel 5, 32 filters\nBN folded · ReLU\n160 × 32 → pool/4", None),
             (0.5, 0.06, 0.18, "heat", A["cnn_c3"], "Conv3", "kernel 3, 64 filters\nBN folded · ReLU\n40 × 64", None),
             (0.6, 0.012, 0.18, "vec", A["cnn_gap"][:, None], "GAP", "64", None),
             (0.66, 0.16, 0.13, "bars", (pc, int(pc.argmax())), "Dense + softmax", f"16 classes\nP(C10) = {pc[10]:.2f}", None)]
    row(0.49, items, f"Plain 1D-CNN — 10,080 parameters, 728,064 MACs; every BN folds into the preceding convolution", "a")
    # (b) CCANet
    g = np.abs(A["cca_gain"])
    items = [(0.02, 0.09, 0.13, "wave", xn, "Input", "640 × 1", None),
             (0.135, 0.12, 0.05, "heat", A["cca_c1"], "Conv1", "k 5, 6 f · ReLU\n636 × 6 → pool/3", None),
             (0.29, 0.085, 0.10, "heat", A["cca_c2"], "Conv2", "k 5, 16 f · ReLU\n208 × 16 → pool/3", None),
             (0.41, 0.05, 0.10, "heat", np.abs(A["cca_c3"]), "Conv3 (f)", "k 5, 16 f\n65 × 16", None),
             (0.50, 0.012, 0.10, "vec", A["cca_att"][:, None], "ECA a", "1 × 16\nσ(conv(GAP f))", "Greens"),
             (0.56, 0.05, 0.10, "heat", np.abs(A["cca_mul"]), "f · a", "65 × 16", None),
             (0.655, 0.07, 0.10, "bars", (g, -1), "BN gain $g_c$", f"16 values, max {g.max():.1f}\nnot foldable", ["#D55E00"]*16),
             (0.77, 0.05, 0.10, "heat", A["cca_bnout"], "BN + ReLU", "65 × 16\n→ flatten 1040", None),
             (0.865, 0.12, 0.13, "bars", (pa_, int(pa_.argmax())), "Dense + softmax", f"16 classes\nP(C10) = {pa_[10]:.2f}", None)]
    ax = row(0.0, items, "1D-CCANet-3 — 18,465 parameters, 218,808 MACs; BN follows the attention product and stays a separate scale", "b")
    gx = ax[6].get_position()
    fig.text(gx.x0 + gx.width/2, gx.y1 + 0.05, "INT8 rounding error of f · a\nis multiplied by $g_c$", ha="center", fontsize=5.8, color="#D55E00")
    # colour key
    cax = fig.add_axes([0.83, 0.905, 0.12, 0.012]); cb = plt.colorbar(plt.cm.ScalarMappable(cmap=ACT), cax=cax, orientation="horizontal")
    cb.set_ticks([0, 1]); cb.set_ticklabels(["0", "max"]); cb.ax.tick_params(labelsize=5.5, length=1.5); cb.outline.set_visible(False)
    fig.text(0.89, 0.925, "activation (per layer)", ha="center", fontsize=5.8)
    save(fig, "Fig04_architectures")

# ------------------------------------------------------------------ Fig 5 compression on real weights
def fig5():
    fig = plt.figure(figsize=(DOUBLE, 104*MM))
    gs = fig.add_gridspec(2, 6, height_ratios=[1, 1], hspace=0.7, wspace=2.2)
    # (a) per-channel symmetric weight quantization (QAT model, conv2)
    ax = fig.add_subplot(gs[0, 0:2]); panel(ax, "a")
    q = W["conv2_int8"]; sc = W["conv2_int8_scales"]
    order = np.argsort(sc); pick = [order[0], order[len(order)//2], order[-1]]
    for c, col in zip(pick, ["#56B4E9", "#0072B2", "#08306b"]):
        qq = np.arange(-127, 128); ax.plot(qq, sc[c]*qq, color=col, lw=0.8)
        codes = q[c].ravel(); ax.plot(codes, sc[c]*codes, "o", ms=1.6, color=col, alpha=0.8, label=f"filter {c}: S = {sc[c]:.4f}")
    ax.axhline(0, color=LIGHT, lw=0.5); ax.axvline(0, color=LIGHT, lw=0.5)
    ax.set_xlabel("INT8 code q (Z = 0)"); ax.set_ylabel("Weight value r = S·q"); ax.set_xlim(-135, 135)
    ax.legend(fontsize=5.6, loc="upper left", handletextpad=0.2); ax.set_title("INT8 weights: symmetric, per filter", loc="left", fontsize=6.8)
    # (b) asymmetric per-tensor activation quantization of the real input
    ax = fig.add_subplot(gs[0, 2:4]); panel(ax, "b")
    S, Z = AQ["serving_default_input:0"]; x = A["cnn_xn"]; tt = gen.t*1e3
    qx = np.clip(np.round(x/S + Z), -128, 127); xr = (qx - Z)*S
    m = (tt >= 3.5) & (tt <= 7.5)
    ax.plot(tt[m], x[m], color=INK, lw=0.9, label="FP32 input")
    ax.step(tt[m], xr[m], where="mid", color="#0072B2", lw=0.9, label=f"INT8, S = {S:.4f}, Z = {int(Z)}")
    ax.set_xlabel("Time (ms), 4 ms zoom of the input"); ax.set_ylabel("v (p.u.)"); ax.legend(fontsize=5.6, loc="upper left")
    ax2 = ax.twinx(); lo, hi = ax.get_ylim(); ax2.set_ylim(lo/S + Z, hi/S + Z); ax2.set_ylabel("INT8 code", fontsize=6.2)
    ax2.spines["right"].set_visible(True); ax2.tick_params(labelsize=6)
    ax.set_title("INT8 activations: asymmetric, per tensor", loc="left", fontsize=6.8)
    # (c) structured pruning criterion
    ax = fig.add_subplot(gs[0, 4:6]); panel(ax, "c")
    x0 = 0
    for name, n in [("l1_conv1", "Conv1"), ("l1_conv2", "Conv2"), ("l1_conv3", "Conv3")]:
        l1 = np.sort(W[name])[::-1]; k = len(l1)
        k50 = int(round(k*0.5)); k75 = max(2, int(round(k*0.25)))
        cols = ["#D55E00" if i < k75 else ("#f0a070" if i < k50 else "#d9d9d9") for i in range(k)]
        ax.bar(x0 + np.arange(k), l1/l1.max(), color=cols, width=0.9)
        ax.text(x0 + k/2, 1.08, n, ha="center", fontsize=6.2)
        x0 += k + 4
    ax.set_xticks([]); ax.set_ylabel("Filter L1 norm (normalised)"); ax.set_ylim(0, 1.15)
    from matplotlib.patches import Patch
    ax.legend([Patch(color="#D55E00"), Patch(color="#f0a070"), Patch(color="#d9d9d9")], ["kept by SP-75", "also kept by SP-50", "removed by SP-50"], fontsize=5.5, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.22), handlelength=1, columnspacing=0.6)
    ax.set_title("SP: lowest-L1 filters removed", loc="left", fontsize=6.8)
    # (d) unstructured pruning mask
    ax = fig.add_subplot(gs[1, 0:3]); panel(ax, "d")
    fpk = np.abs(W["conv2_fp32_folded"].reshape(32, -1)); upk = np.abs(W["conv2_up75"].reshape(32, -1))
    vmax = np.percentile(np.r_[fpk.ravel(), upk.ravel()], 99)
    gap = np.full((32, 6), np.nan); M = np.hstack([fpk, gap, upk])
    cmap = plt.get_cmap("Blues").copy(); cmap.set_bad("white")
    Mm = np.where(np.isnan(M), np.nan, M); Mm = np.ma.masked_where(np.isnan(Mm) | (Mm == 0), Mm)
    cm2 = plt.get_cmap("Blues").copy(); cm2.set_bad("#fff4e6")
    ax.imshow(np.ma.masked_where(M == 0, M), aspect="auto", cmap=cm2, vmin=0, vmax=vmax, interpolation="nearest")
    ax.imshow(np.ma.masked_where(~np.isnan(M), np.zeros_like(M)), aspect="auto", cmap="Greys", vmin=0, vmax=1)
    ax.set_xticks([39.5, 125.5]); ax.set_xticklabels(["FP32: 2,560 weights", "UP-75: 75 % set to zero (cream)"], fontsize=6)
    ax.set_yticks([0, 31]); ax.set_yticklabels(["1", "32"]); ax.set_ylabel("Output filter")
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title("UP-75: single Conv2 weights zeroed, shape unchanged", loc="left", fontsize=6.8)
    # (e) what reaches storage
    ax = fig.add_subplot(gs[1, 3:6]); panel(ax, "e")
    vs = ["fp32", "up50", "up75", "sp50", "sp75", "qat_int8", "sp50_qat"]
    r = S_MAIN[(S_MAIN.arch == "cnn") & (S_MAIN.snr == "clean")].set_index("variant").loc[vs]
    xs = np.arange(len(vs))
    ax.bar(xs - 0.2, r.tflite_kb, 0.38, color=[C[v] for v in vs], label=".tflite file")
    ax.bar(xs + 0.2, r.gzip_kb, 0.38, color="white", edgecolor=[C[v] for v in vs], hatch="////", lw=0.6, label="gzip of the file")
    for x_, a_, b_ in zip(xs, r.tflite_kb, r.gzip_kb):
        ax.text(x_ - 0.2, a_ + 1, f"{a_:.1f}", ha="center", fontsize=5.3); ax.text(x_ + 0.2, b_ + 1, f"{b_:.1f}", ha="center", fontsize=5.3, color="#555")
    ax.set_xticks(xs); ax.set_xticklabels([LABEL[v] for v in vs], fontsize=6, rotation=20, ha="right", rotation_mode="anchor")
    ax.set_ylabel("Size (KB)"); ax.set_ylim(0, 50); ax.legend(fontsize=5.8, loc="upper right")
    ax.set_title("Stored size of the plain 1D-CNN variants", loc="left", fontsize=6.8)
    save(fig, "Fig05_compression")

# ------------------------------------------------------------------ Fig 1 study overview (no flowchart boxes)
def fig1():
    fig = plt.figure(figsize=(DOUBLE, 82*MM))
    cols = [0.01, 0.215, 0.42, 0.625, 0.815]; wcol = 0.17
    heads = ["1  Disturbance signals", "2  Compact 1D-CNNs", "3  Compression", "4  Edge deployment", "5  Evaluation"]
    subs = ["16 IEEE 1159 classes, 640 samples\nat 3.2 kHz; AWGN 5–50 dB and\n49.5–50.5 Hz test sets",
            "Plain 1D-CNN (10.1 k param.)\n1D-CCANet-3 (18.5 k param.)\n5 training seeds each",
            "PTQ and QAT to INT8; structured\n(SP) and unstructured (UP)\npruning; SP + QAT",
            "LiteRT / TFLite Micro + ESP-NN\non an ESP32-S3; latency, arena,\nagreement with host",
            "Macro-F1 vs SNR, Pareto front,\nconfusion, paired statistics,\nPTQ error diagnosis"]
    for x, h, s in zip(cols, heads, subs):
        fig.text(x + 0.005, 0.96, h, fontsize=7.4, fontweight="bold", va="top")
        fig.text(x + 0.005, 0.115, s, fontsize=5.9, va="top", color="#333", linespacing=1.2)
    # 1 waveforms
    rng = np.random.default_rng(7); sig = {}
    for c in range(16): sig[c] = gen.make_signal(c, rng)
    for i, (c, lab) in enumerate([(0, "Normal"), (1, "Sag"), (10, "Sag+Harm, 20 dB"), (6, "Osc. transient")]):
        ax = fig.add_axes([cols[0], 0.70 - i*0.165, wcol, 0.13])
        y = sig[c] if i != 2 else A["cnn_xn"]
        ax.plot(gen.t*1e3, y, color=["#222222", "#0072B2", "#D55E00", "#009E73"][i], lw=0.5); ax.axis("off"); ax.set_ylim(-1.9, 1.9)
        ax.text(0, 1.85, lab, fontsize=5.6, color="#444", va="top")
    # 2 stacked feature maps (real CNN activations)
    for i, key in enumerate(["cnn_c3", "cnn_c2", "cnn_c1"]):
        ax = fig.add_axes([cols[1] + 0.018*i, 0.52 - 0.075*i, 0.13, 0.24]); heat(ax, A[key])
    ax = fig.add_axes([cols[1] + 0.03, 0.24, 0.13, 0.08]); ax.bar(range(16), A["cnn_prob"], color=["#D55E00" if i == 10 else "#bdbdbd" for i in range(16)]); ax.axis("off")
    fig.text(cols[1] + 0.095, 0.225, "softmax output: C10 (correct)", fontsize=5.4, ha="center", va="top", color="#D55E00")
    # 3 compression: real conv2 weights in four forms
    fpk = W["conv2_fp32_folded"].reshape(32, -1); qk = W["conv2_int8"].reshape(32, -1).astype(float); upk = W["conv2_up75"].reshape(32, -1)
    keep = np.sort(np.argsort(W["l1_conv2"])[::-1][:16])
    v = np.percentile(np.abs(fpk), 99)
    panels = [("FP32", fpk, "RdBu_r", v), ("INT8 codes", qk, "RdBu_r", 127), ("SP-50", fpk[keep], "RdBu_r", v), ("UP-75", upk, "RdBu_r", v)]
    for i, (lab, M, cm_, vv) in enumerate(panels):
        r_, c_ = divmod(i, 2)
        h = 0.27 if "SP" not in lab else 0.27*16/32
        ax = fig.add_axes([cols[2] + c_*0.09, 0.56 - r_*0.33 + (0.27 - h), 0.08, h])
        ax.imshow(M, aspect="auto", cmap=cm_, vmin=-vv, vmax=vv, interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_visible(True); s.set_linewidth(0.4); s.set_color("#666")
        ax.set_title(lab, fontsize=5.4, pad=1.5)
    # 4 board photo + measured latency
    ax = fig.add_axes([cols[3], 0.5, wcol, 0.32]); ax.imshow(Image.open("figures/data/esp32s3_board_photo.jpg")); ax.axis("off")
    ax = fig.add_axes([cols[3] + 0.035, 0.25, wcol - 0.045, 0.17])
    names = ["cnn_fp32", "cnn_qat_int8", "cnn_sp50_qat"]; lab = ["FP32", "QAT-INT8", "SP-50+QAT"]
    vals = [ESP.loc[n, "lat_median_us"]/1000 for n in names]
    ax.barh(range(3)[::-1], vals, color=["#222222", "#0072B2", "#CC79A7"], height=0.6)
    for i, v_ in enumerate(vals): ax.text(v_ + 3, 2 - i, f"{v_:.1f} ms", va="center", fontsize=5.6)
    ax.set_yticks(range(3)[::-1]); ax.set_yticklabels(lab, fontsize=5.6); ax.set_xlim(0, 175); ax.set_xticks([0, 50, 100, 150])
    ax.tick_params(labelsize=5.4); ax.set_xlabel("Plain 1D-CNN latency (ms)", fontsize=5.6, labelpad=1)
    # 5 evaluation thumbnails
    ax = fig.add_axes([cols[4] + 0.025, 0.6, 0.15, 0.27])
    order = ["clean", "50dB", "40dB", "30dB", "20dB", "15dB", "10dB"]
    for a, v_, col, ls in [("cnn", "fp32", "#222222", "-"), ("cnn", "qat_int8", "#0072B2", "-"), ("ccanet", "ptq_int8", "#0072B2", "--")]:
        mm = EVAL[(EVAL.arch == a) & (EVAL.variant == v_)].groupby("snr").macro_f1.mean().loc[order]*100
        ax.plot(range(len(order)), mm, color=col, ls=ls, lw=0.8)
    ax.set_xticks([0, 4, 6]); ax.set_xticklabels(["clean", "20", "10 dB"], fontsize=5.2); ax.set_yticks([0, 50, 100]); ax.tick_params(labelsize=5.2, length=1.5)
    ax.text(0.1, 70, "CNN FP32 / QAT", fontsize=5, color="#0072B2"); ax.text(0.1, 30, "CCANet PTQ", fontsize=5, color="#0072B2")
    ax.set_ylabel("Macro-F1 (%)", fontsize=5.6, labelpad=1)
    ax = fig.add_axes([cols[4] + 0.025, 0.26, 0.15, 0.22])
    r = S_MAIN[(S_MAIN.arch == "cnn") & (S_MAIN.snr == "20dB")]
    for _, rr in r.iterrows(): ax.plot(rr.tflite_kb, rr.macro_f1_mean*100, MK[rr.variant], color=C[rr.variant], ms=2.8)
    ax.set_xscale("log"); ax.set_xticks([10, 40]); ax.get_xaxis().set_major_formatter(plt.ScalarFormatter()); ax.minorticks_off()
    ax.tick_params(labelsize=5.2, length=1.5); ax.set_xlabel("TFLite size (KB)", fontsize=5.6, labelpad=1); ax.set_ylabel("F1 @ 20 dB", fontsize=5.6, labelpad=1)
    for x0, x1 in zip(cols[:-1], cols[1:]):
        arrow(fig, (x0 + wcol + 0.008, 0.55), (x1 - 0.008, 0.55), lw=1.0)
    save(fig, "Fig01_overview")

if __name__ == "__main__":
    for f in [fig4, fig5, fig1]:
        f(); print("ok", f.__name__)
