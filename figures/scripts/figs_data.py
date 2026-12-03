"""Figures built directly from experiment outputs (Figs 2, 3, 6-11). Run from the repository root: python figures/scripts/<script>.py"""
import sys, glob, numpy as np, pandas as pd
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import *
import gen
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import matplotlib.ticker as mt

EVAL = pd.read_csv("analysis/eval_all.csv")                     # main protocol, 5 seeds, 11 test sets
S_MAIN = pd.read_csv("results/summary_by_snr.csv")      # main protocol summary (sizes)
S_EXT = pd.read_csv("extended_noise/results/summary_by_snr.csv")      # extended-noise retraining (10-50 dB)
ESP = pd.read_csv("esp32s3/results_espnn.csv")          # seed 42 (Fig. 7 labels)
_ms = pd.read_csv("esp32s3/results_multiseed.csv")       # all five seeds (Fig. 11)
_ms["variant"] = _ms.name.str.replace(r"_s\d+$", "", regex=True)
ESP5 = _ms.groupby("variant", sort=False).agg(input_type=("input_type", "first"), model_bytes=("model_bytes", "mean"),
        arena_used_bytes=("arena_used_bytes", "mean"), lat_median_us=("lat_median_us", "mean"),
        agree_with_host=("agree_with_host", "mean"), agree_min=("agree_with_host", "min"), agree_max=("agree_with_host", "max")).reset_index().rename(columns={"variant": "name"})

# ---------------------------------------------------------------- Fig 2 waveforms
def fig2():
    rng = np.random.default_rng(7); rn = np.random.default_rng(11)
    fig, axs = plt.subplots(4, 4, figsize=(DOUBLE, 118*MM), sharex=True, sharey=True)
    for c, ax in enumerate(axs.flat):
        x = gen.make_signal(c, rng); xn = gen.add_awgn(x, 20, rn)
        ax.plot(gen.t*1e3, xn, color="#9cc3e4", lw=0.55)
        ax.plot(gen.t*1e3, x, color=INK, lw=0.75)
        ax.set_title(f"C{c}  {CLASSES[c]}", fontsize=6.8, pad=2, loc="left")
        ax.set_ylim(-2.15, 2.15); ax.set_yticks([-2, -1, 0, 1, 2]); ax.set_xticks([0, 50, 100, 150, 200])
        ax.axhline(0, color=LIGHT, lw=0.5, zorder=0)
    for ax in axs[-1]: ax.set_xlabel("Time (ms)")
    for ax in axs[:, 0]: ax.set_ylabel("v (p.u.)")
    h = [Line2D([], [], color=INK, lw=0.9), Line2D([], [], color="#9cc3e4", lw=1.4)]
    fig.legend(h, ["Clean", "20 dB AWGN"], loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.025))
    fig.tight_layout(h_pad=0.5, w_pad=0.6); save(fig, "Fig02_waveforms")

# ---------------------------------------------------------------- Fig 3 noise conditions
def fig3():
    rng = np.random.default_rng(7)
    for c in range(10): x = gen.make_signal(c, rng)
    x = gen.make_signal(10, rng)                              # the C10 example of Fig. 2
    snrs = [None, 40, 30, 20, 10, 5]
    cm = plt.get_cmap("cividis")
    fig = plt.figure(figsize=(DOUBLE, 72*MM))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.25, 1, 1], height_ratios=[1, 0.62], wspace=0.45, hspace=0.8)
    ax = fig.add_subplot(gs[:, 0]); panel(ax, "a")
    for i, s in enumerate(snrs):
        rn = np.random.default_rng(100 + i); y = x if s is None else gen.add_awgn(x, s, rn)
        off = -3.0*i
        ax.plot(gen.t*1e3, y + off, color=cm(i/(len(snrs)-0.3)), lw=0.6)
        ax.text(206, off, "Clean" if s is None else f"{s} dB", va="center", fontsize=6.5)
    ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_xlim(0, 232); ax.set_xticks([0,50,100,150,200]); ax.spines["bottom"].set_bounds(0,200); ax.set_xlabel("Time (ms)")
    ax.set_title("C10 Sag+Harm at the tested noise levels", loc="left")
    # (b) spectrum
    ax = fig.add_subplot(gs[0, 1:]); panel(ax, "b")
    f = np.fft.rfftfreq(gen.N, 1/gen.FS)
    for i, s in [(0, None), (3, 20), (4, 10)]:
        rn = np.random.default_rng(100 + i); y = x if s is None else gen.add_awgn(x, s, rn)
        A = 20*np.log10(np.abs(np.fft.rfft(y*np.hanning(gen.N)))/(gen.N/4) + 1e-6)
        ax.plot(f, A, color=cm(i/(len(snrs)-0.3)), lw=0.7, label="Clean" if s is None else f"{s} dB")
    for h in (1, 3, 5, 7):
        ax.axvline(50*h, color=GREY, lw=0.4, ls=":"); ax.text(50*h, 3, f"{h}f$_0$" if h > 1 else "f$_0$", ha="center", fontsize=6, color=GREY)
    ax.set_xlim(0, 800); ax.set_ylim(-90, 8); ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("Amplitude (dB re 1 p.u.)")
    ax.legend(loc="lower right", ncol=3, bbox_to_anchor=(1, -0.02)); ax.set_title("Hann-windowed amplitude spectrum: noise floor against harmonics", loc="left")
    # (c) SNR protocol
    ax = fig.add_subplot(gs[1, 1:]); panel(ax, "c")
    Y = {"tr0": 1.2, "tr1": 0.45, "te0": -0.35, "te1": -1.0}
    for j, (lab, (lo, hi)) in enumerate([("Main training", (20, 50)), ("Extended training", (10, 50))]):
        y = Y[f"tr{j}"]; col = ["#9cc3e4", "#0072B2"][j]
        ax.barh(y, hi - lo, left=lo, height=0.42, color=col)
        ax.text(lo - 0.8, y, lab, ha="right", va="center", fontsize=6.5)
        ax.plot([56], [y], marker="s", color=col, ms=4.5)
    ax.text(56, 1.62, "+10 % clean", ha="center", fontsize=6)
    t_main = [50, 45, 40, 35, 30, 25, 20, 15, 10, 56]; t_ext = [50, 40, 30, 20, 15, 10, 5, 56]
    ax.plot(t_main, [Y["te0"]]*len(t_main), "o", ms=3.2, mfc="white", mec=INK, mew=0.7)
    ax.plot(t_ext, [Y["te1"]]*len(t_ext), "o", ms=3.2, color=INK)
    ax.text(8.0, Y["te0"], "Main tests", ha="right", va="center", fontsize=6.5)
    ax.text(4.2, Y["te1"], "Extended tests", ha="right", va="center", fontsize=6.5)
    ax.set_xlim(-12, 60); ax.set_ylim(-1.4, 1.85); ax.spines["bottom"].set_bounds(5, 56); ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xticks([5, 10, 15, 20, 30, 40, 50, 56]); ax.set_xticklabels(["5", "10", "15", "20", "30", "40", "50", "clean"])
    ax.set_xlabel("SNR (dB)"); ax.set_title("Training SNR ranges and test conditions (both protocols also test 49.5–50.5 Hz at 30 dB)", loc="left", fontsize=6.8)
    save(fig, "Fig03_noise")

# ---------------------------------------------------------------- Fig 6 F1 vs SNR (main protocol)
ORDER = ["clean", "50dB", "45dB", "40dB", "35dB", "30dB", "25dB", "20dB", "15dB", "10dB"]
def fig6():
    xs = np.arange(len(ORDER))
    fig, axs = plt.subplots(1, 2, figsize=(DOUBLE, 68*MM), sharey=True)
    for k, (ax, a) in enumerate(zip(axs, ["cnn", "ccanet"])):
        ax.axvspan(0.6, 7.4, color="#f7f7f7", zorder=0, lw=0)
        ax.text(4, 2, "training SNR range", ha="center", fontsize=6, color=GREY)
        for v in VARS:
            g = EVAL[(EVAL.arch == a) & (EVAL.variant == v)].groupby("snr").macro_f1
            m = g.mean().loc[ORDER]*100; s = g.std().loc[ORDER]*100
            ax.fill_between(xs, m - s, m + s, color=C[v], alpha=0.10, lw=0)
            ax.plot(xs, m, color=C[v], ls=LS[v], marker=MK[v], ms=3, mfc="white" if LS[v] == "--" else C[v], mew=0.7, lw=0.9, label=LABEL[v])
        ax.set_xticks(xs); ax.set_xticklabels(["Clean"] + [o[:-2] for o in ORDER[1:]]); ax.set_xlabel("Test SNR (dB)")
        ax.set_title(ARCH[a], loc="left"); panel(ax, "ab"[k]); ax.set_ylim(0, 102); ax.yaxis.set_major_locator(mt.MultipleLocator(20))
        ax.grid(axis="y", color=LIGHT, lw=0.5)
    axs[0].set_ylabel("Macro-F1 (%)")
    axs[1].legend(loc="lower left", bbox_to_anchor=(1.0, 0.0), handlelength=2.4)
    fig.tight_layout(w_pad=0.8); save(fig, "Fig06_f1_vs_snr")

# ---------------------------------------------------------------- Fig 9 extended-noise retraining (function fig7)
COMMON = ["clean", "50dB", "40dB", "30dB", "20dB", "10dB", "fdev"]
def fig7():
    fig = plt.figure(figsize=(DOUBLE, 92*MM))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.5], wspace=0.62, hspace=0.55)
    ext_order = ["clean", "50dB", "40dB", "30dB", "20dB", "15dB", "10dB", "5dB"]
    main_order = ["clean", "50dB", "40dB", "30dB", "20dB", "15dB", "10dB"]
    pos = {"clean": 55, "50dB": 50, "40dB": 40, "30dB": 30, "20dB": 20, "15dB": 15, "10dB": 10, "5dB": 5}
    sel = ["fp32", "ptq_int8", "qat_int8", "sp50_qat"]
    for k, a in enumerate(["cnn", "ccanet"]):
        ax = fig.add_subplot(gs[k, :2])
        for v in sel:
            g = EVAL[(EVAL.arch == a) & (EVAL.variant == v)].groupby("snr").macro_f1.mean().loc[main_order]*100
            e = S_EXT[(S_EXT.arch == a) & (S_EXT.variant == v)].set_index("snr").loc[ext_order]
            ax.plot([pos[o] for o in main_order], g, color=C[v], ls=":", lw=0.9, marker=MK[v], ms=2.6, mfc="white", mew=0.6)
            ax.errorbar([pos[o] for o in ext_order], e.macro_f1_mean*100, yerr=e.macro_f1_std*100, color=C[v], ls="-", lw=1.0,
                        marker=MK[v], ms=3, capsize=1.2, elinewidth=0.5, label=LABEL[v])
        ax.axvspan(10, 20, color="#fde6d8", lw=0, zorder=0); ax.text(15, 3, "added to\ntraining", ha="center", fontsize=5.8, color="#a3470e")
        ax.set_xlim(58, 2); ax.set_ylim(0, 102); ax.set_xticks([55, 50, 40, 30, 20, 15, 10, 5]); ax.set_xticklabels(["Clean", "50", "40", "30", "20", "15", "10", "5"])
        ax.set_ylabel("Macro-F1 (%)"); ax.set_title(ARCH[a], loc="left"); panel(ax, "ab"[k]); ax.grid(axis="y", color=LIGHT, lw=0.5)
        if k == 1: ax.set_xlabel("Test SNR (dB)")
        if k == 0:
            h, l = ax.get_legend_handles_labels()
            h += [Line2D([], [], color=GREY, ls=":", lw=0.9, marker="o", ms=2.6, mfc="white"), Line2D([], [], color=GREY, ls="-", lw=1.0, marker="o", ms=3)]
            l += ["trained 20–50 dB", "trained 10–50 dB"]
            fig.legend(h, l, loc="upper left", ncol=6, fontsize=6, columnspacing=1.2, bbox_to_anchor=(0.06, 0.995))
    # (c) heat map of the change in macro-F1
    ax = fig.add_subplot(gs[:, 2]); panel(ax, "c")
    rows = [(a, v) for a in ["cnn", "ccanet"] for v in VARS]
    M = np.zeros((len(rows), len(COMMON)))
    for i, (a, v) in enumerate(rows):
        o = S_MAIN[(S_MAIN.arch == a) & (S_MAIN.variant == v)].set_index("snr").macro_f1_mean
        n = S_EXT[(S_EXT.arch == a) & (S_EXT.variant == v)].set_index("snr").macro_f1_mean
        M[i] = (n.loc[COMMON] - o.loc[COMMON]).values*100
    cmap = LinearSegmentedColormap.from_list("d", ["#b2182b", "#f4a582", "#f7f7f7", "#92c5de", "#2166ac", "#053061"])
    from matplotlib.colors import TwoSlopeNorm
    im = ax.imshow(M, cmap=cmap, norm=TwoSlopeNorm(vcenter=0, vmin=-10, vmax=52), aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:+.1f}", ha="center", va="center", fontsize=5.2, color="white" if M[i, j] > 30 else INK)
    ax.set_xticks(range(len(COMMON))); ax.set_xticklabels(["Clean", "50", "40", "30", "20", "10", "f-dev"], rotation=0, fontsize=6)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([LABEL[v] for a, v in rows], fontsize=6)
    ax.axhline(8.5, color="white", lw=2)
    for y, a in [(4, "Plain 1D-CNN"), (13, "1D-CCANet-3")]:
        ax.text(-0.42, 1 - (y + 0.5)/18, a, rotation=90, va="center", ha="center", fontsize=6.5, fontweight="bold", transform=ax.transAxes)
    ax.set_xlabel("Test condition (dB)"); ax.set_title("Change in macro-F1 (points), 10–50 dB minus 20–50 dB training", loc="left", fontsize=6.6)
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.ax.tick_params(labelsize=5.5, length=2); cb.outline.set_visible(False)
    save(fig, "Fig09_extended_noise")
    pd.DataFrame(M, index=[f"{a}_{v}" for a, v in rows], columns=COMMON).round(2).to_csv("figures/data/delta_f1_extended_minus_main.csv")

# ---------------------------------------------------------------- Fig 8 confusion matrices
def summed(a, v):
    tot = np.zeros((16, 16), int)
    for f in glob.glob(f"results/cm20_{a}_s*.npz"):
        z = np.load(f)
        for k in z.files:
            if k.startswith(f"{a}__{v}__"): tot += z[k]
    return tot
def fig8():
    panels = [("cnn", "fp32"), ("cnn", "qat_int8"), ("cnn", "sp50"), ("ccanet", "fp32"), ("ccanet", "ptq_int8"), ("ccanet", "qat_int8")]
    cmap = LinearSegmentedColormap.from_list("b", ["#ffffff", "#c6dbef", "#4292c6", "#08306b"])
    fig, axs = plt.subplots(2, 3, figsize=(DOUBLE, 132*MM))
    for k, (ax, (a, v)) in enumerate(zip(axs.flat, panels)):
        cm = summed(a, v); n = cm.sum(1, keepdims=True); cmn = cm/np.maximum(n, 1)
        im = ax.imshow(cmn*100, cmap=cmap, vmin=0, vmax=100)
        for i in range(16):
            for j in range(16):
                if cmn[i, j] >= 0.05: ax.text(j, i, f"{100*cmn[i, j]:.0f}", ha="center", va="center", fontsize=4.3, color="white" if cmn[i, j] > 0.55 else INK)
        ax.set_xticks(range(16)); ax.set_yticks(range(16)); ax.set_xticklabels([f"C{i}" for i in range(16)], fontsize=4.6, rotation=90)
        ax.set_yticklabels([f"C{i}" for i in range(16)], fontsize=4.6); ax.tick_params(length=1.5, pad=1)
        for s in ax.spines.values(): s.set_visible(True); s.set_linewidth(0.4)
        acc = np.trace(cm)/cm.sum()*100
        ax.set_title(f"{ARCH[a]}  {LABEL[v]}  (acc. {acc:.1f}%)", fontsize=6.8, loc="left"); panel(ax, "abcdef"[k], x=-0.08)
        if k % 3 == 0: ax.set_ylabel("True class")
        if k >= 3: ax.set_xlabel("Predicted class")
        np.savetxt(f"figures/data/cm20_{a}_{v}_sum5seeds.csv", cm, fmt="%d", delimiter=",")
    cb = fig.colorbar(im, ax=axs, fraction=0.015, pad=0.01); cb.set_label("Row-normalised (%)", fontsize=6.5); cb.ax.tick_params(labelsize=6); cb.outline.set_visible(False)
    save(fig, "Fig08_confusion")

# ---------------------------------------------------------------- Fig 7 size vs F1 (function fig9) with Pareto front and MCU latency
ESPMAP = {("cnn", "fp32"): "cnn_fp32", ("cnn", "ptq_int8"): "cnn_ptq_int8", ("cnn", "qat_int8"): "cnn_qat_int8", ("cnn", "sp50"): "cnn_sp50",
          ("cnn", "sp50_qat"): "cnn_sp50_qat", ("cnn", "sp75_qat"): "cnn_sp75_qat", ("cnn", "up75"): "cnn_up75",
          ("ccanet", "fp32"): "ccanet_fp32", ("ccanet", "ptq_int8"): "ccanet_ptq_int8", ("ccanet", "qat_int8"): "ccanet_qat_int8", ("ccanet", "sp50_qat"): "ccanet_sp50_qat"}
def pareto(pts):
    pts = sorted(pts, key=lambda p: (p[0], -p[1])); front = []; best = -1
    for p in pts:
        if p[1] > best: front.append(p); best = p[1]
    return front
OFF = {("cnn", "fp32"): (-6, 3, "right", "bottom"), ("cnn", "up50"): (6, 1, "left", "center"), ("cnn", "up75"): (6, -2, "left", "top"),
       ("cnn", "qat_int8"): (-6, 3, "right", "bottom"), ("cnn", "ptq_int8"): (6, -2, "left", "top"),
       ("ccanet", "fp32"): (-6, 3, "right", "bottom"), ("ccanet", "up50"): (6, 3, "left", "bottom"), ("ccanet", "up75"): (6, -3, "left", "top")}
def fig9():
    fig, axs = plt.subplots(1, 2, figsize=(DOUBLE, 74*MM))
    for k, (ax, a) in enumerate(zip(axs, ["cnn", "ccanet"])):
        pts = []
        for v in VARS:
            r = S_MAIN[(S_MAIN.arch == a) & (S_MAIN.variant == v) & (S_MAIN.snr == "20dB")].iloc[0]
            x, y, e = r.tflite_kb, 100*r.macro_f1_mean, 100*r.macro_f1_std; pts.append((x, y, v))
            ax.errorbar(x, y, yerr=e, color=C[v], marker=MK[v], ms=5, capsize=1.5, lw=0.7, mfc="white" if LS[v] == "--" else C[v], mew=0.9, zorder=3)
            lab = LABEL[v]; dx, dy, ha = 1.07, 0, "left"
            if (a, v) in ESPMAP:
                ms = ESP.set_index("name").loc[ESPMAP[(a, v)], "lat_median_us"]/1000
                lab += f"\n{ms:.1f} ms" if ms < 100 else f"\n{ms:.0f} ms"
            dx, dy, ha, va = OFF.get((a, v), (5, -3, "left", "top"))
            ax.annotate(lab, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=5.6, color=C[v], va=va, ha=ha, linespacing=1.0)
        fr = pareto(pts); fx = [p[0] for p in fr]; fy = [p[1] for p in fr]
        ax.step(fx + [fx[-1]*1.2], fy + [fy[-1]], where="post", color=GREY, lw=0.8, ls=(0, (3, 2)), zorder=1)
        ax.set_xscale("log"); ax.set_xticks([5, 10, 20, 40, 80]); ax.get_xaxis().set_major_formatter(mt.ScalarFormatter()); ax.minorticks_off()
        ax.set_xlim(4.5, 110); ax.set_xlabel("TFLite file size (KB, log scale)"); ax.set_title(f"{ARCH[a]}, 20 dB", loc="left"); panel(ax, "ab"[k])
        ax.grid(color=LIGHT, lw=0.5)
    axs[0].set_ylabel("Macro-F1 at 20 dB (%)")
    axs[1].text(0.03, 0.04, "dashed: Pareto front\nms: median ESP32-S3 latency (seed 42)", transform=axs[1].transAxes, ha="left", fontsize=5.8, color=GREY)
    fig.tight_layout(w_pad=1.2); save(fig, "Fig07_size_vs_f1")

# ---------------------------------------------------------------- Fig 10 PTQ diagnosis
def fig10():
    po = pd.read_csv("figures/data/ccanet_ptq_perop_error.csv"); acc = pd.read_csv("figures/data/ccanet_ptq_layer_error.csv")
    gain = pd.read_csv("figures/data/ccanet_bn_gain.csv"); rt = pd.read_csv("analysis/retention.csv"); bp = pd.read_csv("analysis/bnpre_all.csv")
    fig = plt.figure(figsize=(DOUBLE, 112*MM))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], width_ratios=[1.45, 1, 1], hspace=0.62, wspace=0.5)
    ax = fig.add_subplot(gs[0, :]); panel(ax, "a")
    ops = ["Conv1", "Conv2", "Conv3", "ECA pool", "ECA conv", "Sigmoid", "Multiply", "BN scale", "BN shift+ReLU", "Dense", "Softmax"]
    accmap = {"Conv1": "Conv1", "Conv2": "Conv2", "Conv3": "Conv3", "ECA pool": "ECA pool", "ECA conv": "ECA conv", "Sigmoid": "Sigmoid",
              "Multiply": "Multiply", "BN scale": "BN (scale)", "BN shift+ReLU": "BN (shift)+ReLU", "Dense": "Dense (logits)", "Softmax": "Softmax"}
    xs = np.arange(len(ops))
    g = po[po.op.isin(ops)].groupby("op").ratio
    m = g.mean().loc[ops]; lo = g.min().loc[ops]; hi = g.max().loc[ops]
    ax.bar(xs - 0.2, m, 0.36, color="#bdbdbd", label="isolated (each operation fed its INT8 input), mean of 5 seeds")
    ax.errorbar(xs - 0.2, m, yerr=[m - lo, hi - m], fmt="none", ecolor=INK, lw=0.6, capsize=1.5)
    ax.plot(xs - 0.2, po[(po.seed == 42) & po.op.isin(ops)].set_index("op").ratio.loc[ops], "o", ms=2.6, color="#D55E00", label="isolated, seed 42")
    a42 = acc[acc.seed == 42].set_index("tensor").ratio.loc[[accmap[o] for o in ops]]
    ax.bar(xs + 0.2, a42.values, 0.36, color="#D55E00", alpha=0.85, label="accumulated (whole network in INT8), seed 42")
    ax.axhline(1/np.sqrt(12), color=INK, lw=0.6, ls=":"); ax.text(len(ops) - 0.45, 1/np.sqrt(12)*1.12, "rounding only, 1/√12", fontsize=5.8, ha="right")
    ax.set_yscale("log"); ax.set_ylim(0.1, 150); ax.set_xticks(xs); ax.set_xticklabels([o.replace("BN shift+ReLU","BN shift\n+ReLU").replace("ECA ","ECA\n") for o in ops], fontsize=6.2)
    ax.set_ylabel("RMSE / quantization step"); h_,l_=ax.get_legend_handles_labels(); ax.legend([h_[1],h_[0],h_[2]],[l_[1],l_[0],l_[2]],loc="upper left", fontsize=6, ncol=1)
    ax.axvspan(6.55, 8.45, color="#fde6d8", lw=0, zorder=0); ax.text(7.5, 90, "product → BN gain $g_c$", ha="center", fontsize=6.2, color="#a3470e")
    ax.set_title("Quantization error of 1D-CCANet-3 PTQ-INT8 along the network (320 clean test signals)", loc="left")
    # (b) retention
    ax = fig.add_subplot(gs[1, 0]); panel(ax, "b")
    cfg = ["none", "Multiply", "BN", "Dense", "Multiply+Dense", "BN+Dense", "Multiply+BN", "Multiply+BN+Dense"]
    lab = ["none", "Mult.", "BN", "Dense", "Mult.+Dense", "BN+Dense", "Mult.+BN", "Mult.+BN+Dense"]
    gg = rt.groupby("setting").f1_clean; mm = gg.mean().loc[cfg]*100
    for i, c_ in enumerate(cfg):
        vals = rt[rt.setting == c_].f1_clean*100
        col = "#0072B2" if mm[c_] > 80 else "#9e9e9e"
        ax.plot([mm[c_]], [i], "o", color=col, ms=4.5, zorder=3)
        ax.plot(vals, [i]*len(vals), "|", color=col, ms=5, mew=0.8, alpha=0.8)
    ax.set_yticks(range(len(cfg))); ax.set_yticklabels(lab, fontsize=6); ax.invert_yaxis(); ax.set_xlim(0, 100)
    ax.set_xlabel("Clean macro-F1 (%)"); ax.set_title("Operations kept in FP32 (dot: mean; ticks: seeds)", loc="left", fontsize=6.8); ax.grid(axis="x", color=LIGHT, lw=0.5)
    # (c) gain vs PTQ F1
    ax = fig.add_subplot(gs[1, 1]); panel(ax, "c")
    ptq = EVAL[(EVAL.arch == "ccanet") & (EVAL.variant == "ptq_int8") & (EVAL.snr == "clean")].set_index("seed").macro_f1*100
    gm = gain.set_index("seed").bn_gain_max
    ax.scatter(gm, ptq.loc[gm.index], s=22, color="#D55E00", edgecolor="white", lw=0.5, zorder=3)
    for s_ in gm.index: ax.annotate(f"seed {s_}", (gm[s_], ptq[s_]), xytext=(3, 3), textcoords="offset points", fontsize=5.6)
    ax.set_xlabel("Maximum BN gain $g_c$ (FP32 model)"); ax.set_ylabel("PTQ macro-F1, clean (%)"); ax.set_xlim(15, 60); ax.set_ylim(0, 100)
    ax.set_title("BN gain against PTQ accuracy", loc="left"); ax.grid(color=LIGHT, lw=0.5)
    # (d) BN placement slope graph
    ax = fig.add_subplot(gs[1, 2]); panel(ax, "d")
    orig_fp = EVAL[(EVAL.arch == "ccanet") & (EVAL.variant == "fp32") & (EVAL.snr == "clean")].set_index("seed").macro_f1*100
    for s_ in range(42, 47):
        ax.plot([0, 1], [orig_fp[s_], ptq[s_]], color="#D55E00", lw=0.8, marker="o", ms=2.8, alpha=0.9)
        b = bp[bp.seed == s_].set_index("variant").f1_clean*100
        ax.plot([2, 3], [b["fp32"], b["ptq_int8"]], color="#0072B2", lw=0.8, marker="o", ms=2.8, alpha=0.9)
    ax.set_xticks([0, 1, 2, 3]); ax.set_xticklabels(["FP32", "PTQ", "FP32", "PTQ"]); ax.set_ylim(0, 100); ax.set_xlim(-0.4, 3.4)
    ax.text(0.5, 4, "BN after\nattention", ha="center", fontsize=6, color="#D55E00"); ax.text(2.5, 4, "BN before\nattention", ha="center", fontsize=6, color="#0072B2")
    ax.set_ylabel("Clean macro-F1 (%)"); ax.grid(axis="y", color=LIGHT, lw=0.5)
    ax.set_title("BN placement (5 seeds)", loc="left")
    save(fig, "Fig10_ptq_diagnosis")

# ---------------------------------------------------------------- Fig 11 ESP32-S3
def fig11():
    from PIL import Image
    e = ESP5.copy(); e["ms"] = e.lat_median_us/1000
    nice = {"cnn_fp32": "CNN FP32", "cnn_ptq_int8": "CNN PTQ-INT8", "cnn_qat_int8": "CNN QAT-INT8", "cnn_sp50": "CNN SP-50 (FP32)", "cnn_sp50_qat": "CNN SP-50+QAT",
            "cnn_sp75_qat": "CNN SP-75+QAT", "cnn_up75": "CNN UP-75 (FP32)", "ccanet_fp32": "CCANet FP32", "ccanet_ptq_int8": "CCANet PTQ-INT8",
            "ccanet_qat_int8": "CCANet QAT-INT8", "ccanet_sp50_qat": "CCANet SP-50+QAT"}
    vk = {"cnn_fp32": "fp32", "cnn_ptq_int8": "ptq_int8", "cnn_qat_int8": "qat_int8", "cnn_sp50": "sp50", "cnn_sp50_qat": "sp50_qat", "cnn_sp75_qat": "sp75_qat",
          "cnn_up75": "up75", "ccanet_fp32": "fp32", "ccanet_ptq_int8": "ptq_int8", "ccanet_qat_int8": "qat_int8", "ccanet_sp50_qat": "sp50_qat"}
    fig = plt.figure(figsize=(DOUBLE, 100*MM))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.25], height_ratios=[0.9, 1.1], hspace=0.6, wspace=0.55)
    ax = fig.add_subplot(gs[0, 0]); panel(ax, "a", x=-0.01)
    ax.imshow(Image.open("figures/data/esp32s3_board_photo.jpg")); ax.axis("off")
    ax.set_title("ESP32-S3-N16R8 board used for all measurements", loc="left", fontsize=6.8)
    ax.text(0.0, -0.08, "240 MHz Xtensa LX7 · 512 KB SRAM · ESP-IDF 5.5.6 ·\nesp-tflite-micro 1.4.3 with ESP-NN 1.5.0 · 200 KB arena", transform=ax.transAxes, fontsize=5.8, va="top", color="#444")
    ax = fig.add_subplot(gs[:, 1]); panel(ax, "b")
    e2 = e.iloc[::-1].reset_index(drop=True)
    for i, r in e2.iterrows():
        v = vk[r["name"]]; col = C[v]
        ax.barh(i, r.ms, color=col, height=0.62, alpha=0.95 if r.input_type == "int8" else 0.45, hatch=None if r.input_type == "int8" else "////", edgecolor=col, lw=0.4)
        base = e.set_index("name").loc["cnn_fp32" if r["name"].startswith("cnn") else "ccanet_fp32", "ms"]
        ax.text(r.ms*1.08, i, f"{r.ms:.2f} ms" + (f"  ({base/r.ms:.1f}×)" if r.ms < base*0.99 else ""), va="center", fontsize=5.8)
    ax.set_yticks(range(len(e2))); ax.set_yticklabels([nice[n] for n in e2["name"]], fontsize=6.2)
    ax.set_xscale("log"); ax.set_xlim(1, 400); ax.get_xaxis().set_major_formatter(mt.ScalarFormatter()); ax.set_xticks([1, 3, 10, 30, 100])
    ax.axhline(3.5, color=LIGHT, lw=0.8); ax.set_xlabel("Median latency per inference (ms, log scale)")
    ax.set_title("Measured latency, mean of five seeds (speed-up vs FP32 of same network)", loc="left", fontsize=6.8)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=GREY), plt.Rectangle((0, 0), 1, 1, fc="white", ec=GREY, hatch="////")], labels=["INT8 kernels", "FP32 kernels"], loc="lower right", fontsize=6)
    ax = fig.add_subplot(gs[1, 0]); panel(ax, "c")
    short = {"fp32": "FP32", "ptq_int8": "PTQ", "qat_int8": "QAT", "sp50": "SP-50", "sp50_qat": "SP-50\n+QAT", "sp75_qat": "SP-75\n+QAT", "up75": "UP-75"}
    xs = []; x0 = 0
    for i, r in e.iterrows():
        if r["name"] == "ccanet_fp32": x0 += 0.9
        xs.append(i + x0)
    xs = np.array(xs)
    ax.bar(xs - 0.2, e.model_bytes/1024, 0.38, color="#56B4E9", label="model (flash)")
    ax.bar(xs + 0.2, e.arena_used_bytes/1024, 0.38, color="#E69F00", label="tensor arena (SRAM)")
    for x, r in zip(xs, e.itertuples()):
        ax.text(x, max(r.model_bytes, r.arena_used_bytes)/1024 + 2, f"{100*r.agree_with_host:.0f}", ha="center", fontsize=5.2, color="#444")
        if r.agree_min < 1: ax.plot([x, x], [0, 0], alpha=0)
    ax.set_xticks(xs); ax.set_xticklabels([short[vk[n]].replace("\n","") for n in e["name"]], fontsize=5.6, rotation=60, ha="right", rotation_mode="anchor")
    ax.text(np.mean(xs[:7]), -0.5, "Plain 1D-CNN", ha="center", fontsize=6.2, fontweight="bold", transform=ax.get_xaxis_transform())
    ax.text(np.mean(xs[7:]), -0.5, "1D-CCANet-3", ha="center", fontsize=6.2, fontweight="bold", transform=ax.get_xaxis_transform())
    ax.set_ylabel("Memory (KB)"); ax.set_ylim(0, 92); ax.legend(loc="upper center", ncol=2, fontsize=5.8, bbox_to_anchor=(0.5, 1.03))
    ax.set_title("Memory (numbers: mean % agreement with host)", loc="left", fontsize=6.8, pad=10)
    ax.grid(axis="y", color=LIGHT, lw=0.5)
    save(fig, "Fig11_esp32s3")

if __name__ == "__main__":
    for f in [fig2, fig3, fig6, fig7, fig8, fig9, fig10, fig11]:
        f(); print("ok", f.__name__)
