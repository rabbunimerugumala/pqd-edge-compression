"""Graphical abstract, 13 cm x 5 cm, from the experiment data."""
import sys, numpy as np, pandas as pd
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import *
import gen, matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from PIL import Image
plt.rcParams.update({"font.size":7})
EVAL=pd.read_csv("analysis/eval_all.csv"); S=pd.read_csv("results/summary_by_snr.csv")
A=np.load("figures/data/activations_C10_20dB_s42.npz")
fig=plt.figure(figsize=(130*MM,50*MM))
def arrow(p0,p1): fig.patches.append(FancyArrowPatch(p0,p1,transform=fig.transFigure,arrowstyle="-|>",mutation_scale=8,lw=1.1,color="#888"))
fig.text(0.01,0.95,"Noisy disturbance signal",fontsize=7.5,fontweight="bold",va="top")
ax=fig.add_axes([0.01,0.33,0.22,0.5]); ax.plot(gen.t*1e3,A["cnn_xn"],color="#f0a070",lw=0.6); ax.plot(gen.t*1e3,A["cnn_x"] if "cnn_x" in A.files else A["cnn_xn"],color=INK,lw=0.6); ax.axis("off")
fig.text(0.01,0.25,"16 IEEE 1159 classes\n640 samples, 5–50 dB noise",fontsize=6.3,va="top",color="#333")
fig.text(0.37,0.95,"Accuracy under noise",fontsize=7.5,fontweight="bold",va="top")
ax=fig.add_axes([0.375,0.25,0.26,0.58])
order=["clean","40dB","30dB","20dB","15dB","10dB"]
for a,v,col,ls,lab in [("cnn","fp32","#222222","-","FP32 (43 KB)"),("cnn","qat_int8","#0072B2","-","QAT-INT8 (18 KB)"),("cnn","sp50","#D55E00","-","Pruned SP-50 (15 KB)"),("ccanet","ptq_int8","#0072B2",":","Attention net, PTQ")]:
    m=EVAL[(EVAL.arch==a)&(EVAL.variant==v)].groupby("snr").macro_f1.mean().loc[order]*100
    ax.plot(range(len(order)),m,color=col,ls=ls,lw=1.1,marker="o",ms=2,label=lab)
ax.set_xticks(range(len(order))); ax.set_xticklabels(["clean","40","30","20","15","10"],fontsize=6); ax.set_xlabel("SNR (dB)",fontsize=6.3,labelpad=1)
ax.set_ylim(0,102); ax.set_yticks([0,50,100]); ax.tick_params(labelsize=6,length=2); ax.set_ylabel("Macro-F1 (%)",fontsize=6.3,labelpad=1)
ax.legend(fontsize=5.4,loc="lower left",handlelength=1.6,borderaxespad=0.2)
fig.text(0.70,0.95,"On the ESP32-S3",fontsize=7.5,fontweight="bold",va="top")
ax=fig.add_axes([0.69,0.42,0.30,0.42]); ax.imshow(Image.open("figures/data/esp32s3_board_photo.jpg")); ax.axis("off")
fig.text(0.70,0.36,"INT8: 7.6 ms   FP32: 120.3 ms",fontsize=7,va="top",color="#0072B2",fontweight="bold")
fig.text(0.70,0.25,"15.8× faster, 15 KB RAM, 5 seeds",fontsize=6.3,va="top",color="#333")
arrow((0.24,0.58),(0.31,0.58)); arrow((0.64,0.58),(0.685,0.58))
fig.text(0.5,0.035,"QAT keeps accuracy at 41% of the size; pruning loses robustness in noise; BN after attention breaks PTQ",ha="center",fontsize=6.3,style="italic",color="#333")
for ext in ("pdf","png"): fig.savefig(f"figures/Graphical_Abstract.{ext}",dpi=600,bbox_inches=None)
fig.savefig("figures/Graphical_Abstract.tif",dpi=600,pil_kwargs={"compression":"tiff_lzw"})
from PIL import Image as I; print(I.open("figures/Graphical_Abstract.png").size)
