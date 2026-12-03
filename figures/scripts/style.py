"""Shared publication style for all v7 figures (EPSR: 90 mm single, 190 mm double column)."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, os
MM=1/25.4; SINGLE=90*MM; DOUBLE=190*MM; ONEHALF=140*MM
plt.rcParams.update({
 "font.family":"sans-serif","font.sans-serif":["Arial","Liberation Sans","DejaVu Sans"],
 "font.size":7,"axes.titlesize":7.5,"axes.labelsize":7,"xtick.labelsize":6.5,"ytick.labelsize":6.5,"legend.fontsize":6.5,
 "axes.linewidth":0.6,"xtick.major.width":0.6,"ytick.major.width":0.6,"xtick.major.size":2.5,"ytick.major.size":2.5,
 "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#333333","axes.labelcolor":"#1b1b1b",
 "xtick.color":"#333333","ytick.color":"#333333","text.color":"#1b1b1b","lines.linewidth":1.0,
 "savefig.dpi":600,"savefig.bbox":"tight","savefig.pad_inches":0.02,"pdf.fonttype":42,"ps.fonttype":42,
 "axes.grid":False,"legend.frameon":False,"mathtext.fontset":"dejavusans"})
INK="#1b1b1b"; GREY="#8a8a8a"; LIGHT="#e9e9e9"
# Okabe-Ito based, colour-blind safe; quantization = blue, structured pruning = vermillion,
# SP+QAT = reddish purple, unstructured = bluish green, FP32 = near black
C={"fp32":"#222222","ptq_int8":"#0072B2","qat_int8":"#0072B2","sp50":"#D55E00","sp75":"#D55E00",
   "sp50_qat":"#CC79A7","sp75_qat":"#CC79A7","up50":"#009E73","up75":"#009E73"}
MK={"fp32":"o","ptq_int8":"s","qat_int8":"D","sp50":"^","sp75":"v","sp50_qat":"P","sp75_qat":"X","up50":"<","up75":">"}
LS={"fp32":"-","ptq_int8":"--","qat_int8":"-","sp50":"-","sp75":"--","sp50_qat":"-","sp75_qat":"--","up50":"-","up75":"--"}
LABEL={"fp32":"FP32","ptq_int8":"PTQ-INT8","qat_int8":"QAT-INT8","sp50":"SP-50","sp75":"SP-75","sp50_qat":"SP-50+QAT",
       "sp75_qat":"SP-75+QAT","up50":"UP-50","up75":"UP-75"}
VARS=list(LABEL)
ARCH={"cnn":"Plain 1D-CNN","ccanet":"1D-CCANet-3"}
CLASSES=["Normal","Sag","Swell","Interruption","Harmonics","Flicker","Osc. transient","Imp. transient","Notch","Spike",
 "Sag+Harm","Swell+Harm","Interr.+Harm","Flicker+Harm","Flicker+Sag","Flicker+Swell"]
OUT=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
def panel(ax,letter,x=-0.02,y=1.02,**k):
    ax.text(x,y,f"({letter})",transform=ax.transAxes,fontsize=8,fontweight="bold",ha="right",va="bottom",**k)
def save(fig,name):
    for ext in ("pdf","png","svg"): fig.savefig(os.path.join(OUT,f"{name}.{ext}"))
    fig.savefig(os.path.join(OUT,f"{name}.tif"),dpi=600,pil_kwargs={"compression":"tiff_lzw"})
    plt.close(fig)
