import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nb import cells, ROOT as REPO
os.environ.setdefault("PQD_ROOT", os.path.join(REPO, "PQD_paper"))   # regenerated data are cached here
exec(cells(1, 3))      # install check, imports/configuration, signal generator and data sets
exec(cells(9, 9))      # TFLite conversion and evaluation
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score, confusion_matrix
EXTRA_SNRS=[45,35,25,15]
for j,s in enumerate(EXTRA_SNRS):
    f=os.path.join(DATA,f"test_{s}dB.npz")
    if not os.path.exists(f):
        Xe,ye,_=build_set(N_TEST, DATA_SEEDS["test"]+200+10*j, snr=s); np.savez_compressed(f,X=Xe,y=ye)
    d=np.load(f); TEST[f"{s}dB"]=(d["X"],d["y"])
MD=os.path.join(REPO,"models")+"/"
def scores(y,p):
    return dict(acc=accuracy_score(y,p),macro_f1=f1_score(y,p,average="macro"),
                macro_p=precision_score(y,p,average="macro",zero_division=0),macro_r=recall_score(y,p,average="macro",zero_division=0))
