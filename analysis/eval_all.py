from common import *
import pandas as pd, time
rows=[]; t0=time.time()
for arch in ["cnn","ccanet"]:
  for v in VARIANTS:
    for seed in SEEDS:
      tfl=open(MD+f"{arch}_{v}_s{seed}.tflite","rb").read()
      for tag,(X,y) in TEST.items():
        p=tflite_predict(tfl,X); rows.append(dict(arch=arch,variant=v,seed=seed,snr=tag,**scores(y,p)))
    print(arch,v,round(time.time()-t0),flush=True)
pd.DataFrame(rows).to_csv("eval_all.csv",index=False)
