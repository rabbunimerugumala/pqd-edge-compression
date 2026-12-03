from common import *
exec(cells(5, 8))      # models, training helpers, pruning, QAT wrappers
import pandas as pd, time, sys
def build_ccanet_bnpre(widths=(6,16,16), n_classes=NC):
    inp=keras.Input((N,1),name="input"); x=layers.Reshape((1,N,1),name="to2d")(inp)
    x=conv(widths[0],5,"conv1")(x); x=layers.ReLU(name="relu1")(x); x=layers.MaxPooling2D((1,3),(1,3),name="pool1")(x)
    x=conv(widths[1],5,"conv2")(x); x=layers.ReLU(name="relu2")(x); x=layers.MaxPooling2D((1,3),(1,3),name="pool2")(x)
    f=conv(widths[2],5,"conv3")(x); f=layers.BatchNormalization(name="bn")(f); f=layers.ReLU(name="relu3")(f)
    C=int(widths[2]); a=layers.GlobalAveragePooling2D(name="eca_gap")(f); a=layers.Reshape((1,C,1),name="eca_r1")(a)
    a=layers.Conv2D(1,(1,3),padding="same",use_bias=False,name="eca_conv")(a); a=layers.Activation("sigmoid",name="eca_sig")(a)
    a=layers.Reshape((1,1,C),name="eca_r2")(a); x=layers.Multiply(name="eca_mul")([f,a])
    x=layers.Flatten(name="flat")(x); out=layers.Dense(n_classes,use_bias=False,activation="softmax",name="fc")(x)
    return keras.Model(inp,out,name="ccanet_bnpre")
seeds=[int(s) for s in sys.argv[1:]] or SEEDS
rows=[]
for seed in seeds:
    t0=time.time(); keras.backend.clear_session(); keras.utils.set_random_seed(seed)
    m=build_ccanet_bnpre(); h=fit(m,EPOCHS,LR); ep=len(h.history["loss"])
    calib=Xtr[np.random.default_rng(seed).choice(len(Xtr),CALIB_N,replace=False)]
    res={"fp32":to_tflite(m),"ptq_int8":to_tflite(m,int8=True,calib=calib)}
    q,mode=make_qat(m); fit(q,QAT_EPOCHS,QAT_LR); res["qat_int8"]=to_tflite(q,int8=True,calib=calib)
    for v,tfl in res.items():
        r=dict(seed=seed,variant=v,epochs=ep,kb=len(tfl)/1024,params=n_trainable(m))
        for t in ["clean","30dB","20dB"]:
            r[f"f1_{t}"]=f1_score(TEST[t][1],tflite_predict(tfl,TEST[t][0]),average="macro")
        rows.append(r); print(r,flush=True)
    m.save(f"bnpre_fp32_s{seed}.keras")
    print("seed",seed,"min",round((time.time()-t0)/60,1),flush=True)
    pd.DataFrame(rows).to_csv(f"bnpre_s{'_'.join(map(str,seeds))}.csv",index=False)
