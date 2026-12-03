from common import *
import pandas as pd, io, csv, re
rows=[]
for seed in SEEDS:
    m=keras.models.load_model(MD+f"ccanet_fp32_s{seed}.keras")
    calib=Xtr[np.random.default_rng(seed).choice(len(Xtr),CALIB_N,replace=False)]
    def rep():
        for i in range(len(calib)): yield [calib[i:i+1].astype(np.float32)]
    base=tf.lite.TFLiteConverter.from_keras_model(m); base.optimizations=[tf.lite.Optimize.DEFAULT]; base.representative_dataset=rep
    base.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS_INT8, tf.lite.OpsSet.TFLITE_BUILTINS]
    d0=tf.lite.experimental.QuantizationDebugger(converter=base,debug_dataset=rep); d0.run()
    b=io.StringIO(); d0.layer_statistics_dump(b); b.seek(0); names=[r['tensor_name'] for r in csv.DictReader(b)]
    f=lambda p:[n for n in names if re.search(p,n)]
    MUL=f(r"eca_mul/mul$"); BN=f(r"bn/FusedBatchNorm") ; FC=f(r"fc/MatMul")
    ECA=f(r"eca_gap|eca_conv|eca_sig")
    if seed==42: print(MUL,BN,FC,ECA,flush=True)
    cfgs={"none":[],"Dense":FC,"BN":BN,"Multiply":MUL,"Multiply+BN":MUL+BN,"BN+Dense":BN+FC,"Multiply+Dense":MUL+FC,"Multiply+BN+Dense":MUL+BN+FC,"Attention branch+Multiply+BN+Dense":ECA+MUL+BN+FC}
    for k,nodes in cfgs.items():
        d=tf.lite.experimental.QuantizationDebugger(converter=base,debug_dataset=rep,debug_options=tf.lite.experimental.QuantizationDebugOptions(denylisted_nodes=nodes))
        tfl=d.get_nondebug_quantized_model()
        r=dict(seed=seed,setting=k,kb=len(tfl)/1024)
        for t in ["clean","20dB"]: r[f"f1_{t}"]=f1_score(TEST[t][1],tflite_predict(tfl,TEST[t][0]),average="macro")
        rows.append(r)
    print(seed,flush=True); pd.DataFrame(rows).to_csv("retention.csv",index=False)
