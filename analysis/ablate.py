from common import *
import pandas as pd, time, re
EV=["clean","20dB"]
def ev(tfl):
    return {f"f1_{t}":f1_score(TEST[t][1],tflite_predict(tfl,TEST[t][0]),average="macro") for t in EV}
def conv_for(m, calib, per_channel=True, mode="int8"):
    c=tf.lite.TFLiteConverter.from_keras_model(m)
    if mode=="fp16":
        c.optimizations=[tf.lite.Optimize.DEFAULT]; c.target_spec.supported_types=[tf.float16]; return c
    if mode=="dyn":
        c.optimizations=[tf.lite.Optimize.DEFAULT]; return c
    def rep():
        for i in range(len(calib)): yield [calib[i:i+1].astype(np.float32)]
    c.optimizations=[tf.lite.Optimize.DEFAULT]; c.representative_dataset=rep
    if mode=="int8":
        c.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS_INT8]; c.inference_input_type=tf.int8; c.inference_output_type=tf.int8
    if not per_channel: c._experimental_disable_per_channel=True
    return c
rows=[]; t0=time.time()
for arch in ["ccanet","cnn"]:
  for seed in SEEDS:
    m=keras.models.load_model(MD+f"{arch}_fp32_s{seed}.keras")
    rng=np.random.default_rng(seed); perm=rng.permutation(len(Xtr))
    def add(kind,setting,tfl):
        rows.append(dict(arch=arch,seed=seed,kind=kind,setting=setting,kb=len(tfl)/1024,**ev(tfl)))
    # precision levels
    add("precision","FP16 (weights)",conv_for(m,None,mode="fp16").convert())
    add("precision","INT8 dynamic range (weights only)",conv_for(m,None,mode="dyn").convert())
    # calibration size, per-channel
    for n in [100,300,1000,3000]:
        add("calibration",f"n={n}",conv_for(m,Xtr[perm[:n]]).convert())
    add("granularity","per-tensor weights (n=300)",conv_for(m,Xtr[perm[:300]],per_channel=False).convert())
    if arch=="ccanet":
        calib=Xtr[np.random.default_rng(seed).choice(len(Xtr),CALIB_N,replace=False)]
        base=conv_for(m,calib,mode="mixed")  # float io allowed for mixed
        base.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS_INT8, tf.lite.OpsSet.TFLITE_BUILTINS]
        full=base.convert()
        it=tf.lite.Interpreter(model_content=full); names=[t["name"] for t in it.get_tensor_details()]
        def find(pat): 
            c=[n for n in names if re.search(pat,n)]; return c[0] if c else None
        MUL=find(r"eca_mul/mul$"); BNS=find(r"bn/FusedBatchNormV3\d*$"); BNA=find(r"relu3/Relu;.*bn/FusedBatchNormV3"); FC=find(r"fc/MatMul\d*$")
        if seed==SEEDS[0]: print("nodes:",MUL,BNS,BNA,FC,flush=True)
        def rep():
            for i in range(len(calib)): yield [calib[i:i+1].astype(np.float32)]
        cfgs={"none":[],"Dense":[FC],"BN":[BNS,BNA],"Multiply":[MUL],"Multiply+BN":[MUL,BNS,BNA],"BN+Dense":[BNS,BNA,FC],"Multiply+Dense":[MUL,FC],"Multiply+BN+Dense":[MUL,BNS,BNA,FC]}
        for k,nodes in cfgs.items():
            if k=="none": tfl=full
            else:
                d=tf.lite.experimental.QuantizationDebugger(converter=base,debug_dataset=rep,
                    debug_options=tf.lite.experimental.QuantizationDebugOptions(denylisted_nodes=[n for n in nodes if n]))
                tfl=d.get_nondebug_quantized_model()
            add("retention",k,tfl)
    print(arch,seed,round(time.time()-t0),flush=True)
    pd.DataFrame(rows).to_csv("ablation.csv",index=False)
