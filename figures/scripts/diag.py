import sys,numpy as np,pandas as pd,tensorflow as tf,json
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import gen
NC=16; rng=np.random.default_rng(2028)
X=np.stack([gen.make_signal(c,rng) for c in range(NC) for _ in range(30)]).astype(np.float32)[:,:,None]
names=["ccanet/to2d/Reshape","ccanet/relu1/Relu","ccanet/relu2/Relu","ccanet/conv3/Conv2D1","ccanet/eca_gap/Mean","ccanet/eca_conv/Conv2D2","ccanet/eca_sig/Sigmoid","ccanet/eca_mul/mul","ccanet/bn/FusedBatchNormV32","ccanet/relu3/Relu","ccanet/fc/MatMul2","StatefulPartitionedCall:0"]
lab=["Input","Conv1","Conv2","Conv3","ECA pool","ECA conv","Sigmoid","Multiply","BN (scale)","BN (shift)+ReLU","Dense (logits)","Softmax"]
rows=[];gains=[]
for s in range(42,47):
    f=tf.lite.Interpreter(f"models/ccanet_fp32_s{s}.tflite",experimental_preserve_all_tensors=True);f.allocate_tensors()
    q=tf.lite.Interpreter(f"models/ccanet_ptq_int8_s{s}.tflite",experimental_preserve_all_tensors=True);q.allocate_tensors()
    fd={d['name']:d for d in f.get_tensor_details()}; qd={d['name']:d for d in q.get_tensor_details()}
    acc={n:[] for n in names}
    for x in X:
        f.set_tensor(0,x[None]);f.invoke()
        di=q.get_input_details()[0];sc,z=di['quantization']
        q.set_tensor(di['index'],np.clip(np.round(x[None]/sc+z),-128,127).astype(np.int8));q.invoke()
        for n in names:
            kf=[k for k in fd if k.startswith(n) and len(fd[k]['shape'])>1 and fd[k]['shape'][0]==1][0]
            kq=[k for k in qd if k.startswith(n) and len(qd[k]['shape'])>1 and qd[k]['shape'][0]==1][0]
            a=f.get_tensor(fd[kf]['index']).astype(float); b=q.get_tensor(qd[kq]['index']).astype(float)
            S,Z=qd[kq]['quantization']; acc[n].append(((b-Z)*S-a, S))
    for n,l in zip(names,lab):
        e=np.concatenate([v[0].ravel() for v in acc[n]]); S=acc[n][0][1]
        rows.append(dict(seed=s,tensor=l,rmse=np.sqrt(np.mean(e**2)),step=S,ratio=np.sqrt(np.mean(e**2))/S))
    bn=[d for d in f.get_tensor_details() if d['name']=="ccanet/bn/FusedBatchNormV3"][0]
    g=np.abs(f.get_tensor(bn['index'])); gains.append(dict(seed=s,bn_gain_max=g.max(),bn_gain_median=float(np.median(g))))
pd.DataFrame(rows).to_csv("figures/data/ccanet_ptq_layer_error.csv",index=False)
pd.DataFrame(gains).to_csv("figures/data/ccanet_bn_gain.csv",index=False)
print(pd.DataFrame(rows).pivot(index='tensor',columns='seed',values='ratio').round(2)); print(pd.DataFrame(gains))
