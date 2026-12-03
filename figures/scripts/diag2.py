import sys,numpy as np,pandas as pd,tensorflow as tf
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import gen
from tensorflow.lite.python.interpreter import OpResolverType
R=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
rng=np.random.default_rng(2028)
X=np.stack([gen.make_signal(c,rng) for c in range(16) for _ in range(20)]).astype(np.float32)[:,:,None]
def I(p): it=tf.lite.Interpreter(p,experimental_preserve_all_tensors=True,experimental_op_resolver_type=R); it.allocate_tensors(); return it
def conv(x,w,b,same=False):  # x [L,Cin], w [Cout,1,K,Cin]
    K=w.shape[2]
    if same: p=K//2; x=np.pad(x,((p,p),(0,0)))
    L=x.shape[0]-K+1; out=np.zeros((L,w.shape[0]))
    for k in range(K): out+=x[k:k+L]@w[:,0,k,:].T
    return out+(0 if b is None else b)
def pool(x): L=x.shape[0]//3; return x[:3*L].reshape(L,3,-1).max(1)
OPS=[("Conv1","ccanet/to2d/Reshape","ccanet/relu1/Relu;ccanet/conv1/Conv2D"),("Pool1",None,"ccanet/pool1/MaxPool"),
 ("Conv2",None,"ccanet/relu2/Relu;ccanet/conv2/Conv2D"),("Pool2",None,"ccanet/pool2/MaxPool"),("Conv3",None,"ccanet/conv3/Conv2D1"),
 ("ECA pool",None,"ccanet/eca_gap/Mean"),("ECA conv","ccanet/eca_r1/Reshape","ccanet/eca_conv/Conv2D2"),("Sigmoid",None,"ccanet/eca_sig/Sigmoid"),
 ("Multiply",None,"ccanet/eca_mul/mul"),("BN scale",None,"ccanet/bn/FusedBatchNormV32"),("BN shift+ReLU",None,"ccanet/relu3/Relu;ccanet/bn/FusedBatchNormV3"),
 ("Dense",  "ccanet/flat/Reshape","ccanet/fc/MatMul2"),("Softmax",None,"StatefulPartitionedCall:0")]
rows=[];gains=[]
for s in range(42,47):
    f=I(f"models/ccanet_fp32_s{s}.tflite"); q=I(f"models/ccanet_ptq_int8_s{s}.tflite")
    fT={d['name']:d['index'] for d in f.get_tensor_details()}
    qT={d['name']:d for d in q.get_tensor_details()}
    W=lambda n: f.get_tensor(fT[n])
    gains.append(dict(seed=s,bn_gain_max=float(np.abs(W("ccanet/bn/FusedBatchNormV31")).max())))
    err={o[0]:[] for o in OPS}; steps={}
    di=q.get_input_details()[0]
    for x in X:
        sc,z=di['quantization']; q.set_tensor(di['index'],np.clip(np.round(x[None]/sc+z),-128,127).astype(np.int8)); q.invoke()
        def dq(n):
            d=qT[n]; S,Z=d['quantization']; return (q.get_tensor(d['index']).astype(float)-Z)*S
        a=dq("ccanet/to2d/Reshape")[0,0]; prev=a
        for name,inp,out in OPS:
            if inp: prev=dq(inp).reshape(dq(inp).shape[-2] if dq(inp).ndim>2 else 1,-1) if name!="Dense" else dq(inp)[0]
            if name=="Conv1": y=np.maximum(conv(prev,W("ccanet/conv1/Conv2D"),W("ccanet/conv1/Conv2D1")),0)
            elif name.startswith("Pool"): y=pool(prev)
            elif name=="Conv2": y=np.maximum(conv(prev,W("ccanet/conv2/Conv2D"),W("arith.constant")),0)
            elif name=="Conv3": y=conv(prev,W("ccanet/conv3/Conv2D"),W("arith.constant")); c3=dq("ccanet/conv3/Conv2D1")[0,0]
            elif name=="ECA pool": y=prev.mean(0)
            elif name=="ECA conv": y=conv(dq(inp)[0,0],W("ccanet/eca_conv/Conv2D"),W("ccanet/eca_conv/Conv2D1"),same=True)
            elif name=="Sigmoid": y=1/(1+np.exp(-prev))
            elif name=="Multiply": y=c3*dq("ccanet/eca_sig/Sigmoid")[0,0].ravel()[None,:]
            elif name=="BN scale": y=prev*W("ccanet/bn/FusedBatchNormV31")
            elif name=="BN shift+ReLU": y=np.maximum(prev+W("ccanet/bn/FusedBatchNormV3"),0)
            elif name=="Dense": y=dq(inp)[0]@W("ccanet/fc/MatMul1").T
            elif name=="Softmax": e=np.exp(prev-prev.max()); y=e/e.sum()
            o=dq(out); o=o.reshape(y.shape); S=qT[out]['quantization'][0]
            err[name].append((o-y).ravel()); steps[name]=S; prev=o
    for n in err:
        e=np.concatenate(err[n]); rows.append(dict(seed=s,op=n,ratio=np.sqrt(np.mean(e**2))/steps[n],step=steps[n]))
d=pd.DataFrame(rows); d.to_csv("figures/data/ccanet_ptq_perop_error.csv",index=False)
pd.DataFrame(gains).to_csv("figures/data/ccanet_bn_gain.csv",index=False)
print(d.pivot(index='op',columns='seed',values='ratio').loc[[o[0] for o in OPS]].round(2)); print(pd.DataFrame(gains))
