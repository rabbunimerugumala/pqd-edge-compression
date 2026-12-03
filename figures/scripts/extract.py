"""Extract the model-internal data used by Figs 1, 4 and 5 from the released seed-42 models."""
import os,sys,numpy as np
os.environ["TF_USE_LEGACY_KERAS"]="1"
import tensorflow as tf, tf_keras as k
from tensorflow.lite.python.interpreter import OpResolverType
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import gen
M="models/"; D="figures/data/"
rng=np.random.default_rng(7); rn=np.random.default_rng(11)
x=gen.make_signal(10,rng); xn=gen.add_awgn(x,20,rn)          # C10 Sag+Harm, 20 dB
def acts(path):
    it=tf.lite.Interpreter(path,experimental_preserve_all_tensors=True,experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    it.allocate_tensors(); it.set_tensor(it.get_input_details()[0]['index'],xn[None,:,None].astype(np.float32)); it.invoke()
    return {d['name']:it.get_tensor(d['index']) for d in it.get_tensor_details() if d['shape'].size>1 and d['shape'][0]==1}
a=acts(M+"cnn_fp32_s42.tflite"); g=lambda p:[v for n,v in a.items() if n.startswith(p)][0]
cnn=dict(x=x,xn=xn,c1=g("cnn/relu1")[0,0],c2=g("cnn/relu2")[0,0],c3=g("cnn/relu3")[0,0],gap=g("cnn/gap")[0],prob=g("StatefulPartitionedCall")[0])
b=acts(M+"ccanet_fp32_s42.tflite"); h=lambda p:[v for n,v in b.items() if n.startswith(p)][0]
it=tf.lite.Interpreter(M+"ccanet_fp32_s42.tflite"); it.allocate_tensors()
gain=[it.get_tensor(d['index']) for d in it.get_tensor_details() if d['name']=="ccanet/bn/FusedBatchNormV31"][0]
cca=dict(c1=h("ccanet/relu1")[0,0],c2=h("ccanet/relu2")[0,0],c3=h("ccanet/conv3/Conv2D1")[0,0],att=h("ccanet/eca_sig")[0,0,:,0],
         mul=h("ccanet/eca_mul")[0,0],bnout=h("ccanet/relu3")[0,0],gain=gain,prob=h("StatefulPartitionedCall")[0])
np.savez(D+"activations_C10_20dB_s42.npz",**{"cnn_"+k_:v for k_,v in cnn.items()},**{"cca_"+k_:v for k_,v in cca.items()})
# raw (unfolded) conv kernels and L1 filter norms of the FP32 CNN, seed 42
m=k.models.load_model(M+"cnn_fp32_s42.keras",compile=False)
K={f"conv{i}":m.get_layer(f"conv{i}").get_weights()[0] for i in (1,2,3)}
L1={n:np.abs(w).sum(axis=(0,1,2)) for n,w in K.items()}
# INT8 per-channel scales (QAT) and the sparse kernel of UP-75, conv2
def wt(path,name):
    it=tf.lite.Interpreter(path); it.allocate_tensors()
    d=[d for d in it.get_tensor_details() if d['name'].startswith(name) and len(d['shape'])==4 and d['shape'][0]!=1][0]; return it.get_tensor(d['index']),d['quantization_parameters']['scales']
q,qs=wt(M+"cnn_qat_int8_s42.tflite","cnn/quant_conv2/Conv2D")
try: up,_=wt(M+"cnn_up75_s42.tflite","cnn/conv2/Conv2D")
except Exception as e:
    it=tf.lite.Interpreter(M+"cnn_up75_s42.tflite"); it.allocate_tensors(); print([d['name'] for d in it.get_tensor_details()][:20]); raise
fp,_=wt(M+"cnn_fp32_s42.tflite","cnn/conv2/Conv2D")
np.savez(D+"cnn_s42_weights.npz",conv2_raw=K["conv2"],conv2_fp32_folded=fp,conv2_int8=q,conv2_int8_scales=qs,conv2_up75=up,
         l1_conv1=L1["conv1"],l1_conv2=L1["conv2"],l1_conv3=L1["conv3"])
print("pred cnn",cnn["prob"].argmax(),"cca",cca["prob"].argmax(),"int8 shape",q.shape,"zeros up75",(up==0).mean(),"gain max",np.abs(gain).max())
