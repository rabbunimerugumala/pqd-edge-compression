"""Build main/models_multiseed.cc: all 55 TFLite models (11 variants x seeds 42-46) with the host-interpreter
prediction of each model on the 160 test signals stored in main/testdata.cc.
Run from the repository root: python esp32s3/tools/make_multiseed_arrays.py"""
import re, numpy as np, tensorflow as tf
src=open('esp32s3/main/testdata.cc').read()
xb=bytes(int(h,16) for h in re.search(r'test_x_bytes\[\] = \{([^}]*)\}',src).group(1).split(','))
Xs=np.frombuffer(xb,np.float32).reshape(160,640); ys=np.array(list(map(int,re.search(r'test_y\[\] = \{([^}]*)\}',src).group(1).split(','))))
V=["fp32","ptq_int8","qat_int8","sp50","sp50_qat","sp75_qat","up75"]; VC=["fp32","ptq_int8","qat_int8","sp50_qat"]
MODELS=[(f"{a}_{v}_s{s}",f"{a}_{v}_s{s}") for a,vs in [("cnn",V),("ccanet",VC)] for v in vs for s in range(42,47)]
def host_pred(path):
    it=tf.lite.Interpreter(model_path=path); it.allocate_tensors(); i,o=it.get_input_details()[0],it.get_output_details()[0]; p=[]
    for x in Xs:
        xi=x.reshape(i["shape"])
        if i["dtype"]==np.int8: s,z=i["quantization"]; xi=np.clip(np.round(xi/s+z),-128,127).astype(np.int8)
        it.set_tensor(i["index"],xi); it.invoke(); p.append(int(np.argmax(it.get_tensor(o["index"]))))
    return np.array(p,np.uint8)
def carr(n,b): return f"alignas(16) const unsigned char {n}[] = {{{','.join(f'0x{v:02x}' for v in b)}}};\nconst unsigned int {n}_len = {len(b)};\n"
out=['#include "models.h"\n'];ent=[];tot=0
old=open('esp32s3/main/testdata.cc').read()
for short,f in MODELS:
    p=f"models/{f}.tflite"; b=open(p,'rb').read(); hp=host_pred(p); tot+=len(b)
    out.append(carr(f"m_{short}",b)); out.append(f"const uint8_t hp_{short}[] = {{{','.join(map(str,hp))}}};\n")
    ent.append(f'  {{"{short}", m_{short}, m_{short}_len, hp_{short}}}'); print(short,len(b),round((hp==ys).mean(),4))
out.append("const ModelEntry kModels[] = {\n"+",\n".join(ent)+"\n};\nconst int kNumModels = %d;\n"%len(MODELS))
open('esp32s3/main/models_multiseed.cc','w').write("".join(out)); print("total KB",tot/1024)
