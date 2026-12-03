"""Generate C arrays for the ESP32-S3 benchmark from the exact .tflite files evaluated in the paper.
Also stores 160 test signals (10 per class, 20 dB set) and the host-interpreter prediction of every model,
so the device can report agreement with the host results."""
import sys, os, numpy as np
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "analysis"))
from common import *
import tensorflow as tf
OUT = os.path.join(REPO, "esp32s3", "main") + "/"
MODELS = [("cnn_fp32", "cnn_fp32_s42"), ("cnn_ptq_int8", "cnn_ptq_int8_s42"), ("cnn_qat_int8", "cnn_qat_int8_s42"),
          ("cnn_sp50", "cnn_sp50_s42"), ("cnn_sp50_qat", "cnn_sp50_qat_s42"), ("cnn_sp75_qat", "cnn_sp75_qat_s42"),
          ("cnn_up75", "cnn_up75_s42"), ("ccanet_fp32", "ccanet_fp32_s42"), ("ccanet_ptq_int8", "ccanet_ptq_int8_s42"),
          ("ccanet_qat_int8", "ccanet_qat_int8_s42"), ("ccanet_sp50_qat", "ccanet_sp50_qat_s42")]
X, y = TEST["20dB"]; X = X.reshape(len(X), -1).astype(np.float32)
idx = np.concatenate([np.where(y == c)[0][:10] for c in range(16)]); Xs, ys = X[idx], y[idx].astype(np.uint8)
def host_pred(path):
    it = tf.lite.Interpreter(model_path=path); it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]; p = []
    for x in Xs:
        xi = x.reshape(i["shape"])
        if i["dtype"] == np.int8:
            s, z = i["quantization"]; xi = np.clip(np.round(xi / s + z), -128, 127).astype(np.int8)
        it.set_tensor(i["index"], xi); it.invoke(); p.append(int(np.argmax(it.get_tensor(o["index"]))))
    return np.array(p, np.uint8)
def carr(name, b, typ="unsigned char"):
    h = ",".join(f"0x{v:02x}" for v in b)
    return f"alignas(16) const {typ} {name}[] = {{{h}}};\nconst unsigned int {name}_len = {len(b)};\n"
src = ['#include "models.h"\n']; hdr = ["#pragma once\n#include <cstdint>\nstruct ModelEntry { const char* name; const unsigned char* data; unsigned int len; const uint8_t* host_pred; };\n"]
entries = []
for short, f in MODELS:
    p = MD + f + ".tflite"; b = open(p, "rb").read(); hp = host_pred(p)
    src.append(carr(f"m_{short}", b)); src.append(f"const uint8_t hp_{short}[] = {{{','.join(map(str, hp))}}};\n")
    entries.append(f'  {{"{short}", m_{short}, m_{short}_len, hp_{short}}}')
    print(short, len(b), "host acc on subset", (hp == ys).mean())
src.append("const ModelEntry kModels[] = {\n" + ",\n".join(entries) + "\n};\nconst int kNumModels = %d;\n" % len(MODELS))
hdr.append("extern const ModelEntry kModels[];\nextern const int kNumModels;\n")
open(OUT + "models.cc", "w").write("".join(src)); open(OUT + "models.h", "w").write("".join(hdr))
td = ['#include "testdata.h"\n', carr("test_x_bytes", Xs.tobytes()), f"const uint8_t test_y[] = {{{','.join(map(str, ys))}}};\n"]
open(OUT + "testdata.cc", "w").write("".join(td))
open(OUT + "testdata.h", "w").write("#pragma once\n#include <cstdint>\nconstexpr int kNumTest = %d;\nconstexpr int kLen = 640;\nextern const unsigned char test_x_bytes[];\nextern const uint8_t test_y[];\n" % len(ys))
print("ok", len(ys))
