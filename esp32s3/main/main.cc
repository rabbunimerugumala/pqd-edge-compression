// On-device benchmark of the exact .tflite models evaluated in the paper (ESP32-S3, TFLite Micro + ESP-NN).
// Prints one CSV line per model: RES,name,input_type,model_bytes,arena_used_bytes,lat_median_us,lat_min_us,lat_max_us,acc_subset,agree_with_host
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "models.h"
#include "testdata.h"

#define RUN_ENERGY 0          // set to 1 for the energy measurement run (needs a USB power meter)
constexpr int kWarmup = 10, kRuns = 100;
constexpr size_t kArenaSize = 200 * 1024;
alignas(16) static uint8_t tensor_arena[kArenaSize];
static int64_t lat[kRuns];

static const float* signal(int i) { return reinterpret_cast<const float*>(test_x_bytes) + (size_t)i * kLen; }

static void fill_input(TfLiteTensor* in, const float* x) {
  if (in->type == kTfLiteInt8) {
    const float s = in->params.scale; const int z = in->params.zero_point;
    for (int k = 0; k < kLen; ++k) {
      int q = (int)lroundf(x[k] / s) + z; q = std::min(127, std::max(-128, q)); in->data.int8[k] = (int8_t)q;
    }
  } else {
    memcpy(in->data.f, x, kLen * sizeof(float));
  }
}
static int argmax(const TfLiteTensor* out) {
  int best = 0; const int n = out->dims->data[out->dims->size - 1];
  for (int c = 1; c < n; ++c) {
    if (out->type == kTfLiteInt8 ? out->data.int8[c] > out->data.int8[best] : out->data.f[c] > out->data.f[best]) best = c;
  }
  return best;
}

extern "C" void app_main(void) {
  static tflite::MicroMutableOpResolver<14> resolver;
  resolver.AddConv2D(); resolver.AddMaxPool2D(); resolver.AddMean(); resolver.AddReshape();
  resolver.AddFullyConnected(); resolver.AddSoftmax(); resolver.AddShape(); resolver.AddStridedSlice();
  resolver.AddPack(); resolver.AddMul(); resolver.AddAdd(); resolver.AddLogistic();
  resolver.AddQuantize(); resolver.AddDequantize();
  vTaskDelay(pdMS_TO_TICKS(2000));
  printf("INFO,cpu_mhz=%d,arena_bytes=%u\n", CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ, (unsigned)kArenaSize);
  printf("HDR,name,input_type,model_bytes,arena_used_bytes,lat_median_us,lat_min_us,lat_max_us,acc_subset,agree_with_host\n");

  for (int m = 0; m < kNumModels; ++m) {
    const ModelEntry& e = kModels[m];
    const tflite::Model* model = tflite::GetModel(e.data);
    if (model->version() != 3) { printf("ERR,%s,schema\n", e.name); continue; }
    tflite::MicroInterpreter interp(model, resolver, tensor_arena, kArenaSize);
    if (interp.AllocateTensors() != kTfLiteOk) { printf("ERR,%s,allocate\n", e.name); continue; }
    TfLiteTensor* in = interp.input(0); TfLiteTensor* out = interp.output(0);

    // latency: same input, warm-up then timed runs of Invoke() only
    fill_input(in, signal(0));
    for (int r = 0; r < kWarmup; ++r) interp.Invoke();
    for (int r = 0; r < kRuns; ++r) {
      const int64_t t0 = esp_timer_get_time();
      if (interp.Invoke() != kTfLiteOk) { printf("ERR,%s,invoke\n", e.name); break; }
      lat[r] = esp_timer_get_time() - t0;
    }
    std::sort(lat, lat + kRuns);

    // accuracy on the 160-signal subset and agreement with the host interpreter
    int correct = 0, agree = 0;
    for (int i = 0; i < kNumTest; ++i) {
      fill_input(in, signal(i)); interp.Invoke(); const int p = argmax(out);
      correct += (p == test_y[i]); agree += (p == e.host_pred[i]);
    }
    printf("RES,%s,%s,%u,%u,%lld,%lld,%lld,%.4f,%.4f\n", e.name, in->type == kTfLiteInt8 ? "int8" : "float32",
           e.len, (unsigned)interp.arena_used_bytes(), lat[kRuns / 2], lat[0], lat[kRuns - 1],
           correct / (float)kNumTest, agree / (float)kNumTest);

#if RUN_ENERGY
    // continuous inference for 20 s, then 20 s idle; read the average current on the meter in each phase
    fill_input(in, signal(0));
    printf("ENERGY_START,%s\n", e.name); fflush(stdout);
    int n = 0; const int64_t t_end = esp_timer_get_time() + 20000000;
    while (esp_timer_get_time() < t_end) { interp.Invoke(); ++n; }
    printf("ENERGY_END,%s,invokes=%d\n", e.name, n);
    printf("IDLE_START\n"); fflush(stdout); vTaskDelay(pdMS_TO_TICKS(20000)); printf("IDLE_END\n");
#endif
    vTaskDelay(pdMS_TO_TICKS(200));
  }
  printf("DONE\n");
}
