#pragma once
#include <cstdint>
struct ModelEntry { const char* name; const unsigned char* data; unsigned int len; const uint8_t* host_pred; };
extern const ModelEntry kModels[];
extern const int kNumModels;
