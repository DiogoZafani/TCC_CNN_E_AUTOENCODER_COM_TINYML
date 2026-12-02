#pragma once
#include <TCCTFLMConfig.h>
#include <cstddef>
#include <cstdint>
struct InferenceResult { float score; int prediction; uint32_t clipped_values; uint32_t prepare_us; uint32_t inference_us; uint32_t postprocess_us; };
bool initializeEngine(uint8_t* arena, size_t size);
bool inferFeatures(float* features, InferenceResult& result);
size_t usedArenaBytes();
uint32_t featureCrc32(const uint8_t* bytes, size_t count);
