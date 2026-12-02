#include "mfcc_core.h"

extern "C" int tcc_urbansound8k_mfcc(const float* audio, size_t samples, float* output) {
  static tcc_dsp::Scratch scratch{};
  static float log_mel[tcc_dsp::kMels * tcc_dsp::kFrames];
  return tcc_dsp::compute(audio, samples, output, log_mel, &scratch, nullptr) ? 0 : 1;
}
