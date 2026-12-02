#pragma once
#include <stddef.h>
#include <stdint.h>

namespace tcc_dsp {
constexpr size_t kSamples = 48000, kFft = 480, kBins = 241;
constexpr size_t kFrames = 199, kMels = 128, kCoefficients = 20;
constexpr size_t kFeatures = kFrames * kCoefficients;
struct Complex { float real, imag; };
struct Scratch { Complex input[kFft], output[kFft]; float power[kBins]; };
// Scratch/output may be internal SRAM, logMel in PSRAM. No internal allocation.
// Audio is already mono 16 kHz float32. No resampling, gain, DC removal or I2S.
bool compute(const float* audio, size_t samples, float* mfcc, float* logMel,
             Scratch* scratch, void (*yieldCallback)() = nullptr);
}
