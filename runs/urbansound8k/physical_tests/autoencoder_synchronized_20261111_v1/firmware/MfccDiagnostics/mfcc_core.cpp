#include "mfcc_core.h"
#include "generated/mfcc_tables.h"
#include <cmath>

namespace tcc_dsp {
// Mixed-radix decimation in time, fixed 480 = 2^5 * 3 * 5.
// Tables are generated once from the audited Python contract; no DSP library defaults.
static void fft(Complex* out, const Complex* in, size_t stride, size_t n) {
  if (n == 1) { out[0] = *in; return; }
  const size_t radix = n % 2 == 0 ? 2 : (n % 3 == 0 ? 3 : 5);
  const size_t m = n / radix;
  for (size_t j = 0; j < radix; ++j) fft(out + j * m, in + j * stride, stride * radix, m);
  for (size_t k = 0; k < m; ++k) {
    Complex terms[5];
    for (size_t j = 0; j < radix; ++j) terms[j] = out[j * m + k];
    for (size_t q = 0; q < radix; ++q) {
      float real = 0, imag = 0;
      for (size_t j = 0; j < radix; ++j) {
        const size_t t = (j * (k + q * m) * (kFft / n)) % kFft;
        const float wr = tables::twiddleReal[t], wi = tables::twiddleImag[t];
        real += terms[j].real * wr - terms[j].imag * wi;
        imag += terms[j].real * wi + terms[j].imag * wr;
      }
      out[q * m + k] = {real, imag};
    }
  }
}

bool compute(const float* audio, size_t samples, float* mfcc, float* logMel,
             Scratch* scratch, void (*yieldCallback)()) {
  if (!audio || !mfcc || !logMel || !scratch || samples != kSamples) return false;
  for (size_t i = 0; i < samples; ++i) if (!std::isfinite(audio[i])) return false;
  float maximum = -100.0f;
  for (size_t frame = 0; frame < kFrames; ++frame) {
    for (size_t i = 0; i < kFft; ++i)
      scratch->input[i] = {audio[frame * 240 + i] * tables::window[i], 0.0f};
    fft(scratch->output, scratch->input, 1, kFft);
    for (size_t b = 0; b < kBins; ++b) {
      const Complex z = scratch->output[b];
      scratch->power[b] = z.real * z.real + z.imag * z.imag;
    }
    for (size_t mel = 0; mel < kMels; ++mel) {
      float energy = 0;
      for (size_t j = tables::melOffsets[mel]; j < tables::melOffsets[mel + 1]; ++j)
        energy += scratch->power[tables::melBins[j]] * tables::melWeights[j];
      if (!std::isfinite(energy)) return false;
      const float db = 10.0f * log10f(energy > 1e-10f ? energy : 1e-10f);
      logMel[mel * kFrames + frame] = db;
      if (db > maximum) maximum = db;
    }
    if (yieldCallback && frame % 8 == 0) yieldCallback();
  }
  const float floor = maximum - 80.0f;  // global over 3 seconds, never per-frame
  for (size_t i = 0; i < kMels * kFrames; ++i) if (logMel[i] < floor) logMel[i] = floor;
  for (size_t coefficient = 0; coefficient < kCoefficients; ++coefficient) {
    for (size_t frame = 0; frame < kFrames; ++frame) {
      double sum = 0; // limit accumulation error of the direct orthonormal DCT
      for (size_t mel = 0; mel < kMels; ++mel)
        sum += static_cast<double>(logMel[mel * kFrames + frame]) * tables::dct[coefficient * kMels + mel];
      mfcc[coefficient * kFrames + frame] = static_cast<float>(sum);
      if (!std::isfinite(mfcc[coefficient * kFrames + frame])) return false;
    }
    if (yieldCallback) yieldCallback();
  }
  return true;
}
}
