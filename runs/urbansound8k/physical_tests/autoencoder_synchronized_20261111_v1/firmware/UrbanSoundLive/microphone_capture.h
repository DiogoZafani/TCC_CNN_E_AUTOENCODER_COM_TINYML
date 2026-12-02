#pragma once
#include <stdint.h>
#include <stddef.h>
struct MicStats { uint32_t overflows=0,timeouts=0,warmupUs=0,captureUs=0; size_t receivedBytes=0; int errorCode=0; };
using CaptureWindowCallback = void (*)();
bool captureMicrophone(int32_t* audio, MicStats& stats, CaptureWindowCallback onCaptureWindowReady = nullptr);
