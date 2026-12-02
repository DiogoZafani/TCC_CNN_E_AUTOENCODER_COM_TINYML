// UrbanSound8K live TinyML pipeline: INMP441 -> MFCC -> INT8 model -> MQTT.
// Select CNN/autoencoder with TCC_MODEL_AE and flash one model at a time.
#include <Arduino.h>
#include <WiFi.h>
#include <MQTT.h>
#include <ArduinoJson.h>
#include <TCCTFLM.h>
#include <esp_heap_caps.h>
#include <esp_psram.h>
#include <esp_timer.h>
#include <cmath>
#include "engine.h"
#include "model_data.h"
#include "mfcc_core.h"
#include "microphone_capture.h"
#if __has_include("secrets.h")
#include "secrets.h"
#elif __has_include("../TinyMLBench/secrets.h")
#include "../TinyMLBench/secrets.h"
#else
#include "secrets.example.h"
#endif

#ifndef TCC_MARKED_TRIAL_ONLY
#define TCC_MARKED_TRIAL_ONLY 0
#endif
constexpr const char* kFirmwareVersion = TCC_MODEL_AE
  ? (TCC_MARKED_TRIAL_ONLY ? "urbansound8k-autoencoder-v1-th1250595-marked-led16" : "urbansound8k-autoencoder-v1-th1250595")
  : "urbansound8k-equal-cnn-v1-continuous-majority3-v1";
constexpr uint32_t kCaptureIntervalMs = 250;
constexpr int kGreen = 16;
MQTTClient mqtt(2048);
WiFiClient network;
String deviceId, bootId, eventTopic, statusTopic, commandTopic;
uint8_t* arena = nullptr;
int32_t* microphoneRaw = nullptr;
float* pcm = nullptr;
float* mfcc = nullptr;
float* working = nullptr;
float* logMel = nullptr;
tcc_dsp::Scratch* scratch = nullptr;
const char* arenaLocation = "internal";
bool engineReady = false, finished = false, finishRequested = false;
uint32_t seq = 0, lastNetworkAttempt = 0, lastCapture = 0;
int32_t pendingTrial = -1;
String acousticRunId;
uint32_t windowStartedMs = 0, windowEndedMs = 0;
uint8_t temporalWindowCount = 0, temporalPositiveCount = 0, trialWindowCount = 0;
float temporalMaxScore = 0.0f;
float recentScores[3] = {0.0f, 0.0f, 0.0f};
uint8_t recentPredictions[3] = {0, 0, 0};
uint8_t recentIndex = 0;
constexpr float kTemporalHighThreshold = 0.90f;
constexpr uint8_t kTemporalRequiredWindows = 2;
constexpr uint8_t kTemporalWindowLimit = 3;

void ledGreen(bool on) {
#ifdef RGB_BUILTIN
  rgbLedWrite(RGB_BUILTIN, on ? 0 : 0, on ? kGreen : 0, 0);
#else
  pinMode(LED_BUILTIN, OUTPUT); digitalWrite(LED_BUILTIN, on ? HIGH : LOW);
#endif
}

void resetTemporalState() {
  temporalWindowCount = 0; temporalPositiveCount = 0; trialWindowCount = 0; temporalMaxScore = 0.0f;
  recentIndex = 0; for (int i = 0; i < 3; ++i) { recentScores[i] = 0.0f; recentPredictions[i] = 0; }
}

void announceCaptureWindowReady() {
  windowStartedMs = millis();
  JsonDocument d; d["type"] = "capture_window_ready"; d["device_id"] = deviceId;
  d["boot_id"] = bootId; d["approach"] = kApproach; d["sample_rate_hz"] = 16000;
  d["window_index"] = trialWindowCount + 1; d["capture_start_ms"] = windowStartedMs; d["protocol_run_id"] = acousticRunId;
  if (pendingTrial >= 0) d["trial"] = pendingTrial;
  String payload; serializeJson(d, payload); Serial.println(payload);
}

void publishStatus(const char* state) {
  JsonDocument d; d["type"] = "status"; d["device_id"] = deviceId; d["boot_id"] = bootId; d["state"] = state;
  d["approach"] = kApproach; d["model_id"] = kModelId; d["training_run_id"] = kTrainingRunId;
  d["dataset_id"] = kDatasetId; d["firmware_version"] = kFirmwareVersion;
  d["capture_protocol"] = "cnn-temporal-v2-continuous-rolling-v1"; d["marked_trial_only"] = bool(TCC_MARKED_TRIAL_ONLY);
  d["protocol_run_id"] = acousticRunId; d["feature_shape"] = "20x199x1"; d["sample_rate_hz"] = 16000; d["engine_ready"] = engineReady;
  String payload; serializeJson(d, payload); Serial.println(payload);
  if (mqtt.connected()) mqtt.publish(statusTopic, payload, true, 1);
}

void finishSummary() {
  if (finished) return;
  JsonDocument d; d["type"] = "finish_summary"; d["device_id"] = deviceId; d["boot_id"] = bootId; d["approach"] = kApproach;
  d["model_id"] = kModelId; d["dataset_id"] = kDatasetId; d["type"] = "finish_summary";
  d["protocol_run_id"] = acousticRunId; d["finished_at"] = millis(); d["events_sent"] = seq; d["firmware_version"] = kFirmwareVersion;
  JsonObject hw = d["hardware"].to<JsonObject>();
  hw["chip"] = ESP.getChipModel(); hw["cpu_mhz"] = ESP.getCpuFreqMHz(); hw["firmware_bytes"] = ESP.getSketchSize();
  hw["model_bytes"] = kModelSize; hw["flash_bytes"] = ESP.getFlashChipSize();
  hw["arena_location"] = arenaLocation; hw["arena_allocated_bytes"] = kArenaBytes; hw["arena_used_bytes"] = usedArenaBytes();
  hw["internal_free_bytes"] = heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  hw["internal_min_free_bytes"] = heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  hw["psram_total_bytes"] = psramFound() ? esp_psram_get_size() : 0; hw["psram_free_bytes"] = ESP.getFreePsram();
  String payload; serializeJson(d, payload); Serial.println(payload);
  if (mqtt.connected()) {
    mqtt.publish(statusTopic, payload, false, 1);
    mqtt.publish(String("urbansound8k/") + deviceId + "/summary", payload, false, 1);
  }
  finished = true; ledGreen(false);
}

void messageReceived(String& topic, String& payload) {
  JsonDocument d; if (deserializeJson(d, payload)) return;
  if (topic != commandTopic) return;
  if (strcmp(d["command"] | "", "finish_run") == 0) finishRequested = true;
}

void readSerialCommands() {
  static String line;
  while (Serial.available()) {
    const char c = static_cast<char>(Serial.read());
    if (c == '\n') {
      JsonDocument d;
      if (!deserializeJson(d, line)) {
        const char* command = d["command"] | "";
        if (strcmp(command, "finish_run") == 0) finishRequested = true;
        if (strcmp(command, "status") == 0) publishStatus("online");
        if (strcmp(command, "start_run") == 0 && pendingTrial < 0) {
          acousticRunId = d["run_id"] | ""; finished = false; finishRequested = false; resetTemporalState(); publishStatus("online");
        }
        if (strcmp(command, "mark_trial") == 0) {
          pendingTrial = d["trial"] | -1; resetTemporalState();
          JsonDocument ack;
          ack["type"] = "ready"; ack["device_id"] = deviceId; ack["approach"] = kApproach; ack["trial"] = pendingTrial;
          String ready; serializeJson(ack, ready); Serial.println(ready);
        }
      }
      line = "";
    } else if (c != '\r' && line.length() < 256) {
      line += c;
    }
  }
}

void maintainNetwork() {
  if (WiFi.status() != WL_CONNECTED || !mqtt.connected()) {
    if (millis() - lastNetworkAttempt < 5000) return;
    lastNetworkAttempt = millis();
    if (WiFi.status() != WL_CONNECTED) { WiFi.reconnect(); return; }
    if (mqtt.connect(deviceId.c_str(), MQTT_USER, MQTT_PASSWORD)) {
      mqtt.subscribe(commandTopic, 1); publishStatus("online");
    }
  } else mqtt.loop();
}

bool captureAndPublish() {
  if (finished || !engineReady) return false;
  MicStats mic{};
  const int64_t captureStart = esp_timer_get_time();
  if (!captureMicrophone(microphoneRaw, mic, announceCaptureWindowReady)) return false;
  windowEndedMs = millis();
  const uint32_t captureUs = esp_timer_get_time() - captureStart;
  const int64_t convertStart = esp_timer_get_time();
  uint32_t saturated = 0;
  float sum = 0.0f, sumSquares = 0.0f, peak = 0.0f;
  for (size_t i = 0; i < 48000; ++i) {
    if (microphoneRaw[i] >= 0x7fffff00 || microphoneRaw[i] <= -0x7fffff00) ++saturated;
    pcm[i] = static_cast<float>(microphoneRaw[i] >> 16) / 32768.0f;
    sum += pcm[i]; sumSquares += pcm[i] * pcm[i]; peak = std::max(peak, std::fabs(pcm[i]));
  }
  const float dc = sum / 48000.0f;
  const float rms = std::sqrt(sumSquares / 48000.0f);
  const float acRms = std::sqrt(std::max(0.0f, rms * rms - dc * dc));
  const uint32_t conversionUs = esp_timer_get_time() - convertStart;
  const int64_t dspStart = esp_timer_get_time();
  if (!tcc_dsp::compute(pcm, 48000, mfcc, logMel, scratch, [](){ delay(1); })) return false;
  const uint32_t dspUs = esp_timer_get_time() - dspStart;
  InferenceResult result{};
  const uint32_t inferenceStart = esp_timer_get_time();
  if (!inferFeatures(mfcc, result)) return false;
  const uint32_t totalUs = esp_timer_get_time() - inferenceStart + captureUs + conversionUs + dspUs;
  const int windowPrediction = result.prediction == 1 ? 1 : 0;
  recentPredictions[recentIndex] = windowPrediction;
  recentScores[recentIndex] = result.score;
  recentIndex = (recentIndex + 1) % kTemporalWindowLimit;
  if (temporalWindowCount < kTemporalWindowLimit) ++temporalWindowCount;
  temporalPositiveCount = 0; temporalMaxScore = 0.0f;
  for (uint8_t i = 0; i < temporalWindowCount; ++i) {
    temporalPositiveCount += recentPredictions[i];
    temporalMaxScore = std::max(temporalMaxScore, recentScores[i]);
  }
  const int temporalPrediction = (temporalMaxScore >= kTemporalHighThreshold || (temporalWindowCount >= kTemporalWindowLimit && temporalPositiveCount >= kTemporalRequiredWindows)) ? 1 : 0;
  ledGreen(temporalPrediction == 1);
  JsonDocument d;
  d["schema_version"] = 1; d["type"] = "event"; d["device_id"] = deviceId; d["boot_id"] = bootId; d["seq"] = seq++;
  d["approach"] = kApproach; d["model_id"] = kModelId; d["dataset_id"] = kDatasetId; d["prediction"] = temporalPrediction; d["window_prediction"] = windowPrediction; d["temporal_prediction"] = temporalPrediction; d["temporal_windows"] = temporalWindowCount; d["temporal_positive_windows"] = temporalPositiveCount; d["temporal_max_score"] = temporalMaxScore; d["temporal_low_threshold"] = kThreshold; d["temporal_high_threshold"] = kTemporalHighThreshold; d["temporal_rule"] = "rolling_high_score_or_two_of_three_low";
  if (pendingTrial >= 0) { d["test_trial"] = pendingTrial; trialWindowCount++; if (trialWindowCount >= kTemporalWindowLimit) pendingTrial = -1; }
  d["temporal_ready"] = temporalWindowCount >= kTemporalWindowLimit; d["score"] = result.score; d["threshold"] = kThreshold; d["score_type"] = TCC_MODEL_AE ? "mse_reconstrucao" : "probabilidade_sirene";
  d["timestamp"] = millis(); d["window_index"] = trialWindowCount;
  d["protocol_run_id"] = acousticRunId; d["capture_start_ms"] = windowStartedMs; d["capture_end_ms"] = windowEndedMs;
  JsonObject timing = d["latency"].to<JsonObject>(); timing["capture_us"] = captureUs; timing["conversion_us"] = conversionUs;
  timing["mfcc_us"] = dspUs; timing["prepare_us"] = result.prepare_us; timing["inference_us"] = result.inference_us;
  timing["postprocess_us"] = result.postprocess_us; timing["total_us"] = totalUs;
  JsonObject quality = d["audio_quality"].to<JsonObject>(); quality["saturated_samples"] = saturated;
  quality["quantized_clipped_values"] = result.clipped_values;
  quality["i2s_overflows"] = mic.overflows; quality["i2s_timeouts"] = mic.timeouts; quality["warnings"] = (saturated || mic.overflows || mic.timeouts) ? "verificar_audio" : "";
  quality["rms_full_scale"] = rms; quality["ac_rms_full_scale"] = acRms;
  quality["peak_full_scale"] = peak; quality["dc_offset_full_scale"] = dc;
  JsonObject hw = d["hardware"].to<JsonObject>(); hw["arena_used_bytes"] = usedArenaBytes(); hw["arena_allocated_bytes"] = kArenaBytes;
  hw["internal_free_bytes"] = heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT); hw["internal_min_free_bytes"] = heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  hw["psram_total_bytes"] = psramFound() ? esp_psram_get_size() : 0; hw["psram_free_bytes"] = ESP.getFreePsram(); hw["model_bytes"] = kModelSize; hw["firmware_bytes"] = ESP.getSketchSize(); hw["rssi_dbm"] = WiFi.RSSI();
  String payload; serializeJson(d, payload);
  Serial.println(payload);
  Serial.printf("event seq=%lu prediction=%d score=%.6f mqtt=%d\n",
                static_cast<unsigned long>(seq - 1), result.prediction,
                static_cast<double>(result.score), mqtt.connected() ? 1 : 0);
  return !mqtt.connected() || mqtt.publish(eventTopic, payload, false, 1);
}

void setup() {
  Serial.begin(115200); WiFi.mode(WIFI_STA); WiFi.setAutoReconnect(true); WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  uint64_t mac = ESP.getEfuseMac(); char id[32]; snprintf(id, sizeof(id), "esp32-%012llx", (unsigned long long)mac); deviceId = id;
  char boot[33]; snprintf(boot, sizeof(boot), "%08lx%08lx%08lx%08lx", (unsigned long)esp_random(), (unsigned long)esp_random(), (unsigned long)esp_random(), (unsigned long)esp_random()); bootId = boot;
  eventTopic = String("urbansound8k/") + deviceId + "/event"; statusTopic = String("urbansound8k/") + deviceId + "/status"; commandTopic = String("urbansound8k/") + deviceId + "/command";
  mqtt.begin(MQTT_HOST, MQTT_PORT, network); mqtt.setTimeout(1000); mqtt.setKeepAlive(30); mqtt.onMessage(messageReceived);
  arena = static_cast<uint8_t*>(heap_caps_aligned_alloc(16, kArenaBytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
  if (!arena && psramFound()) { arena = static_cast<uint8_t*>(heap_caps_aligned_alloc(16, kArenaBytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT)); arenaLocation = "psram"; }
  microphoneRaw = static_cast<int32_t*>(heap_caps_malloc(48000 * sizeof(int32_t), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
  pcm = static_cast<float*>(heap_caps_malloc(48000 * sizeof(float), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
  mfcc = static_cast<float*>(heap_caps_malloc(kFeatureCount * sizeof(float), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
  working = mfcc; logMel = static_cast<float*>(heap_caps_malloc(128 * 199 * sizeof(float), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
  scratch = static_cast<tcc_dsp::Scratch*>(heap_caps_malloc(sizeof(tcc_dsp::Scratch), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
  engineReady = arena && microphoneRaw && pcm && mfcc && logMel && scratch && initializeEngine(arena, kArenaBytes);
  ledGreen(false);
  Serial.printf("UrbanSoundLive approach=%s model=%s engine_ready=%d arena=%s model_bytes=%lu\n",
                kApproach, kModelId, engineReady ? 1 : 0, arenaLocation,
                static_cast<unsigned long>(kModelSize));
  publishStatus("boot");
}

void loop() {
  readSerialCommands();
  maintainNetwork();
  if (finishRequested) finishSummary();
  const bool captureRequested = !TCC_MARKED_TRIAL_ONLY || pendingTrial >= 0;
  if (!finished && captureRequested && millis() - lastCapture >= kCaptureIntervalMs) {
    lastCapture = millis();
    captureAndPublish();
  }
  delay(1);
}
