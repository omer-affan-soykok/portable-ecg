/* ESP32 Wi-Fi protocol simulator, NOT AD8232 acquisition firmware.
 * Generates illustrative arbitrary-unit samples at nominal 250 Hz.
 * No ADC/electrode inputs are read. Hardware timing is not validated.
 */
#include <WiFi.h>
#include <WiFiUdp.h>
#include <esp_system.h>
#include <math.h>
#include "config.h"

static WiFiUDP udp;
static constexpr uint32_t PERIOD_US = 4000;
static constexpr size_t BATCH = 25;
static char sessionId[40];
static float samples[BATCH];
static size_t used = 0;
static uint32_t sequence = 0;
static uint32_t sampleIndex = 0;
static uint32_t nextSampleUs = 0;
static uint32_t lastWifiAttemptMs = 0;
static bool streaming = false;

void newSession() {
  snprintf(sessionId, sizeof(sessionId), "esp32sim_%08lx_%08lx",
           (unsigned long)esp_random(), (unsigned long)esp_random());
  sequence = sampleIndex = 0;
  used = 0;
  nextSampleUs = micros();
  Serial.printf("Synthetic session %s\n", sessionId);
}

float syntheticSample(uint32_t index) {
  const float t = index / 250.0f;
  const float phase = fmodf(t, 60.0f / 72.0f);
  float value = 0.025f * sinf(2.0f * PI * 0.3f * t);
  const float centers[] = {0.15f, 0.29f, 0.31f, 0.34f, 0.53f};
  const float widths[] = {0.025f, 0.008f, 0.009f, 0.012f, 0.05f};
  const float amplitudes[] = {0.1f, -0.15f, 1.0f, -0.22f, 0.2f};
  for (size_t i = 0; i < 5; ++i) {
    const float x = (phase - centers[i]) / widths[i];
    value += amplitudes[i] * expf(-0.5f * x * x);
  }
  return value;
}

void sendBatch() {
  char payload[1600];
  int offset = snprintf(payload, sizeof(payload),
      "{\"version\":1,\"session_id\":\"%s\",\"sequence\":%lu,"
      "\"first_sample\":%lu,\"sample_rate_hz\":250,\"units\":\"a.u.\","
      "\"lead_off\":null,\"samples\":[",
      sessionId, (unsigned long)sequence, (unsigned long)(sampleIndex - BATCH));
  for (size_t i = 0; i < BATCH; ++i) {
    if (offset < 0 || (size_t)offset >= sizeof(payload)) return;
    int written = snprintf(payload + offset, sizeof(payload) - offset,
                           i ? ",%.6f" : "%.6f", samples[i]);
    if (written < 0 || (size_t)written >= sizeof(payload) - offset) return;
    offset += written;
  }
  if (offset < 0 || (size_t)offset + 3 > sizeof(payload)) return;
  payload[offset++] = ']';
  payload[offset++] = '}';
  payload[offset] = '\0';
  if (udp.beginPacket(ECG_RECEIVER_IP, ECG_RECEIVER_PORT)) {
    udp.write((const uint8_t *)payload, offset);
    if (!udp.endPacket()) Serial.println("UDP send failed");
  }
  // Advance even when send fails: the receiver must observe the lost range.
  ++sequence;
}

void setup() {
  Serial.begin(115200);
  WiFi.mode(WIFI_STA);
  WiFi.begin(ECG_WIFI_SSID, ECG_WIFI_PASSWORD);
  lastWifiAttemptMs = millis();
}

void loop() {
  if (WiFi.status() != WL_CONNECTED) {
    if (streaming) udp.stop();
    streaming = false;
    if ((uint32_t)(millis() - lastWifiAttemptMs) >= 10000) {
      WiFi.reconnect();
      lastWifiAttemptMs = millis();
    }
    delay(1);
    return;
  }
  if (!streaming) {
    if (!udp.begin(0)) { delay(100); return; }
    newSession();
    streaming = true;
  }
  const uint32_t now = micros();
  if ((int32_t)(now - nextSampleUs) < 0) { delay(1); return; }
  // Do not fabricate a burst of samples after scheduling stalls. Restart the
  // synthetic timebase with a new session so discontinuity remains explicit.
  if ((uint32_t)(now - nextSampleUs) >= PERIOD_US) {
    Serial.println("Scheduling overrun: starting a new synthetic session");
    newSession();
    return;
  }
  samples[used++] = syntheticSample(sampleIndex++);
  nextSampleUs += PERIOD_US;
  if (used == BATCH) { sendBatch(); used = 0; }
  // Avoid index overflow and long-running floating-point time loss.
  if (sampleIndex >= 250UL * 3600UL) newSession();
}
