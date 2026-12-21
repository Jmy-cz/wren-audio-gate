// Wren front end: 1 s of 16 kHz mono → logmel[49][40], matching features.py step by step.
// Plain C99 with no platform libraries (shared by the ESP32-S3 watch and other microcontrollers).
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WREN_SR 16000

// pcm: 16000 int16 samples (÷32768 to float, the same as soundfile reading a wav during training); out: 49*40 floats, one row per frame
void wren_logmel_i16(const int16_t *pcm, float *out);
// x: 16000 floats (-1 to 1)
void wren_logmel_f32(const float *x, float *out);

#ifdef __cplusplus
}
#endif
