// Wren inference on the watch (TFLite Micro + ESP-NN). 1 s of 16 kHz mono → 5 class probabilities; "keep" = clear speech.
#pragma once
#include <stddef.h>
#include <stdint.h>

struct WrenResult {
  float p[5];          // silence, noise, music, unclear_speech, clear_speech
  float keep;          // = p[4]
  int cls;             // argmax class
  uint32_t us_fe;      // front-end time (logmel + quantisation), µs
  uint32_t us_nn;      // model time, µs
};

bool wren_begin();                                   // builds the interpreter; returns false on failure (see the serial log)
bool wren_run(const int16_t* pcm, WrenResult* r);    // pcm: 16000 samples
// takes 1 s of the left channel from an interleaved left/right ring buffer (starting at frame `frame`) and runs on it; mask = number of int16 values in the ring buffer - 1
bool wren_run_ring(const int16_t* ring, uint32_t mask, uint32_t frame, WrenResult* r);
size_t wren_arena_used();
const char* wren_status();                           // "ready: ..." or "failed: <reason>"
bool wren_arena_internal();
void wren_bench(int rounds);                         // prints to serial: outputs for the parity test vectors, difference from the PC reference, mean timing
