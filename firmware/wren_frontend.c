// Wren front end, implementation. Frame length 512, hop 320, Hanning window, rfft power spectrum, 40 triangular mel filters, ln(x+1e-8).
// The 512-point real FFT is done as a 256-point complex FFT plus a split step, which halves the work; the twiddle factors are computed on the first call.
#include "wren_frontend.h"

#include <math.h>

#include "wren_frontend_tables.h"

#define NC (WREN_N_FFT / 2)      // 256-point complex FFT

static float tw_re[NC / 2], tw_im[NC / 2];      // twiddle factors of the 256-point FFT, e^{-2πik/256}
static float sp_re[NC + 1], sp_im[NC + 1];      // for the split step: e^{-2πik/512}, k=0..256
static uint16_t bitrev[NC];
static int ready = 0;

static void init_tables(void) {
    const double PI = 3.14159265358979323846;
    for (int k = 0; k < NC / 2; k++) {
        tw_re[k] = (float)cos(-2.0 * PI * k / NC);
        tw_im[k] = (float)sin(-2.0 * PI * k / NC);
    }
    for (int k = 0; k <= NC; k++) {
        sp_re[k] = (float)cos(-2.0 * PI * k / WREN_N_FFT);
        sp_im[k] = (float)sin(-2.0 * PI * k / WREN_N_FFT);
    }
    int bits = 0;
    while ((1 << bits) < NC) bits++;
    for (int i = 0; i < NC; i++) {
        int r = 0;
        for (int b = 0; b < bits; b++) r |= ((i >> b) & 1) << (bits - 1 - b);
        bitrev[i] = (uint16_t)r;
    }
    ready = 1;
}

static void fft256(float *re, float *im) {
    for (int i = 0; i < NC; i++) {
        int j = bitrev[i];
        if (j > i) {
            float t = re[i]; re[i] = re[j]; re[j] = t;
            t = im[i]; im[i] = im[j]; im[j] = t;
        }
    }
    for (int len = 2; len <= NC; len <<= 1) {
        int half = len >> 1, step = NC / len;
        for (int s = 0; s < NC; s += len) {
            for (int k = 0; k < half; k++) {
                float wr = tw_re[k * step], wi = tw_im[k * step];
                int a = s + k, b = a + half;
                float xr = re[b] * wr - im[b] * wi;
                float xi = re[b] * wi + im[b] * wr;
                re[b] = re[a] - xr; im[b] = im[a] - xi;
                re[a] += xr;        im[a] += xi;
            }
        }
    }
}

// frame: 512 windowed real samples → pw[257] power spectrum
static void power_spectrum(const float *frame, float *pw) {
    static float zr[NC], zi[NC];                       // static: the task stack on the watch is small, so keep this off the stack (not reentrant)
    for (int n = 0; n < NC; n++) { zr[n] = frame[2 * n]; zi[n] = frame[2 * n + 1]; }
    fft256(zr, zi);
    for (int k = 0; k <= NC; k++) {
        int a = k % NC, b = (NC - k) % NC;
        // E = (Z[k] + conj(Z[N-k]))/2 ; O = (Z[k] - conj(Z[N-k]))/(2i)
        float er = 0.5f * (zr[a] + zr[b]), ei = 0.5f * (zi[a] - zi[b]);
        float or_ = 0.5f * (zi[a] + zi[b]), oi = -0.5f * (zr[a] - zr[b]);
        float xr = er + sp_re[k] * or_ - sp_im[k] * oi;
        float xi = ei + sp_re[k] * oi + sp_im[k] * or_;
        pw[k] = xr * xr + xi * xi;
    }
}

static void logmel_core(const float *x, float scale, const int16_t *pcm, float *out) {
    if (!ready) init_tables();
    static float frame[WREN_N_FFT], pw[NC + 1];
    for (int f = 0; f < WREN_N_FRAMES; f++) {
        int o = f * WREN_HOP;
        if (pcm) {
            for (int n = 0; n < WREN_N_FFT; n++) frame[n] = (float)pcm[o + n] * scale * wren_window[n];
        } else {
            for (int n = 0; n < WREN_N_FFT; n++) frame[n] = x[o + n] * wren_window[n];
        }
        power_spectrum(frame, pw);
        for (int m = 0; m < WREN_N_MELS; m++) {
            const float *w = &wren_mel_w[wren_mel_off[m]];
            const float *p = &pw[wren_mel_start[m]];
            float acc = 0.f;
            for (int j = 0; j < wren_mel_len[m]; j++) acc += w[j] * p[j];
            out[f * WREN_N_MELS + m] = logf(acc + 1e-8f);
        }
    }
}

void wren_logmel_i16(const int16_t *pcm, float *out) { logmel_core(0, 1.0f / 32768.0f, pcm, out); }
void wren_logmel_f32(const float *x, float *out) { logmel_core(x, 1.0f, 0, out); }
