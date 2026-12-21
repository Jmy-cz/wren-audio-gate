// Front-end parity check: reads N seconds of raw int16 audio, writes logmel float32
#include <stdio.h>
#include <stdlib.h>
#include "wren_frontend.h"
int main(int argc, char **argv) {
    FILE *f = fopen(argv[1], "rb"), *g = fopen(argv[2], "wb");
    static int16_t pcm[WREN_SR]; static float out[49 * 40];
    int n = 0;
    while (fread(pcm, 2, WREN_SR, f) == WREN_SR) { wren_logmel_i16(pcm, out); fwrite(out, 4, 49 * 40, g); n++; }
    fclose(f); fclose(g); printf("%d seconds\n", n); return 0;
}
