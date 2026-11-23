/* bench_qkernels.c - single-row-batch matmul kernels at Kimi K3.1 Pro shapes.
 *
 *   make bench                      (or: OMP_NUM_THREADS=8 ./bin/bench_kernels)
 *
 * Every format the 16 GB layout reads, on random blocks with sane fp16 scales, best of 15
 * runs after one warm-up. "Gw/s" is weights processed per second, the unit that turns
 * into CPU seconds per token: trunk 54.4 G weights, 16 x 92 experts 48.6 G weights. */
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "k3.h"

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static uint32_t rs = 1;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }

typedef void (*mm_t)(float *, const float *, const void *, int, int);
static void mm_bf16(float *y, const float *x, const void *W, int in, int out) { k3_matmul_bf16(y, x, (const uint16_t *)W, in, out); }

/* bpb = bytes per `blk` weights, doff = fp16 scale offset in the block (-1: bf16) */
static double bench(mm_t f, int in, int out, int blk, int bpb, int doff)
{
    const size_t rowb = (size_t)in / blk * bpb, n = rowb * out;
    unsigned char *W = (unsigned char *)malloc(n);
    for (size_t i = 0; i < n; i++) W[i] = (unsigned char)rnd();
    if (doff >= 0) {
        const uint16_t h = 0x1400;   /* fp16 ~6e-5: keeps every block finite */
        for (size_t b = 0; b < n / bpb; b++) memcpy(W + b * bpb + doff, &h, 2);
    } else {
        for (size_t i = 0; i < n / 2; i++) ((uint16_t *)W)[i] = (uint16_t)(0x3c00 | (rnd() & 0x83ff)) & 0xbfff;
    }
    float *x = (float *)malloc(sizeof(float) * in), *y = (float *)malloc(sizeof(float) * out);
    for (int i = 0; i < in; i++) x[i] = ((float)(rnd() % 2001) - 1000.0f) * 1e-3f;
    f(y, x, W, in, out);
    double best = 1e9;
    for (int r = 0; r < 15; r++) { const double t = now(); f(y, x, W, in, out); const double d = now() - t; if (d < best) best = d; }
    free(W); free(x); free(y);
    return best;
}

int main(void)
{
    struct { const char *name, *what; mm_t f; int in, out, blk, bpb, doff; } K[] = {
        { "bf16",    "trunk q_b 12288x1536", mm_bf16,          1536, 12288,   1,   2,  -1 },
        { "Q8_0",    "trunk 4096x7168",      k3_matmul_q8_0,   7168,  4096,  32,  34,   0 },
        { "Q4_0",    "trunk 4096x7168",      k3_matmul_q4_0,   7168,  4096,  32,  18,   0 },
        { "Q3_K",    "trunk 4096x7168",      k3_matmul_q3k,    7168,  4096, 256, 110, 108 },
        { "IQ1_S",   "expert up 3072x3584",  k3_matmul_iq1s,   3584,  3072, 256,  50,   0 },
        { "IQ2_XXS", "expert up 3072x3584",  k3_matmul_iq2xxs, 3584,  3072, 256,  66,   0 },
        { "IQ2_XXS", "expert down 3584x3072",k3_matmul_iq2xxs, 3072,  3584, 256,  66,   0 },
    };
    printf("threads %d (OMP_NUM_THREADS)\n", omp_get_max_threads());
    printf("%-8s %-22s %9s %8s %10s\n", "format", "shape (rows x in)", "ms", "Gw/s", "GB/s read");
    for (unsigned i = 0; i < sizeof K / sizeof *K; i++) {
        const double t = bench(K[i].f, K[i].in, K[i].out, K[i].blk, K[i].bpb, K[i].doff);
        const double w = (double)K[i].in * K[i].out;
        printf("%-8s %-22s %9.3f %8.2f %10.2f\n", K[i].name, K[i].what, t * 1e3, w / t / 1e9,
               w / K[i].blk * K[i].bpb / t / 1e9);
    }
    return 0;
}
