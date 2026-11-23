/* test_qblock.c - the Q8_0 / Q4_0 / Q3_K trunk kernels and the IQ1_S / IQ2_XXS experts.
 *
 * 1. Each kernel agrees with a reference built from first principles: dequantise every
 *    weight block (k3_dequant_blocks), quantise the activation exactly as the kernel's
 *    contract says (int8 per 32, scale absmax/127, round half to even), and accumulate
 *    sum_b dw*dx*sum_i wq*xq in double. Any layout error (nibble order, scale position,
 *    block stride) gives errors of order 1, not 1e-12.
 * 2. Nibble order is pinned by a hand-built block: element j must decode from the LOW
 *    nibble of qs[j] and element j+16 from the HIGH nibble (ggml's layout).
 * 3. A digest of every output bit is printed. The Makefile builds this test twice,
 *    once native (AVX2) and once with AVX2 disabled, and requires identical digests:
 *    the integer block sums make the two paths bit-identical by construction.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "k3.h"

static uint32_t rs = 2463534242u;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }

static uint16_t f2h(float f)   /* round-to-nearest float -> half for test data only */
{
    union { float f; uint32_t u; } v; v.f = f;
    const uint32_t s = (v.u >> 16) & 0x8000u;
    int e = (int)((v.u >> 23) & 0xff) - 127 + 15;
    uint32_t m = v.u & 0x7fffffu;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7c00u);
    uint32_t h = s | ((uint32_t)e << 10) | (m >> 13);
    if (m & 0x1000u) h++;
    return (uint16_t)h;
}

static double ref_row(const unsigned char *row, int wdt, const float *x, int in)
{
    float *w = (float *)malloc((size_t)in * sizeof(float));
    k3_dequant_blocks(w, row, wdt, in);
    double acc = 0.0;
    for (int b = 0; b < in / 32; b++) {
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) if (fabsf(x[b * 32 + i]) > amax) amax = fabsf(x[b * 32 + i]);
        const float dx = amax / 127.0f, id = dx > 0 ? 1.0f / dx : 0.0f;
        double s = 0.0;
        for (int i = 0; i < 32; i++)
            s += (double)w[b * 32 + i] * (double)lrintf(x[b * 32 + i] * id);
        acc += s * (double)dx;
    }
    free(w);
    return acc;
}

/* IQ1_S reference: dequantise with k3_dequant_iq1s (pinned to ggml by the fixture
 * check), then the same int8-per-32 activation contract as Q8_0. */
static int run_iq1s(int in, int out, uint64_t *digest)
{
    const size_t rowb = (size_t)(in / 256) * 50;
    unsigned char *W = (unsigned char *)malloc(rowb * out);
    for (size_t i = 0; i < rowb * out; i++) W[i] = (unsigned char)rnd();
    for (int o = 0; o < out; o++)
        for (int sb = 0; sb < in / 256; sb++) {
            const uint16_t h = f2h((float)((rnd() % 1000) + 1) * 3e-5f);
            memcpy(W + o * rowb + (size_t)sb * 50, &h, 2);
        }
    float *x = (float *)malloc((size_t)in * sizeof(float));
    for (int i = 0; i < in; i++) x[i] = ((float)(rnd() % 20001) - 10000.0f) * 1e-4f;
    float *y = (float *)malloc((size_t)out * sizeof(float));
    float *w = (float *)malloc((size_t)in * sizeof(float));
    k3_matmul_iq1s(y, x, W, in, out);
    double worst = 0.0;
    for (int o = 0; o < out; o++) {
        k3_dequant_iq1s(w, W + o * rowb, in);
        double acc = 0.0;
        for (int b = 0; b < in / 32; b++) {
            float amax = 0.0f;
            for (int i = 0; i < 32; i++) if (fabsf(x[b * 32 + i]) > amax) amax = fabsf(x[b * 32 + i]);
            const float dx = amax / 127.0f, id = dx > 0 ? 1.0f / dx : 0.0f;
            double s = 0.0;
            for (int i = 0; i < 32; i++) s += (double)w[b * 32 + i] * (double)lrintf(x[b * 32 + i] * id);
            acc += s * (double)dx;
        }
        const double e = fabs((double)y[o] - acc) / (fabs(acc) + 1e-6);
        if (e > worst) worst = e;
        uint32_t bits; memcpy(&bits, &y[o], 4);
        *digest = (*digest ^ bits) * 1099511628211ull;
    }
    const int ok = worst < 1e-5;
    printf("  IQ1_S %5d x %-5d  max rel err vs dequantised reference %.2e  %s\n",
           out, in, worst, ok ? "PASS" : "FAIL");
    free(W); free(x); free(y); free(w);
    return ok;
}

/* Q3_K (trunk) and IQ2_XXS (experts): random block bytes with sane fp16 scales, checked
 * against dequantise-then-int8-activation in double. bpb = bytes per 256, doff = offset
 * of the fp16 d inside the block. */
static int run_256(const char *name, int in, int out, int bpb, int doff,
                   void (*mm)(float *, const float *, const void *, int, int),
                   void (*dq)(float *, const void *, int64_t), uint64_t *digest)
{
    const size_t rowb = (size_t)(in / 256) * bpb;
    unsigned char *W = (unsigned char *)malloc(rowb * out);
    for (size_t i = 0; i < rowb * out; i++) W[i] = (unsigned char)rnd();
    for (int o = 0; o < out; o++)
        for (int sb = 0; sb < in / 256; sb++) {
            const uint16_t h = f2h((float)((rnd() % 1000) + 1) * 3e-5f * ((rnd() & 1) ? 1 : -1));
            memcpy(W + o * rowb + (size_t)sb * bpb + doff, &h, 2);
        }
    float *x = (float *)malloc((size_t)in * sizeof(float));
    for (int i = 0; i < in; i++) x[i] = ((float)(rnd() % 20001) - 10000.0f) * 1e-4f;
    float *y = (float *)malloc((size_t)out * sizeof(float));
    float *w = (float *)malloc((size_t)in * sizeof(float));
    mm(y, x, W, in, out);
    double worst = 0.0;
    for (int o = 0; o < out; o++) {
        dq(w, W + o * rowb, in);
        double acc = 0.0;
        for (int b = 0; b < in / 32; b++) {
            float amax = 0.0f;
            for (int i = 0; i < 32; i++) if (fabsf(x[b * 32 + i]) > amax) amax = fabsf(x[b * 32 + i]);
            const float dx = amax / 127.0f, id = dx > 0 ? 1.0f / dx : 0.0f;
            double s = 0.0;
            for (int i = 0; i < 32; i++) s += (double)w[b * 32 + i] * (double)lrintf(x[b * 32 + i] * id);
            acc += s * (double)dx;
        }
        const double e = fabs((double)y[o] - acc) / (fabs(acc) + 1e-6);
        if (e > worst) worst = e;
        uint32_t bits; memcpy(&bits, &y[o], 4);
        *digest = (*digest ^ bits) * 1099511628211ull;
    }
    const int ok = worst < 1e-5;
    printf("  %-7s %5d x %-5d  max rel err vs dequantised reference %.2e  %s\n",
           name, out, in, worst, ok ? "PASS" : "FAIL");
    free(W); free(x); free(y); free(w);
    return ok;
}

/* decode of blocks quantised by ggml must equal ggml's own dequantisation, bit for bit */
static int fixture_check(const char *path, const char *name, int nbytes,
                         void (*dq)(float *, const void *, int64_t))
{
    FILE *f = fopen(path, "rb");
    unsigned char blk[512]; float want[1024], got[1024];
    int ok = f && fread(blk, 1, (size_t)nbytes, f) == (size_t)nbytes && fread(want, 4, 1024, f) == 1024;
    if (f) fclose(f);
    if (ok) { dq(got, blk, 1024); ok = memcmp(got, want, sizeof got) == 0; }
    printf("  %s decode == ggml dequantize_row (%s): %s\n", name, path, ok ? "PASS" : "FAIL");
    return ok;
}

static int run(int wdt, const char *name, int in, int out, uint64_t *digest)
{
    const int bsz = wdt == K3_WQ8_0 ? 34 : 18;
    const size_t rowb = (size_t)(in / 32) * bsz;
    unsigned char *W = (unsigned char *)malloc(rowb * out);
    for (size_t i = 0; i < rowb * out; i++) W[i] = (unsigned char)rnd();
    for (int o = 0; o < out; o++)
        for (int b = 0; b < in / 32; b++) {
            const float d = (float)((rnd() % 1000) + 1) * 1e-5f * ((rnd() & 1) ? 1 : -1);
            const uint16_t h = f2h(d);
            memcpy(W + o * rowb + (size_t)b * bsz, &h, 2);
        }
    float *x = (float *)malloc((size_t)in * sizeof(float));
    for (int i = 0; i < in; i++) x[i] = ((float)(rnd() % 20001) - 10000.0f) * 1e-4f;
    float *y = (float *)malloc((size_t)out * sizeof(float));
    if (wdt == K3_WQ8_0) k3_matmul_q8_0(y, x, W, in, out);
    else                 k3_matmul_q4_0(y, x, W, in, out);
    double worst = 0.0;
    for (int o = 0; o < out; o++) {
        const double r = ref_row(W + o * rowb, wdt, x, in);
        const double e = fabs((double)y[o] - r) / (fabs(r) + 1e-6);
        if (e > worst) worst = e;
        uint32_t bits; memcpy(&bits, &y[o], 4);
        *digest = (*digest ^ bits) * 1099511628211ull;
    }
    const int ok = worst < 1e-6;
    printf("  %-5s %5d x %-5d  max rel err vs dequantised reference %.2e  %s\n",
           name, out, in, worst, ok ? "PASS" : "FAIL");
    free(W); free(x); free(y);
    return ok;
}

int main(int argc, char **argv)
{
    const char *fixture = argc > 1 ? argv[1] : "tests/fixtures/iq1s_ggml.bin";
    int ok = 1;
    uint64_t digest = 1469598103934665603ull;

    /* nibble order: element j = low nibble of qs[j], element j+16 = high nibble */
    unsigned char blk[18]; const uint16_t one = f2h(1.0f);
    memcpy(blk, &one, 2);
    for (int j = 0; j < 16; j++) blk[2 + j] = (unsigned char)((j & 0xf) | ((15 - j) << 4));
    float deq[32]; k3_dequant_blocks(deq, blk, K3_WQ4_0, 32);
    int nib_ok = 1;
    for (int j = 0; j < 16; j++)
        if (deq[j] != (float)(j - 8) || deq[j + 16] != (float)(15 - j - 8)) nib_ok = 0;
    printf("  Q4_0 nibble order (low = j, high = j+16): %s\n", nib_ok ? "PASS" : "FAIL");
    ok &= nib_ok;

    const int shapes[][2] = { {7168, 96}, {1536, 64}, {512, 128}, {33792, 8} };
    for (unsigned s = 0; s < sizeof shapes / sizeof *shapes; s++) {
        ok &= run(K3_WQ8_0, "Q8_0", shapes[s][0], shapes[s][1], &digest);
        ok &= run(K3_WQ4_0, "Q4_0", shapes[s][0], shapes[s][1], &digest);
    }
    /* IQ1_S decode pinned to ggml: 4 blocks and ggml's dequantize_row_iq1_s output */
    {
        FILE *f = fopen(fixture, "rb");
        unsigned char blk[200]; float want[1024], got[1024];
        int fx_ok = f && fread(blk, 1, 200, f) == 200 && fread(want, 4, 1024, f) == 1024;
        if (f) fclose(f);
        if (fx_ok) {
            k3_dequant_iq1s(got, blk, 1024);
            fx_ok = memcmp(got, want, sizeof got) == 0;
        }
        printf("  IQ1_S decode == ggml dequantize_row_iq1_s (%s): %s\n",
               fixture, fx_ok ? "PASS" : "FAIL");
        ok &= fx_ok;
    }
    ok &= run_iq1s(3584, 96, &digest);    /* expert gate/up: latent in      */
    ok &= run_iq1s(3072, 96, &digest);    /* expert down: moe_inter in      */

    /* Q3_K trunk and IQ2_XXS experts; fixtures sit next to the IQ1_S one */
    char p3[1024], p2[1024];
    const char *slash = strrchr(fixture, '/');
    const int dl = slash ? (int)(slash - fixture) : 0;
    snprintf(p3, sizeof p3, "%.*s%sq3k_ggml.bin", dl, fixture, slash ? "/" : "");
    snprintf(p2, sizeof p2, "%.*s%siq2xxs_ggml.bin", dl, fixture, slash ? "/" : "");
    ok &= fixture_check(p3, "Q3_K", 440, k3_dequant_q3k);
    ok &= fixture_check(p2, "IQ2_XXS", 264, k3_dequant_iq2xxs);
    ok &= run_256("Q3_K", 7168, 96, 110, 108, k3_matmul_q3k, k3_dequant_q3k, &digest);
    ok &= run_256("Q3_K", 33792, 8, 110, 108, k3_matmul_q3k, k3_dequant_q3k, &digest);
    ok &= run_256("Q3_K", 512, 64, 110, 108, k3_matmul_q3k, k3_dequant_q3k, &digest);
    ok &= run_256("IQ2_XXS", 3584, 96, 66, 0, k3_matmul_iq2xxs, k3_dequant_iq2xxs, &digest);
    ok &= run_256("IQ2_XXS", 3072, 96, 66, 0, k3_matmul_iq2xxs, k3_dequant_iq2xxs, &digest);

    /* Q3_K tag on a non-256-wide matrix decodes as Q8_0 (k3_wdt_eff), through k3_mmw */
    {
        const int in = 128, out = 16;
        unsigned char Wq[16 * 4 * 34];
        for (size_t i = 0; i < sizeof Wq; i++) Wq[i] = (unsigned char)rnd();
        for (int o = 0; o < out; o++) for (int b = 0; b < 4; b++) {
            const uint16_t h = f2h(1e-3f); memcpy(Wq + (o * 4 + b) * 34, &h, 2); }
        float xx[128], ya[16], yb[16];
        for (int i = 0; i < in; i++) xx[i] = ((float)(rnd() % 2001) - 1000.0f) * 1e-3f;
        k3_mmw(ya, xx, Wq, K3_WQ3_K, in, out);
        k3_matmul_q8_0(yb, xx, Wq, in, out);
        const int fb = memcmp(ya, yb, sizeof ya) == 0 && k3_row_bytes(K3_WQ3_K, 128) == 136 &&
                       k3_row_bytes(K3_WQ3_K, 7168) == 28 * 110;
        printf("  Q3_K-tagged 128-wide matrix runs as Q8_0, row strides 136 / 3080: %s\n",
               fb ? "PASS" : "FAIL");
        ok &= fb;
    }
    printf("  output digest %016llx\n", (unsigned long long)digest);
    printf("%s\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
