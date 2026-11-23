/* bench_decode_layers.c - CPU time of ONE decode step (T=1) per layer type, at the real
 * Kimi K3.1 Pro dimensions, in the --preset 16gb layout: Q3_K trunk (Q8_0 for rows that
 * are not 256 wide, as quant_trunk.py writes them), IQ2_XXS experts, Q8_0 lm_head.
 * Weights are random; only time is measured. No I/O: weights are resident, so this is the
 * compute that the SSD stream must hide.
 *
 *   gcc -O3 -march=skylake -mtune=skylake -fopenmp -ffp-contract=off -Iinclude -Iinclude/k3 \
 *       tools/bench_decode_layers.c build/src/core/k3_ops.o -lm -o bench_decode_layers
 *   OMP_NUM_THREADS=8 ./bench_decode_layers [ctx ...]
 *
 * Per-token totals use 24 DSA layers, 69 KDA layers, 92 MoE layers (shared expert +
 * latent down/up + 16 IQ2_XXS experts) and the Q8_0 lm_head.
 */
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "k3.h"

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static uint32_t rs = 7;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }

static void *q8(int out, int in)            /* random Q8_0 matrix, d = 2^-10 */
{
    const size_t n = (size_t)out * (in / 32) * 34;
    unsigned char *p = aligned_alloc(64, (n + 63) & ~(size_t)63);
    for (size_t i = 0; i < n; i++) p[i] = (unsigned char)rnd();
    for (size_t b = 0; b < n / 34; b++) { uint16_t h = 0x1400; memcpy(p + b * 34, &h, 2); }
    return p;
}
/* random trunk matrix in the Q3_K-tagged layout: Q3_K when in % 256 == 0, else Q8_0 */
static void *q3(int out, int in)
{
    if (in % 256) return q8(out, in);
    const size_t n = (size_t)out * (in / 256) * 110;
    unsigned char *p = aligned_alloc(64, (n + 63) & ~(size_t)63);
    for (size_t i = 0; i < n; i++) p[i] = (unsigned char)rnd();
    for (size_t b = 0; b < n / 110; b++) { uint16_t h = 0x1400; memcpy(p + b * 110 + 108, &h, 2); }
    return p;
}
static float *f32(size_t n, float s)
{
    float *p = aligned_alloc(64, (n * 4 + 63) & ~(size_t)63);
    for (size_t i = 0; i < n; i++) p[i] = ((float)(rnd() % 2001) - 1000.0f) * s;
    return p;
}

static K3Cfg cfg(void)
{
    K3Cfg c; memset(&c, 0, sizeof c);
    c.hidden = 7168; c.n_layers = 93; c.vocab = 163840; c.rms_eps = 1e-5f;
    c.kda_heads = 96; c.kda_head_dim = 128; c.conv_k = 4; c.gate_lb = -5.0f;
    c.n_heads = 96; c.q_lora = 1536; c.kv_lora = 512; c.qk_nope = 128; c.qk_rope = 64;
    c.v_head = 128; c.mla_out_gate = 1;
    c.n_experts = 896; c.topk = 16; c.n_shared = 2; c.latent = 3584; c.moe_inter = 3072;
    c.routed_scale = 1.0f; c.moe_renorm = 1; c.latent_norm = 1;
    c.first_dense = 1; c.dense_inter = 33792; c.attn_res_block = 12;
    c.situ_b1 = 4.0f; c.situ_b2 = 25.0f;
    c.dsa_heads = 32; c.dsa_dim = 128; c.dsa_topk = 2048; c.dsa_eps = 1e-5f;
    static int fa[1] = { 4 }; c.full_attn = fa; c.n_full_attn = 24;
    return c;
}

int main(int argc, char **argv)
{
    K3Cfg c = cfg();
    const int E = c.hidden, H = c.n_heads, P = c.kda_heads * c.kda_head_dim;
    const int qh = c.qk_nope + c.qk_rope;
    float *x = f32(E, 1e-3f), *out = f32(E, 0);

    /* ---- DSA / MLA layer ---- */
    K3MlaW m; memset(&m, 0, sizeof m);
    m.wdt = K3_WQ3_K;
    m.q_a = q3(c.q_lora, E); m.q_b = q3(H * qh, c.q_lora);
    m.kv_a = q3(c.kv_lora + c.qk_rope, E); m.kv_b = q3(H * (c.qk_nope + c.v_head), c.kv_lora);
    m.o = q3(E, H * c.v_head); m.g = q3(H * c.v_head, E);
    m.q_a_norm = f32(c.q_lora, 1e-3f); m.kv_a_norm = f32(c.kv_lora, 1e-3f);
    m.idx_q = q3(c.dsa_heads * c.dsa_dim, c.q_lora);
    m.idx_k = f32((size_t)c.dsa_dim * E, 1e-4f); m.idx_w = f32((size_t)c.dsa_heads * E, 1e-4f);
    m.idx_kn_w = f32(c.dsa_dim, 1e-3f); m.idx_kn_b = f32(c.dsa_dim, 1e-4f);

    int ctxs[8] = { 512, 2048, 8192 }, nctx = 3;
    if (argc > 1) { nctx = 0; for (int i = 1; i < argc && i < 9; i++) ctxs[nctx++] = atoi(argv[i]); }
    const int cap = ctxs[nctx - 1] + 1;
    float *kvc = f32((size_t)cap * k3_kv_row(&c), 1e-3f), *ropec = f32((size_t)cap * c.qk_rope, 1e-3f);
    float *sc = f32(k3_mla_scratch_cached(&c, 1, cap, 1) + 64, 0);
    printf("threads %d\n", omp_get_max_threads());
    double t_mla[8];
    for (int k = 0; k < nctx; k++) {
        const int cached = ctxs[k];
        k3_mla_cached(out, x, &m, &c, 1, sc, kvc, ropec, cached, cap);   /* warm */
        double best = 1e9;
        for (int r = 0; r < 3; r++) {
            const double t = now();
            k3_mla_cached(out, x, &m, &c, 1, sc, kvc, ropec, cached, cap);
            const double d = now() - t; if (d < best) best = d;
        }
        t_mla[k] = best;
        printf("DSA layer, context %5d : %7.2f ms   x24 = %7.1f ms/token\n", cached, best * 1e3, best * 24e3);
    }

    /* ---- KDA layer ---- */
    K3KdaW kw; memset(&kw, 0, sizeof kw);
    kw.wdt = K3_WQ3_K;
    kw.q = q3(P, E); kw.k = q3(P, E); kw.v = q3(P, E); kw.g = q3(P, E); kw.o = q3(E, P);
    kw.f_a = q3(c.kda_head_dim, E); kw.f_b = q3(P, c.kda_head_dim); kw.b = q3(c.kda_heads, E);
    kw.q_conv = f32((size_t)P * c.conv_k, 1e-2f); kw.k_conv = f32((size_t)P * c.conv_k, 1e-2f);
    kw.v_conv = f32((size_t)P * c.conv_k, 1e-2f);
    kw.A_log = f32(c.kda_heads, 1e-3f); kw.dt_bias = f32(P, 1e-3f); kw.o_norm = f32(c.kda_head_dim, 1e-3f);
    const size_t kper = (size_t)P * c.kda_head_dim + (size_t)3 * P * (c.conv_k - 1);
    float *state = f32(kper, 1e-4f);
    float *ks = f32(k3_kda_scratch(&c, 1) + 64, 0);
    k3_kda_layer(out, x, &kw, &c, 1, state, ks);
    double tk = 1e9;
    for (int r = 0; r < 3; r++) { const double t = now(); k3_kda_layer(out, x, &kw, &c, 1, state, ks); const double d = now() - t; if (d < tk) tk = d; }
    printf("KDA layer             : %7.2f ms   x69 = %7.1f ms/token\n", tk * 1e3, tk * 69e3);

    /* ---- MoE layer: router, latent down/up, shared expert, 16 IQ1_S experts ---- */
    K3MoeW mw; memset(&mw, 0, sizeof mw);
    mw.wdt = K3_WQ3_K;
    mw.gate = f32((size_t)c.n_experts * E, 1e-4f); mw.bias = f32(c.n_experts, 1e-3f);
    mw.down = q3(c.latent, E); mw.up = q3(E, c.latent);
    mw.sh1 = q3(c.moe_inter * 2, E); mw.sh3 = q3(c.moe_inter * 2, E); mw.sh2 = q3(E, c.moe_inter * 2);
    mw.latent_norm = f32(c.latent, 1e-3f);
    /* the 16 routed experts, IQ2_XXS (66 bytes per 256 weights, fp16 d first) */
    const size_t eb = (size_t)c.moe_inter * (c.latent / 256) * 66;
    unsigned char *ex = aligned_alloc(64, eb * 3 * 16);
    for (size_t i = 0; i < eb * 3 * 16; i++) ex[i] = (unsigned char)rnd();
    for (size_t b = 0; b < eb * 3 * 16 / 66; b++) { uint16_t h = 0x1400; memcpy(ex + b * 66, &h, 2); }
    float *z = f32(c.latent, 1e-3f), *gu = f32(2 * c.moe_inter, 0), *edn = f32(c.latent, 0);
    double tr = 1e9, ts = 1e9;
    for (int r = 0; r < 3; r++) {
        double t = now();
        for (int e = 0; e < 16; e++) {
            const unsigned char *b = ex + (size_t)e * 3 * eb;
            k3_matmul_iq2xxs(gu, z, b, c.latent, c.moe_inter);
            k3_matmul_iq2xxs(gu + c.moe_inter, z, b + eb, c.latent, c.moe_inter);
            k3_matmul_iq2xxs(edn, gu, b + 2 * eb, c.moe_inter, c.latent);
        }
        double d = now() - t; if (d < tr) tr = d;
        t = now();
        float *s1 = f32(2 * c.moe_inter * 2, 0);
        k3_mmw(z, x, mw.down, mw.wdt, E, c.latent);
        k3_mmw(s1, x, mw.sh1, mw.wdt, E, 2 * c.moe_inter);
        k3_mmw(s1, x, mw.sh3, mw.wdt, E, 2 * c.moe_inter);
        k3_mmw(out, s1, mw.sh2, mw.wdt, 2 * c.moe_inter, E);
        k3_mmw(out, z, mw.up, mw.wdt, c.latent, E);
        d = now() - t; if (d < ts) ts = d;
        free(s1);
    }
    printf("MoE: 16 IQ2_XXS expts : %7.2f ms   x92 = %7.1f ms/token\n", tr * 1e3, tr * 92e3);
    printf("MoE: shared + latent  : %7.2f ms   x92 = %7.1f ms/token\n", ts * 1e3, ts * 92e3);

    /* ---- lm_head, Q8_0 ---- */
    void *lm = q8(c.vocab, E);
    float *lg = f32(c.vocab, 0);
    k3_matmul_q8_0(lg, x, lm, E, c.vocab);
    double tl = 1e9;
    for (int r = 0; r < 2; r++) { const double t = now(); k3_matmul_q8_0(lg, x, lm, E, c.vocab); const double d = now() - t; if (d < tl) tl = d; }
    printf("lm_head Q8_0          : %7.2f ms\n", tl * 1e3);
    for (int k = 0; k < nctx; k++)
        printf("CPU per token, context %5d: %.2f s wall = %.1f core-seconds\n", ctxs[k],
               t_mla[k] * 24 + tk * 69 + (tr + ts) * 92 + tl,
               (t_mla[k] * 24 + tk * 69 + (tr + ts) * 92 + tl) * omp_get_max_threads());
    return 0;
}
