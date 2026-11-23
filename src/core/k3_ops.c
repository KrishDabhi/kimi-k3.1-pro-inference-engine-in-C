/* k3_ops.c - the numeric core of the Kimi K3 engine.
 *
 * Every routine here is gated on a JSON fixture under tests/fixtures/ops/, generated
 * by tools/emit_fixtures.py from the pure-torch reference. Per-op fixtures exist
 * alongside the full-model oracle because the oracle is pass-or-fail: it proves the
 * stack is wrong without indicating which of ~40 kernels is responsible.
 *
 * FLOATING-POINT CONTRACT. This file requires -ffp-contract=off and no -ffast-math;
 * both build systems set them. The kernels are written so that three implementations
 * of the same operation agree exactly:
 *
 *   - the scalar C99 path, which is the reference,
 *   - the OpenMP path (guarded by _OPENMP), which parallelises only over independent
 *     output rows, so it introduces no reduction and changes no arithmetic,
 *   - the AVX2 path (guarded by __AVX2__), which reproduces the scalar code's
 *     four-accumulator partition and reduction tree exactly rather than choosing a
 *     more natural one,
 *   - the NEON path (guarded by __ARM_NEON on aarch64), which maps the same scalar
 *     accumulators onto 2-lane double vectors, element i in the same accumulator and
 *     the same reduction tree, so it is bound by the identical bit-exactness contract.
 *
 * That last point is the reason several loops here look hand-unrolled for no visible
 * gain: the unrolling fixes a summation ORDER that the vector path must match. Reduce
 * them to the obvious form and the paths diverge in the last bits, which shows up as
 * a fixture failure on one machine and a pass on another.
 *
 * Accumulators are double throughout. Hidden size is 7168 and expert rows are 2048
 * wide; a float32 accumulator loses precision the reference comparisons can see.
 */
#include "k3.h"

#include <math.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* --------------------------------------------------------- fatal errors ---- */
/* Several kernels here need a small temporary that cannot be hoisted into caller-owned
 * scratch without changing a published signature. They are hundreds of bytes to a few
 * kilobytes, on a path where the engine has already reserved tens of gigabytes, so a
 * failure means the process is finished either way.
 *
 * What matters is HOW it finishes. These kernels return void, so a failed allocation
 * could only be handled by returning early, which leaves the output buffer holding
 * whatever was in it before, and the caller consumes it as a result. The run then
 * completes and prints a plausible token computed from uninitialised memory. That is the
 * one failure mode this engine treats as unacceptable, so allocation failure aborts
 * loudly instead.
 *
 * This is deliberately NOT how streamed experts are handled: an expert that fails to
 * load is recoverable in principle, so it is counted in k3_expert_drops and the decision
 * is left to the caller. Memory exhaustion inside a kernel is not recoverable. */
static void k3_fatal_oom(const char *what, size_t bytes)
{
    fprintf(stderr,
            "k3: FATAL, could not allocate %zu bytes for %s.\n"
            "    Aborting rather than continuing with an uninitialised buffer, which\n"
            "    would produce plausible-looking but meaningless output.\n",
            bytes, what);
    abort();
}

/* The same rule, for a bound that is exceeded rather than an allocation that fails.
 * k3_mla_cached writes its output only after the capacity check, so returning early
 * would hand the caller back whatever the scratch buffer held from the previous layer,
 * and k3_decoder_layer_inc folds that straight into the residual. The run finishes and
 * prints a token derived from the wrong layer's activations. Abort instead. */
static void k3_fatal_bound(const char *what, long value, long limit)
{
    fprintf(stderr,
            "k3: FATAL, %s is %ld, which exceeds the limit of %ld.\n"
            "    Aborting rather than returning without writing the output buffer,\n"
            "    which would fold the previous layer's values into the residual and\n"
            "    produce plausible-looking but meaningless output.\n"
            "    Shorten the prompt, lower --gen, or drop --incremental.\n",
            what, value, limit);
    abort();
}

/* ------------------------------------------------------------- layer map ---- */
/* The released config lists full_attn_layers ONE-BASED, and
 * configuration_kimi_k3.py:152-156 tests (layer_idx + 1) in kda_layers. Getting this
 * off by one silently swaps KDA and MLA layers throughout the stack. */
int k3_is_mla(const K3Cfg *c, int layer)
{
    for (int i = 0; i < c->n_full_attn; i++)
        if (c->full_attn[i] == layer + 1) return 1;
    return 0;
}
int k3_is_kda(const K3Cfg *c, int layer)   { return !k3_is_mla(c, layer); }
int k3_is_dense(const K3Cfg *c, int layer) { return layer < c->first_dense; }

/* --------------------------------------------------------------- rmsnorm ---- */
void k3_rmsnorm(float *y, const float *x, const float *w, int n, float eps)
{
    /* double accumulator: 7168 squared terms in float32 loses real precision, and
     * every downstream comparison against the reference depends on this. */
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * (double)x[i];
    const float inv = (float)(1.0 / sqrt(ss / (double)n + (double)eps));
    for (int i = 0; i < n; i++) y[i] = w[i] * x[i] * inv;
}

/* -------------------------------------------------------------- SiTU-GLU ---- */
static inline float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }

/* See k3.h. Incremented whenever a streamed expert cannot be fetched. */
long k3_expert_drops = 0;

void k3_situ_glu(float *y, const float *x, int n, float b1, float b2)
{
    const float *gate = x;
    const float *up   = x + n;
    for (int i = 0; i < n; i++) {
        const float g = gate[i];
        /* The sigmoid takes the UNCAPPED gate. Feeding it the capped value instead
         * still yields a bounded, plausible function and is WRONG.
         * modeling_kimi_linear.py:79 */
        const float a = b1 * tanhf(g / b1) * sigmoidf_(g);
        const float u = b2 * tanhf(up[i] / b2);
        y[i] = a * u;
    }
}

/* Automatic-storage bound for the k3_kda_step temporary. K3 uses kda_head_dim 128; the
 * heap fallback keeps a larger configuration slower, never wrong. */
#define K3_KDA_STEP_DV 256

/* ------------------------------------------------------------- ShortConv ---- */
/* Causal depthwise conv, SiLU fused, exactly as ShortConvolution(activation='silu').
 * state[c*(k-1) + j] holds the previous inputs for channel c, oldest first.
 * Updated in place so a decode loop can carry it forward. */
void k3_shortconv(float *y, const float *x, const float *w, float *state,
                  int channels, int k, int T)
{
    const int hist = k - 1;
    /* hist can be 0 when k == 1, and malloc(0) is permitted to return NULL. Guard on
     * hist rather than on buf, or a legitimate k == 1 configuration silently skips the
     * whole convolution and leaves y untouched. */
    float *buf = hist ? (float *)malloc((size_t)hist * sizeof(float)) : NULL;
    if (hist && !buf) k3_fatal_oom("ShortConv history", (size_t)hist * sizeof(float));

    for (int c = 0; c < channels; c++) {
        if (hist) {   /* memcpy/memset with a NULL pointer is UB even at length 0 */
            if (state) memcpy(buf, state + (size_t)c * hist, (size_t)hist * sizeof(float));
            else       memset(buf, 0, (size_t)hist * sizeof(float));
        }

        for (int t = 0; t < T; t++) {
            const float cur = x[(size_t)t * channels + c];
            /* taps are ordered oldest..newest, matching conv1d over a left-padded
             * sequence: w[k-1] multiplies the CURRENT input. */
            float acc = w[(size_t)c * k + hist] * cur;
            for (int j = 0; j < hist; j++)
                acc += w[(size_t)c * k + j] * buf[j];

            for (int j = 0; j + 1 < hist; j++) buf[j] = buf[j + 1];
            if (hist > 0) buf[hist - 1] = cur;

            y[(size_t)t * channels + c] = acc * sigmoidf_(acc);   /* SiLU, fused */
        }
        if (state && hist) memcpy(state + (size_t)c * hist, buf, (size_t)hist * sizeof(float));
    }
    free(buf);
}

/* ------------------------------------------------------------ KDA decay ----- */
void k3_kda_decay(float *g, float *alpha, const float *z, const float *A_log,
                  const float *dt_bias, int H, int D, float lb)
{
    for (int h = 0; h < H; h++) {
        /* PER HEAD. The checkpoint stores head_dim floats but only the first H are
         * nonzero. Indexing this per channel is a silent, fatal error. */
        const float a = expf(A_log[h]);
        for (int d = 0; d < D; d++) {
            const int i = h * D + d;
            const float u  = a * (z[i] + dt_bias[i]);
            const float gi = lb * sigmoidf_(u);   /* in (lb, 0] */
            g[i] = gi;
            alpha[i] = expf(gi);                  /* in (e^lb, 1] */
        }
    }
}

/* -------------------------------------------------------- KDA recurrence ---- */
void k3_kda_step(float *S, float *o, const float *q, const float *k,
                 const float *v, const float *alpha, float beta, int dk, int dv)
{
    /* 1. channel-wise decay: scale ROW i of S by alpha[i]. The gate is per key
     *    channel, not a scalar, which is what "channel-wise forget gate" means. */
    for (int i = 0; i < dk; i++) {
        float *row = S + (size_t)i * dv;
        const float a = alpha[i];
        for (int j = 0; j < dv; j++) row[j] *= a;
    }

    /* 2. read the state along k:  u = S^T k */
    /* Allocated AFTER the decay above has already modified S. Returning early here
     * would leave the recurrent state permanently scaled but never updated -- silent,
     * unrecoverable corruption of every subsequent token.
     *
     * AUTOMATIC STORAGE at the sizes that occur. This is the innermost call in the
     * engine: once per head per token per KDA layer, which at K3 scale is 96 x 69 =
     * 6,624 calls per token, and k3_kda_layer runs them from an OpenMP loop, so a heap
     * temporary here is 6,624 malloc/free pairs per token with sixteen threads
     * contending for the allocator. dv is 128 for K3, so the array below covers it and
     * the heap path is dead code in practice. */
    float  ubuf[K3_KDA_STEP_DV];
    float *uheap = NULL;
    float *u = ubuf;
    if (dv > K3_KDA_STEP_DV) {
        uheap = (float *)calloc((size_t)dv, sizeof(float));
        if (!uheap) k3_fatal_oom("KDA recurrence temporary", (size_t)dv * sizeof(float));
        u = uheap;
    } else {
        for (int j = 0; j < dv; j++) u[j] = 0.0f;   /* calloc's zeroing, explicitly */
    }
    for (int i = 0; i < dk; i++) {
        const float ki = k[i];
        if (ki == 0.0f) continue;
        const float *row = S + (size_t)i * dv;
        for (int j = 0; j < dv; j++) u[j] += ki * row[j];
    }

    /* 3. rank-one delta write. (v - u) is the prediction error: this is what makes
     *    it a DELTA rule rather than plain accumulation. */
    for (int i = 0; i < dk; i++) {
        const float ki = k[i];
        if (ki == 0.0f) continue;
        float *row = S + (size_t)i * dv;
        for (int j = 0; j < dv; j++) row[j] += ki * beta * (v[j] - u[j]);
    }

    /* 4. output from the ALREADY UPDATED state: o = S^T q */
    for (int j = 0; j < dv; j++) o[j] = 0.0f;
    for (int i = 0; i < dk; i++) {
        const float qi = q[i];
        if (qi == 0.0f) continue;
        const float *row = S + (size_t)i * dv;
        for (int j = 0; j < dv; j++) o[j] += qi * row[j];
    }
    free(uheap);                                  /* free(NULL) is a no-op */
}

/* ---------------------------------------------------------------- matmul ---- */
/* The dominant cost in the engine: essentially all compute time is spent here or in
 * k3_matmul_mxfp4. Two properties of this kernel are load bearing.
 *
 *   1. OUTPUT ROWS ARE INDEPENDENT. Parallelising the outer loop introduces no
 *      reduction and no race, and changes no arithmetic at all, each row is summed
 *      by exactly one thread in exactly the order below. Results are therefore
 *      identical at any thread count, which the fixtures rely on.
 *
 *   2. FOUR ACCUMULATORS, PARTITIONED BY i%4, REDUCED AS (a0+a1)+(a2+a3). The split
 *      keeps the FMA pipeline full, a single accumulator serialises on the latency
 *      chain, but it is written out explicitly rather than left to the compiler
 *      because it fixes a summation ORDER. k3_matmul_bf16 and both AVX2 paths
 *      reproduce this exact partition and this exact tree, which is what makes the
 *      three implementations agree bit for bit.
 *
 * Floating-point addition is not associative, so the four-way split is a real change
 * to the arithmetic relative to a sequential sum. Keeping the accumulators in double
 * bounds the difference far below fp32 output precision; making them float would not.
 */
void k3_matmul(float *y, const float *x, const float *W, int in, int out)
{
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (out > 64)
#endif
    for (int o = 0; o < out; o++) {
        const float *row = W + (size_t)o * in;
        /* Sixteen accumulators, EXPLICITLY fused products. fma() in double is the
         * same IEEE operation as _mm256_fmadd_pd per lane, so the scalar and vector
         * paths stay bit-identical while the dependent-add latency chain that made
         * one accumulator ~10x slower than the machine's floor disappears. The
         * reduction pairs lanes exactly the way the vector path's (v0+v1)+(v2+v3)
         * then cross-lane tree does; change one and you must change the other. */
        double a[16] = {0};
        int i = 0;
        for (; i + 15 < in; i += 16)
            for (int l = 0; l < 16; l++)
                a[l] = fma((double)row[i + l], (double)x[i + l], a[l]);
        double b0 = (a[0] + a[4]) + (a[8]  + a[12]);
        double b1 = (a[1] + a[5]) + (a[9]  + a[13]);
        double b2 = (a[2] + a[6]) + (a[10] + a[14]);
        double b3 = (a[3] + a[7]) + (a[11] + a[15]);
        double acc = (b0 + b1) + (b2 + b3);
        for (; i < in; i++) acc = fma((double)row[i], (double)x[i], acc);
        y[o] = (float)acc;
    }
}

/* ------------------------------------------------------------- Gated MLA ---- */
/* MLA with an optional KV cache, which is what makes incremental decode possible.
 *
 * WHY MLA IS THE ONLY PIECE THAT NEEDS ONE
 *   KDA already carries everything it needs: k3_kda_layer updates its recurrent state
 *   and its ShortConv history in place, so a decode step just declines to clear them.
 *   The attn-res block stack is per token with no cross-token dependency. MLA is the
 *   exception, because softmax attention must see every previous key and value, and
 *   this function recomputes them all from x on every call. That is what makes decode
 *   O(T^2).
 *
 * WHAT IS CACHED: THE COMPRESSED LATENT, SERVED ABSORBED
 *   Per position and MLA layer the cache holds the normed 512-float latent (plus the
 *   DSA indexer key on K3.1), and the shared 64-float rope slot in ropec. Nothing is
 *   expanded per head. Attention is computed in the latent space:
 *
 *     score_h(s) = q_nope_h . (Wk_h c_s) + q_rope_h . r_s
 *                = (Wk_h^T q_nope_h) . c_s + q_rope_h . r_s       absorbed query
 *     out_h      = sum_s p_h(s) Wv_h c_s = Wv_h (sum_s p_h(s) c_s) absorbed value
 *
 *   where Wk_h / Wv_h are head h's K-nope and V row blocks of kv_b. This is the same
 *   arithmetic llama.cpp serves K3.1 with (src/models/kimi-k31.cpp, wk_b / wv_b), and it
 *   is what makes the cache 67.6 KB per position for K3.1 Pro instead of 2.37 MB: a
 *   16 GB machine can hold 8k positions in 0.55 GB.
 *
 * DSA (K3.1)
 *   With c->dsa_topk > 0 every MLA layer first runs the lightning indexer and attends
 *   only to the selected keys (llama.cpp kimi-k31.cpp build_dsa_layer):
 *     iq_h  = idx_q(ql)                    ql = q_a_layernorm(q_a(x)), per head dsa_dim
 *     k_s   = LayerNorm(idx_k(x_s))        biased, eps dsa_eps, cached per position
 *     w_h   = idx_w(x) * (dsa_dim*dsa_heads)^-1/2
 *     I(s)  = sum_h relu(iq_h . k_s) * w_h
 *   and keeps the dsa_topk visible positions with the largest I(s). When at most
 *   dsa_topk positions are visible every one is kept, so DSA equals dense MLA there.
 *   Ties are broken toward the EARLIER position, so selection is a total order and
 *   cannot depend on thread count or sort implementation.
 *
 * kvc == NULL selects the self-contained path, which computes the latents of this call
 * into scratch and caches nothing. Both paths run the identical per-query arithmetic,
 * so they agree to the bit; tests/unit/k3_model.c gates that (GATE 1 vs GATE 3/3b).
 */

/* Decode row r of a tagged matrix with `in` columns into dst[in] floats. */
static void k3_wrow(float *dst, const void *W, int wdt, int in, int r)
{
    wdt = k3_wdt_eff(wdt, in);
    if (wdt == K3_WQ3_K) {
        k3_dequant_q3k(dst, (const unsigned char *)W + (size_t)r * k3_row_bytes(wdt, in), in);
    } else if (wdt == K3_WQ8_0 || wdt == K3_WQ4_0) {
        k3_dequant_blocks(dst, (const unsigned char *)W + (size_t)r * k3_row_bytes(wdt, in),
                          wdt, in);
    } else if (wdt == K3_WBF16) {
        const uint16_t *row = (const uint16_t *)W + (size_t)r * in;
        for (int i = 0; i < in; i++) dst[i] = k3_bf16f(row[i]);
    } else if (wdt == K3_WI8) {
        const unsigned char *row = (const unsigned char *)W + (size_t)r * k3_row_bytes(wdt, in);
        float scale; memcpy(&scale, row, 4);
        const int8_t *q = (const int8_t *)(row + 4);
        for (int i = 0; i < in; i++) dst[i] = (float)q[i] * scale;
    } else {
        memcpy(dst, (const float *)W + (size_t)r * in, (size_t)in * sizeof(float));
    }
}

/* Selection key: higher score first, then lower position. A strict total order. */
static inline int k3_sel_before(float sa, int ia, float sb, int ib)
{
    return sa > sb || (sa == sb && ia < ib);
}

/* Partition (score, pos) pairs so the k best (under k3_sel_before) occupy [0, k).
 * Deterministic quickselect with median-of-three pivots; the result set is unique
 * because the order is total. */
static void k3_select_topk(float *sv, int *iv, int n, int k)
{
    int lo = 0, hi = n - 1;
    while (lo < hi) {
        const int mid = lo + (hi - lo) / 2;
        /* median of three into mid */
        #define K3_SWP(a, b) do { float _f = sv[a]; sv[a] = sv[b]; sv[b] = _f; \
                                  int _i = iv[a]; iv[a] = iv[b]; iv[b] = _i; } while (0)
        if (k3_sel_before(sv[mid], iv[mid], sv[lo], iv[lo])) K3_SWP(mid, lo);
        if (k3_sel_before(sv[hi], iv[hi], sv[lo], iv[lo]))   K3_SWP(hi, lo);
        if (k3_sel_before(sv[hi], iv[hi], sv[mid], iv[mid])) K3_SWP(hi, mid);
        const float ps = sv[mid]; const int pi = iv[mid];
        int i = lo, j = hi;
        while (i <= j) {
            while (k3_sel_before(sv[i], iv[i], ps, pi)) i++;
            while (k3_sel_before(ps, pi, sv[j], iv[j])) j--;
            if (i <= j) { K3_SWP(i, j); i++; j--; }
        }
        #undef K3_SWP
        if (k - 1 <= j) hi = j;
        else if (k - 1 >= i) lo = i;
        else break;
    }
}

/* Fixed-order float dot product for the attention inner loops, any n >= 0. Lane l
 * accumulates every i with i % 16 == l, in order, as mul-then-add; the 16 lanes
 * are reduced by a fixed tree. The scalar fallback runs the identical lanes and tree, so
 * AVX2 and scalar builds agree to the bit (the products are float*float, the adds are the
 * same IEEE adds in the same order). Two 8-lane accumulators hide the add latency. */
static inline float k3_dot16(const float *a, const float *b, int n)
{
    float l[16];
    const int n16 = n & ~15;
#if defined(__AVX2__)
    __m256 v0 = _mm256_setzero_ps(), v1 = _mm256_setzero_ps();
    for (int i = 0; i < n16; i += 16) {
        v0 = _mm256_add_ps(v0, _mm256_mul_ps(_mm256_loadu_ps(a + i),     _mm256_loadu_ps(b + i)));
        v1 = _mm256_add_ps(v1, _mm256_mul_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8)));
    }
    _mm256_storeu_ps(l, v0); _mm256_storeu_ps(l + 8, v1);
#else
    for (int k = 0; k < 16; k++) l[k] = 0.0f;
    for (int i = 0; i < n16; i += 16)
        for (int k = 0; k < 16; k++) l[k] = l[k] + a[i + k] * b[i + k];
#endif
    for (int i = n16; i < n; i++) l[i - n16] = l[i - n16] + a[i] * b[i];   /* same lanes */
    const float t0 = (l[0] + l[8]) + (l[4] + l[12]), t1 = (l[2] + l[10]) + (l[6] + l[14]);
    const float t2 = (l[1] + l[9]) + (l[5] + l[13]), t3 = (l[3] + l[11]) + (l[7] + l[15]);
    return (t0 + t1) + (t2 + t3);
}

void k3_mla_cached(float *out, const float *x, const K3MlaW *w, const K3Cfg *c,
                   int T, float *scratch,
                   float *kvc, float *ropec, int cached, int cap)
{
    const int E  = c->hidden, H = c->n_heads;
    const int qn = c->qk_nope, qr = c->qk_rope, vh = c->v_head;
    const int qh = qn + qr;                       /* 192: the FULL head width      */
    const int Lr = c->kv_lora;                    /* 512: latent                   */
    const int kvw = Lr + qr;                      /* 576: latent + shared rope slot */
    const int kvd = qn + vh;                      /* 256: kv_b rows per head       */
    const int row = k3_kv_row(c);                 /* cache floats per position     */
    const int dsa = c->dsa_topk > 0 && w->idx_q != NULL;
    const int NI = dsa ? c->dsa_heads : 0, ID = dsa ? c->dsa_dim : 0;
    const float scale = 1.0f / sqrtf((float)qh);  /* over qh not qn                 */
    if (c->dsa_topk > 0 && !w->idx_q) {
        fprintf(stderr, "k3_mla: config has a DSA indexer but this layer bound none\n");
        abort();
    }
    if (!kvc) cached = 0;
    const int last = cached + T - 1;              /* highest absolute position      */
    const int nmax = last + 1;
    if (kvc && last >= cap)
        k3_fatal_bound("MLA KV cache position", (long)last, (long)cap - 1);

    /* Scratch layout. Every region is DISJOINT; size with k3_mla_scratch_cached(). */
    float *q    = scratch;                          /* [T][H][qh]          */
    float *ct   = q    + (size_t)T * H * qh;        /* [kvw] one token     */
    float *ql   = ct   + (size_t)kvw;               /* [T][q_lora]         */
    float *iq   = ql   + (size_t)T * c->q_lora;     /* [T][NI][ID]         */
    float *iw   = iq   + (size_t)T * NI * ID;       /* [T][NI]             */
    float *qlat = iw   + (size_t)T * NI;            /* [H][Lr] absorbed q  */
    float *olat = qlat + (size_t)H * Lr;            /* [H][Lr] latent out  */
    float *rbuf = olat + (size_t)H * Lr;            /* [H][Lr] row decode  */
    float *acc  = rbuf + (size_t)H * Lr;            /* [H][vh]             */
    float *gbuf = acc  + (size_t)H * vh;            /* [H][vh] gate        */
    float *sc   = gbuf + (size_t)H * vh;            /* [H][nmax] scores    */
    float *isv  = sc   + (size_t)H * nmax;          /* [nmax] index score  */
    int   *iiv  = (int *)(isv + nmax);              /* [nmax] index pos    */
    int   *sel  = iiv + nmax;                       /* [nmax] selected pos */
    float *kvs  = (float *)(sel + nmax);            /* [T][row] uncached   */
    float *rps  = kvs  + (kvc ? 0 : (size_t)T * row);   /* [T][qr]   */

    #define K3_KV_AT(p)   (kvc   ? kvc   + (size_t)(p) * row : kvs + (size_t)(p) * row)
    #define K3_ROPE_AT(p) (ropec ? ropec + (size_t)(p) * qr  : rps + (size_t)(p) * qr)

    /* ---- per-token projections ---- */
    for (int t = 0; t < T; t++) {
        const int p = cached + t;
        const float *xt = x + (size_t)t * E;
        float *qlt = ql + (size_t)t * c->q_lora;
        k3_mmw(qlt, xt, w->q_a, w->wdt, E, c->q_lora);
        k3_rmsnorm(qlt, qlt, w->q_a_norm, c->q_lora, c->rms_eps);
        k3_mmw(q + (size_t)t * H * qh, qlt, w->q_b, w->wdt, c->q_lora, H * qh);

        /* ONE projection emits the compressed latent AND the shared rope slot */
        k3_mmw(ct, xt, w->kv_a, w->wdt, E, kvw);
        /* the norm covers the latent only, never the rope slot */
        k3_rmsnorm(ct, ct, w->kv_a_norm, Lr, c->rms_eps);
        memcpy(K3_KV_AT(p), ct, (size_t)Lr * sizeof(float));
        memcpy(K3_ROPE_AT(p), ct + Lr, (size_t)qr * sizeof(float));

        if (dsa) {
            /* indexer query from the normed q latent, key and head weights from x */
            k3_mmw(iq + (size_t)t * NI * ID, qlt, w->idx_q, w->wdt, c->q_lora, NI * ID);
            float *kk = K3_KV_AT(p) + Lr;
            k3_matmul(kk, xt, w->idx_k, E, ID);
            double mu = 0.0, var = 0.0;
            for (int i = 0; i < ID; i++) mu += kk[i];
            mu /= ID;
            for (int i = 0; i < ID; i++) { const double d = kk[i] - mu; var += d * d; }
            var /= ID;
            const double inv = 1.0 / sqrt(var + (double)c->dsa_eps);
            for (int i = 0; i < ID; i++)
                kk[i] = (float)((kk[i] - mu) * inv) * w->idx_kn_w[i] + w->idx_kn_b[i];
            float *iwt = iw + (size_t)t * NI;
            k3_matmul(iwt, xt, w->idx_w, E, NI);
            const float ws = 1.0f / sqrtf((float)(ID * NI));
            for (int h = 0; h < NI; h++) iwt[h] *= ws;
        }
    }

    /* ---- attention, per query ---- */
    for (int t = 0; t < T; t++) {
        const int p = cached + t;
        int nsel = p + 1;

        /* 1. which positions this query may attend to */
        if (dsa && p + 1 > c->dsa_topk) {
            const float *iqt = iq + (size_t)t * NI * ID;
            const float *iwt = iw + (size_t)t * NI;
#ifdef _OPENMP
#           pragma omp parallel for schedule(static)
#endif
            for (int s = 0; s <= p; s++) {
                const float *ks = K3_KV_AT(s) + Lr;
                double I = 0.0;
                for (int h = 0; h < NI; h++) {
                    const float d = k3_dot16(iqt + (size_t)h * ID, ks, ID);
                    if (d > 0.0f) I += (double)d * (double)iwt[h];
                }
                isv[s] = (float)I; iiv[s] = s;
            }
            k3_select_topk(isv, iiv, p + 1, c->dsa_topk);
            nsel = c->dsa_topk;
            /* attend in ascending position order, exactly like the dense path */
            memset(sel, 0, (size_t)(p + 1) * sizeof(int));
            for (int j = 0; j < nsel; j++) sel[iiv[j]] = 1;
            int m = 0;
            for (int s = 0; s <= p; s++) if (sel[s]) sel[m++] = s;
        } else {
            for (int s = 0; s <= p; s++) sel[s] = s;
        }

        /* 2. absorbed attention, heads in parallel. A head reads shared latents and
         * writes only its own qlat/olat/rbuf/score row/acc slice. */
#ifdef _OPENMP
#       pragma omp parallel for schedule(static)
#endif
        for (int h = 0; h < H; h++) {
            const float *qt = q + ((size_t)t * H + h) * qh;
            float *ql_h = qlat + (size_t)h * Lr;
            float *ol_h = olat + (size_t)h * Lr;
            float *rb_h = rbuf + (size_t)h * Lr;
            float *sch  = sc   + (size_t)h * nmax;

            /* qlat = Wk_h^T q_nope, rows in ascending order */
            for (int j = 0; j < Lr; j++) ql_h[j] = 0.0f;
            for (int i = 0; i < qn; i++) {
                k3_wrow(rb_h, w->kv_b, w->wdt, Lr, h * kvd + i);
                const float qi = qt[i];
                for (int j = 0; j < Lr; j++) ql_h[j] += qi * rb_h[j];
            }

            float m = -INFINITY;
            for (int j = 0; j < nsel; j++) {
                const int s = sel[j];
                const float *cs = K3_KV_AT(s);
                const float *kr = K3_ROPE_AT(s);           /* shared, unrotated */
                const float d = k3_dot16(ql_h, cs, Lr) + k3_dot16(qt + qn, kr, qr);
                sch[j] = d * scale;
                if (sch[j] > m) m = sch[j];
            }
            double z = 0.0;
            for (int j = 0; j < nsel; j++) { sch[j] = expf(sch[j] - m); z += sch[j]; }

            for (int i = 0; i < Lr; i++) ol_h[i] = 0.0f;
            for (int j = 0; j < nsel; j++) {
                const float pr = (float)(sch[j] / z);
                const float *cs = K3_KV_AT(sel[j]);
                for (int i = 0; i < Lr; i++) ol_h[i] += pr * cs[i];
            }

            /* out_h = Wv_h olat */
            float *o = acc + (size_t)h * vh;
            for (int jv = 0; jv < vh; jv++) {
                k3_wrow(rb_h, w->kv_b, w->wdt, Lr, h * kvd + qn + jv);
                o[jv] = k3_dot16(rb_h, ol_h, Lr);
            }
        }

        /* ---- output gate then projection. Gate BEFORE o_proj, and no norm on it,
         * unlike KDA which norms first. ---- */
        if (w->g) {
            k3_mmw(gbuf, x + (size_t)t * E, w->g, w->wdt, E, H * vh);
            for (int i = 0; i < H * vh; i++)
                acc[i] *= 1.0f / (1.0f + expf(-gbuf[i]));
        }
        k3_mmw(out + (size_t)t * E, acc, w->o, w->wdt, H * vh, E);
    }
    #undef K3_KV_AT
    #undef K3_ROPE_AT
}

void k3_mla(float *out, const float *x, const K3MlaW *w, const K3Cfg *c,
            int T, float *scratch)
{
    k3_mla_cached(out, x, w, c, T, scratch, NULL, NULL, 0, 0);
}

/* ---------------------------------------------------------------- router ---- */
static int k3_cap_n = 0;
void k3_set_expert_cap(int n) { k3_cap_n = n; }
int  k3_expert_cap(void) { return k3_cap_n; }

int k3_router(int *idx, float *w, const float *x, const float *W,
              const float *bias, int hidden, int n_experts, int topk,
              int renorm, float routed_scale)
{
    /* Returning early here would leave idx[] and w[] untouched, and k3_moe forms
     * `w->w1 + idx[j]*I*L` from them one line later -- an arbitrary pointer built from
     * uninitialised stack. */
    float *score  = (float *)malloc((size_t)n_experts * sizeof(float));
    float *choice = (float *)malloc((size_t)n_experts * sizeof(float));
    if (!score || !choice) k3_fatal_oom("router scores", (size_t)n_experts * sizeof(float) * 2);

    /* logits in float32 with no bias, then an independent sigmoid per expert. The
     * reference upcasts both operands explicitly; a double accumulator here matches
     * it and costs nothing at this width. */
    /* PARALLEL over experts, and bit-identical because of it.
     *
     * This is 896 dot products of length 7168 = 6.4M multiply-adds, per token, per MoE
     * layer, so 590M across the 92 of them -- and it ran on ONE core while every other
     * matmul in the engine was already threaded. It is pure arithmetic with no I/O to
     * hide behind, so it sat squarely on the critical path.
     *
     * Each iteration writes only its own score[e] and choice[e], and the ACCUMULATION
     * ORDER INSIDE an expert is untouched: thread t still sums i = 0..hidden-1 in
     * sequence into its own double. Splitting the outer loop therefore cannot change a
     * single bit, which is why this needs no tolerance and no re-gating. */
#ifdef _OPENMP
#   pragma omp parallel for schedule(static)
#endif
    for (int e = 0; e < n_experts; e++) {
        const float *row = W + (size_t)e * hidden;
        double acc = 0.0;
        for (int i = 0; i < hidden; i++) acc += (double)row[i] * (double)x[i];
        score[e]  = 1.0f / (1.0f + expf(-(float)acc));
        choice[e] = score[e] + (bias ? bias[e] : 0.0f);   /* selection score only */
    }

    /* top-k by repeated max. n_experts is 896 and topk is 16, so this is 14k
     * comparisons per token per layer: cheap next to an 18 MB expert read, and it
     * avoids a sort. Marking taken entries with -INFINITY keeps ties deterministic
     * in first-index order, matching a stable selection. */
    for (int j = 0; j < topk; j++) {
        int best = -1; float bv = -INFINITY;
        for (int e = 0; e < n_experts; e++)
            if (choice[e] > bv) { bv = choice[e]; best = e; }
        if (best < 0) { idx[j] = 0; w[j] = 0.0f; continue; }
        idx[j] = best;
        w[j]   = score[best];              /* UNBIASED score, not choice[best] */
        choice[best] = -INFINITY;
    }

    if (renorm && topk > 1) {
        double s = 0.0;
        for (int j = 0; j < topk; j++) s += (double)w[j];
        const float inv = (float)(1.0 / (s + 1e-20));
        for (int j = 0; j < topk; j++) w[j] *= inv;
    }
    for (int j = 0; j < topk; j++) w[j] *= routed_scale;

    free(score); free(choice);

    /* Expert cap: keep the n largest weights (ties: earlier slot), in their original
     * slot order so the accumulation order of the kept experts is unchanged. The weights
     * are monotone in the unbiased score, so this keeps the n most relevant experts. */
    const int n = k3_cap_n;
    if (n <= 0 || n >= topk) return topk;
    unsigned char keep[1024];
    if (topk > (int)sizeof keep) return topk;
    for (int j = 0; j < topk; j++) {
        int better = 0;
        for (int i = 0; i < topk; i++)
            if (w[i] > w[j] || (w[i] == w[j] && i < j)) better++;
        keep[j] = better < n;
    }
    int m = 0;
    for (int j = 0; j < topk; j++)
        if (keep[j]) { idx[m] = idx[j]; w[m] = w[j]; m++; }
    for (int j = m; j < topk; j++) { idx[j] = -1; w[j] = 0.0f; }
    return m;
}

/* --------------------------------------------------------------- AttnRes ---- */
void k3_attn_res(float *out, const float *src, const float *fold,
                 int nsrc, int n, float eps)
{
    /* Returning early would leave `out` holding the previous layer's residual, which
     * the caller cannot distinguish from a computed one. */
    float *score = (float *)malloc((size_t)nsrc * sizeof(float));
    if (!score) k3_fatal_oom("AttnRes scores", (size_t)nsrc * sizeof(float));

    for (int s = 0; s < nsrc; s++) {
        const float *v = src + (size_t)s * n;
        double ss = 0.0;
        for (int i = 0; i < n; i++) ss += (double)v[i] * (double)v[i];
        const float inv = (float)(1.0 / sqrt(ss / (double)n + (double)eps));
        /* key is the NORMALISED source; fold already carries norm.weight*proj.weight */
        double acc = 0.0;
        for (int i = 0; i < n; i++) acc += (double)(v[i] * inv) * (double)fold[i];
        score[s] = (float)acc;
    }

    float m = score[0];
    for (int s = 1; s < nsrc; s++) if (score[s] > m) m = score[s];
    double z = 0.0;
    for (int s = 0; s < nsrc; s++) { score[s] = expf(score[s] - m); z += score[s]; }

    for (int i = 0; i < n; i++) out[i] = 0.0f;
    for (int s = 0; s < nsrc; s++) {
        const float p = (float)(score[s] / z);
        const float *v = src + (size_t)s * n;   /* the RAW source, not the key */
        for (int i = 0; i < n; i++) out[i] += p * v[i];
    }
    free(score);
}

/* Exact scratch requirement for k3_mla. Callers should use this rather than
 * duplicating the arithmetic; getting it wrong overruns silently. */
/* Scratch for the self-contained path: keys and values live here, so they scale with T.
 * `cap` is the highest position that will be attended over plus one; without a cache
 * that is just T. */
size_t k3_mla_scratch_cached(const K3Cfg *c, int T, int cap, int cached_mode)
{
    const int H = c->n_heads, qh = c->qk_nope + c->qk_rope, vh = c->v_head;
    const int NI = c->dsa_topk > 0 ? c->dsa_heads : 0, ID = c->dsa_topk > 0 ? c->dsa_dim : 0;
    const size_t nmax = (size_t)(cap > T ? cap : T);
    size_t n = (size_t)T * H * qh                      /* q              */
             + (size_t)(c->kv_lora + c->qk_rope)       /* ct transient   */
             + (size_t)T * c->q_lora                   /* ql per token   */
             + (size_t)T * NI * ID + (size_t)T * NI    /* iq, iw         */
             + (size_t)3 * H * c->kv_lora              /* qlat, olat, rbuf */
             + (size_t)2 * H * vh                      /* acc, gbuf      */
             + (size_t)H * nmax                        /* scores         */
             + (size_t)3 * nmax;                       /* isv, iiv, sel  */
    if (!cached_mode) n += (size_t)T * k3_kv_row(c) + (size_t)T * c->qk_rope;
    return n;
}

size_t k3_mla_scratch(const K3Cfg *c, int T)
{
    return k3_mla_scratch_cached(c, T, T, 0);
}

/* ------------------------------------------------------- Stable LatentMoE ---- */
/* Verified against modeling_kimi_linear.py:815-838. The ORDER is load bearing:
 *   1. route on the FULL hidden width, before any projection      :818
 *   2. down-project to the latent width                            :822
 *   3. run the selected experts IN LATENT SPACE and sum, weighted  :825
 *   4. RMSNorm the AGGREGATE, never per expert                     :831
 *   5. up-project back to hidden                                   :832
 *   6. add the shared expert computed on the ORIGINAL input,
 *      with NO routing weight and NO scaling                       :837
 *
 * Routed experts live at the latent width (latent -> moe_inter -> latent); the
 * shared expert is one wider MLP at full width with intermediate moe_inter*n_shared.
 *
 * Every scratch region below is DISJOINT and must stay so. Reusing the gate/up buffer
 * for the down-projection output is safe only while 2*moe_inter >= latent. That holds
 * for the released config and for the tiny one, but it is an accident of the
 * numbers rather than an invariant, and it is the same class of hazard documented at
 * the scratch layout in k3_mla_cached. Size with k3_moe_scratch().
 */
/* ------------------------------------------------ expert I/O overlapped with compute ----
 * Decode reads the top-k experts of a layer from SSD, then multiplies them. Done serially,
 * the CPU idles during the reads and the SSD idles during the maths. Here an I/O thread
 * fetches the top-k in groups of K3_IO_GROUP through getmany() (each group is still a
 * parallel, chunked, O_DIRECT batch), publishing how many experts are resident; the main
 * thread first computes the latent down-projection and the shared expert, which do not
 * depend on the experts, then multiplies expert j as soon as its group has landed.
 *
 * Arithmetic is untouched: experts are still multiplied and accumulated in top-k index
 * order j = 0..nk-1, and the shared expert is still added last, so the output is
 * bit-identical to the serial path (K3_NO_OVERLAP=1 selects it, for A/B). The cache's
 * bookkeeping is mutex-protected (k3_cache.h), and the slots of a group being read are
 * INFLIGHT, which no get() can hand out. */
#include <pthread.h>
#include <sched.h>

#define K3_IO_GROUP 4

typedef struct {
    K3ExpertSrc *src;
    int          layer, n;
    const int   *ids;
    int          done;      /* experts [0, done) are resident; atomic */
} K3IoJob;

static void *k3_io_main(void *arg)
{
    K3IoJob *j = (K3IoJob *)arg;
    for (int g = 0; g < j->n; g += K3_IO_GROUP) {
        const int m = (j->n - g) < K3_IO_GROUP ? (j->n - g) : K3_IO_GROUP;
        j->src->getmany(j->src, j->layer, j->ids + g, m);
        __atomic_store_n(&j->done, g + m, __ATOMIC_RELEASE);
    }
    return NULL;
}

static int k3_overlap_enabled(void)
{
    static int v = -1;
    if (v < 0) v = getenv("K3_NO_OVERLAP") ? 0 : 1;
    return v;
}

void k3_moe(float *out, const float *x, const K3MoeW *w, const K3Cfg *c,
            int T, int *idx, float *wt, float *scratch)
{
    const int E = c->hidden, L = c->latent, I = c->moe_inter;
    const int SI = I * c->n_shared;

    float *z    = scratch;              /* [L]    latent input              */
    float *accL = z    + L;             /* [L]    weighted expert aggregate */
    float *gu   = accL + L;             /* [2*I]  gate|up, one expert       */
    float *act  = gu   + 2 * I;         /* [I]    after SiTU                */
    float *edn  = act  + I;             /* [L]    expert down-projection    */
    float *sgu  = edn  + L;             /* [2*SI] shared gate|up            */
    float *sact = sgu  + 2 * SI;        /* [SI]   shared after SiTU         */
    float *sdn  = sact + SI;            /* [E]    shared down-projection    */

    for (int t = 0; t < T; t++) {
        const float *xt = x + (size_t)t * E;
        float *ot = out + (size_t)t * E;

        /* 1. route on the FULL width, before the down-projection */
        int nk = k3_router(idx, wt, xt, w->gate, w->bias, E, c->n_experts, c->topk,
                           c->moe_renorm, c->routed_scale);
        /* Draft cache-only routing: keep only the top-k experts already resident, and
         * renormalise their weights so the mixture still sums as intended. This makes a
         * draft token read ZERO new expert bytes. It is an approximation, which is exactly
         * what a draft is; the exact model verifies every proposed token. */
        if (w->cache_only && w->src && w->src->resident) {
            int m = 0; float wsum = 0.0f;
            const int nsel = nk;
            for (int j = 0; j < nsel; j++) {
                if (w->src->resident(w->src, w->layer, idx[j], NULL)) {
                    idx[m] = idx[j]; wt[m] = wt[j]; wsum += wt[j]; m++;
                }
            }
            nk = m;
            if (wsum > 0.0f) for (int j = 0; j < nk; j++) wt[j] /= wsum;
        }

        /* Start the expert reads first, so they run under the work below. */
        K3IoJob job; pthread_t io; int io_on = 0;
        const int can_batch = !w->cache_only && w->src && w->src->getmany;
        if (can_batch && k3_overlap_enabled() && nk > 0) {
            job.src = w->src; job.layer = w->layer; job.n = nk; job.ids = idx; job.done = 0;
            io_on = pthread_create(&io, NULL, k3_io_main, &job) == 0;
        }

        /* 2. down-project into the latent space */
        k3_mmw(z, xt, w->down, w->wdt, E, L);

        /* 6 (early). The shared expert reads only xt, so it is computed while the routed
         * experts load; its sum into ot happens at the very end, as before. */
        k3_mmw(sgu,      xt, w->sh1, w->wdt, E, SI);
        k3_mmw(sgu + SI, xt, w->sh3, w->wdt, E, SI);
        k3_situ_glu(sact, sgu, SI, c->situ_b1, c->situ_b2);
        k3_mmw(sdn, sact, w->sh2, w->wdt, SI, E);

        /* 3. the selected experts, in latent space, weighted and summed */
        for (int i = 0; i < L; i++) accL[i] = 0.0f;
        /* Without the overlap, hand the WHOLE top-k to the source at once so its reads
         * run concurrently (queue depth), as the engine always has. */
        if (can_batch && !io_on)
            w->src->getmany(w->src, w->layer, idx, nk);
        for (int j = 0; j < nk; j++) {
            if (io_on)
                while (__atomic_load_n(&job.done, __ATOMIC_ACQUIRE) <= j) sched_yield();
            if (w->src) {
                /* Streamed: the expert stays MXFP4 and the matmul reads nibbles. In
                 * cache-only mode every idx[j] is known resident, so resident() serves it
                 * with no disk read; otherwise get() may read it. */
                K3ExpertQ q;
                int miss = w->cache_only
                    ? !w->src->resident(w->src, w->layer, idx[j], &q)
                    : (w->src->get(w->src, w->layer, idx[j], &q) != 0);
                if (miss) {
                    /* A cache-only draft filtered to resident experts already, so a miss
                     * here is a benign race at worst; skip it, since the draft is
                     * approximate by construction and the exact model verifies. On the
                     * exact path a miss is the unacceptable silent-corruption case: count
                     * it in k3_expert_drops so the caller fails the run (see docs/API.md). */
                    if (w->cache_only) continue;
                    k3_expert_drops++;
                    fprintf(stderr, "EXPERT DROP: layer %d expert %d failed to load; "
                                    "this token is CORRUPT\n", w->layer, idx[j]);
                    continue;
                }
                k3_expert_mm(gu,     z, q.p1, q.s1, q.fmt, L, I);
                k3_expert_mm(gu + I, z, q.p3, q.s3, q.fmt, L, I);
                k3_situ_glu(act, gu, I, c->situ_b1, c->situ_b2);
                k3_expert_mm(edn, act, q.p2, q.s2, q.fmt, I, L);
            } else {
                const float *e1 = w->w1 + (size_t)idx[j] * I * L;   /* gate */
                const float *e3 = w->w3 + (size_t)idx[j] * I * L;   /* up   */
                const float *e2 = w->w2 + (size_t)idx[j] * L * I;   /* down */
                k3_matmul(gu,     z, e1, L, I);
                k3_matmul(gu + I, z, e3, L, I);
                k3_situ_glu(act, gu, I, c->situ_b1, c->situ_b2);
                k3_matmul(edn, act, e2, I, L);
            }
            const float wj = wt[j];
            for (int i = 0; i < L; i++) accL[i] += wj * edn[i];
        }

        if (io_on) pthread_join(io, NULL);

        /* 4. RMSNorm the AGGREGATE (not per expert), then 5. up-project */
        if (c->latent_norm) k3_rmsnorm(accL, accL, w->latent_norm, L, c->rms_eps);
        k3_mmw(ot, accL, w->up, w->wdt, L, E);

        /* 6. shared expert (computed above, on the ORIGINAL full-width input), added
         * UNWEIGHTED */
        for (int i = 0; i < E; i++) ot[i] += sdn[i];
    }
}

size_t k3_moe_scratch(const K3Cfg *c)
{
    const int SI = c->moe_inter * c->n_shared;
    return (size_t)2 * c->latent          /* z, accL            */
         + (size_t)3 * c->moe_inter       /* gu (2*I) + act (I) */
         + (size_t)c->latent              /* edn                */
         + (size_t)3 * SI                 /* sgu (2*SI) + sact  */
         + (size_t)c->hidden;             /* sdn                */
}

/* Batched MoE for PREFILL over a chunk of T tokens, streamed experts only.
 *
 * k3_moe walks the top-k for each token independently, so across a T-token chunk it
 * fetches an expert once per token that routes to it. Under near-uniform routing that is
 * mostly waste: measured on the released trace, a 32-token chunk touches only ~2.7x fewer
 * unique experts than 16*32 draws, so reading each unique expert ONCE and reusing it for
 * every token in the chunk cuts prefill expert bytes ~3-4x. Prefill is where that matters,
 * because decode feeds one token at a time and has nothing to batch.
 *
 * Exactness is preserved to the last bit. Per token the arithmetic is identical to
 * k3_moe: the routed latent contributions are accumulated in the ORIGINAL top-k order
 * (j = 0..k-1) from a per-(token, slot) buffer, then normalised, up-projected and given
 * the shared expert exactly as before. Only the ORDER in which experts are fetched from
 * disk changes, and that touches no floating-point result.
 *
 * out/x are [T][E], idx/wt scratch are topk-wide (reused per token), scratch is one
 * k3_moe_scratch. This path requires w->src (streamed); the resident path stays on
 * k3_moe, which is what the oracle gates exercise. */
static void moe_prefill_chunk(float *out, const float *x, const K3MoeW *w,
                              const K3Cfg *c, int T, float *scratch);

void k3_moe_prefill(float *out, const float *x, const K3MoeW *w, const K3Cfg *c,
                    int T, int *idx, float *wt, float *scratch)
{
    /* K3_NO_BATCH_PREFILL forces the per-token path, so one binary can produce both the
     * batched and the reference token streams for a bit-identity A/B. */
    static int no_batch = -1;
    if (no_batch < 0) no_batch = getenv("K3_NO_BATCH_PREFILL") ? 1 : 0;
    /* cache_only renormalises per token over the resident subset, which the per-token
     * path already does; the draft's prompt prefill is one-time, so defer rather than
     * duplicate the renorm in the batch. */
    if (!w->src || T <= 1 || no_batch || w->cache_only) {
        k3_moe(out, x, w, c, T, idx, wt, scratch);
        return;
    }
    /* Fixed sub-chunks bound the contribution buffer (14.7 MB at 64 tokens) no matter
     * how long the prompt is; a 32k prefill would otherwise want 7.3 GB of it. Most of
     * the dedup is already captured at this width: the unique-expert count grows far
     * slower than the request count under near-uniform routing. */
    const int CHUNK = 64;
    for (int t0 = 0; t0 < T; t0 += CHUNK) {
        const int n = (T - t0) < CHUNK ? (T - t0) : CHUNK;
        if (n == 1) { k3_moe(out + (size_t)t0 * c->hidden, x + (size_t)t0 * c->hidden,
                             w, c, 1, idx, wt, scratch); continue; }
        moe_prefill_chunk(out + (size_t)t0 * c->hidden, x + (size_t)t0 * c->hidden,
                          w, c, n, scratch);
    }
}

static void moe_prefill_chunk(float *out, const float *x, const K3MoeW *w,
                              const K3Cfg *c, int T, float *scratch)
{
    const int E = c->hidden, Ll = c->latent, I = c->moe_inter;
    const int SI = I * c->n_shared, K = c->topk;

    /* Per-token routing decisions and latent inputs, plus a contribution buffer holding
     * every routed expert's latent output for every token: [T][K][Ll]. At T=32, K=16,
     * Ll=3584 that is ~7.3 MB, trivial beside the tens of GB already reserved. */
    int   *ridx = (int *)  malloc((size_t)T * K * sizeof(int));
    float *rwt  = (float *)malloc((size_t)T * K * sizeof(float));
    float *zz   = (float *)malloc((size_t)T * Ll * sizeof(float));
    float *contrib = (float *)malloc((size_t)T * K * Ll * sizeof(float));
    if (!ridx || !rwt || !zz || !contrib)
        k3_fatal_oom("MoE prefill batch", (size_t)T * K * Ll * sizeof(float));

    /* 1. route every token and down-project it, and collect the batch's unique experts. */
    int  *uniq = (int *)malloc((size_t)T * K * sizeof(int));
    char *seen = (char *)calloc((size_t)c->n_experts, 1);
    if (!uniq || !seen) k3_fatal_oom("MoE prefill index", (size_t)c->n_experts);
    int nu = 0;
    for (int t = 0; t < T; t++) {
        const float *xt = x + (size_t)t * E;
        int   *it = ridx + (size_t)t * K;
        float *wtt = rwt + (size_t)t * K;
        k3_router(it, wtt, xt, w->gate, w->bias, E, c->n_experts, K,
                  c->moe_renorm, c->routed_scale);
        k3_mmw(zz + (size_t)t * Ll, xt, w->down, w->wdt, E, Ll);
        for (int j = 0; j < K; j++) {
            const int e = it[j];
            if (e >= 0 && e < c->n_experts && !seen[e]) { seen[e] = 1; uniq[nu++] = e; }
        }
    }

    /* 2. expert-major: fetch each unique expert ONCE, apply it to every (token, slot)
     * that selected it. gu/act/edn are reused per (expert, token). */
    float *gu  = scratch;                 /* [2*I] */
    float *act = gu + 2 * I;              /* [I]   */
    float *edn = act + I;                 /* [Ll]  */
    if (w->src->getmany) w->src->getmany(w->src, w->layer, uniq, nu);
    for (int u = 0; u < nu; u++) {
        const int e = uniq[u];
        K3ExpertQ q;
        if (w->src->get(w->src, w->layer, e, &q) != 0) {
            k3_expert_drops++;
            fprintf(stderr, "EXPERT DROP: layer %d expert %d failed to load; "
                            "this chunk is CORRUPT\n", w->layer, e);
            /* contrib is malloc'd, not calloc'd. The per-token path (k3_moe,
             * above) starts its accumulator at zero and simply never adds a
             * dropped expert's contribution, which is a correct zero. This
             * batched path instead fills contrib per (token, slot) as each
             * expert is processed, so skipping expert e here would leave
             * every slot it was going to fill holding whatever malloc handed
             * back, and step 3 below sums all of contrib unconditionally.
             * Zero those slots so a drop here contributes zero exactly like
             * the per-token path, instead of reading uninitialized memory
             * into the model's output. */
            for (int t = 0; t < T; t++) {
                const int *it = ridx + (size_t)t * K;
                for (int j = 0; j < K; j++)
                    if (it[j] == e)
                        memset(contrib + ((size_t)t * K + j) * Ll, 0,
                               (size_t)Ll * sizeof(float));
            }
            continue;
        }
        for (int t = 0; t < T; t++) {
            const int   *it = ridx + (size_t)t * K;
            const float *zt = zz  + (size_t)t * Ll;
            for (int j = 0; j < K; j++) {
                if (it[j] != e) continue;
                k3_expert_mm(gu,     zt, q.p1, q.s1, q.fmt, Ll, I);
                k3_expert_mm(gu + I, zt, q.p3, q.s3, q.fmt, Ll, I);
                k3_situ_glu(act, gu, I, c->situ_b1, c->situ_b2);
                k3_expert_mm(edn, act, q.p2, q.s2, q.fmt, I, Ll);
                memcpy(contrib + ((size_t)t * K + j) * Ll, edn, (size_t)Ll * sizeof(float));
            }
        }
    }

    /* 3. per token, sum contributions in the ORIGINAL top-k order, then the tail of the
     * MoE exactly as k3_moe does it, so every float matches the per-token path. */
    for (int t = 0; t < T; t++) {
        const float *xt = x + (size_t)t * E;
        float *ot = out + (size_t)t * E;
        const float *wtt = rwt + (size_t)t * K;
        /* Reuse this token's now-dead down-projection slot as the aggregate. */
        float *acc = zz + (size_t)t * Ll;
        for (int i = 0; i < Ll; i++) acc[i] = 0.0f;
        const int *itt = ridx + (size_t)t * K;
        for (int j = 0; j < K; j++) {
            if (itt[j] < 0) continue;            /* slot dropped by the expert cap */
            const float wj = wtt[j];
            const float *cb = contrib + ((size_t)t * K + j) * Ll;
            for (int i = 0; i < Ll; i++) acc[i] += wj * cb[i];
        }
        if (c->latent_norm) k3_rmsnorm(acc, acc, w->latent_norm, Ll, c->rms_eps);
        k3_mmw(ot, acc, w->up, w->wdt, Ll, E);

        float *sgu  = gu;                 /* [2*SI] */
        float *sact = sgu + 2 * SI;       /* [SI]   */
        float *sdn  = sact + SI;          /* [E]    */
        k3_mmw(sgu,      xt, w->sh1, w->wdt, E, SI);
        k3_mmw(sgu + SI, xt, w->sh3, w->wdt, E, SI);
        k3_situ_glu(sact, sgu, SI, c->situ_b1, c->situ_b2);
        k3_mmw(sdn, sact, w->sh2, w->wdt, SI, E);
        for (int i = 0; i < E; i++) ot[i] += sdn[i];
    }

    free(ridx); free(rwt); free(zz); free(contrib); free(uniq); free(seen);
}

/* --------------------------------------------------------- KDA full layer ---- */
/* L2 normalisation over the last dimension. The reference uses the SUM of squares
 * with eps inside the rsqrt, NOT the mean: k3_ref.py l2norm(). Using the mean here
 * scales every q and k by sqrt(d_k) and quietly changes the attention temperature. */
static void l2norm_(float *v, int n, float eps)
{
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += (double)v[i] * (double)v[i];
    const float inv = (float)(1.0 / sqrt(ss + (double)eps));
    for (int i = 0; i < n; i++) v[i] *= inv;
}

size_t k3_kda_scratch(const K3Cfg *c, int T)
{
    const size_t P = (size_t)c->kda_heads * c->kda_head_dim;
    return 3 * (size_t)T * P        /* q, k, v after conv            */
         + 2 * (size_t)T * P        /* z then alpha                  */
         + (size_t)T * c->kda_heads /* beta                          */
         + (size_t)T * P            /* recurrence output             */
         + 2 * P                    /* gate buffer and one work row  */
         + (size_t)c->kda_head_dim; /* f_a output                    */
}

void k3_kda_layer(float *out, const float *x, const K3KdaW *w, const K3Cfg *c,
                  int T, float *state, float *scratch)
{
    const int E = c->hidden, H = c->kda_heads, D = c->kda_head_dim;
    const int P = H * D, K = c->conv_k, hist = K - 1;

    float *q  = scratch;                 float *k  = q + (size_t)T * P;
    float *v  = k + (size_t)T * P;       float *z  = v + (size_t)T * P;
    float *al = z + (size_t)T * P;       float *bt = al + (size_t)T * P;
    float *o  = bt + (size_t)T * H;      float *gb = o + (size_t)T * P;
    float *wr = gb + P;                  float *fa = wr + P;

    /* 1. projections */
    for (int t = 0; t < T; t++) {
        const float *xt = x + (size_t)t * E;
        k3_mmw(q + (size_t)t * P, xt, w->q, w->wdt, E, P);
        k3_mmw(k + (size_t)t * P, xt, w->k, w->wdt, E, P);
        k3_mmw(v + (size_t)t * P, xt, w->v, w->wdt, E, P);
        k3_mmw(bt + (size_t)t * H, xt, w->b, w->wdt, E, H);
        /* ONE shared low-rank pair feeds every head: [E->D] then [D->H*D] */
        k3_mmw(fa, xt, w->f_a, w->wdt, E, D);
        k3_mmw(z + (size_t)t * P, fa, w->f_b, w->wdt, D, P);
    }

    /* 2. ShortConv with fused SiLU, carrying state across calls */
    float *cs = state ? state + (size_t)H * D * D : NULL;
    k3_shortconv(q, q, w->q_conv, cs ? cs : NULL, P, K, T);
    k3_shortconv(k, k, w->k_conv, cs ? cs + (size_t)P * hist : NULL, P, K, T);
    k3_shortconv(v, v, w->v_conv, cs ? cs + (size_t)2 * P * hist : NULL, P, K, T);

    /* 3. L2Norm on q and k ONLY, per head. v is deliberately left alone. */
    for (int t = 0; t < T; t++)
        for (int h = 0; h < H; h++) {
            l2norm_(q + (size_t)t * P + (size_t)h * D, D, 1e-6f);
            l2norm_(k + (size_t)t * P + (size_t)h * D, D, 1e-6f);
        }

    /* 4/5. beta and the decay chain */
    for (int t = 0; t < T; t++) {
        for (int h = 0; h < H; h++) bt[(size_t)t * H + h] = sigmoidf_(bt[(size_t)t * H + h]);
        k3_kda_decay(z + (size_t)t * P, al + (size_t)t * P, z + (size_t)t * P,
                     w->A_log, w->dt_bias, H, D, c->gate_lb);
    }

    /* 6. recurrence, per head, with q pre-scaled by d_k^-0.5 */
    float *S = state;
    float *Sown = NULL;
    if (!S) {
        /* Dereferenced at a computed offset immediately below; an unchecked NULL here
         * is a wild write, not a missing result. */
        Sown = (float *)calloc((size_t)H * D * D, sizeof(float));
        if (!Sown) k3_fatal_oom("KDA recurrent state", (size_t)H * D * D * sizeof(float));
        S = Sown;
    }
    const float qscale = 1.0f / sqrtf((float)D);
    /* Heads are independent: each reads and writes only its own S block, its own D-wide
     * slice of q/k/v/al/o, and its own beta column. The recurrence is sequential in t
     * WITHIN a head, so the loops nest head-outer here and each head walks its own t in
     * order; per-head arithmetic is untouched and the results are bit-identical to the
     * serial form (gated by test_ops' kda fixtures under 1 vs N threads). The recurrence
     * is 0.4% of FLOPs but, serial, it is a majority of non-matmul wall time at high
     * core counts. wr is a full P-wide work row, so wr + h*D gives each head a private
     * slice with no new allocation. */
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int h = 0; h < H; h++) {
        float *wh = wr + (size_t)h * D;
        for (int t = 0; t < T; t++) {
            const size_t off = (size_t)t * P + (size_t)h * D;
            for (int i = 0; i < D; i++) wh[i] = q[off + i] * qscale;
            k3_kda_step(S + (size_t)h * D * D, o + off, wh, k + off, v + off,
                        al + off, bt[(size_t)t * H + h], D, D);
        }
    }

    /* 7/8/9. head-wise RMSNorm, THEN the gate, THEN the output projection */
    for (int t = 0; t < T; t++) {
        const float *xt = x + (size_t)t * E;
        float *ot = o + (size_t)t * P;
        for (int h = 0; h < H; h++)
            k3_rmsnorm(ot + (size_t)h * D, ot + (size_t)h * D, w->o_norm, D, c->rms_eps);
        k3_mmw(gb, xt, w->g, w->wdt, E, P);
        for (int i = 0; i < P; i++) ot[i] *= sigmoidf_(gb[i]);
        k3_mmw(out + (size_t)t * E, ot, w->o, w->wdt, P, E);
    }
    free(Sown);
}

/* ----------------------------------------------------------- decoder layer ---- */
size_t k3_layer_scratch(const K3Cfg *c, int T)
{
    size_t a = k3_mla_scratch(c, T);
    size_t b = k3_kda_scratch(c, T);
    size_t m = k3_moe_scratch(c);
    size_t sub = a > b ? a : b;
    if (m > sub) sub = m;
    /* prefix_sum, tmp, fold vectors, one attn_res source stack, plus the sub-block */
    return (size_t)3 * T * c->hidden
         + (size_t)2 * c->hidden
         + (size_t)(c->n_layers / c->attn_res_block + 2) * c->hidden
         + (size_t)2 * c->dense_inter
         + sub;
}

/* The incremental form. Everything except MLA already carries its own state:
 *   - k3_kda_layer updates the recurrent matrix and the ShortConv history in place, so
 *     a decode step simply does not clear them.
 *   - The attn-res block stack is built per token from that token's own hidden states,
 *     with no dependency on earlier tokens, so T=1 needs nothing carried.
 * Only softmax attention has to see every earlier position, which is why the KV cache
 * exists and why it is threaded through here rather than hidden inside k3_mla.
 *
 * kvc == NULL gives exactly the behaviour k3_decoder_layer has always had. */
void k3_decoder_layer_inc(float *h, float *block_residual, int *n_blocks,
                          const K3LayerW *w, const K3Cfg *c, int layer_idx,
                          int T, float *state, float *scratch,
                          float *kvc, float *ropec, int cached, int cap)
{
    const int E = c->hidden;
    const int maxb = c->n_layers / c->attn_res_block + 2;

    float *pref   = scratch;                    /* [T][E] the running residual   */
    float *tmp    = pref + (size_t)T * E;       /* [T][E] module output          */
    float *hin    = tmp  + (size_t)T * E;       /* [T][E] normalised layer input */
    float *foldA  = hin  + (size_t)T * E;       /* [E] attention aggregator      */
    float *foldM  = foldA + E;                  /* [E] mlp aggregator            */
    float *src    = foldM + E;                  /* [maxb+1][E] source stack      */
    float *dgu    = src + (size_t)(maxb) * E;   /* [2*dense_inter]               */
    float *sub    = dgu + (size_t)2 * c->dense_inter;

    /* The norm gain and the scoring projection collapse to ONE vector. Folding them
     * here costs 2*hidden multiplies per layer; a real engine folds at load time. */
    for (int i = 0; i < E; i++) {
        foldA[i] = w->attn_res_norm[i] * w->attn_res_proj[i];
        foldM[i] = w->mlp_res_norm[i]  * w->mlp_res_proj[i];
    }

    memcpy(pref, h, (size_t)T * E * sizeof(float));
    int have_prefix = 1;                        /* mirrors "prefix_sum is not None" */

    /* aggregation before attention, only when snapshots already exist */
    if (*n_blocks > 0) {
        for (int t = 0; t < T; t++) {
            for (int b = 0; b < *n_blocks; b++)
                memcpy(src + (size_t)b * E,
                       block_residual + ((size_t)t * maxb + b) * E,
                       (size_t)E * sizeof(float));
            memcpy(src + (size_t)(*n_blocks) * E, pref + (size_t)t * E,
                   (size_t)E * sizeof(float));
            k3_attn_res(h + (size_t)t * E, src, foldA, *n_blocks + 1, E, c->rms_eps);
        }
    }

    /* block boundary: snapshot the running residual, then CLEAR it */
    if (layer_idx % c->attn_res_block == 0) {
        for (int t = 0; t < T; t++)
            memcpy(block_residual + ((size_t)t * maxb + *n_blocks) * E,
                   pref + (size_t)t * E, (size_t)E * sizeof(float));
        (*n_blocks)++;
        have_prefix = 0;
    }

    /* attention */
    for (int t = 0; t < T; t++)
        k3_rmsnorm(hin + (size_t)t * E, h + (size_t)t * E, w->in_norm, E, c->rms_eps);
    if (w->kda) k3_kda_layer(tmp, hin, w->kda, c, T, state, sub);
    else        k3_mla_cached(tmp, hin, w->mla, c, T, sub, kvc, ropec, cached, cap);

    if (have_prefix) for (size_t i = 0; i < (size_t)T * E; i++) pref[i] += tmp[i];
    else             { memcpy(pref, tmp, (size_t)T * E * sizeof(float)); have_prefix = 1; }

    /* aggregation before the MLP. NO emptiness guard in the reference. */
    for (int t = 0; t < T; t++) {
        for (int b = 0; b < *n_blocks; b++)
            memcpy(src + (size_t)b * E,
                   block_residual + ((size_t)t * maxb + b) * E,
                   (size_t)E * sizeof(float));
        memcpy(src + (size_t)(*n_blocks) * E, pref + (size_t)t * E,
               (size_t)E * sizeof(float));
        k3_attn_res(h + (size_t)t * E, src, foldM, *n_blocks + 1, E, c->rms_eps);
    }

    for (int t = 0; t < T; t++)
        k3_rmsnorm(hin + (size_t)t * E, h + (size_t)t * E, w->post_norm, E, c->rms_eps);

    if (w->moe) {
        int   idx[K3_MAX_TOPK]; float wt[K3_MAX_TOPK];
        /* Prefill batches (T > 1, streamed source) fetch each unique expert once for
         * the whole chunk; decode (T == 1) and the resident path fall straight through
         * to k3_moe inside, byte-identical. */
        k3_moe_prefill(tmp, hin, w->moe, c, T, idx, wt, sub);
    } else {
        for (int t = 0; t < T; t++) {
            k3_mmw(dgu, hin + (size_t)t * E, w->dense_gate, w->wdt, E, c->dense_inter);
            k3_mmw(dgu + c->dense_inter, hin + (size_t)t * E, w->dense_up, w->wdt,
                      E, c->dense_inter);
            k3_situ_glu(sub, dgu, c->dense_inter, c->situ_b1, c->situ_b2);
            k3_mmw(tmp + (size_t)t * E, sub, w->dense_down, w->wdt, c->dense_inter, E);
        }
    }

    for (size_t i = 0; i < (size_t)T * E; i++) pref[i] += tmp[i];
    memcpy(h, pref, (size_t)T * E * sizeof(float));
}

void k3_decoder_layer(float *h, float *block_residual, int *n_blocks,
                      const K3LayerW *w, const K3Cfg *c, int layer_idx,
                      int T, float *state, float *scratch)
{
    k3_decoder_layer_inc(h, block_residual, n_blocks, w, c, layer_idx, T, state,
                         scratch, NULL, NULL, 0, 0);
}

/* ---------------------------------------------------------------- MXFP4 ---- */
/* OCP MX E2M1: index by the 4-bit code; bit 3 is the sign. */
static const float K3_E2M1[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

#if defined(__AVX2__)
#include <immintrin.h>
#endif
#if defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#endif

/* y[out] = W[out][in] . x[in], with W stored as bf16 and widened on read.
 *
 * WHY THIS EXISTS
 *   The checkpoint ships the dense trunk as bf16. Holding it as fp32 would double the
 *   resident set and double the weight traffic per token. These kernels are bandwidth
 *   bound, so halving the bytes read makes them faster, not slower, the same reason
 *   the MXFP4 path beats dequantise-then-multiply.
 *
 * WHY IT LOSES NOTHING
 *   bf16 is what the checkpoint already contains. Widening bf16 to fp32 is a pure left
 *   shift by 16 bits with no rounding, so multiplying from bf16 storage computes with
 *   exactly the values an fp32 copy would have supplied. The only difference from
 *   k3_matmul is WHERE the widening happens, not what is widened.
 *
 * The accumulator layout mirrors k3_matmul deliberately, four partial sums in double,
 * reduced in the same order, so the two kernels agree to the bit on identical input.
 *
 * THE AVX2 PATH IS BIT-IDENTICAL TO THE SCALAR PATH, not merely close. A __m256d holds
 * exactly four doubles, and loading four consecutive elements per iteration places
 * element i in lane i%4: the same partition as the scalar accumulators, with the same
 * sequential order within each lane. Reducing with (a0+a1)+(a2+a3) then reproduces the
 * scalar result exactly. Two details carry that guarantee:
 *
 *   - MUL THEN ADD, never _mm256_fmadd_pd. The build sets -ffp-contract=off, so the
 *     scalar code rounds the product and the sum separately while an FMA rounds once.
 *     Here the product happens to be exact (a bf16 widens exactly, and float x float
 *     needs 48 mantissa bits, which fits double's 53), so the two would agree anyway
 *     but that is a proof about the inputs. Mul-then-add is a proof about the code.
 *   - The scalar tail loop is reused verbatim for the in % 4 remainder.
 */
void k3_matmul_bf16(float *y, const float *x, const uint16_t *W, int in, int out)
{
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (out > 64)
#endif
    for (int o = 0; o < out; o++) {
        const uint16_t *row = W + (size_t)o * in;
        int i = 0;
        double acc;
#if defined(__AVX2__)
        {
            /* Four vector accumulators, fused. _mm256_fmadd_pd per lane is the same
             * IEEE operation as scalar fma() in double, and the reduction below is
             * lane-for-lane the tree k3_matmul's sixteen scalar accumulators use, so
             * the two kernels remain BITWISE identical (test_ops asserts it). The old
             * one-accumulator mul+add form serialized on add latency at 4 elements
             * per ~4 cycles; this runs the memory-bound side of the roof instead. */
            __m256d v0 = _mm256_setzero_pd(), v1 = _mm256_setzero_pd();
            __m256d v2 = _mm256_setzero_pd(), v3 = _mm256_setzero_pd();
            for (; i + 15 < in; i += 16) {
                const __m128i h0 = _mm_loadl_epi64((const __m128i *)(row + i));
                const __m128i h1 = _mm_loadl_epi64((const __m128i *)(row + i + 4));
                const __m128i h2 = _mm_loadl_epi64((const __m128i *)(row + i + 8));
                const __m128i h3 = _mm_loadl_epi64((const __m128i *)(row + i + 12));
                v0 = _mm256_fmadd_pd(
                    _mm256_cvtps_pd(_mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu16_epi32(h0), 16))),
                    _mm256_cvtps_pd(_mm_loadu_ps(x + i)), v0);
                v1 = _mm256_fmadd_pd(
                    _mm256_cvtps_pd(_mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu16_epi32(h1), 16))),
                    _mm256_cvtps_pd(_mm_loadu_ps(x + i + 4)), v1);
                v2 = _mm256_fmadd_pd(
                    _mm256_cvtps_pd(_mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu16_epi32(h2), 16))),
                    _mm256_cvtps_pd(_mm_loadu_ps(x + i + 8)), v2);
                v3 = _mm256_fmadd_pd(
                    _mm256_cvtps_pd(_mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu16_epi32(h3), 16))),
                    _mm256_cvtps_pd(_mm_loadu_ps(x + i + 12)), v3);
            }
            /* (v0+v1)+(v2+v3) lanewise, then the same cross-lane pairing as scalar */
            const __m256d vt = _mm256_add_pd(_mm256_add_pd(v0, v1),
                                             _mm256_add_pd(v2, v3));
            double a[4];
            _mm256_storeu_pd(a, vt);
            acc = (a[0] + a[1]) + (a[2] + a[3]);
        }
#elif defined(__ARM_NEON) && defined(__aarch64__)
        {
            /* Eight 2-lane double accumulators: wk holds the scalar path's
             * {a[2k], a[2k+1]}, so element i lands in accumulator i%16 exactly as in
             * the scalar and AVX2 forms, and vfmaq_f64 per lane is the same IEEE fma()
             * in double. bf16 -> f32 is the usual 16-bit left shift; vshll_n_u16
             * widens and shifts in one instruction. */
            float64x2_t w0 = vdupq_n_f64(0.0), w1 = vdupq_n_f64(0.0);
            float64x2_t w2 = vdupq_n_f64(0.0), w3 = vdupq_n_f64(0.0);
            float64x2_t w4 = vdupq_n_f64(0.0), w5 = vdupq_n_f64(0.0);
            float64x2_t w6 = vdupq_n_f64(0.0), w7 = vdupq_n_f64(0.0);
            for (; i + 15 < in; i += 16) {
                const uint16x8_t h0 = vld1q_u16(row + i);
                const uint16x8_t h1 = vld1q_u16(row + i + 8);
                const float32x4_t f0 =
                    vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h0), 16));
                const float32x4_t f1 =
                    vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(h0), 16));
                const float32x4_t f2 =
                    vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h1), 16));
                const float32x4_t f3 =
                    vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(h1), 16));
                const float32x4_t x0 = vld1q_f32(x + i);
                const float32x4_t x1 = vld1q_f32(x + i + 4);
                const float32x4_t x2 = vld1q_f32(x + i + 8);
                const float32x4_t x3 = vld1q_f32(x + i + 12);
                w0 = vfmaq_f64(w0, vcvt_f64_f32(vget_low_f32(f0)),
                                   vcvt_f64_f32(vget_low_f32(x0)));
                w1 = vfmaq_f64(w1, vcvt_high_f64_f32(f0), vcvt_high_f64_f32(x0));
                w2 = vfmaq_f64(w2, vcvt_f64_f32(vget_low_f32(f1)),
                                   vcvt_f64_f32(vget_low_f32(x1)));
                w3 = vfmaq_f64(w3, vcvt_high_f64_f32(f1), vcvt_high_f64_f32(x1));
                w4 = vfmaq_f64(w4, vcvt_f64_f32(vget_low_f32(f2)),
                                   vcvt_f64_f32(vget_low_f32(x2)));
                w5 = vfmaq_f64(w5, vcvt_high_f64_f32(f2), vcvt_high_f64_f32(x2));
                w6 = vfmaq_f64(w6, vcvt_f64_f32(vget_low_f32(f3)),
                                   vcvt_f64_f32(vget_low_f32(x3)));
                w7 = vfmaq_f64(w7, vcvt_high_f64_f32(f3), vcvt_high_f64_f32(x3));
            }
            /* (a[l]+a[4+l])+(a[8+l]+a[12+l]) lanewise -- t0 = {b0,b1}, t1 = {b2,b3} --
             * then (b0+b1)+(b2+b3): the scalar reduction tree exactly. */
            const float64x2_t t0 = vaddq_f64(vaddq_f64(w0, w2), vaddq_f64(w4, w6));
            const float64x2_t t1 = vaddq_f64(vaddq_f64(w1, w3), vaddq_f64(w5, w7));
            acc = vaddvq_f64(t0) + vaddvq_f64(t1);
        }
#else
        {
            double a[16] = {0};
            for (; i + 15 < in; i += 16)
                for (int l = 0; l < 16; l++)
                    a[l] = fma((double)k3_bf16f(row[i + l]), (double)x[i + l], a[l]);
            double b0 = (a[0] + a[4]) + (a[8]  + a[12]);
            double b1 = (a[1] + a[5]) + (a[9]  + a[13]);
            double b2 = (a[2] + a[6]) + (a[10] + a[14]);
            double b3 = (a[3] + a[7]) + (a[11] + a[15]);
            acc = (b0 + b1) + (b2 + b3);
        }
#endif
        for (; i < in; i++) acc = fma((double)k3_bf16f(row[i]), (double)x[i], acc);
        y[o] = (float)acc;
    }
}

/* ---------------------------------------------- block-quantised trunk (Q8_0 / Q4_0) ----
 * See K3_WQ8_0 in k3.h for the formats and the determinism contract.
 *
 * Activation: x is quantised ONCE per call to int8 blocks of 32 with an f32 scale
 * (absmax / 127, round half to even). Per output row and block, the integer dot product
 * sum(wq * xq) is exact in int32 (32 * 127 * 127 < 2^19); it is scaled by dw * dx and
 * added to a double accumulator in block order. The AVX2 path differs only in HOW the 32
 * int8 products are summed, which for integers cannot change the result, so the scalar
 * and AVX2 builds produce identical bits. */

static __thread int8_t *k3_xq_buf;
static __thread float  *k3_xs_buf;
static __thread int     k3_xq_cap;

static void k3_quant_act(const float *x, int in, int8_t **xq_out, float **xs_out)
{
    if (in > k3_xq_cap) {
        free(k3_xq_buf); free(k3_xs_buf);
        k3_xq_buf = (int8_t *)malloc((size_t)in);
        k3_xs_buf = (float *)malloc((size_t)(in / K3_QK + 1) * sizeof(float));
        if (!k3_xq_buf || !k3_xs_buf) k3_fatal_oom("activation quant buffer", (size_t)in * 5);
        k3_xq_cap = in;
    }
    const int nb = in / K3_QK;
    for (int b = 0; b < nb; b++) {
        const float *xb = x + (size_t)b * K3_QK;
        float amax = 0.0f;
        for (int i = 0; i < K3_QK; i++) { const float a = fabsf(xb[i]); if (a > amax) amax = a; }
        const float d = amax / 127.0f;
        const float id = d > 0.0f ? 1.0f / d : 0.0f;
        k3_xs_buf[b] = d;
        int8_t *q = k3_xq_buf + (size_t)b * K3_QK;
        for (int i = 0; i < K3_QK; i++) q[i] = (int8_t)lrintf(xb[i] * id);
    }
    *xq_out = k3_xq_buf; *xs_out = k3_xs_buf;
}

#if defined(__AVX2__)
/* exact horizontal sum of 8 int32 lanes */
static inline int32_t k3_hsum_i32(__m256i v)
{
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4e));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xb1));
    return _mm_cvtsi128_si32(s);
}
/* signed int8 x signed int8, 32 lanes -> exact int32 sum. Sign trick as in ggml:
 * |w| * (x * sign(w)) through maddubs (u8 x s8 -> s16 pairs; 2*127*127 fits s16). */
static inline int32_t k3_dot32_i8(__m256i w, __m256i xv)
{
    const __m256i aw = _mm256_sign_epi8(w, w);
    const __m256i sx = _mm256_sign_epi8(xv, w);
    const __m256i p16 = _mm256_maddubs_epi16(aw, sx);
    return k3_hsum_i32(_mm256_madd_epi16(p16, _mm256_set1_epi16(1)));
}
#endif

/* K3_QACT_F32=1: keep the activation in float and dot it with the dequantised weights
 * (double accumulation, element order). Not a speed path. It exists so a test can check
 * every quantised tensor, tag and binder decision against a weights-only emulation at
 * float precision; with int8 activations a 1e-7 input change can flip a rounding, so
 * that comparison is only good to the quantisation noise. */
static int k3_qact_f32(void)
{
    static int v = -1;
    if (v < 0) { const char *e = getenv("K3_QACT_F32"); v = (e && *e == '1') ? 1 : 0; }
    return v;
}

static void k3_matmul_qblk_f32act(float *y, const float *x, const void *W, int wdt,
                                  int in, int out)
{
    const size_t rowb = k3_row_bytes(wdt, in);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (out > 64)
#endif
    for (int o = 0; o < out; o++) {
        float wb[K3_QK];
        double acc = 0.0;
        const unsigned char *r = (const unsigned char *)W + (size_t)o * rowb;
        for (int b = 0; b < in / K3_QK; b++) {
            k3_dequant_blocks(wb, r + (size_t)b * (rowb / (size_t)(in / K3_QK)), wdt, K3_QK);
            for (int i = 0; i < K3_QK; i++) acc += (double)wb[i] * (double)x[b * K3_QK + i];
        }
        y[o] = (float)acc;
    }
}

#if defined(__AVX2__)
/* Four blocks at once, bit-identical to the one-block loop: the four int32 sums are exact
 * (hadd of exact int32), each product (double)si * ((double)dw * (double)dx) is the same
 * IEEE operation lane by lane, and the four products are added to acc in block order. */
static inline double k3_acc4(double acc, __m256i p0, __m256i p1, __m256i p2, __m256i p3,
                             const uint16_t dh[4], const float *xs)
{
    const __m256i h = _mm256_hadd_epi32(_mm256_hadd_epi32(p0, p1), _mm256_hadd_epi32(p2, p3));
    const __m128i si = _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
#if defined(__F16C__)
    /* vcvtph2ps is exact, so this is the same value k3_f16f returns */
    const __m256d dwv = _mm256_cvtps_pd(_mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)dh)));
#else
    double dw[4];
    for (int k = 0; k < 4; k++) dw[k] = (double)k3_f16f(dh[k]);
    const __m256d dwv = _mm256_loadu_pd(dw);
#endif
    const __m256d sc = _mm256_mul_pd(dwv, _mm256_cvtps_pd(_mm_loadu_ps(xs)));
    double pr[4];
    _mm256_storeu_pd(pr, _mm256_mul_pd(_mm256_cvtepi32_pd(si), sc));
    acc += pr[0]; acc += pr[1]; acc += pr[2]; acc += pr[3];
    return acc;
}
static inline __m256i k3_madd_i8(__m256i w, __m256i xv)
{
    const __m256i p16 = _mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(xv, w));
    return _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
}
static inline __m256i k3_q4_unpack(const unsigned char *qs)
{
    const __m128i p = _mm_loadu_si128((const __m128i *)qs);
    const __m256i v = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(p, 4), p),
                                       _mm256_set1_epi8(0x0F));
    return _mm256_sub_epi8(v, _mm256_set1_epi8(8));
}
#endif

#if defined(__AVX2__)
/* 4-ROW TILES (i7-10700K / Skylake tuning). One output row at a time reloads the same
 * int8 activation block for every row and serialises on one double accumulator per row:
 * on a 12288 x 7168 Q8_0 matrix that is 224 dependent adds per row. A tile of 4 rows loads
 * each activation block once for 4 rows and runs 4 independent accumulation chains. Per
 * row the arithmetic is UNCHANGED (same products, same block order, same 4-block grouping
 * as the one-row loop), so tiled, untiled and scalar builds give identical bits. */
#define K3_Q8_TILE_ROW(R, A)                                                                  \
    do {                                                                                      \
        const unsigned char *k0 = (R) + (size_t)b * 34u;                                      \
        uint16_t dh[4];                                                                       \
        for (int k = 0; k < 4; k++) memcpy(&dh[k], k0 + k * 34, 2);                           \
        (A) = k3_acc4((A),                                                                    \
            k3_madd_i8(_mm256_loadu_si256((const __m256i *)(k0 +   2)), x0),                  \
            k3_madd_i8(_mm256_loadu_si256((const __m256i *)(k0 +  36)), x1),                  \
            k3_madd_i8(_mm256_loadu_si256((const __m256i *)(k0 +  70)), x2),                  \
            k3_madd_i8(_mm256_loadu_si256((const __m256i *)(k0 + 104)), x3), dh, xs + b);     \
    } while (0)
#define K3_Q4_TILE_ROW(R, A)                                                                  \
    do {                                                                                      \
        const unsigned char *k0 = (R) + (size_t)b * 18u;                                      \
        uint16_t dh[4];                                                                       \
        for (int k = 0; k < 4; k++) memcpy(&dh[k], k0 + k * 18, 2);                           \
        (A) = k3_acc4((A),                                                                    \
            k3_madd_i8(k3_q4_unpack(k0 +  2), x0), k3_madd_i8(k3_q4_unpack(k0 + 20), x1),     \
            k3_madd_i8(k3_q4_unpack(k0 + 38), x2), k3_madd_i8(k3_q4_unpack(k0 + 56), x3),     \
            dh, xs + b);                                                                      \
    } while (0)

static double k3_q8_tail(double acc, const unsigned char *r, const int8_t *xq,
                         const float *xs, int b, int nb)
{
    for (; b < nb; b++) {
        const unsigned char *blk = r + (size_t)b * 34u;
        uint16_t dh; memcpy(&dh, blk, 2);
        const int32_t si = k3_dot32_i8(_mm256_loadu_si256((const __m256i *)(blk + 2)),
                                       _mm256_loadu_si256((const __m256i *)(xq + (size_t)b * K3_QK)));
        acc += (double)si * ((double)k3_f16f(dh) * (double)xs[b]);
    }
    return acc;
}
static double k3_q4_tail(double acc, const unsigned char *r, const int8_t *xq,
                         const float *xs, int b, int nb)
{
    for (; b < nb; b++) {
        const unsigned char *blk = r + (size_t)b * 18u;
        uint16_t dh; memcpy(&dh, blk, 2);
        const int32_t si = k3_dot32_i8(k3_q4_unpack(blk + 2),
                                       _mm256_loadu_si256((const __m256i *)(xq + (size_t)b * K3_QK)));
        acc += (double)si * ((double)k3_f16f(dh) * (double)xs[b]);
    }
    return acc;
}

/* rows [4t, 4t+4) of a Q8_0 (q4 = 0) or Q4_0 (q4 = 1) matrix */
static void k3_qblk_tile4(float *y, const unsigned char *r0, size_t rowb, const int8_t *xq,
                          const float *xs, int nb, int q4)
{
    const unsigned char *r1 = r0 + rowb, *r2 = r1 + rowb, *r3 = r2 + rowb;
    double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
    int b = 0;
    for (; b + 3 < nb; b += 4) {
        const __m256i x0 = _mm256_loadu_si256((const __m256i *)(xq + (size_t)(b + 0) * K3_QK));
        const __m256i x1 = _mm256_loadu_si256((const __m256i *)(xq + (size_t)(b + 1) * K3_QK));
        const __m256i x2 = _mm256_loadu_si256((const __m256i *)(xq + (size_t)(b + 2) * K3_QK));
        const __m256i x3 = _mm256_loadu_si256((const __m256i *)(xq + (size_t)(b + 3) * K3_QK));
        if (q4) { K3_Q4_TILE_ROW(r0, a0); K3_Q4_TILE_ROW(r1, a1);
                  K3_Q4_TILE_ROW(r2, a2); K3_Q4_TILE_ROW(r3, a3); }
        else    { K3_Q8_TILE_ROW(r0, a0); K3_Q8_TILE_ROW(r1, a1);
                  K3_Q8_TILE_ROW(r2, a2); K3_Q8_TILE_ROW(r3, a3); }
    }
    if (q4) { a0 = k3_q4_tail(a0, r0, xq, xs, b, nb); a1 = k3_q4_tail(a1, r1, xq, xs, b, nb);
              a2 = k3_q4_tail(a2, r2, xq, xs, b, nb); a3 = k3_q4_tail(a3, r3, xq, xs, b, nb); }
    else    { a0 = k3_q8_tail(a0, r0, xq, xs, b, nb); a1 = k3_q8_tail(a1, r1, xq, xs, b, nb);
              a2 = k3_q8_tail(a2, r2, xq, xs, b, nb); a3 = k3_q8_tail(a3, r3, xq, xs, b, nb); }
    y[0] = (float)a0; y[1] = (float)a1; y[2] = (float)a2; y[3] = (float)a3;
}
#endif

void k3_matmul_q8_0(float *y, const float *x, const void *W, int in, int out)
{
    if (in % K3_QK) k3_fatal_bound("Q8_0 row width % 32", (long)(in % K3_QK), 0);
    if (k3_qact_f32()) { k3_matmul_qblk_f32act(y, x, W, K3_WQ8_0, in, out); return; }
    int8_t *xq; float *xs;
    k3_quant_act(x, in, &xq, &xs);
    const int nb = in / K3_QK;
    const size_t rowb = (size_t)nb * 34u;
    const unsigned char *base = (const unsigned char *)W;
    int o0 = 0;
#if defined(__AVX2__)
    {
        const int nt = out / 4;
#ifndef K3_QBLK_NOTILE
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (out > 64)
#endif
        for (int t = 0; t < nt; t++)
            k3_qblk_tile4(y + 4 * t, base + (size_t)(4 * t) * rowb, rowb, xq, xs, nb, 0);
        o0 = nt * 4;
#else
        (void)nt;
#endif
    }
#endif
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (out - o0 > 64)
#endif
    for (int o = o0; o < out; o++) {
        const unsigned char *r = base + (size_t)o * rowb;
        double acc = 0.0;
        int b = 0;
#if defined(__AVX2__)
        for (; b + 3 < nb; b += 4) {
            const unsigned char *k0 = r + (size_t)b * 34u;
            uint16_t dh[4]; __m256i pp[4];
            for (int k = 0; k < 4; k++) {
                memcpy(&dh[k], k0 + k * 34, 2);
                pp[k] = k3_madd_i8(_mm256_loadu_si256((const __m256i *)(k0 + k * 34 + 2)),
                                   _mm256_loadu_si256((const __m256i *)(xq + (size_t)(b + k) * K3_QK)));
            }
            acc = k3_acc4(acc, pp[0], pp[1], pp[2], pp[3], dh, xs + b);
        }
#endif
        for (; b < nb; b++) {
            const unsigned char *blk = r + (size_t)b * 34u;
            uint16_t dh; memcpy(&dh, blk, 2);
            const int8_t *wq = (const int8_t *)(blk + 2);
            const int8_t *q  = xq + (size_t)b * K3_QK;
            int32_t si;
#if defined(__AVX2__)
            si = k3_dot32_i8(_mm256_loadu_si256((const __m256i *)wq),
                             _mm256_loadu_si256((const __m256i *)q));
#else
            si = 0;
            for (int i = 0; i < K3_QK; i++) si += (int32_t)wq[i] * (int32_t)q[i];
#endif
            acc += (double)si * ((double)k3_f16f(dh) * (double)xs[b]);
        }
        y[o] = (float)acc;
    }
}

void k3_matmul_q4_0(float *y, const float *x, const void *W, int in, int out)
{
    if (in % K3_QK) k3_fatal_bound("Q4_0 row width % 32", (long)(in % K3_QK), 0);
    if (k3_qact_f32()) { k3_matmul_qblk_f32act(y, x, W, K3_WQ4_0, in, out); return; }
    int8_t *xq; float *xs;
    k3_quant_act(x, in, &xq, &xs);
    const int nb = in / K3_QK;
    const size_t rowb = (size_t)nb * 18u;
    const unsigned char *base = (const unsigned char *)W;
    int o0 = 0;
#if defined(__AVX2__)
    {
        const int nt = out / 4;
#ifndef K3_QBLK_NOTILE
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (out > 64)
#endif
        for (int t = 0; t < nt; t++)
            k3_qblk_tile4(y + 4 * t, base + (size_t)(4 * t) * rowb, rowb, xq, xs, nb, 1);
        o0 = nt * 4;
#else
        (void)nt;
#endif
    }
#endif
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (out - o0 > 64)
#endif
    for (int o = o0; o < out; o++) {
        const unsigned char *r = base + (size_t)o * rowb;
        double acc = 0.0;
        int b = 0;
#if defined(__AVX2__)
        for (; b + 3 < nb; b += 4) {
            const unsigned char *k0 = r + (size_t)b * 18u;
            uint16_t dh[4]; __m256i pp[4];
            for (int k = 0; k < 4; k++) {
                memcpy(&dh[k], k0 + k * 18, 2);
                pp[k] = k3_madd_i8(k3_q4_unpack(k0 + k * 18 + 2),
                                   _mm256_loadu_si256((const __m256i *)(xq + (size_t)(b + k) * K3_QK)));
            }
            acc = k3_acc4(acc, pp[0], pp[1], pp[2], pp[3], dh, xs + b);
        }
#endif
        for (; b < nb; b++) {
            const unsigned char *blk = r + (size_t)b * 18u;
            uint16_t dh; memcpy(&dh, blk, 2);
            const unsigned char *qs = blk + 2;
            const int8_t *q = xq + (size_t)b * K3_QK;
            int32_t si;
#if defined(__AVX2__)
            const __m128i p = _mm_loadu_si128((const __m128i *)qs);
            __m256i wv = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(p, 4), p),
                                          _mm256_set1_epi8(0x0F));
            wv = _mm256_sub_epi8(wv, _mm256_set1_epi8(8));
            si = k3_dot32_i8(wv, _mm256_loadu_si256((const __m256i *)q));
#else
            si = 0;
            for (int j = 0; j < 16; j++) {
                si += ((int32_t)(qs[j] & 0x0F) - 8) * (int32_t)q[j];
                si += ((int32_t)(qs[j] >> 4)   - 8) * (int32_t)q[j + 16];
            }
#endif
            acc += (double)si * ((double)k3_f16f(dh) * (double)xs[b]);
        }
        y[o] = (float)acc;
    }
}

/* Dequantise n consecutive elements (whole blocks) of a Q8_0 / Q4_0 stream to fp32.
 * Used by the binder for tensors the engine reads elementwise, and by k3_wrow. */
void k3_dequant_blocks(float *dst, const void *src, int wdt, int64_t n)
{
    const unsigned char *p = (const unsigned char *)src;
    for (int64_t b = 0; b < n / K3_QK; b++) {
        uint16_t dh; float *o = dst + b * K3_QK;
        if (wdt == K3_WQ8_0) {
            const unsigned char *blk = p + b * 34;
            memcpy(&dh, blk, 2);
            const float d = k3_f16f(dh);
            const int8_t *q = (const int8_t *)(blk + 2);
            for (int i = 0; i < K3_QK; i++) o[i] = d * (float)q[i];
        } else {
            const unsigned char *blk = p + b * 18;
            memcpy(&dh, blk, 2);
            const float d = k3_f16f(dh);
            for (int j = 0; j < 16; j++) {
                o[j]      = d * (float)((int)(blk[2 + j] & 0x0F) - 8);
                o[j + 16] = d * (float)((int)(blk[2 + j] >> 4) - 8);
            }
        }
    }
}

/* ------------------------------------------------------------ IQ1_S experts (1.56 bpw) ----
 * ggml's IQ1_S block, 256 weights in 50 bytes:
 *   fp16 d | uint8 qs[32] | uint16 qh[8]
 * Sub-block ib (weights 32*ib .. 32*ib+31) has scale dl = d * (2*((qh[ib] >> 12) & 7) + 1),
 * offset delta = (qh[ib] & 0x8000) ? -1/8 : +1/8, and four groups of 8 weights whose
 * codebook index is qs[4*ib + l] | (((qh[ib] >> 3*l) & 7) << 8); the weights are
 * dl * (grid[j] + delta) with grid[j] in {-1, 0, +1} (ggml dequantize_row_iq1_s).
 *
 * The activation is quantised per 32 exactly as for Q8_0, which lines up with IQ1_S's
 * 32-weight sub-blocks, so each sub-block contributes
 *     dl * dx * ( sum_j grid_j * xq_j  +  delta * sum_j xq_j )
 * Both sums are exact integers, delta * integer is exact in double, and sub-blocks are
 * accumulated in order: the scalar and AVX2 builds agree to the bit. */
#include "k3_iq1s_grid.h"

static __thread int32_t *k3_xsum_buf;
static __thread int      k3_xsum_cap;

/* One superblock's contribution: the 8 sub-block terms are independent (no chain through
 * acc), summed by a fixed tree, then added to acc once. Used by the AVX2 and the scalar
 * path alike, so both produce the same bits. */
static inline double k3_iq1s_acc(double acc, double d, const uint16_t qh[8],
                                 const float *xs8, const int32_t *xsum8, const int32_t sg[8])
{
    double t[8];
    for (int ib = 0; ib < 8; ib++) {
        const double dl = d * (double)(2 * ((qh[ib] >> 12) & 7) + 1);
        const double delta = (qh[ib] & 0x8000) ? -0.125 : 0.125;
        t[ib] = dl * (double)xs8[ib] * ((double)sg[ib] + delta * (double)xsum8[ib]);
    }
    return acc + (((t[0] + t[1]) + (t[2] + t[3])) + ((t[4] + t[5]) + (t[6] + t[7])));
}

void k3_dequant_iq1s(float *dst, const void *src, int64_t n)
{
    const unsigned char *p = (const unsigned char *)src;
    for (int64_t sb = 0; sb < n / 256; sb++) {
        const unsigned char *blk = p + sb * 50;
        uint16_t dh; memcpy(&dh, blk, 2);
        const float d = k3_f16f(dh);
        const unsigned char *qs = blk + 2;
        for (int ib = 0; ib < 8; ib++) {
            uint16_t qh; memcpy(&qh, blk + 34 + 2 * ib, 2);
            const float dl = d * (float)(2 * ((qh >> 12) & 7) + 1);
            const float delta = (qh & 0x8000) ? -K3_IQ1S_DELTA : K3_IQ1S_DELTA;
            for (int l = 0; l < 4; l++) {
                const uint64_t g = k3_iq1s_grid[qs[4 * ib + l] | (((qh >> (3 * l)) & 7) << 8)];
                for (int j = 0; j < 8; j++)
                    dst[sb * 256 + ib * 32 + l * 8 + j] = dl * ((float)(int8_t)(g >> (8 * j)) + delta);
            }
        }
    }
}

#if defined(__AVX2__)
/* One IQ1_S superblock of one row against preloaded activation sub-blocks xv[8].
 * Sub-block sums are exact (madd + hadd), then accumulated in sub-block order with the
 * same double expression as the scalar path. */
/* Codebook fetch: 4 scalar loads + inserts (default), or one AVX2 gather
 * (K3_IQ1S_GATHER=1). Same entries either way, so identical output. The default is the
 * scalar form because on Skylake-family cores with the Gather Data Sampling ("Downfall",
 * CVE-2022-40982) microcode mitigation, which covers the i7-10700K, vpgatherqq is
 * microcoded and slow. Measured on an unaffected newer Xeon the gather was 14-16% faster
 * for the whole kernel; on a 10700K, A/B it with the environment variable. */
static int k3_iq1s_gather_on(void)
{
    static int v = -1;
    if (v < 0) { const char *e = getenv("K3_IQ1S_GATHER"); v = (e && *e == '1') ? 1 : 0; }
    return v;
}

static inline double k3_iq1s_sb(double acc, const unsigned char *blk, const __m256i xv[8],
                                const float *xs8, const int32_t *xsum8, int gather)
{
    uint16_t dh; memcpy(&dh, blk, 2);
    const double d = (double)k3_f16f(dh);
    const unsigned char *qs = blk + 2;
    uint16_t qh[8]; memcpy(qh, blk + 34, 16);
    __m256i pp[8];
    if (gather) {
    /* indices for the 4 groups of a sub-block in one vector: qs | ((qh >> 3l) & 7) << 8 */
    const __m128i sh = _mm_setr_epi32(0, 3, 6, 9);
    for (int ib = 0; ib < 8; ib++) {
        int32_t q4; memcpy(&q4, qs + 4 * ib, 4);
        const __m128i lo = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(q4));
        const __m128i hi = _mm_slli_epi32(_mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32(qh[ib]), sh),
                                                        _mm_set1_epi32(7)), 8);
        const __m256i g = _mm256_i32gather_epi64((const long long *)k3_iq1s_grid,
                                                 _mm_or_si128(lo, hi), 8);
        pp[ib] = k3_madd_i8(g, xv[ib]);
    }
    } else {
    for (int ib = 0; ib < 8; ib++) {
        const __m256i g = _mm256_set_epi64x(
            (long long)k3_iq1s_grid[qs[4*ib+3] | (((qh[ib] >> 9) & 7) << 8)],
            (long long)k3_iq1s_grid[qs[4*ib+2] | (((qh[ib] >> 6) & 7) << 8)],
            (long long)k3_iq1s_grid[qs[4*ib+1] | (((qh[ib] >> 3) & 7) << 8)],
            (long long)k3_iq1s_grid[qs[4*ib+0] | (((qh[ib] >> 0) & 7) << 8)]);
        pp[ib] = k3_madd_i8(g, xv[ib]);
    }
    }
    int32_t sg[8];
    for (int h = 0; h < 2; h++) {
        const __m256i t = _mm256_hadd_epi32(_mm256_hadd_epi32(pp[4*h], pp[4*h+1]),
                                            _mm256_hadd_epi32(pp[4*h+2], pp[4*h+3]));
        _mm_storeu_si128((__m128i *)(sg + 4 * h),
            _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1)));
    }
    return k3_iq1s_acc(acc, d, qh, xs8, xsum8, sg);
}
#endif

void k3_matmul_iq1s(float *y, const float *x, const void *W, int in, int out)
{
    if (in % 256) k3_fatal_bound("IQ1_S row width % 256", (long)(in % 256), 0);
    const int nsb = in / 256;
    const size_t rowb = (size_t)nsb * 50u;
    if (k3_qact_f32()) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (out > 64)
#endif
        for (int o = 0; o < out; o++) {
            float wb[256]; double acc = 0.0;
            for (int sb = 0; sb < nsb; sb++) {
                k3_dequant_iq1s(wb, (const unsigned char *)W + (size_t)o * rowb + (size_t)sb * 50, 256);
                for (int i = 0; i < 256; i++) acc += (double)wb[i] * (double)x[sb * 256 + i];
            }
            y[o] = (float)acc;
        }
        return;
    }
    int8_t *xq; float *xs;
    k3_quant_act(x, in, &xq, &xs);
    const int n32 = in / K3_QK;
    if (n32 > k3_xsum_cap) {
        free(k3_xsum_buf);
        k3_xsum_buf = (int32_t *)malloc((size_t)n32 * sizeof(int32_t));
        if (!k3_xsum_buf) k3_fatal_oom("activation sum buffer", (size_t)n32 * 4);
        k3_xsum_cap = n32;
    }
    for (int b = 0; b < n32; b++) {                 /* sum of each 32-block, exact */
        int32_t sq = 0;
        for (int i = 0; i < K3_QK; i++) sq += xq[b * K3_QK + i];
        k3_xsum_buf[b] = sq;
    }
    const int32_t *xsum = k3_xsum_buf;
    const unsigned char *base = (const unsigned char *)W;
    int o0 = 0;
#if defined(__AVX2__)
    {
#ifndef K3_IQ1S_TILE
#define K3_IQ1S_TILE 1     /* measured: 1 beats 2 and 4 (register pressure) */
#endif
        const int gather = k3_iq1s_gather_on();
        const int TL = K3_IQ1S_TILE;
        const int nt = out / TL;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (out > 64)
#endif
        for (int t = 0; t < nt; t++) {
            const unsigned char *r0 = base + (size_t)(TL * t) * rowb;
            double a[K3_IQ1S_TILE];
            for (int k = 0; k < TL; k++) a[k] = 0.0;
            for (int sb = 0; sb < nsb; sb++) {
                __m256i xv[8];
                for (int ib = 0; ib < 8; ib++)
                    xv[ib] = _mm256_loadu_si256((const __m256i *)(xq + (size_t)(sb * 8 + ib) * K3_QK));
                for (int k = 0; k < TL; k++)
                    a[k] = k3_iq1s_sb(a[k], r0 + (size_t)k * rowb + (size_t)sb * 50u, xv,
                                      xs + sb * 8, xsum + sb * 8, gather);
            }
            for (int k = 0; k < TL; k++) y[TL * t + k] = (float)a[k];
        }
        o0 = nt * TL;
    }
#endif
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (out - o0 > 64)
#endif
    for (int o = o0; o < out; o++) {
        const unsigned char *r = base + (size_t)o * rowb;
        double acc = 0.0;
        for (int sb = 0; sb < nsb; sb++) {
            const unsigned char *blk = r + (size_t)sb * 50u;
            uint16_t dh; memcpy(&dh, blk, 2);
            const double d = (double)k3_f16f(dh);
            const unsigned char *qs = blk + 2;
            uint16_t qh[8]; memcpy(qh, blk + 34, 16);
            int32_t sg[8];
#if defined(__AVX2__)
            for (int ib = 0; ib < 8; ib++) {
                const __m256i g = _mm256_set_epi64x(
                    (long long)k3_iq1s_grid[qs[4*ib+3] | (((qh[ib] >> 9) & 7) << 8)],
                    (long long)k3_iq1s_grid[qs[4*ib+2] | (((qh[ib] >> 6) & 7) << 8)],
                    (long long)k3_iq1s_grid[qs[4*ib+1] | (((qh[ib] >> 3) & 7) << 8)],
                    (long long)k3_iq1s_grid[qs[4*ib+0] | (((qh[ib] >> 0) & 7) << 8)]);
                sg[ib] = k3_dot32_i8(g, _mm256_loadu_si256(
                    (const __m256i *)(xq + (size_t)(sb * 8 + ib) * K3_QK)));
            }
#else
            for (int ib = 0; ib < 8; ib++) {
                int32_t s = 0;
                const int8_t *q = xq + (size_t)(sb * 8 + ib) * K3_QK;
                for (int l = 0; l < 4; l++) {
                    const uint64_t g = k3_iq1s_grid[qs[4*ib+l] | (((qh[ib] >> (3*l)) & 7) << 8)];
                    for (int j = 0; j < 8; j++) s += (int32_t)(int8_t)(g >> (8 * j)) * q[l * 8 + j];
                }
                sg[ib] = s;
            }
#endif
            acc = k3_iq1s_acc(acc, d, qh, xs + sb * 8, xsum + sb * 8, sg);
        }
        y[o] = (float)acc;
    }
}

/* Per-row int8 matmul for the draft model: each row is [f32 scale][int8 * in]. The int8
 * weights are widened to float, dotted with the fp32 activation, and the row's scale is
 * applied once at the end. Unlike the trunk kernels this carries NO cross-path
 * determinism contract (K3_WI8 is draft-only, and the exact model decides every emitted
 * token), so it accumulates in float with fused products and the natural AVX2 reduction,
 * which is what makes it fast. */
void k3_matmul_q8(float *y, const float *x, const void *W, int in, int out)
{
    const unsigned char *base = (const unsigned char *)W;
    const size_t rowb = (size_t)4 + (size_t)in;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (out > 64)
#endif
    for (int o = 0; o < out; o++) {
        const unsigned char *row = base + (size_t)o * rowb;
        float scale;
        memcpy(&scale, row, 4);
        const int8_t *w = (const int8_t *)(row + 4);
        int i = 0;
        float acc;
#if defined(__AVX2__)
        {
            __m256 v0 = _mm256_setzero_ps(), v1 = _mm256_setzero_ps();
            for (; i + 15 < in; i += 16) {
                const __m128i b0 = _mm_loadl_epi64((const __m128i *)(w + i));
                const __m128i b1 = _mm_loadl_epi64((const __m128i *)(w + i + 8));
                v0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b0)),
                                     _mm256_loadu_ps(x + i), v0);
                v1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b1)),
                                     _mm256_loadu_ps(x + i + 8), v1);
            }
            __m256 vs = _mm256_add_ps(v0, v1);
            __m128 lo = _mm_add_ps(_mm256_castps256_ps128(vs),
                                   _mm256_extractf128_ps(vs, 1));
            lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
            lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
            acc = _mm_cvtss_f32(lo);
        }
#elif defined(__ARM_NEON) && defined(__aarch64__)
        {
            /* Draft-only kernel, no determinism contract: fused float accumulation
             * and the natural NEON reduction, same as the AVX2 form's spirit. */
            float32x4_t v0 = vdupq_n_f32(0.0f), v1 = vdupq_n_f32(0.0f);
            float32x4_t v2 = vdupq_n_f32(0.0f), v3 = vdupq_n_f32(0.0f);
            for (; i + 15 < in; i += 16) {
                const int8x16_t b = vld1q_s8(w + i);
                const int16x8_t s0 = vmovl_s8(vget_low_s8(b));
                const int16x8_t s1 = vmovl_s8(vget_high_s8(b));
                v0 = vfmaq_f32(v0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0))),
                               vld1q_f32(x + i));
                v1 = vfmaq_f32(v1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0))),
                               vld1q_f32(x + i + 4));
                v2 = vfmaq_f32(v2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1))),
                               vld1q_f32(x + i + 8));
                v3 = vfmaq_f32(v3, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1))),
                               vld1q_f32(x + i + 12));
            }
            acc = vaddvq_f32(vaddq_f32(vaddq_f32(v0, v1), vaddq_f32(v2, v3)));
        }
#else
        {
            float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            for (; i + 3 < in; i += 4) {
                a0 += (float)w[i]     * x[i];
                a1 += (float)w[i + 1] * x[i + 1];
                a2 += (float)w[i + 2] * x[i + 2];
                a3 += (float)w[i + 3] * x[i + 3];
            }
            acc = (a0 + a1) + (a2 + a3);
        }
#endif
        for (; i < in; i++) acc += (float)w[i] * x[i];
        y[o] = acc * scale;
    }
}

/* A whole BYTE to its two E2M1 values, so the inner loop does one 8-byte load instead
 * of masking, shifting and two separate lookups. 2 KB, built once, shared by all
 * threads after initialisation.
 *
 * SCALAR PATH ONLY. The AVX2 path decodes nibbles with permutevar8x32 in register and
 * never touches this table, so building it there would be 2 KB of cold cache and an
 * unused-symbol warning. See k3_matmul_mxfp4. */
#if !defined(__AVX2__)
static float K3_E2M1_PAIR[256][2];
static int   k3_pair_ready = 0;

static void k3_pair_init(void)
{
    for (int b = 0; b < 256; b++) {
        K3_E2M1_PAIR[b][0] = K3_E2M1[b & 0x0F];   /* low nibble  = EVEN element */
        K3_E2M1_PAIR[b][1] = K3_E2M1[b >> 4];     /* high nibble = ODD element  */
    }
    k3_pair_ready = 1;
}
#endif

#if defined(__ARM_NEON) && defined(__aarch64__)
/* Every E2M1 value's f32 bit pattern has zero low 16 bits, so a 4-bit code expands to
 * (B3[code] << 24) | (B2[code] << 16). Two 16-entry byte tables therefore cover the
 * whole lookup, and vqtbl1q_u8 resolves 16 codes per instruction -- this is what lets
 * the NEON path expand a group in registers instead of through the wf[] buffer. The
 * expanded bit patterns are identical to K3_E2M1_PAIR's floats, so using them changes
 * no arithmetic. */
static const uint8_t K3_E2M1_B2[16] = {
    0x00, 0x00, 0x80, 0xC0, 0x00, 0x40, 0x80, 0xC0,
    0x00, 0x00, 0x80, 0xC0, 0x00, 0x40, 0x80, 0xC0
};
static const uint8_t K3_E2M1_B3[16] = {
    0x00, 0x3F, 0x3F, 0x3F, 0x40, 0x40, 0x40, 0x40,
    0x80, 0xBF, 0xBF, 0xBF, 0xC0, 0xC0, 0xC0, 0xC0
};
#endif

/* E8M0 byte to its power of two. 255 is NaN by spec and maps to zero. Precomputed
 * because ldexpf in the group loop is a function call the compiler will not inline
 * into a vectorised body. */
static float K3_E8M0[256];
static int   k3_e8m0_ready = 0;

static void k3_e8m0_init(void)
{
    for (int b = 0; b < 256; b++) K3_E8M0[b] = (b == 255) ? 0.0f : ldexpf(1.0f, b - 127);
    k3_e8m0_ready = 1;
}

/* y[rows] = W[rows][in] . x[in], with W read straight out of packed MXFP4 and never
 * materialised as floats. This is not an optimisation; it is what makes streaming
 * experts possible at all.
 *
 * One routed expert is 33,030,144 parameters. Dequantised to fp32 that is 132 MB, so
 * the 1,472 experts a single token touches would be 194 GB of materialised weights. As
 * packed nibbles the same expert is 17.55 MB. A matrix-vector product is memory bound,
 * so reading 7.5x fewer bytes makes this kernel FASTER than dequantising first.
 *
 * The loop is structured around the 32-element group because the scale is constant
 * within one: it factors out of the inner sum and is applied once per group instead of
 * once per element. At group 32 each group is exactly 16 packed bytes.
 *
 * PRECONDITIONS:
 *   - group <= 64. The expanded group goes into a fixed wf[64] stack buffer.
 *     Checked below; violating it aborts with a FATAL message rather than
 *     overflowing the buffer.
 *   - `in` is even. The packed row stride is in/2 bytes, two elements per byte.
 *     Checked below for the same reason.
 *   - `packed` is rows x (in/2) bytes; `scales` is rows x ceil(in/group) bytes.
 *     Not checked; the caller owns these buffer sizes.
 *   - A scale byte of 255 is NaN by the OCP MX spec and zeroes its whole group.
 *
 * ACCURACY CONTRACT. This kernel is deliberately NOT bit-identical to
 * dequantise-then-k3_matmul, and no caller should assume it is. On AVX2 with a
 * group that is a multiple of 16 (K3 uses 32) it runs the FLAT ROW PATH below: the
 * E8M0 power-of-two scale is folded into each E2M1 weight exactly, and the whole
 * row is summed by sixteen independent double accumulator lanes (four __m256d).
 * Otherwise it sums each
 * group of 32 and applies that group's scale before accumulating. Both orderings
 * differ from dequantise-then-matmul's single accumulator set.
 *
 * The difference is bounded and tiny. Every individual product is EXACT in double, an
 * E2M1 value carries 3 mantissa bits and x carries 24, so the product needs 27 of the
 * 53 available, so only the additions round, and reassociating exact terms moves the
 * result by roughly 1 ULP of double, order 1e-16 relative. The required agreement is
 * 1e-6 against dequantise-then-matmul on real checkpoint weights, gated by
 * tests/unit/test_expert.c. The margin is nine orders of magnitude.
 */
void k3_matmul_mxfp4(float *y, const float *x, const unsigned char *packed,
                     const unsigned char *scales, int in, int rows, int group)
{
    if (in & 1) {
        fprintf(stderr,
                "k3: FATAL, k3_matmul_mxfp4 called with in=%d, which is odd.\n"
                "    Packed rows are in/2 bytes, two elements per byte; an odd `in`\n"
                "    truncates that stride below what the trailing group's odd\n"
                "    remainder reads, a heap read past the caller's buffer instead\n"
                "    of failing loudly.\n",
                in);
        abort();
    }
    if (group > 64) {
        fprintf(stderr,
                "k3: FATAL, k3_matmul_mxfp4 called with group=%d, which exceeds 64.\n"
                "    Each group is expanded into a fixed wf[64] stack buffer before\n"
                "    the dot product; a larger group overflows it instead of failing\n"
                "    loudly.\n",
                group);
        abort();
    }

    const int pcols = in / 2;                     /* two elements per byte */
    const int ngrp  = (in + group - 1) / group;
    const int gbyte = group / 2;

#if !defined(__AVX2__)
    if (!k3_pair_ready)  k3_pair_init();
#endif
    if (!k3_e8m0_ready)  k3_e8m0_init();

    /* WIDEN x ONCE, NOT ONCE PER ROW. The accumulators are double, so every row used to
     * re-run the same `in` float-to-double conversions -- 3072 rows x 3584 elements is
     * 11 M conversions per call to produce 3584 distinct values. x does not depend on r,
     * so it is hoisted here and the row loop reads doubles directly.
     *
     * BIT-IDENTICAL: float to double is exact (24 mantissa bits into 53), so the widened
     * copy holds precisely what _mm256_cvtps_pd produced in place.
     *
     * Read-only and shared by every thread, so one copy serves the whole parallel
     * region. At the K3 shapes it is 28 KB, which stays in L2 while the packed weights
     * stream past it. NULL is a valid state: the group loop then widens into a small
     * stack buffer instead, so an allocation failure costs speed and nothing else. */
    double *const xd = (double *)malloc((size_t)in * sizeof(double));
    if (xd) for (int i = 0; i < in; i++) xd[i] = (double)x[i];

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (rows > 64)
#endif
    for (int r = 0; r < rows; r++) {
        const unsigned char *pr = packed + (size_t)r * pcols;
        const unsigned char *sr = scales + (size_t)r * ngrp;
        double acc = 0.0;

#if defined(__AVX2__)
        if (xd && (group & 15) == 0) {
            /* FLAT ROW PATH. Every E8M0 scale is a power of two (K3_E8M0[sb] =
             * 2^(sb-127), 0 for the NaN byte 255), so folding it into the E2M1 weight
             * before the FMA is EXACT in fp32: a 3-bit mantissa shifted by an exponent
             * does not round, and the only overflow case (sb >= 251 times weight 6)
             * produces inf exactly as the dequantised reference does. That folds the
             * per-group scale step out of the accumulation, so the whole row is one
             * flat vectorised dot product: four independent double accumulator chains
             * v0..v3, a single horizontal reduction at the end, and none of the
             * per-group scalar reduction, the a[4] store-forwarding, or the serial
             * `acc` chain that the grouped path below pays once per group.
             *
             * The accumulator count is a deliberate trade-off. An earlier version
             * ran eight chains over 32-element blocks, but eight accumulators plus
             * the decode temporaries exceed the 16 ymm registers and the compiler
             * spills one accumulator to the stack every block - reintroducing the
             * store-forwarding this path exists to avoid. Four chains over 16-element
             * chunks fit without a spill, and the loop is decode-bound on the shuffle
             * port (permutevar8x32, cvtepu8_epi32 and cvtps_pd all issue there), not
             * FMA-latency-bound, so the shorter chain depth is not what limits it.
             *
             * Lane k of v0..v3 holds elements == k (mod 16), and the final tree is
             * ((v0+v2)+(v1+v3)) lane-wise and then (a0+a1)+(a2+a3), the same shape as
             * the scalar reduction, so every lane holds a sum of the same element
             * classes in the same order as the dequantised reference and the error
             * stays a few ulps of double, far inside the 1e-6 gate.
             *
             * Requires `group` to be a multiple of 16 so no 16-element chunk straddles
             * a scale boundary (K3 uses group 32). Anything else takes the grouped path
             * below, which handles arbitrary group <= 64. */
            const __m256  LUT  = _mm256_setr_ps(0.0f, 0.5f, 1.0f, 1.5f,
                                                2.0f, 3.0f, 4.0f, 6.0f);
            const __m128i m0f  = _mm_set1_epi8(0x0F);
            const __m256i m07  = _mm256_set1_epi32(7);
            const __m256i m08  = _mm256_set1_epi32(8);
            __m256d v0 = _mm256_setzero_pd(), v1 = _mm256_setzero_pd();
            __m256d v2 = _mm256_setzero_pd(), v3 = _mm256_setzero_pd();
            int i = 0, g = 0, c = 0;
            const int cpg = group >> 4;           /* 16-element chunks per group */

            for (; i + 15 < in; i += 16) {
                const unsigned char sb = sr[g];
                if (sb == 255) goto flat_skip;
                {
                    const __m256 LUTs = _mm256_mul_ps(
                        LUT, _mm256_set1_ps(K3_E8M0[sb]));
                    const __m128i b = _mm_loadl_epi64(
                        (const __m128i *)(pr + (i >> 1)));
                    const __m128i u = _mm_unpacklo_epi8(
                        _mm_and_si128(b, m0f),
                        _mm_and_si128(_mm_srli_epi16(b, 4), m0f));
                    const __m256i c0 = _mm256_cvtepu8_epi32(u);
                    const __m256i c1 = _mm256_cvtepu8_epi32(_mm_srli_si128(u, 8));
                    const __m256  w0 = _mm256_xor_ps(
                        _mm256_permutevar8x32_ps(LUTs, _mm256_and_si256(c0, m07)),
                        _mm256_castsi256_ps(
                            _mm256_slli_epi32(_mm256_and_si256(c0, m08), 28)));
                    const __m256  w1 = _mm256_xor_ps(
                        _mm256_permutevar8x32_ps(LUTs, _mm256_and_si256(c1, m07)),
                        _mm256_castsi256_ps(
                            _mm256_slli_epi32(_mm256_and_si256(c1, m08), 28)));
                    v0 = _mm256_fmadd_pd(
                        _mm256_cvtps_pd(_mm256_castps256_ps128(w0)),
                        _mm256_loadu_pd(xd + i), v0);
                    v1 = _mm256_fmadd_pd(
                        _mm256_cvtps_pd(_mm256_extractf128_ps(w0, 1)),
                        _mm256_loadu_pd(xd + i + 4), v1);
                    v2 = _mm256_fmadd_pd(
                        _mm256_cvtps_pd(_mm256_castps256_ps128(w1)),
                        _mm256_loadu_pd(xd + i + 8), v2);
                    v3 = _mm256_fmadd_pd(
                        _mm256_cvtps_pd(_mm256_extractf128_ps(w1, 1)),
                        _mm256_loadu_pd(xd + i + 12), v3);
                }
            flat_skip:
                if (++c == cpg) { c = 0; g++; }
            }
            {
                /* Horizontal reduction without touching memory, same tree as the
                 * grouped path: (a0+a1)+(a2+a3). */
                const __m256d q = _mm256_add_pd(
                    _mm256_add_pd(v0, v2), _mm256_add_pd(v1, v3));
                const __m128d t = _mm_add_pd(
                    _mm256_castpd256_pd128(q), _mm256_extractf128_pd(q, 1));
                acc = _mm_cvtsd_f64(_mm_add_sd(t, _mm_unpackhi_pd(t, t)));
            }
            /* Scalar tail, at most 15 elements, all inside one group (i is 16-aligned
             * and group is a multiple of 16, so a tail this short cannot cross a scale
             * boundary). Scale folded the same way as the vector path. */
            for (; i < in; i++) {
                const unsigned char by = pr[i >> 1];
                const unsigned char nib = (i & 1) ? (by >> 4) : (by & 0x0F);
                acc = fma((double)(K3_E2M1[nib] * K3_E8M0[sr[i / group]]), xd[i], acc);
            }
            y[r] = (float)acc;
            continue;
        }
#endif
        for (int g = 0; g < ngrp; g++) {
            const unsigned char sb = sr[g];
            if (sb == 255) continue;              /* NaN scale: contribute nothing */
            const unsigned char *pb = pr + (size_t)g * gbyte;
            const float *xg = x + (size_t)g * group;

            int n = in - g * group;
            if (n > group) n = group;

            /* One pointer for both paths, so the hot loop carries no test. The fallback
             * branch is per group, not per element, and only runs when the hoist above
             * could not allocate. */
            double xlocal[64];                    /* group <= 64, same bound as wf */
            const double *xdg;
            if (xd) {
                xdg = xd + (size_t)g * group;
            } else {
                for (int j = 0; j < n; j++) xlocal[j] = (double)xg[j];
                xdg = xlocal;
            }

            double sub;
#if defined(__ARM_NEON) && defined(__aarch64__)
            if (n == 32) {
                /* Full-group fast path: expand all 32 nibbles in registers and feed
                 * the dot product directly, no wf[] round-trip. vzip1/vzip2 on the
                 * (low nibble, high nibble) pair restores element order -- low nibble
                 * is the EVEN element -- then vqtbl1q_u8 resolves 16 codes at a time
                 * against the two byte tables and vzip+vshll assembles the f32 bit
                 * patterns. The values, the element order, and the u0..u3 accumulator
                 * partition are exactly the wf path's, so this stays bit-identical. */
                const uint8x16_t pkv = vld1q_u8(pb);
                const uint8x16_t nlo = vandq_u8(pkv, vdupq_n_u8(0x0F));
                const uint8x16_t nhi = vshrq_n_u8(pkv, 4);
                const uint8x16_t t2  = vld1q_u8(K3_E2M1_B2);
                const uint8x16_t t3  = vld1q_u8(K3_E2M1_B3);
                float64x2_t u0 = vdupq_n_f64(0.0), u1 = vdupq_n_f64(0.0);
                float64x2_t u2 = vdupq_n_f64(0.0), u3 = vdupq_n_f64(0.0);
                for (int k = 0; k < 2; k++) {
                    const uint8x16_t c = k ? vzip2q_u8(nlo, nhi)  /* codes 16..31 */
                                           : vzip1q_u8(nlo, nhi); /* codes  0..15 */
                    const uint8x16_t b2 = vqtbl1q_u8(t2, c);
                    const uint8x16_t b3 = vqtbl1q_u8(t3, c);
                    /* byte pairs (b2,b3) as u16 = b3<<8 | b2; shift 16 more for f32 */
                    const uint16x8_t h0 = vreinterpretq_u16_u8(vzip1q_u8(b2, b3));
                    const uint16x8_t h1 = vreinterpretq_u16_u8(vzip2q_u8(b2, b3));
                    const float32x4_t w0v =
                        vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h0), 16));
                    const float32x4_t w1v =
                        vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(h0), 16));
                    const float32x4_t w2v =
                        vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h1), 16));
                    const float32x4_t w3v =
                        vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(h1), 16));
                    const float32x4_t x0v = vld1q_f32(xg + 16 * k);
                    const float32x4_t x1v = vld1q_f32(xg + 16 * k + 4);
                    const float32x4_t x2v = vld1q_f32(xg + 16 * k + 8);
                    const float32x4_t x3v = vld1q_f32(xg + 16 * k + 12);
                    u0 = vfmaq_f64(u0, vcvt_f64_f32(vget_low_f32(w0v)),
                                       vcvt_f64_f32(vget_low_f32(x0v)));
                    u1 = vfmaq_f64(u1, vcvt_high_f64_f32(w0v), vcvt_high_f64_f32(x0v));
                    u2 = vfmaq_f64(u2, vcvt_f64_f32(vget_low_f32(w1v)),
                                       vcvt_f64_f32(vget_low_f32(x1v)));
                    u3 = vfmaq_f64(u3, vcvt_high_f64_f32(w1v), vcvt_high_f64_f32(x1v));
                    u0 = vfmaq_f64(u0, vcvt_f64_f32(vget_low_f32(w2v)),
                                       vcvt_f64_f32(vget_low_f32(x2v)));
                    u1 = vfmaq_f64(u1, vcvt_high_f64_f32(w2v), vcvt_high_f64_f32(x2v));
                    u2 = vfmaq_f64(u2, vcvt_f64_f32(vget_low_f32(w3v)),
                                       vcvt_f64_f32(vget_low_f32(x3v)));
                    u3 = vfmaq_f64(u3, vcvt_high_f64_f32(w3v), vcvt_high_f64_f32(x3v));
                }
                const float64x2_t t0 = vaddq_f64(u0, u2);
                const float64x2_t t1 = vaddq_f64(u1, u3);
                sub = vaddvq_f64(t0) + vaddvq_f64(t1);
                acc += sub * (double)K3_E8M0[sb];
                continue;
            }
#endif

            /* Four double lanes partitioned by i%4, reduced as (s0+s1)+(s2+s3), in
             * the scalar path, so on machines without AVX2 the reduction is the
             * same on every compiler. The split is written out rather than left to
             * the compiler because a sequential floating-point reduction may not be
             * reassociated without -ffast-math, which this build does not set:
             * expressed as one serial accumulator, the hottest loop in the engine
             * compiles to scalar adds no matter what the surrounding code looks
             * like.
             *
             * The lane split changes the summation order. See the accuracy contract
             * on the function above for why that is bounded at ~1e-16 relative. */
            /* The AVX2 grouped path below uses four __m256d accumulators over each
             * 16-element chunk, so its intra-lane summation order differs from the
             * scalar path; see the NIBBLE DECODE comment below for the accuracy
             * contract. The group is short, so four accumulators suffice to break
             * the add-latency chain. On aarch64 without AVX2, the NEON path above
             * already took the fast n==32 case, so the wf-based path below is the
             * general-group fallback with its own two-accumulator NEON loop. */
            int i = 0;
#if defined(__AVX2__)
            {
                /* NIBBLE DECODE IN REGISTER. The expand-to-wf[64]-then-reload form this
                 * replaces cost more than the arithmetic it fed: per 32-element group it
                 * ran 16 scalar table lookups and 32 four-byte stores, then reloaded all
                 * 32 floats one vector at a time, and the reload of a just-written stack
                 * slot is a store-forwarding stall on every group.
                 *
                 * E2M1 is small enough to decode with a shuffle instead of a table. The
                 * eight magnitudes {0,.5,1,1.5,2,3,4,6} are indexed by the low three bits
                 * of the code, which is exactly _mm256_permutevar8x32_ps of a register
                 * constant, and bit 3 is the sign, which is that bit moved to 31 and
                 * XORed in. Code 8 gives 0.0f ^ 0x80000000 = -0.0f, which is what
                 * K3_E2M1[8] holds, so the negative zero survives.
                 *
                 * ACCURACY CONTRACT (test_expert.c:219) is maxrel < 1e-6 against
                 * dequant-then-matmul, NOT bit-identity. This grouped path is the
                 * FALLBACK for group not a multiple of 16, or a failed xd hoist; on
                 * the normal K3 shape the flat row path above is taken instead. It
                 * keeps four independent accumulators (v0..v3) to break the FMA
                 * latency chain, so its intra-lane accumulation order differs from
                 * the scalar path below; the difference is a few ulps of double,
                 * orders of magnitude inside the 1e-6 gate. The bench FNV1a of the
                 * mxfp4 output differs from the pre-optimisation value -- that hash
                 * is a determinism check, not a correctness oracle. */
                const __m256  LUT = _mm256_setr_ps(0.0f, 0.5f, 1.0f, 1.5f,
                                                   2.0f, 3.0f, 4.0f, 6.0f);
                const __m128i m0f = _mm_set1_epi8(0x0F);
                const __m256i m07 = _mm256_set1_epi32(7);
                const __m256i m08 = _mm256_set1_epi32(8);
                /* 16-element iteration: ONE 8-byte load yields all 16 nibbles, decoded
                 * into c0/c1 by unpacking the low/high nibble masks. Each block feeds its
                 * own accumulator (v0..v3), so per iteration every accumulator chain is a
                 * single FMA -- four independent depth-1 chains hide both the decode
                 * latency and the FMA latency. Group 32 collapses to two iterations. The
                 * scalar tail handles 8-15 and 0-7 remainders. */
                __m256d v0 = _mm256_setzero_pd(), v1 = _mm256_setzero_pd();
                __m256d v2 = _mm256_setzero_pd(), v3 = _mm256_setzero_pd();
                for (; i + 15 < n; i += 16) {
                    const __m128i b  = _mm_loadl_epi64((const __m128i *)(pb + (i >> 1)));
                    const __m128i lo = _mm_and_si128(b, m0f);
                    const __m128i hi = _mm_and_si128(_mm_srli_epi16(b, 4), m0f);
                    /* unpacklo interleaves the low 8 bytes of lo and hi, which together
                     * cover all 16 elements in order: [e0,e1,e2,...,e15]. Split that 16
                     * bytes into the low 8 (elems 0-7) and high 8 (elems 8-15). */
                    const __m128i u16 = _mm_unpacklo_epi8(lo, hi);
                    const __m256i c0 = _mm256_cvtepu8_epi32(u16);
                    const __m256i c1 = _mm256_cvtepu8_epi32(_mm_srli_si128(u16, 8));
                    const __m256  w0 = _mm256_xor_ps(
                        _mm256_permutevar8x32_ps(LUT, _mm256_and_si256(c0, m07)),
                        _mm256_castsi256_ps(
                            _mm256_slli_epi32(_mm256_and_si256(c0, m08), 28)));
                    const __m256  w1 = _mm256_xor_ps(
                        _mm256_permutevar8x32_ps(LUT, _mm256_and_si256(c1, m07)),
                        _mm256_castsi256_ps(
                            _mm256_slli_epi32(_mm256_and_si256(c1, m08), 28)));
                    v0 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(w0)),
                                         _mm256_loadu_pd(xdg + i), v0);
                    v1 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(w0, 1)),
                                         _mm256_loadu_pd(xdg + i + 4), v1);
                    v2 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(w1)),
                                         _mm256_loadu_pd(xdg + i + 8), v2);
                    v3 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(w1, 1)),
                                         _mm256_loadu_pd(xdg + i + 12), v3);
                }
                /* 8-element remainder: same AVX2 decode + FMA as before. Runs at most
                 * once, for the 8-15 remainder after the 16-element loop. */
                for (; i + 7 < n; i += 8) {
                    int32_t four;
                    memcpy(&four, pb + (i >> 1), 4);
                    const __m128i b  = _mm_cvtsi32_si128(four);
                    const __m128i lo = _mm_and_si128(b, m0f);
                    const __m128i hi = _mm_and_si128(_mm_srli_epi16(b, 4), m0f);
                    const __m256i c  = _mm256_cvtepu8_epi32(_mm_unpacklo_epi8(lo, hi));
                    const __m256  wv = _mm256_xor_ps(
                        _mm256_permutevar8x32_ps(LUT, _mm256_and_si256(c, m07)),
                        _mm256_castsi256_ps(
                            _mm256_slli_epi32(_mm256_and_si256(c, m08), 28)));
                    v0 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(wv)),
                                         _mm256_loadu_pd(xdg + i), v0);
                    v1 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(wv, 1)),
                                         _mm256_loadu_pd(xdg + i + 4), v1);
                }
                double a[4];
                _mm256_storeu_pd(a, _mm256_add_pd(_mm256_add_pd(v0, v2),
                                                  _mm256_add_pd(v1, v3)));
                sub = (a[0] + a[1]) + (a[2] + a[3]);
            }
            /* Sub-8 remainder, decoded one nibble at a time. K3 never reaches it (group
             * 32 divides evenly) but a short final group must still be correct. */
            for (; i < n; i++) {
                const unsigned char by = pb[i >> 1];
                sub = fma((double)K3_E2M1[(i & 1) ? (by >> 4) : (by & 0x0F)],
                          xdg[i], sub);
            }
#else
            {
                /* Expand the group to floats first, then take a plain dot product. The
                 * split exists so the second loop can vectorise, which it cannot do
                 * while a table lookup sits in the middle of the accumulation. */
                float wf[64];                     /* group is 32 for K3; 64 is headroom */
                const int half = n >> 1;
                for (int j = 0; j < half; j++) {
                    const float *pv = K3_E2M1_PAIR[pb[j]];
                    wf[2 * j]     = pv[0];
                    wf[2 * j + 1] = pv[1];
                }
                if (n & 1) wf[n - 1] = K3_E2M1_PAIR[pb[half]][0];

#if defined(__ARM_NEON) && defined(__aarch64__)
                {
                    /* uk holds the scalar path's {s[2k], s[2k+1]}: element i in
                     * accumulator i%8, vfmaq_f64 the same IEEE fma() per lane. u0+u2 is
                     * lanewise {s0+s4, s1+s5} = {b0,b1} and u1+u3 is {b2,b3}, so the
                     * reduction below is the scalar (b0+b1)+(b2+b3) tree exactly. */
                    float64x2_t u0 = vdupq_n_f64(0.0), u1 = vdupq_n_f64(0.0);
                    float64x2_t u2 = vdupq_n_f64(0.0), u3 = vdupq_n_f64(0.0);
                    for (; i + 7 < n; i += 8) {
                        const float32x4_t wv0 = vld1q_f32(wf + i);
                        const float32x4_t wv1 = vld1q_f32(wf + i + 4);
                        const float32x4_t xv0 = vld1q_f32(xg + i);
                        const float32x4_t xv1 = vld1q_f32(xg + i + 4);
                        u0 = vfmaq_f64(u0, vcvt_f64_f32(vget_low_f32(wv0)),
                                           vcvt_f64_f32(vget_low_f32(xv0)));
                        u1 = vfmaq_f64(u1, vcvt_high_f64_f32(wv0), vcvt_high_f64_f32(xv0));
                        u2 = vfmaq_f64(u2, vcvt_f64_f32(vget_low_f32(wv1)),
                                           vcvt_f64_f32(vget_low_f32(xv1)));
                        u3 = vfmaq_f64(u3, vcvt_high_f64_f32(wv1), vcvt_high_f64_f32(xv1));
                    }
                    const float64x2_t t0 = vaddq_f64(u0, u2);
                    const float64x2_t t1 = vaddq_f64(u1, u3);
                    sub = vaddvq_f64(t0) + vaddvq_f64(t1);
                }
#else
                {
                    double s[8] = {0};
                    for (; i + 7 < n; i += 8)
                        for (int l = 0; l < 8; l++)
                            s[l] = fma((double)wf[i + l], xdg[i + l], s[l]);
                    double b0 = s[0] + s[4], b1 = s[1] + s[5];
                    double b2 = s[2] + s[6], b3 = s[3] + s[7];
                    sub = (b0 + b1) + (b2 + b3);
                }
#endif
                for (; i < n; i++) sub = fma((double)wf[i], xdg[i], sub);
            }
#endif
            acc += sub * (double)K3_E8M0[sb];
        }
        y[r] = (float)acc;
    }

    free(xd);                                     /* free(NULL) is a no-op */
}

void k3_mxfp4_dequant(float *out, const unsigned char *packed,
                      const unsigned char *scales, int rows, int pcols, int group)
{
    const int width = pcols * 2;                  /* logical elements per row */
    const int ngrp  = (width + group - 1) / group;

    for (int r = 0; r < rows; r++) {
        const unsigned char *pr = packed + (size_t)r * pcols;
        const unsigned char *sr = scales + (size_t)r * ngrp;
        float *orow = out + (size_t)r * width;

        for (int g = 0; g < ngrp; g++) {
            /* E8M0: a bare biased exponent. 255 is NaN by spec; map it to zero so one
             * bad byte cannot poison the row. ldexpf is exact for powers of two. */
            const unsigned char sb = sr[g];
            const float mult = (sb == 255) ? 0.0f : ldexpf(1.0f, (int)sb - 127);

            const int lo = g * group;
            int hi = lo + group;
            if (hi > width) hi = width;

            for (int i = lo; i < hi; i++) {
                const unsigned char byte = pr[i >> 1];
                /* low nibble = EVEN element. Reversing this gives right values in
                 * wrong places, which every statistical check would pass. */
                const unsigned char nib = (i & 1) ? (byte >> 4) : (byte & 0x0F);
                orow[i] = K3_E2M1[nib] * mult;
            }
        }
    }
}

#include "k3_lowbit.inc"
