/* k3_lowbit.inc - included at the end of k3_ops.c (it uses that file's static helpers:
 * k3_quant_act, k3_qact_f32, k3_madd_i8, k3_hsum_i32, k3_fatal_bound, k3_fatal_oom).
 *
 * Two ggml block formats, both decoded bit-exactly as ggml does:
 *
 *   Q3_K     trunk matrices, 3.4375 bits/weight (tools/quant_trunk.py --type q3_k)
 *   IQ2_XXS  routed experts, 2.0625 bits/weight (tools/iq1s_experts.py --type iq2_xxs)
 *
 * Both keep the engine's determinism contract: the activation is quantised to int8 per 32
 * (k3_quant_act), every 32-weight slice of a row gives an EXACT integer dot product, and
 * slices are added to a double accumulator in index order with one fixed expression.
 * The AVX2 paths change only how the integer products are summed, so the scalar and AVX2
 * builds produce the same bits. */
#include "k3_lowbit_grids.h"

/* ================================================================ Q3_K (110 B / 256) ==
 * block_q3_K: uint8 hmask[32] | uint8 qs[64] | uint8 scales[12] | fp16 d
 * Slice c = 4h + j (h = 0,1; j = 0..3) covers weights 128h + 32j .. +31. Weight l of the
 * slice is   ((qs[32h + l] >> 2j) & 3) - ((hmask[l] >> (4h + j)) & 1 ? 0 : 4)   in -4..3,
 * scaled by d * sc[8h + 2j + (l >= 16)] where sc[] are 16 signed 6-bit scales (value-32).
 * (ggml dequantize_row_q3_K.) */
#define K3_Q3K_BYTES 110

static inline void k3_q3k_scales(const unsigned char *s12, int8_t sc[16])
{
    uint32_t aux[4];
    memcpy(aux, s12, 12);
    const uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu;
    const uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    memcpy(sc, aux, 16);
    for (int i = 0; i < 16; i++) sc[i] = (int8_t)(sc[i] - 32);
}

static inline int k3_q3k_w(const unsigned char *blk, int c, int l)
{
    const int h = c >> 2, j = c & 3;
    const int lo = (blk[32 + 32 * h + l] >> (2 * j)) & 3;
    return lo - (((blk[l] >> (4 * h + j)) & 1) ? 0 : 4);
}

void k3_dequant_q3k(float *dst, const void *src, int64_t n)
{
    const unsigned char *p = (const unsigned char *)src;
    for (int64_t sb = 0; sb < n / 256; sb++) {
        const unsigned char *blk = p + sb * K3_Q3K_BYTES;
        uint16_t dh; memcpy(&dh, blk + 108, 2);
        const float d = k3_f16f(dh);
        int8_t sc[16]; k3_q3k_scales(blk + 96, sc);
        for (int c = 0; c < 8; c++) {
            const int s = 8 * (c >> 2) + 2 * (c & 3);
            for (int l = 0; l < 32; l++) {
                const float dl = d * (float)sc[s + (l >> 4)];
                dst[sb * 256 + 32 * c + l] = dl * (float)k3_q3k_w(blk, c, l);
            }
        }
    }
}

/* One superblock's contribution. The 8 slice terms sg[c] * d * dx[c] are independent,
 * summed by a fixed tree and added to acc once; the scalar and AVX2 paths both end here,
 * so they produce the same bits. */
static inline double k3_q3k_acc(double acc, double d, const float *xs8, const int32_t sg[8])
{
    double t[8];
    for (int c = 0; c < 8; c++) t[c] = (double)sg[c] * (d * (double)xs8[c]);
    return acc + (((t[0] + t[1]) + (t[2] + t[3])) + ((t[4] + t[5]) + (t[6] + t[7])));
}

/* exact integer slice sums sg[c] = sc[a] * sum_{l<16} w*x + sc[a+1] * sum_{l>=16} w*x */
static inline void k3_q3k_sb_sums(const unsigned char *blk, const int8_t *xq, int32_t sg[8])
{
    int8_t sc[16]; k3_q3k_scales(blk + 96, sc);
#if defined(__AVX2__)
    const __m256i hv = _mm256_loadu_si256((const __m256i *)blk);
    const __m256i m3 = _mm256_set1_epi8(3), m4 = _mm256_set1_epi8(4), z = _mm256_setzero_si256();
    __m256i pp[8];
    for (int h = 0; h < 2; h++) {
        const __m256i qv = _mm256_loadu_si256((const __m256i *)(blk + 32 + 32 * h));
        for (int j = 0; j < 4; j++) {
            const int c = 4 * h + j, s = 8 * h + 2 * j;
            __m256i q2;
            switch (j) {                         /* immediate shifts */
            case 0:  q2 = qv; break;
            case 1:  q2 = _mm256_srli_epi16(qv, 2); break;
            case 2:  q2 = _mm256_srli_epi16(qv, 4); break;
            default: q2 = _mm256_srli_epi16(qv, 6); break;
            }
            q2 = _mm256_and_si256(q2, m3);
            const __m256i hb = _mm256_and_si256(hv, _mm256_set1_epi8((char)(1 << (4 * h + j))));
            const __m256i w = _mm256_sub_epi8(q2, _mm256_and_si256(_mm256_cmpeq_epi8(hb, z), m4));
            const __m256i xv = _mm256_loadu_si256((const __m256i *)(xq + 32 * c));
            const __m256i p16 = _mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(xv, w));
            /* scale while pairing: int16 lanes 0-7 are weights 0-15 (scale sc[s]), lanes
             * 8-15 weights 16-31 (sc[s+1]); |p16| <= 1016, |sc| <= 32 -> exact int32 */
            pp[c] = _mm256_madd_epi16(p16, _mm256_set_m128i(_mm_set1_epi16(sc[s + 1]),
                                                             _mm_set1_epi16(sc[s])));
        }
    }
    for (int k = 0; k < 2; k++) {
        const __m256i t = _mm256_hadd_epi32(_mm256_hadd_epi32(pp[4*k], pp[4*k+1]),
                                            _mm256_hadd_epi32(pp[4*k+2], pp[4*k+3]));
        _mm_storeu_si128((__m128i *)(sg + 4 * k),
            _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1)));
    }
#else
    for (int c = 0; c < 8; c++) {
        const int s = 8 * (c >> 2) + 2 * (c & 3);
        const int8_t *q = xq + 32 * c;
        int32_t s0 = 0, s1 = 0;
        for (int l = 0; l < 16; l++) s0 += k3_q3k_w(blk, c, l) * (int32_t)q[l];
        for (int l = 16; l < 32; l++) s1 += k3_q3k_w(blk, c, l) * (int32_t)q[l];
        sg[c] = (int32_t)sc[s] * s0 + (int32_t)sc[s + 1] * s1;
    }
#endif
}

void k3_matmul_q3k(float *y, const float *x, const void *W, int in, int out)
{
    if (in % 256) k3_fatal_bound("Q3_K row width % 256", (long)(in % 256), 0);
    const int nsb = in / 256;
    const size_t rowb = (size_t)nsb * K3_Q3K_BYTES;
    const unsigned char *base = (const unsigned char *)W;
    if (k3_qact_f32()) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (out > 64)
#endif
        for (int o = 0; o < out; o++) {
            float wb[256]; double acc = 0.0;
            for (int sb = 0; sb < nsb; sb++) {
                k3_dequant_q3k(wb, base + (size_t)o * rowb + (size_t)sb * K3_Q3K_BYTES, 256);
                for (int i = 0; i < 256; i++) acc += (double)wb[i] * (double)x[sb * 256 + i];
            }
            y[o] = (float)acc;
        }
        return;
    }
    int8_t *xq; float *xs;
    k3_quant_act(x, in, &xq, &xs);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (out > 64)
#endif
    for (int o = 0; o < out; o++) {
        const unsigned char *r = base + (size_t)o * rowb;
        double acc = 0.0;
        for (int sb = 0; sb < nsb; sb++) {
            const unsigned char *blk = r + (size_t)sb * K3_Q3K_BYTES;
            uint16_t dh; memcpy(&dh, blk + 108, 2);
            int32_t sg[8];
            k3_q3k_sb_sums(blk, xq + (size_t)sb * 256, sg);
            acc = k3_q3k_acc(acc, (double)k3_f16f(dh), xs + sb * 8, sg);
        }
        y[o] = (float)acc;
    }
}

/* ============================================================ IQ2_XXS (66 B / 256) ==
 * block_iq2_xxs: fp16 d | uint16 qs[32]. Slice ib (weights 32ib .. 32ib+31) is 8 bytes:
 *   bytes 0-3  four codebook indices, one per group of 8 weights (k3_iq2xxs_grid)
 *   bytes 4-7  as uint32 a: bits 7l..7l+6 = sign index of group l (k3_ksigns_iq2xs,
 *              8 signs with even parity), bits 28-31 = ls
 * weight = d * (0.5 + ls) * 0.25 * grid * sign = d/8 * (2ls + 1) * grid * sign
 * (ggml dequantize_row_iq2_xxs). The slice term is
 *   d/8 * dx * (2ls+1) * sum(grid * sign * xq)
 * with the sum an exact integer (|.| <= 43 * 127 * 32) and d/8 exact in double. */
#define K3_IQ2XXS_BYTES 66

void k3_dequant_iq2xxs(float *dst, const void *src, int64_t n)
{
    const unsigned char *p = (const unsigned char *)src;
    for (int64_t sb = 0; sb < n / 256; sb++) {
        const unsigned char *blk = p + sb * K3_IQ2XXS_BYTES;
        uint16_t dh; memcpy(&dh, blk, 2);
        const float d = k3_f16f(dh);
        for (int ib = 0; ib < 8; ib++) {
            const unsigned char *s = blk + 2 + 8 * ib;
            uint32_t a; memcpy(&a, s + 4, 4);
            const float db = d * (0.5f + (float)(a >> 28)) * 0.25f;
            for (int l = 0; l < 4; l++) {
                const uint64_t g = k3_iq2xxs_grid[s[l]];
                const uint8_t signs = k3_ksigns_iq2xs[(a >> (7 * l)) & 127];
                for (int j = 0; j < 8; j++) {
                    const float gv = (float)(uint8_t)(g >> (8 * j));
                    dst[sb * 256 + ib * 32 + l * 8 + j] = db * gv * ((signs >> j) & 1 ? -1.f : 1.f);
                }
            }
        }
    }
}

#if defined(__AVX2__)
/* k3_iq2_sgn[i]: the 8 signs of k3_ksigns_iq2xs[i] as int8 +1 / -1 bytes, for
 * _mm256_sign_epi8. Built once; the source table is constant. */
static uint64_t k3_iq2_sgn[128];
static pthread_once_t k3_iq2_sgn_once = PTHREAD_ONCE_INIT;
static void k3_iq2_sgn_init(void)
{
    for (int i = 0; i < 128; i++) {
        uint64_t v = 0;
        for (int j = 0; j < 8; j++)
            v |= (uint64_t)((k3_ksigns_iq2xs[i] >> j) & 1 ? 0xFFu : 0x01u) << (8 * j);
        k3_iq2_sgn[i] = v;
    }
}
#endif

/* exact sum(grid * sign * xq) over slice s (8 bytes) */
static inline int32_t k3_iq2xxs_slice_dot(const unsigned char *s, const int8_t *q)
{
    uint32_t a; memcpy(&a, s + 4, 4);
#if defined(__AVX2__)
    const __m256i g = _mm256_set_epi64x((long long)k3_iq2xxs_grid[s[3]],
                                        (long long)k3_iq2xxs_grid[s[2]],
                                        (long long)k3_iq2xxs_grid[s[1]],
                                        (long long)k3_iq2xxs_grid[s[0]]);
    const __m256i sg = _mm256_set_epi64x((long long)k3_iq2_sgn[(a >> 21) & 127],
                                         (long long)k3_iq2_sgn[(a >> 14) & 127],
                                         (long long)k3_iq2_sgn[(a >> 7) & 127],
                                         (long long)k3_iq2_sgn[a & 127]);
    /* grid bytes are 8..43 (unsigned operand), signed activations carry the signs;
     * |pair sum| <= 2 * 43 * 127 fits int16. */
    const __m256i xv = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)q), sg);
    const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(g, xv), _mm256_set1_epi16(1));
    return k3_hsum_i32(p);
#else
    int32_t sum = 0;
    for (int l = 0; l < 4; l++) {
        const uint64_t g = k3_iq2xxs_grid[s[l]];
        const uint8_t signs = k3_ksigns_iq2xs[(a >> (7 * l)) & 127];
        for (int j = 0; j < 8; j++) {
            const int32_t v = (int32_t)(uint8_t)(g >> (8 * j)) * (int32_t)q[8 * l + j];
            sum += (signs >> j) & 1 ? -v : v;
        }
    }
    return sum;
#endif
}

void k3_matmul_iq2xxs(float *y, const float *x, const void *W, int in, int out)
{
    if (in % 256) k3_fatal_bound("IQ2_XXS row width % 256", (long)(in % 256), 0);
#if defined(__AVX2__)
    pthread_once(&k3_iq2_sgn_once, k3_iq2_sgn_init);
#endif
    const int nsb = in / 256;
    const size_t rowb = (size_t)nsb * K3_IQ2XXS_BYTES;
    const unsigned char *base = (const unsigned char *)W;
    if (k3_qact_f32()) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (out > 64)
#endif
        for (int o = 0; o < out; o++) {
            float wb[256]; double acc = 0.0;
            for (int sb = 0; sb < nsb; sb++) {
                k3_dequant_iq2xxs(wb, base + (size_t)o * rowb + (size_t)sb * K3_IQ2XXS_BYTES, 256);
                for (int i = 0; i < 256; i++) acc += (double)wb[i] * (double)x[sb * 256 + i];
            }
            y[o] = (float)acc;
        }
        return;
    }
    int8_t *xq; float *xs;
    k3_quant_act(x, in, &xq, &xs);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (out > 64)
#endif
    for (int o = 0; o < out; o++) {
        const unsigned char *r = base + (size_t)o * rowb;
        double acc = 0.0;
        for (int sb = 0; sb < nsb; sb++) {
            const unsigned char *blk = r + (size_t)sb * K3_IQ2XXS_BYTES;
            uint16_t dh; memcpy(&dh, blk, 2);
            const double d8 = (double)k3_f16f(dh) * 0.125;
            for (int ib = 0; ib < 8; ib++) {
                const unsigned char *s = blk + 2 + 8 * ib;
                const int b = sb * 8 + ib;
                const int32_t ls2 = 2 * (int32_t)(s[7] >> 4) + 1;
                const int32_t si = ls2 * k3_iq2xxs_slice_dot(s, xq + (size_t)b * K3_QK);
                acc += (double)si * (d8 * (double)xs[b]);
            }
        }
        y[o] = (float)acc;
    }
}
