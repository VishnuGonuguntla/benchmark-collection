// BLIS-style blocked GEMM with an MR x NR intrinsics micro-kernel.
//
//   NC loop (jc)                     column block of B / C
//     KC loop (kc)    pack B once    [NC/NR][KC][NR]   -> L3
//       MC loop (ic)  pack A         [MC/MR][KC][MR]   -> L2
//         NR loop (jr)               B micro-panel     -> L1
//           MR loop (ir)             micro-kernel      -> registers
#include "kernel.h"

#include <stdio.h>
#include <stdlib.h>
#if defined(GEMM_SIMD_AVX512) || defined(GEMM_SIMD_AVX2)
#include <immintrin.h>
#endif

#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define ROUND_UP(x, m) (((x) + (m) - 1) / (m) * (m))
#define UNROLL _Pragma("GCC unroll 32")

#if defined(GEMM_SIMD_AVX512) && defined(DATATYPE_FP32)
typedef __m512 vec_t;
#  define V_LOAD(p)       _mm512_load_ps(p)
#  define V_LOADU(p)      _mm512_loadu_ps(p)
#  define V_STOREU(p, v)  _mm512_storeu_ps(p, v)
#  define V_SET1(x)       _mm512_set1_ps(x)
#  define V_ZERO()        _mm512_setzero_ps()
#  define V_FMA(a, b, c)  _mm512_fmadd_ps(a, b, c)
#elif defined(GEMM_SIMD_AVX512)
typedef __m512d vec_t;
#  define V_LOAD(p)       _mm512_load_pd(p)
#  define V_LOADU(p)      _mm512_loadu_pd(p)
#  define V_STOREU(p, v)  _mm512_storeu_pd(p, v)
#  define V_SET1(x)       _mm512_set1_pd(x)
#  define V_ZERO()        _mm512_setzero_pd()
#  define V_FMA(a, b, c)  _mm512_fmadd_pd(a, b, c)
#elif defined(GEMM_SIMD_AVX2) && defined(DATATYPE_FP32)
typedef __m256 vec_t;
#  define V_LOAD(p)       _mm256_load_ps(p)
#  define V_LOADU(p)      _mm256_loadu_ps(p)
#  define V_STOREU(p, v)  _mm256_storeu_ps(p, v)
#  define V_SET1(x)       _mm256_set1_ps(x)
#  define V_ZERO()        _mm256_setzero_ps()
#  define V_FMA(a, b, c)  _mm256_fmadd_ps(a, b, c)
#elif defined(GEMM_SIMD_AVX2)
typedef __m256d vec_t;
#  define V_LOAD(p)       _mm256_load_pd(p)
#  define V_LOADU(p)      _mm256_loadu_pd(p)
#  define V_STOREU(p, v)  _mm256_storeu_pd(p, v)
#  define V_SET1(x)       _mm256_set1_pd(x)
#  define V_ZERO()        _mm256_setzero_pd()
#  define V_FMA(a, b, c)  _mm256_fmadd_pd(a, b, c)
#else
typedef GEMM_T vec_t;
#  define V_LOAD(p)       (*(p))
#  define V_LOADU(p)      (*(p))
#  define V_STOREU(p, v)  (*(p) = (v))
#  define V_SET1(x)       (x)
#  define V_ZERO()        ((GEMM_T)0)
#  define V_FMA(a, b, c)  ((a) * (b) + (c))
#endif

// C[MRK][NRK] = Ap * Bp + beta * C.  has_c == (beta != 0), hoisted by the
// caller; when 0, C is never read.
static inline void micro_kernel(size_t km, const GEMM_T *restrict Ap,
                                const GEMM_T *restrict Bp,
                                GEMM_T *restrict C, size_t ldc, GEMM_T beta,
                                const int has_c)
{
    vec_t acc[MRK][NR_VECS];
    UNROLL for (int m = 0; m < MRK; m++) {
        UNROLL for (int v = 0; v < NR_VECS; v++) acc[m][v] = V_ZERO();
        __builtin_prefetch(C + (size_t)m * ldc, 1, 3);
        __builtin_prefetch(C + (size_t)m * ldc + NRK - 1, 1, 3);
    }

    for (size_t k = 0; k < km; k++) {
        vec_t b[NR_VECS];
        UNROLL for (int v = 0; v < NR_VECS; v++) b[v] = V_LOAD(Bp + v * VLEN);
        UNROLL for (int m = 0; m < MRK; m++) {
            const vec_t a = V_SET1(Ap[m]);
            UNROLL for (int v = 0; v < NR_VECS; v++)
                acc[m][v] = V_FMA(a, b[v], acc[m][v]);
        }
        Ap += MRK;
        Bp += NRK;
    }

    if (has_c) {
        const vec_t vb = V_SET1(beta);
        UNROLL for (int m = 0; m < MRK; m++)
            UNROLL for (int v = 0; v < NR_VECS; v++)
                acc[m][v] = V_FMA(vb, V_LOADU(C + (size_t)m * ldc + v * VLEN),
                                  acc[m][v]);
    }
    UNROLL for (int m = 0; m < MRK; m++)
        UNROLL for (int v = 0; v < NR_VECS; v++)
            V_STOREU(C + (size_t)m * ldc + v * VLEN, acc[m][v]);
}

// Boundary tile: compute into a full-size buffer, copy the valid part.
static void edge_kernel(size_t km, const GEMM_T *Ap, const GEMM_T *Bp,
                        GEMM_T *C, size_t ldc, GEMM_T beta,
                        const int has_c, size_t mm, size_t nn)
{
    GEMM_T tmp[MRK * NRK] __attribute__((aligned(64)));
    micro_kernel(km, Ap, Bp, tmp, NRK, (GEMM_T)0, 0);
    if (has_c) {
        for (size_t m = 0; m < mm; m++)
            for (size_t n = 0; n < nn; n++)
                C[m * ldc + n] = tmp[m * NRK + n] + beta * C[m * ldc + n];
    } else {
        for (size_t m = 0; m < mm; m++)
            for (size_t n = 0; n < nn; n++)
                C[m * ldc + n] = tmp[m * NRK + n];
    }
}

// Packed A: micro-panels of MRK rows, k-major, alpha folded in, zero-padded.
static void pack_A(const GEMM_T *A, size_t lda, size_t im, size_t km,
                   GEMM_T alpha, GEMM_T *dst)
{
    for (size_t ii = 0; ii < im; ii += MRK, dst += km * MRK) {
        for (size_t m = 0; m < MRK; m++) {
            if (ii + m < im) {
                const GEMM_T *src = A + (ii + m) * lda;
                for (size_t k = 0; k < km; k++) dst[k * MRK + m] = alpha * src[k];
            } else {
                for (size_t k = 0; k < km; k++) dst[k * MRK + m] = 0;
            }
        }
    }
}

// Packed B: micro-panels of NRK columns, zero-padded.
static void pack_B(const GEMM_T *B, size_t ldb, size_t km, size_t jm,
                   GEMM_T *dst)
{
    for (size_t jj = 0; jj < jm; jj += NRK, dst += km * NRK) {
        const size_t nn = MIN((size_t)NRK, jm - jj);
        for (size_t k = 0; k < km; k++) {
            const GEMM_T *src = B + k * ldb + jj;
            GEMM_T *d = dst + k * NRK;
            if (nn == NRK) {
                UNROLL for (int v = 0; v < NR_VECS; v++)
                    V_STOREU(d + v * VLEN, V_LOADU(src + v * VLEN));
            } else {
                size_t n = 0;
                for (; n < nn; n++) d[n] = src[n];
                for (; n < NRK; n++) d[n] = 0;
            }
        }
    }
}

// Thread-local packing scratch, 64-byte aligned, grown on demand; allocated
// and first written by the owning thread, so it is NUMA-local.
static _Thread_local GEMM_T *tls_ab = NULL, *tls_bb = NULL;
static _Thread_local size_t  tls_ab_cap = 0, tls_bb_cap = 0;

static GEMM_T *grow_scratch(GEMM_T **buf, size_t *cap, size_t elems)
{
    if (*cap < elems) {
        free(*buf);
        *buf = NULL; *cap = 0;
        size_t bytes = (elems * sizeof(GEMM_T) + 63) & ~(size_t)63;
        if (posix_memalign((void **)buf, 64, bytes) != 0) return NULL;
        *cap = elems;
    }
    return *buf;
}

static size_t env_kb(const char *name, size_t def)
{
    const char *v = getenv(name);
    char *end;
    long x = v ? strtol(v, &end, 10) : 0;
    if (x > 0 && *end == 0) return (size_t)x;
    fprintf(stderr, "warning: %s not set, using %zu KB (source env/<arch>.env)\n", name, def);
    return def;
}

gemm_tiles gemm_kernel_tiles(void)
{
    const size_t l1 = env_kb("GEMM_L1_KB", 48);
    const size_t l2 = env_kb("GEMM_L2_KB", 1024);
    const size_t l3 = env_kb("GEMM_L3_KB", 2048);
    const size_t s = sizeof(GEMM_T);
    // half of each cache level for the panel that is meant to live there
    size_t kc = l1 * 512 / (NRK * s) / 8 * 8;
#ifdef GEMM_KC
    kc = GEMM_KC;
#endif
    if (kc < 8) kc = 8;
    size_t mc = l2 * 512 / (kc * s) / MRK * MRK;
    size_t nc = l3 * 512 / (kc * s) / NRK * NRK;
#ifdef GEMM_MC
    mc = GEMM_MC;
#endif
#ifdef GEMM_NC
    nc = GEMM_NC;
#endif
    if (mc < MRK) mc = MRK;
    if (nc < NRK) nc = NRK;
    gemm_tiles t;
    t.MC = (int)MIN(mc, (size_t)4096);     // -T accepts at most 4096
    t.NC = (int)MIN(nc, (size_t)4096);
    t.KC = (int)MIN(kc, (size_t)4096);
    t.MR = MRK;
    t.NR = NRK;
    return t;
}

void gemm_blocked(const GEMM_T *A, const GEMM_T *B, GEMM_T *C,
                  size_t N, size_t K,
                  size_t r0, size_t r1, size_t c0, size_t c1,
                  GEMM_T alpha, GEMM_T beta, const gemm_tiles *t)
{
    if (r0 >= r1 || c0 >= c1) return;
    const size_t MC = ROUND_UP((size_t)t->MC, MRK);
    const size_t NC = ROUND_UP((size_t)t->NC, NRK);
    const size_t KC = (size_t)t->KC;
    // size the scratch to what this call can actually use
    const size_t amax = ROUND_UP(MIN(MC, r1 - r0), MRK) * MIN(KC, K);
    const size_t bmax = ROUND_UP(MIN(NC, c1 - c0), NRK) * MIN(KC, K);
    GEMM_T *Ab = grow_scratch(&tls_ab, &tls_ab_cap, amax);
    GEMM_T *Bb = grow_scratch(&tls_bb, &tls_bb_cap, bmax);
    if (!Ab || !Bb) abort();

    for (size_t jc = c0; jc < c1; jc += NC) {
        const size_t jm = MIN(NC, c1 - jc);
        for (size_t kc = 0; kc < K; kc += KC) {
            const size_t km = MIN(KC, K - kc);
            const GEMM_T b = kc == 0 ? beta : (GEMM_T)1;
            const int has_c = (b != (GEMM_T)0);   // loop-invariant flag
            pack_B(B + kc * N + jc, N, km, jm, Bb);

            for (size_t ic = r0; ic < r1; ic += MC) {
                const size_t im = MIN(MC, r1 - ic);
                pack_A(A + ic * K + kc, K, im, km, alpha, Ab);

                for (size_t jr = 0; jr < jm; jr += NRK) {
                    const size_t nn = MIN((size_t)NRK, jm - jr);
                    const GEMM_T *Bp = Bb + jr * km;
                    for (size_t ir = 0; ir < im; ir += MRK) {
                        const size_t mm = MIN((size_t)MRK, im - ir);
                        const GEMM_T *Ap = Ab + ir * km;
                        GEMM_T *Cp = C + (ic + ir) * N + jc + jr;
                        if (mm == MRK && nn == NRK)
                            micro_kernel(km, Ap, Bp, Cp, N, b, has_c);
                        else
                            edge_kernel(km, Ap, Bp, Cp, N, b, has_c, mm, nn);
                    }
                }
            }
        }
    }
}
