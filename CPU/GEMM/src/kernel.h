#ifndef KERNEL_H
#define KERNEL_H

#include <stddef.h>
#include "levels.h"

// ---------------------------------------------------------------------------
// Register-tiled, cache-blocked GEMM kernel (intrinsics), shared by V2..V6.
//
// Everything below can be set at build time (config.mk -> -D flags):
//   GEMM_SIMD_AVX512 | GEMM_SIMD_AVX2   instruction set (default: from -march)
//   GEMM_MR, GEMM_NR_VECS               register tile: MR rows x NR_VECS vectors
//   (cache sizes per core come from env GEMM_L1_KB / GEMM_L2_KB / GEMM_L3_KB at run time)
//   GEMM_MC, GEMM_KC, GEMM_NC           block sizes; default: derived from caches
// MC/NC/KC stay overridable at run time with -T.
// ---------------------------------------------------------------------------
#if !defined(GEMM_SIMD_AVX512) && !defined(GEMM_SIMD_AVX2)
#  if defined(__AVX512F__)
#    define GEMM_SIMD_AVX512
#  elif defined(__AVX2__) && defined(__FMA__)
#    define GEMM_SIMD_AVX2
#  endif
#endif

#if defined(GEMM_SIMD_AVX512)
#  ifndef __AVX512F__
#    error "SIMD=AVX512 needs an AVX-512 -march (see LADDER_ARCH)"
#  endif
#  define VEC_BYTES 64
#  define SIMD_REGS 32
#  define DEF_MR 8
#  define DEF_NR_VECS 3
#elif defined(GEMM_SIMD_AVX2)
#  if !defined(__AVX2__) || !defined(__FMA__)
#    error "SIMD=AVX2 needs an -march with AVX2 and FMA (see LADDER_ARCH)"
#  endif
#  define VEC_BYTES 32
#  define SIMD_REGS 16
#  define DEF_MR 6
#  define DEF_NR_VECS 2
#else                       /* portable scalar fallback */
#  define VEC_BYTES (int)sizeof(GEMM_T)
#  define SIMD_REGS 32
#  define DEF_MR 4
#  define DEF_NR_VECS 4
#endif

#ifdef GEMM_MR
#  define MRK GEMM_MR
#else
#  define MRK DEF_MR
#endif
#ifdef GEMM_NR_VECS
#  define NR_VECS GEMM_NR_VECS
#else
#  define NR_VECS DEF_NR_VECS
#endif

#ifdef DATATYPE_FP32
#  define GEMM_ELEM_BYTES 4
#else
#  define GEMM_ELEM_BYTES 8
#endif
#if defined(GEMM_SIMD_AVX512) || defined(GEMM_SIMD_AVX2)
#  define VLEN (VEC_BYTES / GEMM_ELEM_BYTES)
#else
#  define VLEN 1
#endif
#define NRK (NR_VECS * VLEN)

// accumulators + one row of B vectors + one broadcast of A
_Static_assert(MRK * NR_VECS + NR_VECS + 1 <= SIMD_REGS,
               "register tile MR x NR_VECS does not fit the register file");

// Default MC/NC/KC for this build.
gemm_tiles gemm_kernel_tiles(void);

// C[r0:r1, c0:c1] = alpha * A[r0:r1,:] * B[:, c0:c1] + beta * C, single thread.
void gemm_blocked(const GEMM_T *A, const GEMM_T *B, GEMM_T *C,
                  size_t N, size_t K,
                  size_t r0, size_t r1, size_t c0, size_t c1,
                  GEMM_T alpha, GEMM_T beta, const gemm_tiles *t);

#endif // KERNEL_H
