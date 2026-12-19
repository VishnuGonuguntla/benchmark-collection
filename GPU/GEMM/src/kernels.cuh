#ifndef KERNELS_CUH
#define KERNELS_CUH
#include "portability.h"
#include <stdio.h>
#include <stddef.h>

// ---------------------------------------------------------------------------
// The optimization ladder.  Every level computes, at its own depth of
// optimization, the same row-major problem
//
//     C[M x N] = alpha * A[M x K] * B[K x N] + beta * C[M x N]
//
//   V0  naive             one thread = one C element, global memory only
//   V1  shared tiling     classic TILE x TILE shared-memory tiles (8/16/32)
//   V2  register tiling   BMxBN block tile, each thread owns a TMxTN
//                         micro-tile of accumulators
//   V3  + prefetch        padded shared tiles; the next K-tile is staged
//                         into registers while the current tile is computed
//   V4  tuned SIMT        double-buffered shared memory, 4-wide vectorized
//                         cooperative global loads, transposed B tile
//   V5  copy_async        SIMT, cp.async multi-stage pipeline
//   V6  tensor cores      WMMA (NVIDIA) / rocWMMA (AMD): fp16/bf16->fp32,
//                         TF32 on NVIDIA FP32 builds
//
// Levels 2..4 are templated on (BM,BN,BK,TM,TN) and instantiated for a
// curated set of tile configs selected at runtime with -T.  They require
// M%BM==0, N%BN==0, K%BK==0; the harness aligns all dimensions to 256,
// which satisfies every instantiation.  All kernels use 64-bit global
// addressing so that huge shapes (e.g. 37632^2) do not overflow.
// ---------------------------------------------------------------------------

#define LEVEL_V0   0
#define LEVEL_V1   1
#define LEVEL_V2   2
#define LEVEL_V3   3
#define LEVEL_V4   4
#define LEVEL_V5   5   // copy_async (SIMT)
#define LEVEL_V6   6   // tensor cores
#define LEVEL_BLAS 7

#ifndef LEVEL_MASK
#define LEVEL_MASK 0xFF   // bit per compiled level (V0..V6 + BLAS)
#endif

// ---------------------------------------------------------------------------
// Shared launch arguments for every ladder kernel.  Launchers return false
// when the configuration cannot run on this device (e.g. the dynamic shared
// memory request exceeds the GPU's opt-in limit); the harness then skips
// that level with a message instead of aborting.
// ---------------------------------------------------------------------------
struct LaunchArgs {
  int M, N, K;
  ACCUM alpha, beta;
  const STORAGE *A, *B;
  ACCUM *C;
};
typedef bool (*LaunchFn)(const LaunchArgs &);

// Bank-conflict padding: one 16-byte line worth of elements
// (float:4, double:2, half:8).
#define SMEM_PAD (16 / (int)sizeof(STORAGE))

// Per-datatype compile-time parameters shared by the generic kernels.
// SIMT_MIN_BLOCKS: __launch_bounds__ min resident blocks for the register-tiled
// kernels.  Two blocks/SM caps registers at 128/thread, fine for half/float
// 8x8 micro-tiles but it would force an FP64 8x8 tile (64 doubles = 128 regs
// of accumulators alone) to spill, so doubles ask for 1.
template <typename T>
struct DtTraits {
  static constexpr int SIMT_MIN_BLOCKS = (sizeof(T) >= 8) ? 1 : 2;
};

// XOR swizzle for transposed A tiles stored as [k][m]: the 4 consecutive-k
// scalar stores of neighbouring threads would otherwise hit the same bank.
// XOR-ing bits 3..5 of m with (k/4) moves each k-row to a different bank
// group while keeping every aligned 8-element m-chunk contiguous, so the
// 16-byte fragment reads stay vector loads.  Needs BM >= 64.
__device__ __forceinline__ int a_swz(int k) { return ((k >> 2) & 7) << 3; }

// 4-element staging vector (the compiler emits wide global loads).
// alignas(4*sizeof(T)) keeps the vector's alignment requirement exactly
// what the 4-element-multiple offsets guarantee (16 B for float, 8 B for
// half; doubles split into two 16 B loads).
template <typename T>
struct alignas(4 * sizeof(T)) Vec4 { T v[4]; };

// Opt-in to dynamic shared memory beyond the 48 KB default.
static inline bool smem_optin(void *func, size_t bytes)
{
  if (bytes <= 48u * 1024u) return true;
  cudaError_t e = cudaFuncSetAttribute((const void *)func,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       (int)bytes);
  return e == cudaSuccess;
}

// ===========================================================================
// V0 — naive: one thread per output element, no shared memory.
// Any shape (boundary-masked).
// ===========================================================================
__global__ void gemm_v0_naive(int M, int N, int K, ACCUM alpha,
                              const STORAGE *A, const STORAGE *B,
                              ACCUM beta, ACCUM *C)
{
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row >= M || col >= N) return;

  ACCUM sum = 0;
  const size_t arow = (size_t)row * K;
  for (int k = 0; k < K; ++k)
    sum += (ACCUM)A[arow + k] * (ACCUM)B[(size_t)k * N + col];

  size_t c = (size_t)row * N + col;
  C[c] = alpha * sum + beta * C[c];
}

static bool launch_v0(const LaunchArgs &a)
{
  int NUM_THREAD = 32;
  dim3 thr(NUM_THREAD, NUM_THREAD);
  dim3 grid((a.N + NUM_THREAD - 1) / NUM_THREAD, (a.M + NUM_THREAD - 1) / NUM_THREAD);
  gemm_v0_naive<<<grid, thr>>>(a.M, a.N, a.K, a.alpha, a.A, a.B, a.beta, a.C);
  return true;
}

// ===========================================================================
// V1 — shared-memory tiling (generalized version of the original NAIVE
// variant).  TILE x TILE block tile, one thread per shared slot, boundary
// masking -> works for any M/N/K.  The A row is read from shared memory in
// 16-byte vectors (EPC elements per LDS) instead of one element per LDS,
// which cuts shared-load instructions per FMA; B (conflict-free, contiguous
// across tx) stays scalar.  Still one output per thread, so shared-memory
// bandwidth caps this level well below register-tiled V2.
// ===========================================================================
template <int TILE>
__global__ void gemm_v1_shared(int M, int N, int K, ACCUM alpha,
                               const STORAGE *A, const STORAGE *B,
                               ACCUM beta, ACCUM *C)
{
  constexpr int EPC = 16 / (int)sizeof(STORAGE);      // elements per 16 B
  static_assert(TILE % EPC == 0, "TILE must be a multiple of the 16 B vector width");
  __shared__ __align__(16) STORAGE sA[TILE * TILE];
  __shared__ __align__(16) STORAGE sB[TILE * TILE];

  const int tx = threadIdx.x, ty = threadIdx.y;
  const int row = blockIdx.y * TILE + ty;
  const int col = blockIdx.x * TILE + tx;

  ACCUM sum = 0;
  const int numTiles = (K + TILE - 1) / TILE;

  for (int t = 0; t < numTiles; ++t) {
    int k = t * TILE + tx;
    sA[ty * TILE + tx] = (row < M && k < K) ? A[(size_t)row * K + k] : (STORAGE)0;
    k = t * TILE + ty;
    sB[ty * TILE + tx] = (k < K && col < N) ? B[(size_t)k * N + col] : (STORAGE)0;
    __syncthreads();

    #pragma unroll
    for (int i0 = 0; i0 < TILE; i0 += EPC) {
      uint4 u = *(const uint4 *)&sA[ty * TILE + i0];  // one LDS.128 -> EPC A values
      const STORAGE *a = (const STORAGE *)&u;
      #pragma unroll
      for (int q = 0; q < EPC; ++q)
        sum += (ACCUM)a[q] * (ACCUM)sB[(i0 + q) * TILE + tx];
    }
    __syncthreads();
  }

  if (row < M && col < N) {
    size_t c = (size_t)row * N + col;
    C[c] = alpha * sum + beta * C[c];
  }
}

template <int TILE>
static bool launch_v1(const LaunchArgs &a)
{
  dim3 thr(TILE, TILE);
  dim3 grid((a.N + TILE - 1) / TILE, (a.M + TILE - 1) / TILE);
  gemm_v1_shared<TILE><<<grid, thr>>>(a.M, a.N, a.K, a.alpha, a.A, a.B, a.beta, a.C);
  return true;
}

// ===========================================================================
// V2 — register tiling.  Block computes a BMxBN tile; thread (x,y) owns a
// TMxTN micro-tile of accumulators so every shared-memory read feeds TM*TN
// FMAs.  What makes it fast on CUDA cores:
//   * A is stored TRANSPOSED in shared memory ([BK][BM]) so a thread's TM
//     A-values for one k are contiguous and fetched with 16-byte vector
//     loads (same for the TN B-values, already contiguous in [BK][BN]);
//   * global loads are 4-element vectors;
//   * large default tile (128x128x16, 8x8 micro-tile).
// Still plain single-buffered tiles, no padding, no prefetch (those are V3,
// V4).  TM and TN must be multiples of the 16 B vector width (half:8,
// float:4, double:2).
// ===========================================================================
template <int BM, int BN, int BK, int TM, int TN>
__global__ void gemm_v2_reg(int M, int N, int K, ACCUM alpha,
                            const STORAGE *A, const STORAGE *B,
                            ACCUM beta, ACCUM *C)
{
  constexpr int EPC = 16 / (int)sizeof(STORAGE);
  static_assert(TM % EPC == 0 && TN % EPC == 0 && BM % EPC == 0 && BN % EPC == 0,
                "V2 tiles must be multiples of the 16 B vector width");
  static_assert(BM >= 64, "a_swz needs BM >= 64");
  extern __shared__ __align__(16) unsigned char v2_raw[];
  STORAGE *sAt = (STORAGE *)v2_raw;         // [BK][BM]   (A transposed)
  STORAGE *sB  = sAt + BK * BM;             // [BK][BN]

  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  constexpr int NT = (BM / TM) * (BN / TN);
  const int m0  = blockIdx.y * BM;
  const int n0  = blockIdx.x * BN;

  ACCUM acc[TM][TN];
  #pragma unroll
  for (int i = 0; i < TM; ++i)
    #pragma unroll
    for (int j = 0; j < TN; ++j) acc[i][j] = 0;

  for (int k0 = 0; k0 < K; k0 += BK) {
    // A tile: vector global loads along k, transposed scalar smem stores
    for (int e = tid; e < BM * (BK / 4); e += NT) { 
      int r = e / (BK / 4), kc = e % (BK / 4);
      Vec4<STORAGE> v = *(const Vec4<STORAGE> *)&A[(size_t)(m0 + r) * K + k0 + kc * 4];
      #pragma unroll
      for (int j = 0; j < 4; ++j) sAt[(kc * 4 + j) * BM + (r ^ a_swz(kc * 4 + j))] = v.v[j];
    }
    // B tile: vector global loads along n, contiguous smem stores
    for (int e = tid; e < BK * (BN / 4); e += NT) {
      int k = e / (BN / 4), nc = e % (BN / 4);
      Vec4<STORAGE> v = *(const Vec4<STORAGE> *)&B[(size_t)(k0 + k) * N + n0 + nc * 4];
      #pragma unroll
      for (int j = 0; j < 4; ++j) sB[k * BN + nc * 4 + j] = v.v[j];
    }
    __syncthreads();

    #pragma unroll
    for (int k = 0; k < BK; ++k) {
      ACCUM fa[TM], fb[TN];
      const STORAGE *pa = &sAt[k * BM + ((threadIdx.y * TM) ^ a_swz(k))];
      const STORAGE *pb = &sB[k * BN + threadIdx.x * TN];
      #pragma unroll
      for (int c = 0; c < TM; c += EPC) {
        uint4 u = *(const uint4 *)&pa[c];            // 16 B vector read
        const STORAGE *e = (const STORAGE *)&u;
        #pragma unroll
        for (int q = 0; q < EPC; ++q) fa[c + q] = (ACCUM)e[q];
      }
      #pragma unroll
      for (int c = 0; c < TN; c += EPC) {
        uint4 u = *(const uint4 *)&pb[c];
        const STORAGE *e = (const STORAGE *)&u;
        #pragma unroll
        for (int q = 0; q < EPC; ++q) fb[c + q] = (ACCUM)e[q];
      }
      #pragma unroll
      for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] += fa[i] * fb[j];
    }
    __syncthreads();
  }

  const int ra = m0 + threadIdx.y * TM;
  const int cb = n0 + threadIdx.x * TN;
  #pragma unroll
  for (int i = 0; i < TM; ++i) {
    #pragma unroll
    for (int j = 0; j < TN; ++j) {
      size_t c = (size_t)(ra + i) * N + cb + j;
      C[c] = alpha * acc[i][j] + beta * C[c];
    }
  }
}

template <int BM, int BN, int BK, int TM, int TN>
static bool launch_v2(const LaunchArgs &a)
{
  dim3 thr(BN / TN, BM / TM);
  dim3 grid(a.N / BN, a.M / BM);
  size_t smem = (size_t)(BM * BK + BK * BN) * sizeof(STORAGE);
  if (!smem_optin((void *)&gemm_v2_reg<BM, BN, BK, TM, TN>, smem)) return false;
  gemm_v2_reg<BM, BN, BK, TM, TN><<<grid, thr, smem>>>(a.M, a.N, a.K, a.alpha, a.A, a.B, a.beta, a.C);
  return true;
}

// ===========================================================================
// V3 — V2 plus bank-conflict padding and register prefetching: the next
// K-tile's global loads are issued into per-thread registers *before* the
// current tile's FMAs run and only written to shared memory afterwards,
// hiding global-memory latency.  Each thread stages TM*KS A values (its
// rows) and TN*KS B values (its columns), KS = BK/blockDim.x; the threads
// together cover each tile exactly once.  Requires blockDim.x == blockDim.y
// (true for all instantiations below).
// ===========================================================================
template <int BM, int BN, int BK, int TM, int TN>
__global__ void gemm_v3_prefetch(int M, int N, int K, ACCUM alpha,
                                 const STORAGE *A, const STORAGE *B,
                                 ACCUM beta, ACCUM *C)
{
  extern __shared__ STORAGE smem[];
  const int SA_STR = BK + SMEM_PAD;
  const int SB_STR = BN + SMEM_PAD;
  STORAGE *sA = smem;                        // [BM][SA_STR]
  STORAGE *sB = smem + BM * SA_STR;          // [BK][SB_STR]

  constexpr int KS = (BK * TN) / BN;         // k-slice width per thread
                                              // (blockDim.x == BN/TN by launch)
  const int m0 = blockIdx.y * BM;
  const int n0 = blockIdx.x * BN;

  const int rowA = m0 + threadIdx.y * TM;
  const int colB = n0 + threadIdx.x * TN;

  ACCUM acc[TM][TN];
  #pragma unroll
  for (int i = 0; i < TM; ++i)
    #pragma unroll
    for (int j = 0; j < TN; ++j) acc[i][j] = 0;

  STORAGE ra[TM * KS], rb[TN * KS];

  auto load_stage = [&](int k0) {
    #pragma unroll
    for (int i = 0; i < TM; ++i)
      #pragma unroll
      for (int q = 0; q < KS; ++q)
        ra[i * KS + q] = A[(size_t)(rowA + i) * K + k0 + threadIdx.x * KS + q];
    // B: one 4-element vector load per (k-row, 4 columns) instead of TN
    // strided scalar loads (neighbouring threads own adjacent column groups,
    // so a warp now reads full 32 B sectors).
    #pragma unroll
    for (int q = 0; q < KS; ++q)
      #pragma unroll
      for (int j0 = 0; j0 < TN; j0 += 4) {
        Vec4<STORAGE> v = *(const Vec4<STORAGE> *)&B[(size_t)(k0 + threadIdx.y * KS + q) * N + colB + j0];
        #pragma unroll
        for (int j = 0; j < 4; ++j) rb[(j0 + j) * KS + q] = v.v[j];
      }
  };
  auto store_stage = [&]() {
    #pragma unroll
    for (int i = 0; i < TM; ++i)
      #pragma unroll
      for (int q = 0; q < KS; ++q)
        sA[(threadIdx.y * TM + i) * SA_STR + threadIdx.x * KS + q] = ra[i * KS + q];
    #pragma unroll
    for (int j = 0; j < TN; ++j)
      #pragma unroll
      for (int q = 0; q < KS; ++q)
        sB[(threadIdx.y * KS + q) * SB_STR + threadIdx.x * TN + j] = rb[j * KS + q];
  };

  load_stage(0);
  store_stage();
  __syncthreads();

  for (int k0 = 0; k0 < K; k0 += BK) {
    if (k0 + BK < K) load_stage(k0 + BK);    // issue next global loads early

    #pragma unroll
    for (int k = 0; k < BK; ++k) {
      ACCUM fa[TM], fb[TN];
      #pragma unroll
      for (int i = 0; i < TM; ++i) fa[i] = (ACCUM)sA[(threadIdx.y * TM + i) * SA_STR + k];
      #pragma unroll
      for (int j = 0; j < TN; ++j) fb[j] = (ACCUM)sB[k * SB_STR + threadIdx.x * TN + j];
      #pragma unroll
      for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] += fa[i] * fb[j];
    }

    __syncthreads();                         // all threads done reading
    if (k0 + BK < K) {
      store_stage();                         // deposit prefetched tile
      __syncthreads();
    }
  }

  #pragma unroll
  for (int i = 0; i < TM; ++i) {
    #pragma unroll
    for (int j = 0; j < TN; ++j) {
      size_t c = (size_t)(rowA + i) * N + colB + j;
      C[c] = alpha * acc[i][j] + beta * C[c];
    }
  }
}

template <int BM, int BN, int BK, int TM, int TN>
static bool launch_v3(const LaunchArgs &a)
{
  dim3 thr(BN / TN, BM / TM);
  dim3 grid(a.N / BN, a.M / BM);
  size_t smem = (size_t)(BM * (BK + SMEM_PAD) + BK * (BN + SMEM_PAD)) * sizeof(STORAGE);
  if (!smem_optin((void *)&gemm_v3_prefetch<BM, BN, BK, TM, TN>, smem)) return false;
  gemm_v3_prefetch<BM, BN, BK, TM, TN><<<grid, thr, smem>>>(a.M, a.N, a.K, a.alpha, a.A, a.B, a.beta, a.C);
  return true;
}

// ===========================================================================
// V4 — tuned SIMT.  Double-buffered shared memory with *register-staged*
// prefetch: the next K-tile's 4-wide vectorized global loads are issued into
// registers before the FMA loop and only written to the other shared buffer
// afterwards, so global latency is genuinely hidden (a direct global->shared
// copy stalls on the load before it can store).  One __syncthreads() per
// K-step.  B stays row-major ([BK][BN+pad]) — the fragment reads are
// contiguous along n and the shared stores are conflict-free; the earlier
// transposed-B layout caused heavy bank conflicts on its scattered stores.
// ===========================================================================
template <int BM, int BN, int BK, int TM, int TN>
__global__ void __launch_bounds__((BM / TM) * (BN / TN), DtTraits<STORAGE>::SIMT_MIN_BLOCKS)
gemm_v4_tuned(int M, int N, int K, ACCUM alpha,
              const STORAGE *A, const STORAGE *B,
              ACCUM beta, ACCUM *C)
{
  constexpr int EPC = 16 / (int)sizeof(STORAGE);
  static_assert(TM % EPC == 0 && TN % EPC == 0 && BM % EPC == 0 && BN % EPC == 0 && BM >= 64,
                "V4 tiles must be multiples of the 16 B vector width");
  extern __shared__ __align__(16) unsigned char v4_raw[];
  STORAGE *smem = (STORAGE *)v4_raw;
  constexpr int SB_STR = BN + SMEM_PAD;
  constexpr int BUF_SZ = BK * BM + BK * SB_STR;   // [BK][BM] swizzled A^T + [BK][SB_STR] B
  constexpr int NT     = (BM / TM) * (BN / TN);
  constexpr int TOT_A  = BM * (BK / 4);      // 4-element A vectors per tile
  constexpr int TOT_B  = BK * (BN / 4);      // 4-element B vectors per tile
  constexpr int CA     = (TOT_A + NT - 1) / NT;
  constexpr int CB     = (TOT_B + NT - 1) / NT;

  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int m0  = blockIdx.y * BM;
  const int n0  = blockIdx.x * BN;

  ACCUM acc[TM][TN];
  #pragma unroll
  for (int i = 0; i < TM; ++i)
    #pragma unroll
    for (int j = 0; j < TN; ++j) acc[i][j] = 0;

  Vec4<STORAGE> ra[CA], rb[CB];

  auto load_regs = [&](int k0) {
    #pragma unroll
    for (int c = 0; c < CA; ++c) {
      int e = tid + c * NT;
      if (TOT_A % NT == 0 || e < TOT_A) {
        int r = e / (BK / 4), kc = e % (BK / 4);
        ra[c] = *(const Vec4<STORAGE> *)&A[(size_t)(m0 + r) * K + k0 + kc * 4];
      }
    }
    #pragma unroll
    for (int c = 0; c < CB; ++c) {
      int e = tid + c * NT;
      if (TOT_B % NT == 0 || e < TOT_B) {
        int k = e / (BN / 4), nc = e % (BN / 4);
        rb[c] = *(const Vec4<STORAGE> *)&B[(size_t)(k0 + k) * N + n0 + nc * 4];
      }
    }
  };
  auto store_regs = [&](STORAGE *dst) {
    STORAGE *sAt = dst;                      // A transposed: [BK][BM], XOR-swizzled
    #pragma unroll
    for (int c = 0; c < CA; ++c) {
      int e = tid + c * NT;
      if (TOT_A % NT == 0 || e < TOT_A) {
        int r = e / (BK / 4), kc = e % (BK / 4);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          int k = kc * 4 + j;
          sAt[k * BM + (r ^ a_swz(k))] = ra[c].v[j];
        }
      }
    }
    STORAGE *sB = dst + BK * BM;             // [BK][SB_STR]
    #pragma unroll
    for (int c = 0; c < CB; ++c) {
      int e = tid + c * NT;
      if (TOT_B % NT == 0 || e < TOT_B) {
        int k = e / (BN / 4), nc = e % (BN / 4);
        #pragma unroll
        for (int j = 0; j < 4; ++j)          // scalar stores: always aligned
          sB[k * SB_STR + nc * 4 + j] = rb[c].v[j];
      }
    }
  };

  load_regs(0);
  store_regs(smem);
  __syncthreads();

  const int KT = K / BK;
  for (int kt = 0; kt < KT; ++kt) {
    const int cur = kt & 1;
    if (kt + 1 < KT) load_regs((kt + 1) * BK);   // global loads in flight during FMAs

    const STORAGE *sAt = smem + cur * BUF_SZ;
    const STORAGE *sB  = sAt + BK * BM;

    #pragma unroll
    for (int k = 0; k < BK; ++k) {
      ACCUM fa[TM], fb[TN];
      const STORAGE *pa = &sAt[k * BM + ((threadIdx.y * TM) ^ a_swz(k))];
      const STORAGE *pb = &sB[k * SB_STR + threadIdx.x * TN];
      #pragma unroll
      for (int c = 0; c < TM; c += EPC) {
        uint4 u = *(const uint4 *)&pa[c];            // 16 B vector read
        const STORAGE *e = (const STORAGE *)&u;
        #pragma unroll
        for (int q = 0; q < EPC; ++q) fa[c + q] = (ACCUM)e[q];
      }
      #pragma unroll
      for (int c = 0; c < TN; c += EPC) {
        uint4 u = *(const uint4 *)&pb[c];
        const STORAGE *e = (const STORAGE *)&u;
        #pragma unroll
        for (int q = 0; q < EPC; ++q) fb[c + q] = (ACCUM)e[q];
      }
      #pragma unroll
      for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] += fa[i] * fb[j];
    }

    // The other buffer was last read in iteration kt-1 (before its trailing
    // barrier), so it is free to overwrite while peers finish this tile.
    if (kt + 1 < KT) store_regs(smem + (cur ^ 1) * BUF_SZ);
    __syncthreads();
  }

  const int row0 = m0 + threadIdx.y * TM;
  const int cb   = n0 + threadIdx.x * TN;
  #pragma unroll
  for (int i = 0; i < TM; ++i) {
    #pragma unroll
    for (int j = 0; j < TN; ++j) {
      size_t c = (size_t)(row0 + i) * N + cb + j;
      C[c] = alpha * acc[i][j] + beta * C[c];
    }
  }
}

template <int BM, int BN, int BK, int TM, int TN>
static bool launch_v4(const LaunchArgs &a)
{
  dim3 thr(BN / TN, BM / TM);
  dim3 grid(a.N / BN, a.M / BM);
  size_t smem = 2 * (size_t)(BK * BM + BK * (BN + SMEM_PAD)) * sizeof(STORAGE);
  if (!smem_optin((void *)&gemm_v4_tuned<BM, BN, BK, TM, TN>, smem)) return false;
  gemm_v4_tuned<BM, BN, BK, TM, TN><<<grid, thr, smem>>>(a.M, a.N, a.K, a.alpha, a.A, a.B, a.beta, a.C);
  return true;
}

namespace v5 {

__device__ __forceinline__ unsigned smem_u32(const void *p)
{
  return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

// cp.async with 4/8-byte (.ca, cached in L1) or 16-byte (.cg, L1 bypass) copies.
template <int BYTES>
__device__ __forceinline__ void cp_async(void *s, const void *g)
{
  static_assert(BYTES == 4 || BYTES == 8 || BYTES == 16, "cp.async supports 4, 8, 16 bytes");
#if defined(__CUDA_ARCH__)
  if constexpr (BYTES == 16)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(s)), "l"(g) : "memory");
  else
    asm volatile("cp.async.ca.shared.global [%0], [%1], %2;\n" ::"r"(smem_u32(s)), "l"(g), "n"(BYTES) : "memory");
#endif
}
__device__ __forceinline__ void cp_async_commit()
{
#if defined(__CUDA_ARCH__)
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
template <int N>
__device__ __forceinline__ void cp_async_wait()
{
#if defined(__CUDA_ARCH__)
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
#endif
}

template <typename STORAGE, typename T>
__device__ __forceinline__ STORAGE cvt(T x) { return static_cast<STORAGE>(x); }

// Per-type layout constants.
template <typename T>
struct Layout {
  static constexpr int ES  = (int)sizeof(T);       // element bytes
  static constexpr int KP  = ES >= 4 ? 1 : 4 / ES; // k values per A copy unit
  static constexpr int U   = ES * KP;              // A copy-unit bytes (4 or 8)
  static constexpr int CH  = 16 / U;               // A rows per 16 B chunk
  static constexpr int WIN = 128 / U;              // A rows per 128 B (one bank sweep)
  static constexpr int VEC = 16 / ES;              // B elements per 16 B chunk
  // XOR the row index with a multiple of CH: keeps 16 B chunks intact and permutes the
  // 8 chunks of each 128 B window differently for every k-unit row.
  __host__ __device__ static constexpr int swz(int kp) { return (kp & 7) * CH; }
};

} // namespace v5

template <int BM, int BN, int BK, int TM, int TN, int STAGES, int MIN_BLOCKS>
__global__ void __launch_bounds__((BM / TM) * (BN / TN), MIN_BLOCKS)
gemm_v5_async(int M, int N, int K, ACCUM alpha,
              const STORAGE *__restrict__ A, const STORAGE *__restrict__ B,
              ACCUM beta, ACCUM *__restrict__ C)
{
  using L = v5::Layout<STORAGE>;
  constexpr int KP = L::KP, CH = L::CH, VEC = L::VEC;

  constexpr int WTR = 4, WTC = 8;              // threads per warp along M, N
  constexpr int TR = BM / TM, TC = BN / TN;    // thread grid of the block
  constexpr int NT = TR * TC;
  constexpr int WARPS_N = TC / WTC;
  static_assert(TR % WTR == 0 && TC % WTC == 0, "block thread grid must tile into 4x8 warps");
  static_assert(TM % CH == 0, "TM must be a multiple of the A chunk height (16 B / unit)");
  static_assert(TN % VEC == 0, "TN must be a multiple of 16 B worth of elements");
  static_assert(BK % KP == 0, "BK must be a multiple of the k-pack");
  static_assert(BM % L::WIN == 0, "BM must cover whole 128 B swizzle windows");
  static_assert(STAGES >= 2, "need at least double buffering");

  // A copy mapping: thread -> (row a_m, k-unit a_kp); one pass covers NT / BKP rows.
  constexpr int BKP      = BK / KP;
  constexpr int A_RPP    = NT / BKP;
  constexpr int A_PASSES = BM / A_RPP;
  static_assert(NT % BKP == 0 && A_RPP % L::WIN == 0 && BM % A_RPP == 0,
                "A pass must cover whole swizzle windows (e.g. NT=256 with BK/KP=8)");
  // B copy mapping: thread -> (k b_k, 16 B chunk b_nc); one pass covers NT / (BN/VEC) k-rows.
  constexpr int B_CPR    = BN / VEC;           // 16 B chunks per B row
  constexpr int B_RPP    = NT / B_CPR;
  constexpr int B_PASSES = BK / B_RPP;
  static_assert(BN % VEC == 0 && NT % B_CPR == 0 && B_RPP > 0 && BK % B_RPP == 0,
                "B tile must divide evenly into 16 B copies");

  constexpr int A_ELEMS  = BK * BM;            // As[BKP][BM][KP]
  constexpr int STAGE_SZ = A_ELEMS + BK * BN;  // elements of T per stage
  static_assert((A_ELEMS * (int)sizeof(STORAGE)) % 16 == 0, "B region must stay 16 B aligned");

  extern __shared__ __align__(16) unsigned char v5_raw[];
  STORAGE *smem = reinterpret_cast<STORAGE *>(v5_raw);

  const int tid  = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5;
  // Chunk q of this thread's rows starts at a_row0 + q * (WTR * CH);
  // chunk q of its columns starts at b_col0 + q * (WTC * VEC).
  const int a_row0 = (warp / WARPS_N) * (WTR * TM) + (lane / WTC) * CH;
  const int b_col0 = (warp % WARPS_N) * (WTC * TN) + (lane % WTC) * VEC;

  const int m0 = blockIdx.y * BM;
  const int n0 = blockIdx.x * BN;

  // Per-thread copy addresses, computed once.
  const int a_kp = tid % BKP, a_m = tid / BKP;
  const STORAGE *gA = A + (size_t)(m0 + a_m) * K + a_kp * KP;
  // (a_m + c*A_RPP) ^ s == (a_m ^ s) + c*A_RPP because A_RPP is a multiple of the swizzle window.
  const int sA_off = (a_kp * BM + (a_m ^ L::swz(a_kp))) * KP;

  const int b_k = tid / B_CPR, b_nc = tid % B_CPR;
  const STORAGE *gB = B + (size_t)b_k * N + n0 + b_nc * VEC;
  const int sB_off = A_ELEMS + b_k * BN + b_nc * VEC;

  auto load_stage = [&](int stage, int kt) {
    STORAGE *s = smem + stage * STAGE_SZ;
    const STORAGE *ga = gA + (size_t)kt * BK;
    const STORAGE *gb = gB + (size_t)kt * BK * N;
    #pragma unroll
    for (int c = 0; c < A_PASSES; ++c)
      v5::cp_async<L::U>(s + sA_off + c * A_RPP * KP, ga + (size_t)c * A_RPP * K);
    #pragma unroll
    for (int c = 0; c < B_PASSES; ++c)
      v5::cp_async<16>(s + sB_off + c * B_RPP * BN, gb + (size_t)c * B_RPP * N);
  };

  ACCUM acc[TM][TN];
  #pragma unroll
  for (int i = 0; i < TM; ++i)
    #pragma unroll
    for (int j = 0; j < TN; ++j) acc[i][j] = ACCUM(0);

  const int KT = K / BK;

  #pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < KT) load_stage(s, s);
    v5::cp_async_commit();                     // always commit: keeps group counting uniform
  }

  for (int kt = 0; kt < KT; ++kt) {
    v5::cp_async_wait<STAGES - 2>();           // tile kt has landed (for this thread's copies)
    __syncthreads();                           // ... for all threads; tile kt-1 fully consumed

    {
      const int nk = kt + STAGES - 1;
      if (nk < KT) load_stage(nk % STAGES, nk);   // refills the buffer of tile kt-1
      v5::cp_async_commit();
    }

    const STORAGE *sA = smem + (kt % STAGES) * STAGE_SZ;
    const STORAGE *sB = sA + A_ELEMS;

    #pragma unroll
    for (int kp = 0; kp < BKP; ++kp) {
      // A: one 16 B read gives CH rows x KP k-values; covers KP k-steps at once.
      ACCUM fa[KP][TM];
      const int s = L::swz(kp);                // compile-time: kp is unrolled
      #pragma unroll
      for (int q = 0; q < TM / CH; ++q) {
        const int r0 = (a_row0 + q * (WTR * CH)) ^ s;
        const uint4 u = *reinterpret_cast<const uint4 *>(&sA[(kp * BM + r0) * KP]);
        const STORAGE *e = reinterpret_cast<const STORAGE *>(&u);
        #pragma unroll
        for (int r = 0; r < CH; ++r)
          #pragma unroll
          for (int kk = 0; kk < KP; ++kk) fa[kk][q * CH + r] = v5::cvt<ACCUM>(e[r * KP + kk]);
      }

      #pragma unroll
      for (int kk = 0; kk < KP; ++kk) {
        const int k = kp * KP + kk;
        ACCUM fb[TN];
        #pragma unroll
        for (int q = 0; q < TN / VEC; ++q) {   // B: 8 threads x 16 B contiguous
          const uint4 u = *reinterpret_cast<const uint4 *>(&sB[k * BN + b_col0 + q * (WTC * VEC)]);
          const STORAGE *e = reinterpret_cast<const STORAGE *>(&u);
          #pragma unroll
          for (int v = 0; v < VEC; ++v) fb[q * VEC + v] = v5::cvt<STORAGE>(e[v]);
        }
        #pragma unroll
        for (int i = 0; i < TM; ++i)
          #pragma unroll
          for (int j = 0; j < TN; ++j) acc[i][j] += fa[kk][i] * fb[j];
      }
    }
  }
  v5::cp_async_wait<0>();

  // Epilogue: per (row, column chunk) write VEC values of C (type ACCUM,
  // which may be wider than STORAGE, e.g. FP16 builds: STORAGE=half,
  // ACCUM=float) in 16 B pieces.
  constexpr int EPP    = 16 / (int)sizeof(ACCUM);  // ACCUM elements per 16 B piece
  constexpr int PIECES = VEC / EPP;
  static_assert(VEC % EPP == 0 && PIECES >= 1, "column chunk must be whole 16 B pieces of C");
  const bool read_c = (beta != ACCUM(0));          // BLAS semantics: C is not read when beta == 0
  #pragma unroll
  for (int qi = 0; qi < TM / CH; ++qi) {
    #pragma unroll
    for (int r = 0; r < CH; ++r) {
      const int i = qi * CH + r;
      const size_t row = (size_t)(m0 + a_row0 + qi * (WTR * CH) + r) * N;
      #pragma unroll
      for (int q = 0; q < TN / VEC; ++q) {
        #pragma unroll
        for (int p = 0; p < PIECES; ++p) {
          ACCUM *cp = &C[row + n0 + b_col0 + q * (WTC * VEC) + p * EPP];
          uint4 u = read_c ? *reinterpret_cast<const uint4 *>(cp) : make_uint4(0, 0, 0, 0);
          ACCUM *e = reinterpret_cast<ACCUM *>(&u);
          #pragma unroll
          for (int t = 0; t < EPP; ++t)
            e[t] = alpha * acc[i][q * VEC + p * EPP + t] + beta * e[t];
          *reinterpret_cast<uint4 *>(cp) = u;
        }
      }
    }
  }
}

// Launcher for the code base's STORAGE / ACCUM types.
template <int BM, int BN, int BK, int TM, int TN, int STAGES, int MIN_BLOCKS>
static bool launch_v5(const LaunchArgs &a)
{
  if (a.M % BM || a.N % BN || a.K % BK) return false;
  if ((reinterpret_cast<uintptr_t>(a.A) | reinterpret_cast<uintptr_t>(a.B) |
       reinterpret_cast<uintptr_t>(a.C)) & 15) return false;
  constexpr int NT = (BM / TM) * (BN / TN);
  dim3 thr(NT);                                // 1-D block: warp layout is computed in the kernel
  dim3 grid(a.N / BN, a.M / BM);
  size_t smem = (size_t)STAGES * (BK * BM + BK * BN) * sizeof(STORAGE);
  auto kern = gemm_v5_async<BM, BN, BK, TM, TN, STAGES, MIN_BLOCKS>;
  if (!smem_optin((void *)kern, smem)) return false;
  kern<<<grid, thr, smem>>>(a.M, a.N, a.K, a.alpha, a.A, a.B, a.beta, a.C);
  return true;
}
// ===========================================================================
// V6 — tensor cores via the WMMA API.
//   NVIDIA: nvcuda::wmma (mma.h) — fp16 inputs on FP16 builds, TF32 on
//           FP32 builds (compute capability 8.0+).
//   AMD:    rocWMMA (MFMA instructions, gfx908+) — fp16 inputs only.
// Each wave computes a 32x32 warp tile (2x2 fragments of 16x16).  The
// accumulator fragments are staged through shared memory so the alpha/beta
// epilogue runs cooperatively across the whole block.
// ===========================================================================
#ifdef ENABLE_V5

#ifdef _HIP
#include <rocwmma/rocwmma.hpp>
#define WM_NS        rocwmma
#define WM_ROW       rocwmma::row_major
#define WM_MEM_ROW   rocwmma::mem_row_major
#else
#include <mma.h>
#define WM_NS        nvcuda::wmma
#define WM_ROW       nvcuda::wmma::row_major          // fragment layout TAG
#define WM_MEM_ROW   nvcuda::wmma::mem_row_major      // store_matrix_sync enum
#endif

#ifndef ENABLE_V5_FP64   // legacy simple kernel: FP16 / TF32 only
#ifdef DTYPE_FP16
#  ifdef _HIP
     typedef rocwmma::float16_t WM_T;
#  else
     typedef __half WM_T;
#  endif
#  define WM_K 16
#else /* FP32 build -> TF32, NVIDIA only */
#  define WM_T float
#  define WM_K 8
#endif

// Thread-block geometry: WAVES_X x WAVES_Y waves, WM_TPW threads each.
#ifdef _HIP
constexpr int WM_TPW  = 64;   // CDNA wavefront is 64 lanes
constexpr int WM_WAVES_X = 1, WM_WAVES_Y = 2;   // block tile 64 x 32
#else
constexpr int WM_TPW  = 32;   // NVIDIA warp is 32 lanes
constexpr int WM_WAVES_X = 2, WM_WAVES_Y = 2;   // block tile 64 x 64
#endif
constexpr int WM_BM = WM_WAVES_Y * 32;
constexpr int WM_BN = WM_WAVES_X * 32;

__global__ void gemm_t_wmma(int M, int N, int K, ACCUM alpha,
                             const STORAGE *A, const STORAGE *B,
                             ACCUM beta, ACCUM *C)
{
  constexpr int WAVES = WM_WAVES_X * WM_WAVES_Y;
  constexpr int SP = 32 + 4;                 // staged tile pitch (pad to kill conflicts)

  __shared__ float stage[WAVES * 32 * SP];

#ifdef DTYPE_FP16
  WM_NS::fragment<WM_NS::matrix_a, 16, 16, WM_K, WM_T, WM_ROW> af[2];
  WM_NS::fragment<WM_NS::matrix_b, 16, 16, WM_K, WM_T, WM_ROW> bf[2];
#else
  WM_NS::fragment<WM_NS::matrix_a, 16, 16, WM_K, WM_NS::precision::tf32, WM_ROW> af[2];
  WM_NS::fragment<WM_NS::matrix_b, 16, 16, WM_K, WM_NS::precision::tf32, WM_ROW> bf[2];
#endif
  WM_NS::fragment<WM_NS::accumulator, 16, 16, WM_K, float> acc[2][2];
  #pragma unroll
  for (int i = 0; i < 2; ++i)
    #pragma unroll
    for (int j = 0; j < 2; ++j) WM_NS::fill_fragment(acc[i][j], 0.0f);

  const int wid = (threadIdx.y * (WM_TPW * WM_WAVES_X) + threadIdx.x) / WM_TPW;
  const int wm  = wid / WM_WAVES_X, wn = wid % WM_WAVES_X;
  const int m0  = blockIdx.y * WM_BM + wm * 32;
  const int n0  = blockIdx.x * WM_BN + wn * 32;

  for (int k0 = 0; k0 < K; k0 += WM_K) {
    #pragma unroll
    for (int i = 0; i < 2; ++i)
      WM_NS::load_matrix_sync(af[i], (const WM_T *)&A[(size_t)(m0 + i * 16) * K + k0], K);
    #pragma unroll
    for (int j = 0; j < 2; ++j)
      WM_NS::load_matrix_sync(bf[j], (const WM_T *)&B[(size_t)k0 * N + n0 + j * 16], N);
#if defined(ENABLE_V5_TF32) && !defined(_HIP)
    // TF32 tensor cores consume 19-bit operands: round-to-nearest every FP32
    // element of the fragments with the dedicated conversion (cvt.rna.tf32.f32)
    // instead of letting the MMA truncate the raw FP32 bits.
    #pragma unroll
    for (int i = 0; i < 2; ++i)
      #pragma unroll
      for (int t = 0; t < af[i].num_elements; ++t) af[i].x[t] = WM_NS::__float_to_tf32(af[i].x[t]);
    #pragma unroll
    for (int j = 0; j < 2; ++j)
      #pragma unroll
      for (int t = 0; t < bf[j].num_elements; ++t) bf[j].x[t] = WM_NS::__float_to_tf32(bf[j].x[t]);
#endif
    #pragma unroll
    for (int i = 0; i < 2; ++i)
      #pragma unroll
      for (int j = 0; j < 2; ++j)
        WM_NS::mma_sync(acc[i][j], af[i], bf[j], acc[i][j]);
  }

  // Dump accumulators to shared memory, then apply alpha/beta cooperatively.
  #pragma unroll
  for (int i = 0; i < 2; ++i)
    #pragma unroll
    for (int j = 0; j < 2; ++j)
      WM_NS::store_matrix_sync(&stage[wid * 32 * SP + i * 16 * SP + j * 16],
                               acc[i][j], SP, WM_MEM_ROW);
  __syncthreads();

  const int bm0 = blockIdx.y * WM_BM, bn0 = blockIdx.x * WM_BN;
  const int nthr = WM_TPW * WM_WAVES_X * WM_WAVES_Y;
  for (int t = threadIdx.y * (WM_TPW * WM_WAVES_X) + threadIdx.x; t < WM_BM * WM_BN; t += nthr) {
    int r = t / WM_BN, cix = t % WM_BN;
    int w = (r / 32) * WM_WAVES_X + (cix / 32);          // wave owning the element
    float v = stage[w * 32 * SP + (r % 32) * SP + (cix % 32)];
    size_t c = (size_t)(bm0 + r) * N + bn0 + cix;
    C[c] = alpha * (ACCUM)v + beta * C[c];
  }
}

static bool launch_t(const LaunchArgs &a)
{
  dim3 thr(WM_TPW * WM_WAVES_X, WM_WAVES_Y);
  dim3 grid(a.N / WM_BN, a.M / WM_BM);
  gemm_t_wmma<<<grid, thr>>>(a.M, a.N, a.K, a.alpha, a.A, a.B, a.beta, a.C);
  return true;
}

#endif // !ENABLE_V5_FP64

#if !defined(_HIP) && (defined(DTYPE_FP16) || defined(ENABLE_V5_FP64))
constexpr int T5_GROUP_M = 8;                // L2 swizzle group (tile rows)

__device__ __forceinline__ void t5_cp16(void *smem_dst, const void *gsrc)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  unsigned s = (unsigned)__cvta_generic_to_shared(smem_dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gsrc));
#else
  *(uint4 *)smem_dst = *(const uint4 *)gsrc;
#endif
}
__device__ __forceinline__ void t5_commit()
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::);
#endif
}
template <int N>
__device__ __forceinline__ void t5_wait()
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}
#endif

// ---------------------------------------------------------------------------
// V6 (tiled) — NVIDIA FP16 only.  Shared-memory tiled WMMA with a multi-stage
// cp.async pipeline (sm_80+; plain copies on older parts).  Templated on
//   BMxBNxBK block tile, STAGES pipeline depth, WARPS_M x WARPS_N warps
// (warp tile = (BM/WARPS_M) x (BN/WARPS_N), built from 16x16x16 fragments).
// Shared tiles are padded by 8 halves (keeps cp.async 16 B- and wmma 32 B-
// alignment).  The cp.async thread mapping makes every group of 8 lanes write
// 8 consecutive rows of the same 16 B chunk (bank-conflict-free stores).
// Block indices are remapped in groups of GROUP_M tile-rows so concurrently
// running blocks share A/B tiles in L2.  Epilogue: fragments are staged
// through a per-warp 16x16 float scratch (reusing pipeline smem).
// Requires M%BM==0, N%BN==0, K%BK==0 (the harness aligns to 256).
// ---------------------------------------------------------------------------
#if !defined(_HIP) && defined(DTYPE_FP16)
#define VT_TILED 1

// MIN_BLOCKS: __launch_bounds__ min-blocks-per-SM hint; caps registers/thread
// at 65536/(threads*MIN_BLOCKS) so the compiler does not exceed the budget
// (and spills only if it truly cannot fit).
template <int BM, int BN, int BK, int STAGES, int WARPS_M, int WARPS_N, bool USE_BF16, int MIN_BLOCKS>
__global__ void __launch_bounds__(WARPS_M * WARPS_N * 32, MIN_BLOCKS)
gemm_t_tiled(int M, int N, int K, ACCUM alpha,
              const STORAGE *A, const STORAGE *B, ACCUM beta, ACCUM *C)
{
  constexpr int THREADS = WARPS_M * WARPS_N * 32;
  constexpr int WTM = BM / WARPS_M, WTN = BN / WARPS_N;   // warp tile
  constexpr int FM = WTM / 16, FN = WTN / 16;             // fragments per warp
  constexpr int LDA = BK + 8, LDB = BN + 8;               // padded pitches (halves)
  constexpr int A_STAGE = BM * LDA, B_STAGE = BK * LDB;
  constexpr int CPR_A = BK / 8;                           // 16 B chunks per A row
  constexpr int A_CH = (BM * BK / 8) / THREADS;           // cp.async per thread
  constexpr int B_CH = (BK * BN / 8) / THREADS;
  constexpr int SCR_LD = 20;                              // epilogue scratch pitch
  static_assert(WTM % 16 == 0 && WTN % 16 == 0 && BK % 16 == 0 && BM % 8 == 0, "bad tile");
  static_assert((BM * BK / 8) % THREADS == 0 && (BK * BN / 8) % THREADS == 0, "tile/thread mismatch");
  static_assert(STAGES >= 2, "need >= 2 stages");
  static_assert((size_t)WARPS_M * WARPS_N * 16 * SCR_LD * 4 <=
                (size_t)STAGES * (A_STAGE + B_STAGE) * sizeof(__half), "scratch too big");

  extern __shared__ __align__(128) unsigned char t5_raw[];
  __half *sA = (__half *)t5_raw;                           // [STAGES][BM][LDA]
  __half *sB = sA + STAGES * A_STAGE;                      // [STAGES][BK][LDB]

  // ---- L2-friendly block order (grouped along M) --------------------------
  const int num_m = gridDim.y, num_n = gridDim.x;
  const int pid   = blockIdx.y * num_n + blockIdx.x;
  const int width = T5_GROUP_M * num_n;
  const int first_m = (pid / width) * T5_GROUP_M;
  const int gsz   = min(num_m - first_m, T5_GROUP_M);
  const int bm    = first_m + (pid % gsz);
  const int bn    = (pid % width) / gsz;
  const int m0 = bm * BM, n0 = bn * BN;

  const int tid = threadIdx.x;
  const int wid = tid >> 5, lane = tid & 31;
  const int wm = wid / WARPS_N, wn = wid % WARPS_N;
  const __half *gA = (const __half *)A;
  const __half *gB = (const __half *)B;

  auto load_tile = [&](int stage, int kt) {
    const int k0 = kt * BK;
    __half *dA = sA + stage * A_STAGE;
    __half *dB = sB + stage * B_STAGE;
    #pragma unroll
    for (int q = 0; q < A_CH; ++q) {
      int c = tid + q * THREADS;
      // 8 lanes = 8 consecutive rows, same chunk -> conflict-free smem stores
      int r = (c / (8 * CPR_A)) * 8 + (c & 7), c8 = ((c >> 3) % CPR_A) * 8;
      t5_cp16(&dA[r * LDA + c8], &gA[(size_t)(m0 + r) * K + k0 + c8]);
    }
    #pragma unroll
    for (int q = 0; q < B_CH; ++q) {
      int c = tid + q * THREADS;
      int r = c / (BN / 8), c8 = (c % (BN / 8)) * 8;
      t5_cp16(&dB[r * LDB + c8], &gB[(size_t)(k0 + r) * N + n0 + c8]);
    }
  };

  WM_NS::fragment<WM_NS::accumulator, 16, 16, 16, float> acc[FM][FN];
  #pragma unroll
  for (int i = 0; i < FM; ++i)
    #pragma unroll
    for (int j = 0; j < FN; ++j) WM_NS::fill_fragment(acc[i][j], 0.0f);

  const int KT = K / BK;
  #pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < KT) load_tile(s, s);
    t5_commit();                              // always commit: uniform group counting
  }

  for (int kt = 0; kt < KT; ++kt) {
    t5_wait<STAGES - 2>();                    // tile kt has landed
    __syncthreads();                          // ...for all threads; stage (kt-1) is free

    const int nk = kt + STAGES - 1;
    if (nk < KT) load_tile(nk % STAGES, nk);
    t5_commit();

    const __half *tA = sA + (kt % STAGES) * A_STAGE;
    const __half *tB = sB + (kt % STAGES) * B_STAGE;
    #pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
      WM_NS::fragment<WM_NS::matrix_a, 16, 16, 16, __half, WM_ROW> af[FM];
      WM_NS::fragment<WM_NS::matrix_b, 16, 16, 16, __half, WM_ROW> bf[FN];
      #pragma unroll
      for (int i = 0; i < FM; ++i)
        WM_NS::load_matrix_sync(af[i], tA + (wm * WTM + i * 16) * LDA + kk, LDA);
      #pragma unroll
      for (int j = 0; j < FN; ++j)
        WM_NS::load_matrix_sync(bf[j], tB + kk * LDB + wn * WTN + j * 16, LDB);
      #pragma unroll
      if constexpr (USE_BF16) {
        // FP16 storage -> BF16 tensor cores: A/B fragments of 16x16x16 have the
        // same per-lane element layout for 16-bit types, so convert element-wise
        // (half -> float -> bf16) and issue the BF16 MMA.
        WM_NS::fragment<WM_NS::matrix_a, 16, 16, 16, __nv_bfloat16, WM_ROW> abf[FM];
        WM_NS::fragment<WM_NS::matrix_b, 16, 16, 16, __nv_bfloat16, WM_ROW> bbf[FN];
        #pragma unroll
        for (int i = 0; i < FM; ++i)
          #pragma unroll
          for (int t = 0; t < af[i].num_elements; ++t)
            abf[i].x[t] = __float2bfloat16_rn(__half2float(af[i].x[t]));
        #pragma unroll
        for (int j = 0; j < FN; ++j)
          #pragma unroll
          for (int t = 0; t < bf[j].num_elements; ++t)
            bbf[j].x[t] = __float2bfloat16_rn(__half2float(bf[j].x[t]));
        #pragma unroll
        for (int i = 0; i < FM; ++i)
          #pragma unroll
          for (int j = 0; j < FN; ++j)
            WM_NS::mma_sync(acc[i][j], abf[i], bbf[j], acc[i][j]);
      } else {
        #pragma unroll
        for (int i = 0; i < FM; ++i)
          #pragma unroll
          for (int j = 0; j < FN; ++j)
            WM_NS::mma_sync(acc[i][j], af[i], bf[j], acc[i][j]);
      }
    }
  }

  // ---- epilogue: reuse pipeline smem as per-warp 16x16 float scratch ------
  t5_wait<0>();
  __syncthreads();
  float *scr = (float *)t5_raw + wid * (16 * SCR_LD);
  #pragma unroll
  for (int i = 0; i < FM; ++i) {
    #pragma unroll
    for (int j = 0; j < FN; ++j) {
      WM_NS::store_matrix_sync(scr, acc[i][j], SCR_LD, WM_MEM_ROW);
      __syncwarp();
      const int rbase = m0 + wm * WTM + i * 16;
      const int cbase = n0 + wn * WTN + j * 16;
      #pragma unroll
      for (int e = lane; e < 256; e += 32) {
        size_t c = (size_t)(rbase + (e >> 4)) * N + cbase + (e & 15);
        C[c] = alpha * scr[(e >> 4) * SCR_LD + (e & 15)] + beta * C[c];
      }
      __syncwarp();
    }
  }
}

template <int BM, int BN, int BK, int STAGES, int WARPS_M, int WARPS_N, bool USE_BF16 = false, int MIN_BLOCKS = 1>
static bool launch_t_tiled(const LaunchArgs &a)
{
  constexpr size_t smem =
      (size_t)STAGES * (BM * (BK + 8) + BK * (BN + 8)) * sizeof(__half);
  if (a.M % BM || a.N % BN || a.K % BK) return false;
  auto kfn = gemm_t_tiled<BM, BN, BK, STAGES, WARPS_M, WARPS_N, USE_BF16, MIN_BLOCKS>;
  if (!smem_optin((void *)kfn, smem)) return false;
  // ask for the largest shared-memory carveout so 2 big blocks can co-reside
  cudaFuncSetAttribute((const void *)kfn,
                       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  dim3 grid(a.N / BN, a.M / BM);
  kfn<<<grid, WARPS_M * WARPS_N * 32, smem>>>(a.M, a.N, a.K, a.alpha, a.A, a.B, a.beta, a.C);
  return true;
}
#endif // !_HIP && DTYPE_FP16

// ---------------------------------------------------------------------------
// V5 (tiled, FP64) — NVIDIA only (sm_80+): FP64 tensor cores (DMMA) through
// nvcuda::wmma 8x8x4 double fragments.  Same structure as the FP16 tiled
// kernel: shared-memory tiles in a multi-stage cp.async pipeline (16 B = 2
// doubles per copy), L2-friendly block order, per-warp scratch epilogue.
// Tiles are padded by 2 doubles (16 B): keeps cp.async 16 B- and wmma 32 B-
// alignment (ldm must be a multiple of 2 doubles) and breaks bank-aligned
// row strides.  DMMA is an IEEE FP64 FMA, so results match the exact path.
// Requires M%BM==0, N%BN==0, K%BK==0 (BK multiple of 4).
// ---------------------------------------------------------------------------
#if defined(ENABLE_V5_FP64)
#define VT_TILED_FP64 1

template <int BM, int BN, int BK, int STAGES, int WARPS_M, int WARPS_N>
__global__ void __launch_bounds__(WARPS_M * WARPS_N * 32)
gemm_t_tiled_fp64(int M, int N, int K, ACCUM alpha,
                   const STORAGE *A, const STORAGE *B, ACCUM beta, ACCUM *C)
{
  constexpr int THREADS = WARPS_M * WARPS_N * 32;
  constexpr int WTM = BM / WARPS_M, WTN = BN / WARPS_N;   // warp tile
  constexpr int FM = WTM / 8, FN = WTN / 8;               // 8x8 fragments per warp
  constexpr int PAD = 2;                                  // doubles (16 B)
  constexpr int LDA = BK + PAD, LDB = BN + PAD;
  constexpr int A_STAGE = BM * LDA, B_STAGE = BK * LDB;   // doubles
  constexpr int CPR_A = BK / 2;                           // 16 B chunks per A row
  constexpr int A_CH = (BM * BK / 2) / THREADS;           // cp.async per thread
  constexpr int B_CH = (BK * BN / 2) / THREADS;
  constexpr int SCR_LD = 10;                              // epilogue scratch pitch
  static_assert(WTM % 8 == 0 && WTN % 8 == 0 && BK % 4 == 0 && BM % 8 == 0, "bad tile");
  static_assert((BM * BK / 2) % THREADS == 0 && (BK * BN / 2) % THREADS == 0, "tile/thread mismatch");
  static_assert(STAGES >= 2, "need >= 2 stages");
  static_assert((size_t)WARPS_M * WARPS_N * 8 * SCR_LD * 8 <=
                (size_t)STAGES * (A_STAGE + B_STAGE) * sizeof(double), "scratch too big");

  extern __shared__ __align__(128) unsigned char t5d_raw[];
  double *sA = (double *)t5d_raw;                          // [STAGES][BM][LDA]
  double *sB = sA + STAGES * A_STAGE;                      // [STAGES][BK][LDB]

  // ---- L2-friendly block order (grouped along M) --------------------------
  const int num_m = gridDim.y, num_n = gridDim.x;
  const int pid   = blockIdx.y * num_n + blockIdx.x;
  const int width = T5_GROUP_M * num_n;
  const int first_m = (pid / width) * T5_GROUP_M;
  const int gsz   = min(num_m - first_m, T5_GROUP_M);
  const int bm    = first_m + (pid % gsz);
  const int bn    = (pid % width) / gsz;
  const int m0 = bm * BM, n0 = bn * BN;

  const int tid = threadIdx.x;
  const int wid = tid >> 5, lane = tid & 31;
  const int wm = wid / WARPS_N, wn = wid % WARPS_N;
  const double *gA = (const double *)A;
  const double *gB = (const double *)B;

  auto load_tile = [&](int stage, int kt) {
    const int k0 = kt * BK;
    double *dA = sA + stage * A_STAGE;
    double *dB = sB + stage * B_STAGE;
    #pragma unroll
    for (int q = 0; q < A_CH; ++q) {
      int c = tid + q * THREADS;
      // 8 lanes = 8 consecutive rows, same 16 B chunk -> conflict-free smem stores
      int r = (c / (8 * CPR_A)) * 8 + (c & 7), c2 = ((c >> 3) % CPR_A) * 2;
      t5_cp16(&dA[r * LDA + c2], &gA[(size_t)(m0 + r) * K + k0 + c2]);
    }
    #pragma unroll
    for (int q = 0; q < B_CH; ++q) {
      int c = tid + q * THREADS;
      int r = c / (BN / 2), c2 = (c % (BN / 2)) * 2;
      t5_cp16(&dB[r * LDB + c2], &gB[(size_t)(k0 + r) * N + n0 + c2]);
    }
  };

  using FragA = WM_NS::fragment<WM_NS::matrix_a, 8, 8, 4, double, WM_ROW>;
  using FragB = WM_NS::fragment<WM_NS::matrix_b, 8, 8, 4, double, WM_ROW>;
  using FragC = WM_NS::fragment<WM_NS::accumulator, 8, 8, 4, double>;

  FragC acc[FM][FN];
  #pragma unroll
  for (int i = 0; i < FM; ++i)
    #pragma unroll
    for (int j = 0; j < FN; ++j) WM_NS::fill_fragment(acc[i][j], 0.0);

  const int KT = K / BK;
  #pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < KT) load_tile(s, s);
    t5_commit();                              // always commit: uniform group counting
  }

  for (int kt = 0; kt < KT; ++kt) {
    t5_wait<STAGES - 2>();                    // tile kt has landed
    __syncthreads();                          // ...for all threads; stage (kt-1) is free

    const int nk = kt + STAGES - 1;
    if (nk < KT) load_tile(nk % STAGES, nk);
    t5_commit();

    const double *tA = sA + (kt % STAGES) * A_STAGE;
    const double *tB = sB + (kt % STAGES) * B_STAGE;
    #pragma unroll
    for (int kk = 0; kk < BK; kk += 4) {
      FragA af[FM];
      FragB bf[FN];
      #pragma unroll
      for (int i = 0; i < FM; ++i)
        WM_NS::load_matrix_sync(af[i], tA + (wm * WTM + i * 8) * LDA + kk, LDA);
      #pragma unroll
      for (int j = 0; j < FN; ++j)
        WM_NS::load_matrix_sync(bf[j], tB + kk * LDB + wn * WTN + j * 8, LDB);
      #pragma unroll
      for (int i = 0; i < FM; ++i)
        #pragma unroll
        for (int j = 0; j < FN; ++j)
          WM_NS::mma_sync(acc[i][j], af[i], bf[j], acc[i][j]);
    }
  }

  // ---- epilogue: reuse pipeline smem as per-warp 8x8 double scratch -------
  t5_wait<0>();
  __syncthreads();
  double *scr = (double *)t5d_raw + wid * (8 * SCR_LD);
  #pragma unroll
  for (int i = 0; i < FM; ++i) {
    #pragma unroll
    for (int j = 0; j < FN; ++j) {
      WM_NS::store_matrix_sync(scr, acc[i][j], SCR_LD, WM_MEM_ROW);
      __syncwarp();
      const int rbase = m0 + wm * WTM + i * 8;
      const int cbase = n0 + wn * WTN + j * 8;
      #pragma unroll
      for (int e = lane; e < 64; e += 32) {
        size_t c = (size_t)(rbase + (e >> 3)) * N + cbase + (e & 7);
        C[c] = alpha * scr[(e >> 3) * SCR_LD + (e & 7)] + beta * C[c];
      }
      __syncwarp();
    }
  }
}

template <int BM, int BN, int BK, int STAGES, int WARPS_M, int WARPS_N>
static bool launch_t_tiled_fp64(const LaunchArgs &a)
{
  constexpr size_t smem =
      (size_t)STAGES * (BM * (BK + 2) + BK * (BN + 2)) * sizeof(double);
  if (a.M % BM || a.N % BN || a.K % BK) return false;
  auto kfn = gemm_t_tiled_fp64<BM, BN, BK, STAGES, WARPS_M, WARPS_N>;
  if (!smem_optin((void *)kfn, smem)) return false;
  cudaFuncSetAttribute((const void *)kfn,
                       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  dim3 grid(a.N / BN, a.M / BM);
  kfn<<<grid, WARPS_M * WARPS_N * 32, smem>>>(a.M, a.N, a.K, a.alpha, a.A, a.B, a.beta, a.C);
  return true;
}
#endif // ENABLE_V5_FP64

#endif // ENABLE_V5

// ===========================================================================
// Level registry: per level, the curated tile configurations compiled into
// the binary.  -T selects among them at runtime (index 0 = textbook
// default).  Tile fields describe the config for divisibility checks.
// ===========================================================================
struct TileOpt {
  const char *label;
  LaunchFn    fn;
  int BM, BN, BK;             // block-tile granularity (V0/V6/BLAS: 0/loose)
};

static const TileOpt V0_OPTS[] = {{"default", launch_v0, 0, 0, 0}};

static const TileOpt V1_OPTS[] = {
  {"shared 32x32",  launch_v1<32>, 32, 32, 32},
  {"shared 16x16",  launch_v1<16>, 16, 16, 16},
};

static const TileOpt V2_OPTS[] = {
  {"128x128x16/8x8", launch_v2<128, 128, 16, 8, 8>, 128, 128, 16},
  {"128x64x16/8x8",  launch_v2<128, 64, 16, 8, 8>, 128, 64, 16},
  {"64x64x64/8x8",   launch_v2<64, 64, 64, 8, 8>, 64, 64, 64},
  {"64x64x16/8x8",   launch_v2<64, 64, 16, 8, 8>, 64, 64, 16},
  // {"64x32x32/8x8",   launch_v2<64, 32, 32, 8, 8>, 64, 32, 32},
  // {"64x64x16/8x8",   launch_v2<64, 64, 16, 8, 8>, 64, 64, 16},
  // {"64x32x16/8x8",   launch_v2<64, 32, 16, 8, 8>, 64, 32, 16},
};

static const TileOpt V3_OPTS[] = {
  {"128x128x16/8x8", launch_v3<128, 128, 16, 8, 8>, 128, 128, 16},
  {"64x64x16/4x4",   launch_v3<64, 64, 16, 4, 4>, 64, 64, 16},
  {"64x64x64/4x4",   launch_v3<64, 64, 64, 4, 4>, 64, 64, 64},
  {"64x64x64/8x8",   launch_v3<64, 64, 64, 8, 8>, 64, 64, 64},
  {"64x64x32/4x4",   launch_v3<64, 64, 32, 4, 4>, 64, 64, 32},
  {"128x64x16/8x4",  launch_v3<128, 64, 16, 8, 4>, 128, 64, 16},
  {"64x64x16/8x8",   launch_v3<64, 64, 16, 8, 8>, 64, 64, 8},
};

static const TileOpt V4_OPTS[] = {
  {"128x128x16/8x8", launch_v4<128, 128, 16, 8, 8>, 128, 128, 16},
  {"128x64x16/8x8",  launch_v4<128, 64, 16, 8, 8>, 128, 64, 16},
  {"128x128x32/8x8", launch_v4<128, 128, 32, 8, 8>, 128, 128, 32},
  {"64x64x16/8x8",   launch_v4<64, 64, 16, 8, 8>, 64, 64, 16},
};

// BK differs per dtype so the per-thread A/B copy mapping divides evenly
// (gemm_v5_async's static_asserts; see DtTraits::SIMT_MIN_BLOCKS above for
// why FP64 asks for MIN_BLOCKS=1 while FP32/FP16 ask for 2).
#if defined(DTYPE_FP64)
static const TileOpt V5_OPTS[] = {
  {"async 128x128x16/8x8 3-stage", launch_v5<128, 128, 16, 8, 8, 3, DtTraits<STORAGE>::SIMT_MIN_BLOCKS>, 128, 128, 16},
};
#elif defined(DTYPE_FP16)
static const TileOpt V5_OPTS[] = {
  {"async 128x128x16/8x8 3-stage", launch_v5<128, 128, 16, 8, 8, 3, DtTraits<STORAGE>::SIMT_MIN_BLOCKS>, 128, 128, 16},
  // 128 threads, 16x8 per-thread tile: 24 shared loads per 128 FMAs (vs 16 per 64).
  // BK=8 is forced by the A copy mapping (NT/(BK/KP) must be a multiple of 32 rows).
  {"async 128x128x8/16x8 3-stage", launch_v5<128, 128, 8, 16, 8, 3, 2>, 128, 128, 8},
  // cuBLAS-shaped (ncu: 1152 blocks of 256 thr, ~254 regs, 1 block/SM at 6144^2): 256x128 tile,
  // 16x8 per thread, one block per SM.
  {"async 256x128x16/16x8 3-stage", launch_v5<256, 128, 16, 16, 8, 3, 1>, 256, 128, 16},
  {"async 256x128x16/16x8 4-stage", launch_v5<256, 128, 16, 16, 8, 4, 1>, 256, 128, 16},
};
#else
static const TileOpt V5_OPTS[] = {
  {"async 128x128x8/8x8 3-stage", launch_v5<128, 128, 8, 8, 8, 3, DtTraits<STORAGE>::SIMT_MIN_BLOCKS>, 128, 128, 8},
};
#endif

#ifdef ENABLE_V5
#  if defined(ENABLE_V5_FP64)
static const TileOpt V6_OPTS[] = {
  {"dmma 128x128x16 3-stage",       launch_t_tiled_fp64<128, 128, 16, 3, 2, 4>, 128, 128, 16},
  {"dmma 128x128x16 4-stage",       launch_t_tiled_fp64<128, 128, 16, 4, 2, 4>, 128, 128, 16},
  {"dmma 128x64x16 3-stage w32x32", launch_t_tiled_fp64<128, 64, 16, 3, 4, 2>, 128, 64, 16},
};
#  elif defined(DTYPE_FP16)
#    ifdef VT_TILED
static const TileOpt V6_OPTS[] = {
  {"wmma 128x128x32 3-stage",        launch_t_tiled<128, 128, 32, 3, 2, 4, false, 2>, 128, 128, 32},
  {"wmma 128x128x32 4-stage",        launch_t_tiled<128, 128, 32, 4, 2, 4, false, 2>, 128, 128, 32},
  {"wmma 128x128x64 3-stage",        launch_t_tiled<128, 128, 64, 3, 2, 4, false, 2>, 128, 128, 64},
  {"wmma 128x256x32 4-stage w64x64", launch_t_tiled<128, 256, 32, 4, 2, 4>, 128, 256, 32},
  {"wmma 16x16x16 simple (global frags)", launch_t, 16, 16, 16},
  {"wmma bf16 128x128x32 3-stage",   launch_t_tiled<128, 128, 32, 3, 2, 4, true>, 128, 128, 32},
  {"wmma bf16 128x128x32 4-stage",   launch_t_tiled<128, 128, 32, 4, 2, 4, true>, 128, 128, 32},
};
#    else
    case LEVEL_V5:   return "V5 copy_async";
static const TileOpt V6_OPTS[] = {{"wmma 16x16x16 fp16->fp32", launch_t, 16, 16, 16}};
#    endif
#  else
static const TileOpt V6_OPTS[] = {{"wmma 16x16x8 tf32",        launch_t, 16, 16, 8}};
#  endif
#endif

struct LevelInfo {
  int             id;
  const char     *name;
  const TileOpt  *opts;
  int             nopts;
  bool            compiled;
};

static inline bool level_compiled(int id)
{
  if (!((LEVEL_MASK >> id) & 1)) return false;
  if (id == LEVEL_V6) {
#ifdef ENABLE_V5
    return true;
#else
    return false;
#endif
  }
  return true;
}

static inline const char *level_base_name(int id)
{
  switch (id) {
    case LEVEL_V0:   return "V0 naive (global only)";
    case LEVEL_V1:   return "V1 shared tiling";
    case LEVEL_V2:   return "V2 register tiling";
    case LEVEL_V3:   return "V3 + prefetch padding";
    case LEVEL_V4:   return "V4 tuned SIMT";
    case LEVEL_V5:   return "V5 copy_async";
    case LEVEL_V6:   return "V6 tensor cores";
    default:         return "BLAS";
  }
}

static inline LevelInfo get_level(int id)
{
  LevelInfo li = {id, level_base_name(id), nullptr, 0, level_compiled(id)};
  switch (id) {
    case LEVEL_V0: li.opts = V0_OPTS; li.nopts = 1; break;
    case LEVEL_V1: li.opts = V1_OPTS; li.nopts = (int)(sizeof(V1_OPTS) / sizeof(V1_OPTS[0])); break;
    case LEVEL_V2: li.opts = V2_OPTS; li.nopts = (int)(sizeof(V2_OPTS) / sizeof(V2_OPTS[0])); break;
    case LEVEL_V3: li.opts = V3_OPTS; li.nopts = (int)(sizeof(V3_OPTS) / sizeof(V3_OPTS[0])); break;
    case LEVEL_V4: li.opts = V4_OPTS; li.nopts = (int)(sizeof(V4_OPTS) / sizeof(V4_OPTS[0])); break;
    case LEVEL_V5: li.opts = V5_OPTS; li.nopts = (int)(sizeof(V5_OPTS) / sizeof(V5_OPTS[0])); break;
#ifdef ENABLE_V5
    case LEVEL_V6: li.opts = V6_OPTS; li.nopts = (int)(sizeof(V6_OPTS) / sizeof(V6_OPTS[0])); break;
#endif
    default: break;   // BLAS: no tile options
  }
  return li;
}

// Per-level correctness tolerances for -v (element check |x-y|<=atol+rtol|y|).
static inline void level_tolerance(int id, double &atol, double &rtol)
{
#if defined(DTYPE_FP64)
  atol = 1e-6; rtol = 1e-10;
#elif defined(DTYPE_FP16)
  atol = 1e-2; rtol = 5e-3;
#else
  atol = 1e-2; rtol = 5e-3;
#ifdef ENABLE_V5_TF32
  if (id == LEVEL_V6) rtol = 5e-2;           // TF32 rounds inputs to 10 bits
#endif
#endif
}

#endif // KERNELS_CUH
