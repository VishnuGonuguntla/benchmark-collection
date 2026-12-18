#include "levels.h"
#include "library.h"          // vendor rung registry
#include "kernel.h"           // blocked micro-kernel (V2..V6)

#include <stdlib.h>
#include <string.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define MIN(a, b) ((a) < (b) ? (a) : (b))

// Row band owned by rank r of a team of nt threads.
static void rank_rowband(size_t M, int r, int nt, size_t *r0, size_t *r1)
{
    *r0 = M * (size_t)r / (size_t)nt;
    *r1 = M * (size_t)(r + 1) / (size_t)nt;
}

// Which NUMA node owns rank r (grouped plan); 0 if no plan.
static int rank_node(const gemm_numa_ctx *nz, int r)
{
    if (nz && nz->plan && r < nz->plan->nthreads) return nz->plan->node[r];
    return 0;
}

// ---------------------------------------------------------------------------
// V0 — naive ijk, parallelized over C rows.  Deliberately the textbook
// loop: strided B-column reads, no blocking, no locality planning.
// ---------------------------------------------------------------------------
int rung_v0_naive(gemm_ctx *c, const gemm_tiles *t, const gemm_numa_ctx *nz)
{
    (void)t; (void)nz;
    const size_t M = c->M, N = c->N, K = c->K;
    const GEMM_T alpha = c->alpha, beta = c->beta;
    const GEMM_T *A = c->A, *B = c->B;
    GEMM_T *C = c->C;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (size_t i = 0; i < M; i++) {
        for (size_t j = 0; j < N; j++) {
            GEMM_T s = 0;
            for (size_t k = 0; k < K; k++)
                s += A[i * K + k] * B[k * N + j];
            C[i * N + j] = alpha * s + beta * C[i * N + j];
        }
    }
    return 0;
}

// ---------------------------------------------------------------------------
// V1 — pure loop-reordering lesson: ikj instead of ijk, so every inner
// update is a row-contiguous vector FMA (daxpy-like).  NO blocking: B is
// re-streamed once per row of A, so this rung collapses once B no longer
// fits in cache.  That failure is what V2's blocking fixes.
// ---------------------------------------------------------------------------
int rung_v1_block(gemm_ctx *c, const gemm_tiles *t, const gemm_numa_ctx *nz)
{
    (void)t; (void)nz;
    const size_t M = c->M, N = c->N, K = c->K;
    const GEMM_T alpha = c->alpha, beta = c->beta;
    const int scale_c = (beta != (GEMM_T)1.0);   // loop-invariant flag
    const GEMM_T *A = c->A, *B = c->B;
    GEMM_T *C = c->C;

#ifdef _OPENMP
    #pragma omp parallel
#endif
    {
        int rank = 0, nt = 1;
#ifdef _OPENMP
        rank = omp_get_thread_num(); nt = omp_get_num_threads();
#endif
        size_t r0, r1;
        rank_rowband(M, rank, nt, &r0, &r1);

        for (size_t i = r0; i < r1; i++) {
            GEMM_T *crow = C + i * N;
            const GEMM_T *arow = A + i * K;
            if (scale_c) {
#ifdef _OPENMP
                #pragma omp simd
#endif
                for (size_t j = 0; j < N; j++) crow[j] *= beta;
            }
            for (size_t k = 0; k < K; k++) {
                GEMM_T av = alpha * arow[k];
                if (av == 0) continue;
                const GEMM_T *brow = B + k * N;
#ifdef _OPENMP
                #pragma omp simd
#endif
                for (size_t j = 0; j < N; j++)
                    crow[j] += av * brow[j];
            }
        }
    }
    return 0;
}
// Smallest row band worth a thread: below this the fork/join + barrier cost of
// a big OpenMP team outweighs the compute (matters for N << threads * band).
#define MIN_BAND_ROWS 32

int gemm_active_threads(size_t M, int nt)
{
    size_t want = M / MIN_BAND_ROWS;
    if (want < 1) want = 1;
    return (int)MIN(want, (size_t)nt);
}

int rung_v2_micro(gemm_ctx *c, const gemm_tiles *t, const gemm_numa_ctx *nz)
{
    const size_t M = c->M, N = c->N, K = c->K;
    const GEMM_T alpha = c->alpha, beta = c->beta;
    const GEMM_T *A = c->A, *B = c->B;
    GEMM_T *C = c->C;

    int nmax = 1;
#ifdef _OPENMP
    nmax = omp_get_max_threads();
#endif
    const int nact = gemm_active_threads(M, nmax);
    // rank_rowband() below always divides M across exactly nact workers, so
    // shrinking the team to nact changes nothing about which rows get
    // computed or which physical core a given rank runs on (a smaller OMP
    // team reuses the same thread-0..nact-1 prefix of the pool that
    // numa_apply_plan() already pinned) -- it only removes the fork/join/
    // barrier cost of nmax-nact idle ranks, which otherwise dominates once
    // M is small relative to nmax.
#ifdef _OPENMP
    #pragma omp parallel num_threads(nact)
#endif
    {
        int rank = 0;
#ifdef _OPENMP
        rank = omp_get_thread_num();
#endif
        size_t r0, r1;
        rank_rowband(M, rank, nact, &r0, &r1);
        const GEMM_T *Bp = B;
        if (nz && nz->Brep[0]) Bp = nz->Brep[rank_node(nz, rank)];
        gemm_blocked(A, Bp, C, N, K, r0, r1, 0, N, alpha, beta, t);
    }
    return 0;
}

// V3: identical kernel; the RUNNER has restaged A/B/C with spread-placed
// first-touch and pinned the team (that is the optimization being shown).
int rung_v3_firsttouch(gemm_ctx *c, const gemm_tiles *t, const gemm_numa_ctx *nz)
{
    return rung_v2_micro(c, t, nz);
}

// V4: staged buffers + per-node B replicas; rank picks its node's copy.
int rung_v4_repl(gemm_ctx *c, const gemm_tiles *t, const gemm_numa_ctx *nz)
{
    return rung_v2_micro(c, t, nz);
}

// V5: V4 + a P x Q grid of row/column bands per node.  Row bands stay
// inside the node's staged slice (locality preserved); the extra column
// split gives sibling threads disjoint B panels that are re-used across
// the P row bands -> panel reuse in LLC.
int rung_v5_grid(gemm_ctx *c, const gemm_tiles *t, const gemm_numa_ctx *nz)
{
    const size_t M = c->M, N = c->N, K = c->K;
    const GEMM_T alpha = c->alpha, beta = c->beta;
    const GEMM_T *A = c->A, *B = c->B;
    GEMM_T *C = c->C;
    
    const numa_plan_t *pl = nz ? nz->plan : NULL;
    int nmax = 1;
#ifdef _OPENMP
    nmax = omp_get_max_threads();
#endif
    const int nact = gemm_active_threads(M, nmax);
    // The P x Q grid below is only valid when it divides a full team's
    // worth of work (its row/column math is keyed to pl->node_start_rank /
    // pl->node_rank_count, which were built for pl->nthreads == nmax
    // ranks). When there isn't a full team's worth of rows to hand out,
    // fall back to V4's cheap, already-team-shrunk path instead of paying
    // full-team fork/join for a handful of active ranks.
    if (!pl || nact < pl->nthreads) return rung_v4_repl(c, t, nz);

#ifdef _OPENMP
    #pragma omp parallel
#endif
    {
        int r = 0, nt = 1;
#ifdef _OPENMP
        r = omp_get_thread_num(); nt = omp_get_num_threads();
#endif
        int ni = rank_node(nz, r);
        int base = pl->node_start_rank[ni];
        int cnt  = pl->node_rank_count[ni];
        int slot = r - base;
        if (cnt <= 0 || slot < 0 || slot >= cnt) {
            size_t r0, r1;
            rank_rowband(M, r, nt, &r0, &r1);
            gemm_blocked(A, B, C, N, K, r0, r1, 0, N, alpha, beta, t);
        } else {
            /* grid: P row bands x Q column bands with P*Q = cnt */
            int P = (int)(sqrt((double)cnt) + 0.5);
            if (P < 1) P = 1;
            while (P > 1 && cnt % P) P--;
            int Q = cnt / P;
            int p = slot / Q, q = slot % Q;

            size_t nb0 = M * (size_t)base / (size_t)nt;
            size_t nb1 = M * (size_t)(base + cnt) / (size_t)nt;
            size_t rr0 = nb0 + (nb1 - nb0) * (size_t)p / (size_t)P;
            size_t rr1 = nb0 + (nb1 - nb0) * (size_t)(p + 1) / (size_t)P;
            size_t cc0 = N * (size_t)q / (size_t)Q;
            size_t cc1 = N * (size_t)(q + 1) / (size_t)Q;

            const GEMM_T *Bp = nz->Brep[0] ? nz->Brep[ni] : B;
            gemm_blocked(A, Bp, C, N, K, rr0, rr1, cc0, cc1, alpha, beta, t);
        }
    }
    return 0;
}

// ---------------------------------------------------------------------------
// V6 — one partition shared by compute and first-touch: each NUMA node owns a
// contiguous row band of C (proportional to its threads), and the node's
// threads split that band into a P x Q grid.
// ---------------------------------------------------------------------------
#define MIN_TILE_ELEMS (32 * 256)

int gemm_grid_threads(size_t M, size_t N, int nmax)
{
    size_t want = M * N / MIN_TILE_ELEMS;
    if (want < 1) want = 1;
    return (int)MIN(want, (size_t)nmax);
}

// i-th of n boundaries over [0, len), rounded down to a multiple of `unit`
// (counted in whole units, so the work stays balanced to within one unit).
static size_t split_at(size_t len, size_t i, size_t n, size_t unit)
{
    size_t units = (len + unit - 1) / unit;
    return MIN(units * i / n * unit, len);
}

void gemm_grid_tile(const numa_plan_t *pl, size_t M, size_t N, int rank,
                    gemm_tile *out)
{
    const int node = pl->node[rank];
    const int base = pl->node_start_rank[node];
    const int cnt  = pl->node_rank_count[node];
    const int slot = rank - base;
    const size_t nt = (size_t)pl->nthreads;

    const size_t nb0 = split_at(M, (size_t)base, nt, MRK);
    const size_t nb1 = split_at(M, (size_t)(base + cnt), nt, MRK);
    const size_t rows = nb1 - nb0;

    // P x Q = cnt with tiles as square as possible: minimizes the A and B
    // data each thread has to pack per FLOP
    int P = 1;
    double best = -1.0;
    for (int p = 1; p <= cnt; p++) {
        if (cnt % p) continue;
        double cost = (double)rows / p + (double)N / (cnt / p);
        if (best < 0 || cost < best) { best = cost; P = p; }
    }
    const int Q = cnt / P;
    const int p = slot / Q, q = slot % Q;

    out->r0 = nb0 + split_at(rows, (size_t)p, (size_t)P, MRK);
    out->r1 = nb0 + split_at(rows, (size_t)p + 1, (size_t)P, MRK);
    out->c0 = split_at(N, (size_t)q, (size_t)Q, NRK);
    out->c1 = split_at(N, (size_t)q + 1, (size_t)Q, NRK);
    out->node = node;
    out->slot = slot;
    out->cnt = cnt;
    out->q = q;
    out->Q = Q;
}

int rung_v6_numa2d(gemm_ctx *c, const gemm_tiles *t, const gemm_numa_ctx *nz)
{
    const numa_plan_t *pl = nz ? nz->plan : NULL;
    if (!pl) return rung_v2_micro(c, t, nz);

#ifdef _OPENMP
    #pragma omp parallel num_threads(pl->nthreads)
#endif
    {
        int rank = 0, nt = 1;
#ifdef _OPENMP
        rank = omp_get_thread_num(); nt = omp_get_num_threads();
#endif
        // the loop only matters if the runtime hands out a smaller team
        for (int r = rank; r < pl->nthreads; r += nt) {
            gemm_tile g;
            gemm_grid_tile(pl, c->M, c->N, r, &g);
            const GEMM_T *Bp = nz->Brep[g.node] ? nz->Brep[g.node] : c->B;
            gemm_blocked(c->A, Bp, c->C, c->N, c->K, g.r0, g.r1, g.c0, g.c1,
                         c->alpha, c->beta, t);
        }
    }
    return 0;
}

// ---------------------------------------------------------------------------
// One row per rung of the ladder.  The hand-written rungs come first; the
// vendor rungs are labelled from the library registry so that a new library
// appears in the table by adding a row there.
// ---------------------------------------------------------------------------
const level_desc LEVEL_TABLE[LVL_COUNT] = {
    { LVL_V0,  "V0 naive-omp ijk",           0, 0 },
    { LVL_V1,  "V1 ikj row locality",        0, 0 },
    { LVL_V2,  "V2 blocked micro-kernel",    1, 0 },
    { LVL_V3,  "V3 + NUMA first-touch",      1, 1 },
    { LVL_V4,  "V4 + B replication",         1, 1 },
    { LVL_V5,  "V5 + 2D tile grid",          1, 1 },
    { LVL_V6,  "V6 2D NUMA first-touch",     1, 1 },
    { LVL_BF16, "BF16 vdpbf16ps outer",      0, 0 },
    { LVL_MKL,      BLAS_NAME_MKL      " (" CBLAS_GEMM_SYM ")", 0, 0 },
    { LVL_AOCL,     BLAS_NAME_AOCL     " (" CBLAS_GEMM_SYM ")", 0, 0 },
    { LVL_OPENBLAS, BLAS_NAME_OPENBLAS " (" CBLAS_GEMM_SYM ")", 0, 0 },
};

// ---------------------------------------------------------------------------
int level_compiled(int id)
{
    if (id < 0 || id >= LVL_COUNT) return 0;
    if (!(LEVEL_MASK & LVL_BIT(id))) return 0;
    // vendor rungs additionally need their library to have been configured
    if (LVL_IS_LIB(id)) return blas_lib_compiled(LIB_FOR_LVL(id));
    return 1;
}

gemm_tiles tiles_default(void)
{
    return gemm_kernel_tiles();
}

int tiles_candidates(gemm_tiles *out, int max)
{
    /* percentages of the build's default (MC, NC, KC) tried by -T tune */
    static const int scale[][3] = {
        { 100, 100, 100 }, {  50, 100, 100 }, { 200, 100, 100 },
        { 100,  50, 100 }, { 100, 200, 100 }, { 100, 100,  50 },
        { 100, 100, 200 }, { 100, 100, 300 }, {  50,  50, 200 },
        {  25,  25, 100 },
    };
    const gemm_tiles base = tiles_default();
    int n = 0;
    for (size_t i = 0;
         i < sizeof(scale) / sizeof(scale[0]) && n < max; i++) {
        gemm_tiles t = base;
        t.MC = (int)MIN((long)base.MC * scale[i][0] / 100, 4096L);
        t.NC = (int)MIN((long)base.NC * scale[i][1] / 100, 4096L);
        t.KC = (int)MIN((long)base.KC * scale[i][2] / 100, 4096L);
        out[n++] = t;
    }
    return n;
}
