#include "mmms.cuh"
#include "mmvq.cuh"
#include "quantize.cuh"
#include "mmid.cuh"
#include "unary.cuh"
#include "cp-async.cuh"
#include "graph.cuh"

#include <array>
#include <atomic>
#include <map>
#include <set>
#include <mutex>
#include <vector>

// Batched MS_C x f32 matrix multiplication on tensor cores (mma.m16n8k16, f16 inputs, f32 sums).
//
// The MS_C blocks are decoded in registers straight into the A fragments of the mma, there is no f16 copy of the weights.
// The A and B values are the ones of the dequantize + cuBLAS path: w = f16(v*d) and f16(y).
//
// The products of an mma can be summed in any order of k, so each thread decodes runs of 16 consecutive weights,
// and y is stored in the matching order (mmms_convert_y): within each group of MMMS_BK = 64 k values,
// k value p = 16*t + 4*s + 2*h + e goes to position 16*s + 2*t + 8*h + e,
// the position from which mma step s reads it in the fragment half h of the threads with lane % 4 == t.

#define MMMS_BK   64 // k values per pipeline stage
#define MMMS_SROW (MMMS_BK + 8) // f16 values per smem row of the y tile, the padding avoids bank conflicts of ldmatrix

// Turing has no cp.async: the y tiles are copied synchronously, the barrier of each chunk makes them visible
static __device__ __forceinline__ void mmms_cp_async_commit() {
#ifdef CP_ASYNC_AVAILABLE
    asm volatile("cp.async.commit_group;");
#endif // CP_ASYNC_AVAILABLE
}

template <int n>
static __device__ __forceinline__ void mmms_cp_async_wait() {
#ifdef CP_ASYNC_AVAILABLE
    asm volatile("cp.async.wait_group %0;" : : "n"(n));
#endif // CP_ASYNC_AVAILABLE
}

// async: cp.async (if available); the synchronous copy is faster for the narrow n tiles of small batches
template <bool async>
static __device__ __forceinline__ void mmms_copy_16(const unsigned int dst, const void * src) {
#ifdef CP_ASYNC_AVAILABLE
    if constexpr (async) {
        cp_async_cg_16<0>(dst, src);
        return;
    }
#endif // CP_ASYNC_AVAILABLE
    const uint4 v = *(const uint4 *) src;
    asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" : : "r"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

// D (+)= A*B for one m16n8k16 tile with f16 sums (first: D = A*B), on Turing as two m16n8k8
template <bool first>
static __device__ __forceinline__ void mmms_mma_f16(uint32_t & d0, uint32_t & d1,
        const uint32_t a0, const uint32_t a1, const uint32_t a2, const uint32_t a3, const uint32_t b0, const uint32_t b1) {
#if defined(AMPERE_MMA_AVAILABLE)
    if constexpr (first) {
        asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %8};"
            : "=r"(d0), "=r"(d1) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
    } else {
        asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};"
            : "+r"(d0), "+r"(d1) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
#elif defined(TURING_MMA_AVAILABLE)
    if constexpr (first) {
        asm("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3}, {%4}, {%5, %5};"
            : "=r"(d0), "=r"(d1) : "r"(a0), "r"(a1), "r"(b0), "r"(0));
    } else {
        asm("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3}, {%4}, {%0, %1};"
            : "+r"(d0), "+r"(d1) : "r"(a0), "r"(a1), "r"(b0));
    }
    asm("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3}, {%4}, {%0, %1};"
        : "+r"(d0), "+r"(d1) : "r"(a2), "r"(a3), "r"(b1));
#else
    GGML_UNUSED_VARS(d0, d1, a0, a1, a2, a3, b0, b1);
    NO_DEVICE_CODE;
#endif // defined(AMPERE_MMA_AVAILABLE)
}

// D += A*B for one m16n8k16 tile with f32 sums, on Turing as two m16n8k8
static __device__ __forceinline__ void mmms_mma_f32(float (&d)[4],
        const uint32_t a0, const uint32_t a1, const uint32_t a2, const uint32_t a3, const uint32_t b0, const uint32_t b1) {
#if defined(AMPERE_MMA_AVAILABLE)
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#elif defined(TURING_MMA_AVAILABLE)
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(b0));
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a2), "r"(a3), "r"(b1));
#else
    GGML_UNUSED_VARS(d, a0, a1, a2, a3, b0, b1);
    NO_DEVICE_CODE;
#endif // defined(AMPERE_MMA_AVAILABLE)
}

// y as f16 in the k order above: [ne12*ne13][ne11_pad][ne10], the columns ne11..ne11_pad-1 are zero.
// Each column is scaled by a power of two so that its largest magnitude is in [32, 64): the f16 values and the f16 sums
// of the mma do not overflow, and the scale is exact (inv_scale undoes it on the output).
// One block per column; a thread writes 16 bytes of y, the words 4*q .. 4*q+3 (q = 2*s + h) of a group of MMMS_BK
// k values: word t holds the k values 16*t + 4*s + 2*h + e (e = 0, 1).
#define MMMS_CONVERT_NT 256
template <bool aligned>
static __global__ void __launch_bounds__(MMMS_CONVERT_NT)
mmms_convert_y(
        const float * __restrict__ x, uint4 * __restrict__ y, float * __restrict__ inv_scale,
        const int ne10, const int ne11, const int ne11_pad, const int ne12,
        const int64_t s11, const int64_t s12, const int64_t s13) {
    const int64_t col = blockIdx.x;
    const int     i11 = col % ne11_pad;
    const int     i12 = (col / ne11_pad) % ne12;
    const int64_t i13 = (col / ne11_pad) / ne12;
    const int     tid = threadIdx.x;

    uint4 * yc = y + col*(ne10/8);
    if (i11 >= ne11) {
        for (int iq = tid; iq < ne10/8; iq += MMMS_CONVERT_NT) {
            yc[iq] = make_uint4(0, 0, 0, 0);
        }
        if (tid == 0) {
            inv_scale[col] = 1.0f;
        }
        return;
    }

    const float * xc = x + i13*s13 + i12*s12 + i11*s11;

    float amax = 0.0f;
    for (int i = 2*tid; i < ne10; i += 2*MMMS_CONVERT_NT) {
        const float2 v = aligned ? *(const float2 *) (xc + i) : make_float2(xc[i], xc[i + 1]);
        amax = fmaxf(amax, fmaxf(fabsf(v.x), fabsf(v.y)));
    }
    amax = warp_reduce_max(amax);
    __shared__ float amax_warp[MMMS_CONVERT_NT/WARP_SIZE];
    if (tid % WARP_SIZE == 0) {
        amax_warp[tid / WARP_SIZE] = amax;
    }
    __syncthreads();
    amax = 0.0f;
#pragma unroll
    for (int w = 0; w < MMMS_CONVERT_NT/WARP_SIZE; ++w) {
        amax = fmaxf(amax, amax_warp[w]);
    }

    // amax = m*2^e with m in [0.5, 1): scale by 2^(6 - e), not for 0, inf or nan
    int e = 0;
    if (amax > 0.0f && isfinite(amax)) {
        frexpf(amax, &e);
        e = min(max(6 - e, -100), 100);
    } else {
        e = 0;
    }
    const float scale = ldexpf(1.0f, e/2)*ldexpf(1.0f, e - e/2); // 2^e also beyond the float exponent range of one ldexpf
    if (tid == 0) {
        inv_scale[col] = 1.0f/scale;
    }

    for (int iq = tid; iq < ne10/8; iq += MMMS_CONVERT_NT) {
        const int q = iq % (MMMS_BK/8);
        const float * xq = xc + (iq / (MMMS_BK/8))*MMMS_BK + 4*(q/2) + 2*(q%2);
        uint32_t w[4];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const float2 v = aligned ? *(const float2 *) (xq + 16*t) : make_float2(xq[16*t], xq[16*t + 1]);
            const half2 h = __floats2half2_rn(v.x*scale, v.y*scale);
            w[t] = *(const uint32_t *) &h;
        }
        yc[iq] = make_uint4(w[0], w[1], w[2], w[3]);
    }
}

// mmms_convert_y reading the column once: block (col) keeps it in registers, r iq groups of 8 values per thread
#define MMMS_CONVERT1_NT 512
template <bool aligned, int r>
static __global__ void __launch_bounds__(MMMS_CONVERT1_NT)
mmms_convert_y1(
        const float * __restrict__ x, uint4 * __restrict__ y, float * __restrict__ inv_scale,
        const int ne10, const int ne11, const int ne11_pad, const int ne12,
        const int64_t s11, const int64_t s12, const int64_t s13) {
    const int64_t col = blockIdx.x;
    const int     i11 = col % ne11_pad;
    const int     i12 = (col / ne11_pad) % ne12;
    const int64_t i13 = (col / ne11_pad) / ne12;
    const int     tid = threadIdx.x;
    const int     niq = ne10/8;

    uint4 * yc = y + col*niq;
    if (i11 >= ne11) {
        for (int iq = tid; iq < niq; iq += MMMS_CONVERT1_NT) {
            yc[iq] = make_uint4(0, 0, 0, 0);
        }
        if (tid == 0) {
            inv_scale[col] = 1.0f;
        }
        return;
    }

    const float * xc = x + i13*s13 + i12*s12 + i11*s11;

    float2 v[r][4];
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < r; ++j) {
        const int iq = tid + j*MMMS_CONVERT1_NT;
        if (iq < niq) {
            const int q = iq % (MMMS_BK/8);
            const float * xq = xc + (iq / (MMMS_BK/8))*MMMS_BK + 4*(q/2) + 2*(q%2);
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                v[j][t] = aligned ? *(const float2 *) (xq + 16*t) : make_float2(xq[16*t], xq[16*t + 1]);
                amax = fmaxf(amax, fmaxf(fabsf(v[j][t].x), fabsf(v[j][t].y)));
            }
        }
    }
    amax = warp_reduce_max(amax);
    __shared__ float amax_warp[MMMS_CONVERT1_NT/WARP_SIZE];
    if (tid % WARP_SIZE == 0) {
        amax_warp[tid / WARP_SIZE] = amax;
    }
    __syncthreads();
    amax = 0.0f;
#pragma unroll
    for (int w = 0; w < MMMS_CONVERT1_NT/WARP_SIZE; ++w) {
        amax = fmaxf(amax, amax_warp[w]);
    }

    int e = 0;
    if (amax > 0.0f && isfinite(amax)) {
        frexpf(amax, &e);
        e = min(max(6 - e, -100), 100);
    } else {
        e = 0;
    }
    const float scale = ldexpf(1.0f, e/2)*ldexpf(1.0f, e - e/2);
    if (tid == 0) {
        inv_scale[col] = 1.0f/scale;
    }

#pragma unroll
    for (int j = 0; j < r; ++j) {
        const int iq = tid + j*MMMS_CONVERT1_NT;
        if (iq < niq) {
            uint32_t w[4];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const half2 h = __floats2half2_rn(v[j][t].x*scale, v[j][t].y*scale);
                w[t] = *(const uint32_t *) &h;
            }
            yc[iq] = make_uint4(w[0], w[1], w[2], w[3]);
        }
    }
}

// state bits [pos, pos + 14) of the MSB-first words wn
template <int pos, int nw>
static __device__ __forceinline__ uint32_t mmms_state(const uint32_t (&wn)[nw]) {
    constexpr int i  = pos / 32;
    constexpr int sh = pos % 32;
    if constexpr (sh + GGML_MS_L <= 32) {
        return (wn[i] << sh) >> (32 - GGML_MS_L);
    } else {
        static_assert(i + 1 < nw, "state outside of the loaded words");
        return __funnelshift_l(wn[i + 1], wn[i], sh) >> (32 - GGML_MS_L);
    }
}

// f16 bits of 1536 + v for state s: 0x6600 + v is in [0x6400, 0x6800), where the f16 spacing is 1
static __device__ __forceinline__ uint32_t mmms_value_f16(const uint32_t s) {
    const uint32_t x = GGML_MS_C_A*s + GGML_MS_C_B;
#if !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A
    return __dp4a(x, 0x01010101u, 0x6600u - 510u);
#else
    // no unsigned __dp4a (HIP defines __CUDA_ARCH__ but has no __dp4a; older NVIDIA archs): the same sum in plain integer ops
    return (x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + (x >> 24) + 0x6600u - 510u;
#endif // !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A
}

// words per block: the stream [s0][qs] is 32 + 512*k bits, the word i >= 1 is the big endian word i of the block
template <int k>
struct mmms_block {
    static constexpr int bs   = 4 + 64*k;               // bytes
    static constexpr int nwn  = (15*k + 13)/32 + 1;     // words holding the 16 states of a thread
    static constexpr int nwl  = nwn + 1;                // loaded words (the run can start anywhere in a word)
    static constexpr int wmax = 16*k;                   // last word of the stream
};

// the raw words of the 16 states that thread t decodes in chunk c (of 8) of block ib of a row
template <int k>
static __device__ __forceinline__ void mmms_load_words(
        const char * __restrict__ xr, const int ib, const int c, const int t, uint32_t (&w)[mmms_block<k>::nwl]) {
    using bl = mmms_block<k>;
    const int b0 = 32 - GGML_MS_L + k*(c*MMMS_BK + 16*t);
    const uint32_t * wp = (const uint32_t *) (xr + (int64_t) ib*bl::bs);
#pragma unroll
    for (int i = 0; i < bl::nwl; ++i) {
        w[i] = wp[min(b0/32 + i, bl::wmax)];
    }
}

// the code bits of the run of 16 states of thread t in chunk c, MSB first from the first state
template <int k>
static __device__ __forceinline__ void mmms_prep(
        const uint32_t (&w)[mmms_block<k>::nwl], const int c, const int t, uint32_t (&wn)[mmms_block<k>::nwn]) {
    using bl = mmms_block<k>;
    const int b0 = 32 - GGML_MS_L + k*(c*MMMS_BK + 16*t);

    uint32_t wb[bl::nwl];
    wb[0] = b0 < 32 ? w[0] >> 16 : __byte_perm(w[0], 0, 0x0123); // word 0 holds d (low) and s0 (high)
#pragma unroll
    for (int i = 1; i < bl::nwl; ++i) {
        wb[i] = __byte_perm(w[i], 0, 0x0123);
    }
#pragma unroll
    for (int i = 0; i < bl::nwn; ++i) {
        wn[i] = __funnelshift_l(wb[i + 1], wb[i], b0 % 32);
    }
}

// the weights f16(v*d) of states 4*s .. 4*s+3 of the run: f0 = states 4s, 4s+1, f1 = states 4s+2, 4s+3
template <int k, int s>
static __device__ __forceinline__ void mmms_decode_step(
        const uint32_t (&wn)[mmms_block<k>::nwn], const half2 d2, uint32_t & f0, uint32_t & f1) {
    using bl = mmms_block<k>;
    const uint32_t h0 = mmms_value_f16(mmms_state<k*(4*s + 0), bl::nwn>(wn));
    const uint32_t h1 = mmms_value_f16(mmms_state<k*(4*s + 1), bl::nwn>(wn));
    const uint32_t h2 = mmms_value_f16(mmms_state<k*(4*s + 2), bl::nwn>(wn));
    const uint32_t h3 = mmms_value_f16(mmms_state<k*(4*s + 3), bl::nwn>(wn));
    const half2 off = make_half2(1536.0f, 1536.0f);
    const uint32_t p0 = __byte_perm(h0, h1, 0x5410);
    const uint32_t p1 = __byte_perm(h2, h3, 0x5410);
    const half2 w0 = __hmul2(__hsub2(*(const half2 *) &p0, off), d2);
    const half2 w1 = __hmul2(__hsub2(*(const half2 *) &p1, off), d2);
    f0 = *(const uint32_t *) &w0;
    f1 = *(const uint32_t *) &w1;
}

static __device__ __forceinline__ half2 mmms_load_d(const char * __restrict__ xr, const int ib, const int bs) {
    const uint32_t w0 = *(const uint32_t *) (xr + (int64_t) ib*bs);
    const uint32_t d2 = __byte_perm(w0, 0, 0x1010);
    return *(const half2 *) &d2;
}


// Tile: 16*nwarps rows of src0 x bn columns of src1, warp tile: 16 rows x bn columns.
// Pipeline per chunk of MMMS_BK k values: the y tiles are loaded with cp.async MMMS_NSTAGES - 1 chunks ahead,
// the code words one chunk ahead, the weights of each k16 step are decoded right before its mma.
// Stream-k: the (tile, chunk) iterations are split evenly over the blocks of the grid. A tile done by one block is written
// to dst, the parts of a split tile go to a buffer (slot 0: first tile of the block, slot 1: last tile of the block)
// and mul_mat_ms_c_fixup adds them in block order.
#define MMMS_NSTAGES 3
#define MMMS_SK_MIN_CHUNKS 8 // stream-k: fewest chunks per block
#ifndef MMMS_ID_PF2
#define MMMS_ID_PF2 1 // ids: the code words two chunks ahead (compile-time switch)
#endif
#ifndef MMMS_DENSE_PF2
#define MMMS_DENSE_PF2 0 // dense: the code words two chunks ahead too (GB10: no gain measured, 16 warps would spill)
#endif

template <int i, int n, typename F>
static __device__ __forceinline__ void static_for(F && f) {
    if constexpr (i < n) {
        f(std::integral_constant<int, i>{});
        static_for<i + 1, n>(f);
    }
}

template <int bn>
static constexpr size_t mmms_nbytes_shared() {
    return MMMS_NSTAGES*bn*MMMS_SROW*sizeof(half);
}

struct mmms_args {
    const char * x; const half2 * y; const float * inv_scale; float * dst; float * part;
    const char * x_up; int glu_op; float glu_limit; // gate/up fusion: x is the gate, x_up the up weights
    int64_t s01_up; int64_t s02_up; int64_t s03_up;
    int ne00; int ne01; int64_t s01; int64_t s02; int64_t s03;
    int ne1; int ne11_pad; int ne12; int ne13; int r2; int r3;
    int64_t s1; int64_t s2; int64_t s3;
    int ntiles_m; int ntiles_n; int ntiles; int nblocks;
    // MUL_MAT_ID: the column tiles of the experts (ntiles_n of them), the sorted (token, slot) pairs, y in src1 column order
    const ggml_cuda_mm_id_tile_spec * tile_spec; const int32_t * ids_dst; int n_used; int ne11_src;
    // INT8 path: the scale of each weight row at [r], its reciprocal at [w_nrows + r] (mmms_i8_weight_scales); w_scale_up: of x_up
    const float * w_scale; int64_t w_nrows; const float * w_scale_up;
};

// first iteration of block b
static __device__ __forceinline__ int64_t mmms_it_begin(const int b, const int64_t total, const int nblocks) {
    return b*total/nblocks;
}

// the dst element of value l of n tile j of the thread (row, column within the tile)
static __device__ __forceinline__ int mmms_out_row(const int warp, const int lane, const int l) {
    return 16*warp + lane/4 + 8*(l/2);
}
static __device__ __forceinline__ int mmms_out_col(const int lane, const int j, const int l) {
    return 8*j + 2*(lane%4) + l%2;
}

// glu: warps 0 .. nwarps/2 - 1 compute rows of the gate (a.x), the others the same rows of the up weights (a.x_up),
// the tile is written as glu(gate, up); one block per tile (no stream-k), bm = 8*nwarps output rows
// ids (MUL_MAT_ID): column tile tn is a.tile_spec[tn], up to bn sorted (token, slot) pairs of one expert; y holds the src1
// columns in their own order, each pair reads its src1 column and writes its dst column; one block per tile (no stream-k)
template <int k, int nwarps, int bn, bool acc_f16, bool glu, bool ids, bool tc>
static __device__ __forceinline__ void mul_mat_ms_c_body(
        const mmms_args & a, const char * __restrict__ xw, const int64_t s01, const int64_t s02, const int64_t s03) {
#if defined(TURING_MMA_AVAILABLE)
    using bl = mmms_block<k>;
    constexpr int bm      = glu ? 8*nwarps : 16*nwarps;
    constexpr int nthr    = nwarps*WARP_SIZE;
    constexpr int ntn     = bn/8;                  // n tiles of the mma
    constexpr int npieces = bn*MMMS_BK*2/16;       // 16 byte pieces of a y stage
    constexpr int cpb     = QK_MS/MMMS_BK;         // chunks per block
    constexpr int sbytes  = bn*MMMS_SROW*sizeof(half);
    static_assert(ntn % 2 == 0 && npieces % nthr == 0, "bad tile");

    extern __shared__ half2 tile_y[];
    const unsigned int ty0 = (unsigned int) __cvta_generic_to_shared(tile_y);

    // ids: the y column and the (token, slot) pair of each column of the tile, after the y stages
    [[maybe_unused]] int * ids_ycol = (int *) ((char *) tile_y + MMMS_NSTAGES*sbytes);
    [[maybe_unused]] int * ids_pair = ids_ycol + bn;

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp*WARP_SIZE + lane;
    const int g    = lane / 4;
    const int t    = lane % 4;

    const int     nchunks = a.ne00/MMMS_BK;
    const int64_t total   = (int64_t) a.ntiles*nchunks;
    const int64_t it_end  = mmms_it_begin(blockIdx.x + 1, total, a.nblocks);
    int64_t it  = mmms_it_begin(blockIdx.x, total, a.nblocks);
    int     seg = 0;

    while (it < it_end) {
        // tiles in the order (batch, row tile, column tile): blocks running at the same time share rows of src0
        const int tile = it / nchunks;
        const int kc0  = it % nchunks;
        const int kc1  = min((int64_t) nchunks, kc0 + (it_end - it));
        // ids: the row tiles of a column tile are neighbours (they read the same y columns)
        const int tn   = ids ? tile / a.ntiles_m : tile % a.ntiles_n;
        const int tm   = ids ? tile % a.ntiles_m : (tile / a.ntiles_n) % a.ntiles_m;
        const int iz   = ids ? 0 : tile / (a.ntiles_n*a.ntiles_m);
        const int i12  = iz % a.ne12;
        const int i13  = iz / a.ne12;

        const int col0 = ids ? 0 : tn*bn;
        const int wr   = glu ? warp % (nwarps/2) : warp; // warp row
        const int row0 = tm*bm + 16*wr;

        const char * x0 = xw + (i13/a.r3)*s03 + (i12/a.r2)*s02;
        [[maybe_unused]] int ncols = 0; // ids: pairs in the tile
        if constexpr (ids) {
            const ggml_cuda_mm_id_tile_spec ts = a.tile_spec[tn];
            if (ts.col_low == ts.col_high) {
                return; // one tile per block
            }
            ncols = ts.col_high - ts.col_low;
            for (int j = tid; j < bn; j += nthr) {
                const int pair = a.ids_dst[ts.col_low + min(j, ncols - 1)];
                const int iex  = pair % a.n_used;
                ids_ycol[j] = (pair / a.n_used)*a.ne11_src + iex % a.ne11_src;
                ids_pair[j] = pair;
            }
            __syncthreads();
            x0 = xw + (int64_t) (glu && warp >= nwarps/2 ? ts.padding : ts.expert)*s02; // glu: padding = the up expert
        }
        const char * xa = x0 + min(row0 + g + 0, a.ne01 - 1)*s01;
        const char * xb = x0 + min(row0 + g + 8, a.ne01 - 1)*s01;

        const half2 * yz = a.y + ((int64_t) iz*a.ne11_pad + col0)*(a.ne00/2);

        // ids: the columns of the n tile pairs that hold pairs (the y loads and mma of the others are skipped)
        [[maybe_unused]] const int ncols_act = ids ? (ncols + 15)/16*16 : bn;
        auto load_y = [&](const int kc) {
            const unsigned int dst_tile = ty0 + (kc % MMMS_NSTAGES)*sbytes;
#pragma unroll
            for (int i = 0; i < npieces/nthr; ++i) {
                const int p    = i*nthr + tid;
                const int col  = p / 8;
                const int part = p % 8;
                if (ids && col >= ncols_act) {
                    continue;
                }
                const half2 * yc = ids ? a.y + (int64_t) ids_ycol[col]*(a.ne00/2) : yz + (int64_t) col*(a.ne00/2);
                mmms_copy_16<(bn >= 64)>(dst_tile + (col*MMMS_SROW + 8*part)*sizeof(half), yc + kc*(MMMS_BK/2) + 4*part);
            }
        };

        // the words of the next chunk; ids (memory bound, few columns per weight): also those of the chunk after it
        constexpr bool pf2 = (ids && tc && MMMS_ID_PF2) || (!glu && MMMS_DENSE_PF2 && nwarps <= 8);
        uint32_t wa[bl::nwl];
        uint32_t wb[bl::nwl];
        half2 da;
        half2 db;
        [[maybe_unused]] uint32_t wa2[bl::nwl];
        [[maybe_unused]] uint32_t wb2[bl::nwl];
        [[maybe_unused]] half2 da2;
        [[maybe_unused]] half2 db2;
        auto load_words = [&](const int kc) {
            const int ib = kc / cpb;
            const int c  = kc % cpb;
            mmms_load_words<k>(xa, ib, c, t, wa);
            mmms_load_words<k>(xb, ib, c, t, wb);
            da = mmms_load_d(xa, ib, bl::bs);
            db = mmms_load_d(xb, ib, bl::bs);
        };
        [[maybe_unused]] auto load_words2 = [&](const int kc) {
            const int ib = kc / cpb;
            const int c  = kc % cpb;
            mmms_load_words<k>(xa, ib, c, t, wa2);
            mmms_load_words<k>(xb, ib, c, t, wb2);
            da2 = mmms_load_d(xa, ib, bl::bs);
            db2 = mmms_load_d(xb, ib, bl::bs);
        };

        float acc[ntn][4];
#pragma unroll
        for (int j = 0; j < ntn; ++j) {
            acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
        }

        load_y(kc0);
        mmms_cp_async_commit();
        if (kc0 + 1 < kc1) {
            load_y(kc0 + 1);
        }
        mmms_cp_async_commit();
        load_words(kc0);
        if constexpr (pf2) {
            load_words2(min(kc0 + 1, kc1 - 1));
        }

        for (int kc = kc0; kc < kc1; ++kc) {
            mmms_cp_async_wait<1>();
            __syncthreads(); // y of chunk kc is in smem, all warps are done with the stage of chunk kc - 1
            if (kc + 2 < kc1) {
                load_y(kc + 2);
            }
            mmms_cp_async_commit();

            // code bits of this chunk, then the words of the next chunk (after the last chunk: the last words again)
            uint32_t wna[bl::nwn];
            uint32_t wnb[bl::nwn];
            mmms_prep<k>(wa, kc % cpb, t, wna);
            mmms_prep<k>(wb, kc % cpb, t, wnb);
            const half2 dca = da;
            const half2 dcb = db;
            if constexpr (pf2) {
#pragma unroll
                for (int i = 0; i < bl::nwl; ++i) {
                    wa[i] = wa2[i];
                    wb[i] = wb2[i];
                }
                da = da2;
                db = db2;
                load_words2(min(kc + 2, kc1 - 1));
            } else {
                load_words(min(kc + 1, kc1 - 1));
            }

            const unsigned int ty = ty0 + (kc % MMMS_NSTAGES)*sbytes;

            [[maybe_unused]] uint32_t hacc[ntn][2];

            // 16 warps: the weights of step s + 1 are decoded before the mma of step s are issued
            constexpr bool pipe = nwarps == 16;
            [[maybe_unused]] uint32_t an[4];
            if constexpr (pipe) {
                mmms_decode_step<k, 0>(wna, dca, an[0], an[2]);
                mmms_decode_step<k, 0>(wnb, dcb, an[1], an[3]);
            }
            static_for<0, MMMS_BK/16>([&](auto s_) {
                constexpr int s = decltype(s_)::value;
                uint32_t a0, a1, a2, a3;
                if constexpr (pipe) {
                    a0 = an[0];
                    a1 = an[1];
                    a2 = an[2];
                    a3 = an[3];
                    if constexpr (s + 1 < MMMS_BK/16) {
                        mmms_decode_step<k, s + 1>(wna, dca, an[0], an[2]);
                        mmms_decode_step<k, s + 1>(wnb, dcb, an[1], an[3]);
                    }
                } else {
                    mmms_decode_step<k, s>(wna, dca, a0, a2);
                    mmms_decode_step<k, s>(wnb, dcb, a1, a3);
                }

#pragma unroll
                for (int j = 0; j < ntn; j += 2) {
                    if (ids && 8*j >= ncols_act) {
                        break;
                    }
                    // matrices: (tile j, k 0..7), (tile j, k 8..15), (tile j+1, k 0..7), (tile j+1, k 8..15) of step s
                    const int mi = lane / 8;
                    const int n  = 8*(j + mi/2) + lane % 8;
                    const unsigned int addr = ty + (n*MMMS_SROW + 16*s + 8*(mi % 2))*sizeof(half);
                    uint32_t b[4];
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                        : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(addr));
#pragma unroll
                    for (int jj = 0; jj < 2; ++jj) {
                        if constexpr (acc_f16) {
                            mmms_mma_f16<s == 0>(hacc[j + jj][0], hacc[j + jj][1], a0, a1, a2, a3, b[2*jj + 0], b[2*jj + 1]);
                        } else {
                            mmms_mma_f32(acc[j + jj], a0, a1, a2, a3, b[2*jj + 0], b[2*jj + 1]);
                        }
                    }
                }
            });

            if constexpr (acc_f16) {
#pragma unroll
                for (int j = 0; j < ntn; ++j) {
                    const float2 lo = __half22float2(*(const half2 *) &hacc[j][0]);
                    const float2 hi = __half22float2(*(const half2 *) &hacc[j][1]);
                    acc[j][0] += lo.x;
                    acc[j][1] += lo.y;
                    acc[j][2] += hi.x;
                    acc[j][3] += hi.y;
                }
            }
        }

        if constexpr (glu) {
            // the gate warps pass their sums through smem (the y stages, all warps are done with them), the up warps write
            [[maybe_unused]] float * dz = a.dst + i13*a.s3 + i12*a.s2;
            float * xs = (float *) tile_y;
            constexpr int nh = ntn/2; // n tiles per exchange
            static_assert((nwarps/2)*nh*4*WARP_SIZE*sizeof(float) <= MMMS_NSTAGES*sbytes, "glu exchange does not fit");
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                __syncthreads();
                if (warp < nwarps/2) {
#pragma unroll
                    for (int jj = 0; jj < nh; ++jj) {
#pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            xs[((wr*nh + jj)*4 + l)*WARP_SIZE + lane] = acc[h*nh + jj][l];
                        }
                    }
                }
                __syncthreads();
                if (warp >= nwarps/2) {
#pragma unroll
                    for (int jj = 0; jj < nh; ++jj) {
#pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            const int m = tm*bm + mmms_out_row(wr, lane, l);
                            const int n = col0 + mmms_out_col(lane, h*nh + jj, l);
                            if constexpr (ids) {
                                if (m < a.ne01 && n < ncols) {
                                    const int   pair = ids_pair[n];
                                    const float is   = a.inv_scale[ids_ycol[n]];
                                    const float gv   = xs[((wr*nh + jj)*4 + l)*WARP_SIZE + lane]*is;
                                    a.dst[(int64_t) (pair / a.n_used)*a.s2 + (pair % a.n_used)*a.s1 + m] =
                                        ggml_cuda_op_glu_single((ggml_glu_op) a.glu_op, gv, acc[h*nh + jj][l]*is, a.glu_limit);
                                }
                            } else if (m < a.ne01 && n < a.ne1) {
                                const float is = a.inv_scale[(int64_t) iz*a.ne11_pad + n];
                                const float gv = xs[((wr*nh + jj)*4 + l)*WARP_SIZE + lane]*is;
                                dz[n*a.s1 + m] = ggml_cuda_op_glu_single((ggml_glu_op) a.glu_op, gv, acc[h*nh + jj][l]*is, a.glu_limit);
                            }
                        }
                    }
                }
            }
        } else if (ids) {
#pragma unroll
            for (int j = 0; j < ntn; ++j) {
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const int m = tm*bm + mmms_out_row(warp, lane, l);
                    const int n = mmms_out_col(lane, j, l);
                    if (m < a.ne01 && n < ncols) {
                        const int pair = ids_pair[n];
                        a.dst[(pair / a.n_used)*a.s2 + (pair % a.n_used)*a.s1 + m] = acc[j][l]*a.inv_scale[ids_ycol[n]];
                    }
                }
            }
        } else if (kc0 == 0 && kc1 == nchunks) {
            float * dz = a.dst + i13*a.s3 + i12*a.s2;
#pragma unroll
            for (int j = 0; j < ntn; ++j) {
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const int m = tm*bm + mmms_out_row(warp, lane, l);
                    const int n = col0 + mmms_out_col(lane, j, l);
                    if (m < a.ne01 && n < a.ne1) {
                        dz[n*a.s1 + m] = acc[j][l]*a.inv_scale[(int64_t) iz*a.ne11_pad + n];
                    }
                }
            }
        } else {
            // part of a tile, in the order of the thread values (coalesced)
            float * p = a.part + ((int64_t) 2*blockIdx.x + (seg == 0 ? 0 : 1))*bm*bn;
#pragma unroll
            for (int j = 0; j < ntn; ++j) {
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    p[((warp*ntn + j)*4 + l)*WARP_SIZE + lane] = acc[j][l];
                }
            }
        }

        it += kc1 - kc0;
        seg++;
        __syncthreads(); // the next tile reuses the y stages
    }
#else
    GGML_UNUSED_VARS(a, xw, s01, s02, s03);
    NO_DEVICE_CODE;
#endif // defined(TURING_MMA_AVAILABLE)
}

// k_up: the type of the up weights with glu (the gate and up warps run the body of their own type, the barriers match)
// tc (ids): the constants tuned on the GB10 (code words two chunks ahead, 2-4 blocks per SM), else those of ms-frac-widths
template <int k, int k_up, int nwarps, int bn, bool acc_f16, bool glu, bool ids, bool tc>
static __device__ __forceinline__ void mul_mat_ms_c_kernel_body(const mmms_args & a) {
    if constexpr (glu && k != k_up) {
        if (threadIdx.y >= nwarps/2) {
            mul_mat_ms_c_body<k_up, nwarps, bn, acc_f16, glu, ids, tc>(a, a.x_up, a.s01_up, a.s02_up, a.s03_up);
        } else {
            mul_mat_ms_c_body<k,    nwarps, bn, acc_f16, glu, ids, tc>(a, a.x,    a.s01,    a.s02,    a.s03);
        }
    } else if constexpr (glu) {
        const bool up = threadIdx.y >= nwarps/2;
        mul_mat_ms_c_body<k, nwarps, bn, acc_f16, glu, ids, tc>(a, up ? a.x_up : a.x, up ? a.s01_up : a.s01, up ? a.s02_up : a.s02, up ? a.s03_up : a.s03);
    } else {
        mul_mat_ms_c_body<k, nwarps, bn, acc_f16, glu, ids, tc>(a, a.x, a.s01, a.s02, a.s03);
    }
}

// the launch bounds of ms-frac-widths (no block minimum: an explicit minimum of 1 lets ptxas take up to 255 registers)
template <int k, int k_up, int nwarps, int bn, bool acc_f16, bool glu = false, bool ids = false, bool tc = true>
static __global__ void __launch_bounds__(nwarps*WARP_SIZE)
mul_mat_ms_c(const mmms_args a) {
    mul_mat_ms_c_kernel_body<k, k_up, nwarps, bn, acc_f16, glu, ids, tc>(a);
}

// the tuned MUL_MAT_ID kernels (cc 12.1): 2 (8 warps) or 4 (4 warps) blocks per SM
template <int k, int k_up, int nwarps, int bn, bool acc_f16, bool glu, bool ids, bool tc>
static __global__ void __launch_bounds__(nwarps*WARP_SIZE, nwarps <= 4 ? 4 : 2)
mul_mat_ms_c_tuned(const mmms_args a) {
    mul_mat_ms_c_kernel_body<k, k_up, nwarps, bn, acc_f16, glu, ids, tc>(a);
}

// sums the parts of the tiles that more than one block worked on, in block order
template <int nwarps, int bn>
static __global__ void __launch_bounds__(nwarps*WARP_SIZE)
mul_mat_ms_c_fixup(const mmms_args a) {
    constexpr int bm  = 16*nwarps;
    constexpr int ntn = bn/8;

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;

    const int     tile    = blockIdx.x;
    const int     nchunks = a.ne00/MMMS_BK;
    const int64_t total   = (int64_t) a.ntiles*nchunks;
    const int64_t it0     = (int64_t) tile*nchunks;
    const int64_t it1     = it0 + nchunks;

    // the block that has the first iteration of the tile
    int b = min((int64_t) a.nblocks - 1, it0*a.nblocks/total);
    while (b > 0 && mmms_it_begin(b, total, a.nblocks) > it0) {
        b--;
    }
    while (b + 1 < a.nblocks && mmms_it_begin(b + 1, total, a.nblocks) <= it0) {
        b++;
    }
    if (mmms_it_begin(b, total, a.nblocks) <= it0 && mmms_it_begin(b + 1, total, a.nblocks) >= it1) {
        return; // done by one block
    }

    float acc[ntn][4] = {};
    for (; b < a.nblocks; ++b) {
        const int64_t bb = mmms_it_begin(b, total, a.nblocks);
        const int64_t be = mmms_it_begin(b + 1, total, a.nblocks);
        if (bb >= it1) {
            break;
        }
        if (be <= bb) {
            continue; // no iterations
        }
        const int slot = bb / nchunks == tile ? 0 : 1; // first or last tile of block b
        const float * p = a.part + ((int64_t) 2*b + slot)*bm*bn;
#pragma unroll
        for (int j = 0; j < ntn; ++j) {
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                acc[j][l] += p[((warp*ntn + j)*4 + l)*WARP_SIZE + lane];
            }
        }
    }

    const int tn  = tile % a.ntiles_n;
    const int tm  = (tile / a.ntiles_n) % a.ntiles_m;
    const int iz  = tile / (a.ntiles_n*a.ntiles_m);
    const int i12 = iz % a.ne12;
    const int i13 = iz / a.ne12;
    float * dz = a.dst + i13*a.s3 + i12*a.s2;
#pragma unroll
    for (int j = 0; j < ntn; ++j) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int m = tm*bm + mmms_out_row(warp, lane, l);
            const int n = tn*bn + mmms_out_col(lane, j, l);
            if (m < a.ne01 && n < a.ne1) {
                dz[n*a.s1 + m] = acc[j][l]*a.inv_scale[(int64_t) iz*a.ne11_pad + n];
            }
        }
    }
}

// Small batches (MMMS_SMALL_MIN_COLS .. MMMS_SMALL_MAX_COLS columns, below that the exact mat-vec is cheaper): one mma tile
// holds all columns, so the weights are decoded once and the column count costs nearly nothing.
// Same values as above: w = f16(v*d), y = f16(y*scale), f32 sums.
// The weights are the B operand (n8 = 8 rows per block), the columns the A operand (rows 8..15 of A are zero), so a block
// streams 8 rows; its warps split them into super-chunks of MMMS_SC k values (warp w: super-chunks w, w + nwarps, ...).
// In a super-chunk thread t decodes the MMMS_SC/4 consecutive states MMMS_SC/4*t .. of row g = lane/4, so the 4 threads of
// a row read contiguous bytes, as runs u of 16 states that feed 4 mma steps each (step s: states 4*s + 0..3 of the run, as
// in mmms_decode_step). y is f16 with k = MMMS_SC/4*t + 16*u + i of a super-chunk stored at 64*u + 16*t + i: the B fragments
// of run u are 16 consecutive values and the 4 threads of a column read adjacent ones.
// The weight loads fetch 256 bytes into L2 (the other threads of the row and the next warps read the rest) and are evicted
// from L1 first (y stays). The words of the next super-chunk of a warp are loaded before the current one is decoded.
// When the row tiles fill few waves of the GPU the blocks (tile, part) also split K, the last block of a tile adds the
// parts in part order (deterministic).
#define MMMS_SMALL_MIN_COLS 4
#define MMMS_SMALL_MAX_COLS 8
#define MMMS_SMALL_NWARPS   8
#define MMMS_SC             256  // k values per super-chunk
#define MMMS_SMALL_CONVERT_SLICE 2048 // k values per block of mmms_small_convert_y

// y as f16 [ne12*ne13][ne11][ne10] with the column scale of mmms_convert_y, in the order above; block (col, part) converts
// k values part*MMMS_SMALL_CONVERT_SLICE .. of col and reads the whole column for the scale.
template <bool aligned>
static __global__ void __launch_bounds__(MMMS_CONVERT_NT)
mmms_small_convert_y(
        const float * __restrict__ x, half2 * __restrict__ y, float * __restrict__ inv_scale,
        const int ne10, const int ne11, const int ne12, const int64_t s11, const int64_t s12, const int64_t s13) {
    const int64_t col = blockIdx.x;
    const int     i11 = col % ne11;
    const int     i12 = (col / ne11) % ne12;
    const int64_t i13 = (col / ne11) / ne12;
    const int     tid = threadIdx.x;

    const float * xc = x + i13*s13 + i12*s12 + i11*s11;

    float amax = 0.0f;
    for (int i = 2*tid; i < ne10; i += 2*MMMS_CONVERT_NT) {
        const float2 v = aligned ? *(const float2 *) (xc + i) : make_float2(xc[i], xc[i + 1]);
        amax = fmaxf(amax, fmaxf(fabsf(v.x), fabsf(v.y)));
    }
    amax = warp_reduce_max(amax);
    __shared__ float amax_warp[MMMS_CONVERT_NT/WARP_SIZE];
    if (tid % WARP_SIZE == 0) {
        amax_warp[tid / WARP_SIZE] = amax;
    }
    __syncthreads();
    amax = 0.0f;
#pragma unroll
    for (int w = 0; w < MMMS_CONVERT_NT/WARP_SIZE; ++w) {
        amax = fmaxf(amax, amax_warp[w]);
    }

    // the scale of mmms_convert_y
    int e = 0;
    if (amax > 0.0f && isfinite(amax)) {
        frexpf(amax, &e);
        e = min(max(6 - e, -100), 100);
    } else {
        e = 0;
    }
    const float scale = ldexpf(1.0f, e/2)*ldexpf(1.0f, e - e/2);
    if (blockIdx.y == 0 && tid == 0) {
        inv_scale[col] = 1.0f/scale;
    }

    half2 * yc = y + col*(ne10/2);
    const int i1 = min(ne10, (int) (blockIdx.y + 1)*MMMS_SMALL_CONVERT_SLICE);
    for (int q = blockIdx.y*MMMS_SMALL_CONVERT_SLICE + 2*tid; q < i1; q += 2*MMMS_CONVERT_NT) {
        const int r = q % MMMS_SC;
        const int i = q - r + MMMS_SC/4*((r/16) % 4) + 16*(r/64) + r % 16;
        const float2 v = aligned ? *(const float2 *) (xc + i) : make_float2(xc[i], xc[i + 1]);
        yc[q/2] = __floats2half2_rn(v.x*scale, v.y*scale);
    }
}

// the words of the MMMS_SC/4 states of thread t in super-chunk h of a block start at bit 18 of stream word
// k*MMMS_SC/128*t + k*MMMS_SC/32*h of the block
template <int k>
struct mmms_sc_block {
    static constexpr int nw = (MMMS_SC/4*k + 31)/32 + 1;
};

template <int k>
static __device__ __forceinline__ void mmms_sc_load(
        const char * __restrict__ xr, const int ib, const int base, uint32_t (&w)[mmms_sc_block<k>::nw], half2 & d) {
    using bl = mmms_block<k>;
    const uint32_t * wp = (const uint32_t *) (xr + (int64_t) ib*bl::bs) + base;
#pragma unroll
    for (int i = 0; i < mmms_sc_block<k>::nw; ++i) {
#if defined(AMPERE_MMA_AVAILABLE) // the L2::256B prefetch hint needs sm_80 (with it the sm_75 PTX does not assemble)
        asm volatile("ld.global.L1::evict_first.L2::256B.u32 %0, [%1];" : "=r"(w[i]) : "l"(wp + i));
#else
        w[i] = wp[i];
#endif // defined(AMPERE_MMA_AVAILABLE)
    }
    d = mmms_load_d(xr, ib, bl::bs);
}

// code bits of run u (states 16*u .. 16*u + 15 of the thread), MSB first from its first state; first: the words start at word 0
template <int k, int u>
static __device__ __forceinline__ void mmms_sc_prep(
        const uint32_t (&w)[mmms_sc_block<k>::nw], const bool first, uint32_t (&wn)[mmms_block<k>::nwn]) {
    constexpr int nw  = mmms_sc_block<k>::nw;
    constexpr int nwn = mmms_block<k>::nwn;
    constexpr int off = 32 - GGML_MS_L + 16*k*u;
    constexpr int o   = off / 32;
    constexpr int sh  = off % 32;
    uint32_t wb[nwn + 1];
#pragma unroll
    for (int i = 0; i <= nwn; ++i) {
        const int j = o + i < nw ? o + i : nw - 1; // a clamped word only fills bits after the last state
        wb[i] = __byte_perm(w[j], 0, 0x0123);
        if (j == 0) {
            wb[i] = first ? w[0] >> 16 : wb[i]; // word 0 of the block holds d (low) and s0 (high)
        }
    }
#pragma unroll
    for (int i = 0; i < nwn; ++i) {
        wn[i] = sh == 0 ? wb[i] : __funnelshift_l(wb[i + 1], wb[i], sh);
    }
}

// thread (g, t): row g of the tile (B operand), column g (A operand); its sums are column g, rows 2*t and 2*t + 1.
// grid: (row tiles * ksplit, 1, ne12*ne13), ksplit in a.nblocks
template <int k>
static __global__ void __launch_bounds__(MMMS_SMALL_NWARPS*WARP_SIZE)
mul_mat_ms_c_small(const mmms_args a, int * __restrict__ counters) {
#if defined(TURING_MMA_AVAILABLE)
    using bl  = mmms_block<k>;
    using sbl = mmms_sc_block<k>;
    constexpr int nwarps = MMMS_SMALL_NWARPS;
    constexpr int scpb   = QK_MS/MMMS_SC; // super-chunks per block
    constexpr int nruns  = MMMS_SC/64;    // runs of 16 states per thread and super-chunk

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int g    = lane / 4;
    const int t    = lane % 4;

    // the parts of a tile are adjacent blocks
    const int ksplit = a.nblocks;
    const int ks     = blockIdx.x % ksplit;
    const int tm     = blockIdx.x / ksplit;
    const int iz     = blockIdx.z;
    const int i12    = iz % a.ne12;
    const int i13    = iz / a.ne12;
    const int row0   = 8*tm;

    const char * xr = a.x + (i13/a.r3)*a.s03 + (i12/a.r2)*a.s02 + min(row0 + g, a.ne01 - 1)*a.s01;

    // column g of y (the threads of the columns >= ne1 use zeros)
    const bool    has_col = g < a.ne1;
    const uint4 * yc      = (const uint4 *) (a.y + ((int64_t) iz*a.ne1 + (has_col ? g : 0))*(a.ne00/2));

    const int nsc = a.ne00/MMMS_SC;
    const int sc0 = (int) ((int64_t) ks*nsc/ksplit);
    const int sc1 = (int) ((int64_t) (ks + 1)*nsc/ksplit);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    uint32_t wp[sbl::nw];
    half2    dp;
    auto load_sc = [&](const int isc) {
        mmms_sc_load<k>(xr, isc / scpb, k*MMMS_SC/128*t + k*MMMS_SC/32*(isc % scpb), wp, dp);
    };
    if (sc0 + warp < sc1) {
        load_sc(sc0 + warp);
    }

    for (int isc = sc0 + warp; isc < sc1; isc += nwarps) {
        const bool first = t == 0 && isc % scpb == 0;

        // y of all runs of the super-chunk, then the words of the next super-chunk of the warp
        uint4 y[nruns][2];
#pragma unroll
        for (int u = 0; u < nruns; ++u) {
            y[u][0] = make_uint4(0, 0, 0, 0);
            y[u][1] = make_uint4(0, 0, 0, 0);
            if (has_col) {
                const int i8 = (isc*MMMS_SC + 64*u + 16*t)/8;
                y[u][0] = yc[i8 + 0];
                y[u][1] = yc[i8 + 1];
            }
        }

        uint32_t w[sbl::nw];
#pragma unroll
        for (int i = 0; i < sbl::nw; ++i) {
            w[i] = wp[i];
        }
        const half2 d = dp;
        if (isc + nwarps < sc1) {
            load_sc(isc + nwarps);
        }

        static_for<0, nruns>([&](auto u_) {
            constexpr int u = decltype(u_)::value;
            const uint32_t b[8] = {y[u][0].x, y[u][0].y, y[u][0].z, y[u][0].w, y[u][1].x, y[u][1].y, y[u][1].z, y[u][1].w};

            uint32_t wn[bl::nwn];
            mmms_sc_prep<k, u>(w, first, wn);
            static_for<0, 4>([&](auto s_) {
                constexpr int s = decltype(s_)::value;
                uint32_t f0, f1;
                mmms_decode_step<k, s>(wn, d, f0, f1);
                mmms_mma_f32(acc, b[2*s + 0], 0, b[2*s + 1], 0, f0, f1);
            });
        });
    }

    // sums of the warps in warp order
    __shared__ float red[nwarps - 1][2][WARP_SIZE];
    if (warp > 0) {
        red[warp - 1][0][lane] = acc[0];
        red[warp - 1][1][lane] = acc[1];
    }
    __syncthreads();
    if (warp > 0) {
        return;
    }
#pragma unroll
    for (int i = 0; i < nwarps - 1; ++i) {
        acc[0] += red[i][0][lane];
        acc[1] += red[i][1][lane];
    }

    if (ksplit > 1) {
        // part ks of the tile, then the last block of the tile adds the parts in order
        const int64_t tile = (int64_t) iz*(gridDim.x/ksplit) + tm;
        float * part = a.part + tile*ksplit*(2*WARP_SIZE);
        part[(2*ks + 0)*WARP_SIZE + lane] = acc[0];
        part[(2*ks + 1)*WARP_SIZE + lane] = acc[1];
        __threadfence();
        int last = 0;
        if (lane == 0) {
            last = atomicAdd(counters + tile, 1) == ksplit - 1;
        }
        if (!__shfl_sync(0xFFFFFFFF, last, 0)) {
            return;
        }
        __threadfence();
        float sum0 = 0.0f;
        float sum1 = 0.0f;
        for (int i = 0; i < ksplit; ++i) {
            sum0 += __ldcg(part + (2*i + 0)*WARP_SIZE + lane);
            sum1 += __ldcg(part + (2*i + 1)*WARP_SIZE + lane);
        }
        acc[0] = sum0;
        acc[1] = sum1;
    }

    if (has_col) {
        float * dz = a.dst + i13*a.s3 + i12*a.s2 + g*a.s1;
        const float is = a.inv_scale[(int64_t) iz*a.ne1 + g];
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            const int row = row0 + 2*t + l;
            if (row < a.ne01) {
                dz[row] = acc[l]*is;
            }
        }
    }
#else
    GGML_UNUSED_VARS(a, counters);
    NO_DEVICE_CODE;
#endif // defined(TURING_MMA_AVAILABLE)
}

// y_conv, inv_scale_conv: where src1 is converted to (a.y and a.inv_scale, writable), nullptr if a.y already holds it
template <int k>
static void mul_mat_ms_c_small_run(ggml_backend_cuda_context & ctx, mmms_args a, const ggml_tensor * src1, half2 * y_conv, float * inv_scale_conv) {
    GGML_TENSOR_LOCALS(int64_t, ne1, src1, ne);
    GGML_TENSOR_LOCALS(size_t,  nb1, src1, nb);
    cudaStream_t stream = ctx.stream();

    const int id = ggml_cuda_get_device();
    static int occupancy[GGML_CUDA_MAX_DEVICES] = {0};
    if (occupancy[id] == 0) {
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy[id], mul_mat_ms_c_small<k>, MMMS_SMALL_NWARPS*WARP_SIZE, 0));
        occupancy[id] = std::max(occupancy[id], 1);
    }

    // K split over blocks only when the row tiles fill less than a few waves: whole rows per block stream best
    const int ntiles_m = (a.ne01 + 7)/8;
    const int ntiles   = ntiles_m*a.ne12*a.ne13;
    const int nslots   = ggml_cuda_info().devices[id].nsm*occupancy[id];
    const int nsc      = a.ne00/MMMS_SC;
    const int ksplit   = std::max(1, std::min((4*nslots + ntiles - 1)/ntiles, nsc/MMMS_SMALL_NWARPS));

    ggml_cuda_pool_alloc<int>   counters(ctx.pool(), ksplit > 1 ? ntiles : 1);
    ggml_cuda_pool_alloc<float> part(ctx.pool(), ksplit > 1 ? (size_t) ntiles*ksplit*2*WARP_SIZE : 1);
    a.part    = part.get();
    a.nblocks = ksplit;

    if (ksplit > 1) {
        CUDA_CHECK(cudaMemsetAsync(counters.get(), 0, ntiles*sizeof(int), stream));
    }

    if (y_conv != nullptr) {
        const bool aligned = (uintptr_t) src1->data % 8 == 0 && nb11 % 8 == 0 && nb12 % 8 == 0 && nb13 % 8 == 0;
        const dim3 grid(ne12*ne13*ne11, (ne10 + MMMS_SMALL_CONVERT_SLICE - 1)/MMMS_SMALL_CONVERT_SLICE);
        if (aligned) {
            mmms_small_convert_y<true><<<grid, MMMS_CONVERT_NT, 0, stream>>>((const float *) src1->data, y_conv,
                inv_scale_conv, ne10, ne11, ne12, nb11/sizeof(float), nb12/sizeof(float), nb13/sizeof(float));
        } else {
            mmms_small_convert_y<false><<<grid, MMMS_CONVERT_NT, 0, stream>>>((const float *) src1->data, y_conv,
                inv_scale_conv, ne10, ne11, ne12, nb11/sizeof(float), nb12/sizeof(float), nb13/sizeof(float));
        }
        CUDA_CHECK(cudaGetLastError());
    }

    const dim3 grid(ntiles_m*ksplit, 1, a.ne12*a.ne13);
    const dim3 block(WARP_SIZE, MMMS_SMALL_NWARPS, 1);
    mul_mat_ms_c_small<k><<<grid, block, 0, stream>>>(a, counters.get());
}

static void ggml_cuda_mul_mat_ms_small(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const bool cache_ok) {
    GGML_TENSOR_BINARY_OP_LOCALS;

    GGML_ASSERT(ne00 % MMMS_SC == 0);

    // the f16 y is kept for the next matmuls of this graph evaluation that read src1 (Q, K, V; gate, up). Only for the
    // MUL_MAT nodes themselves (cache_ok: callers such as MUL_MAT_ID hold pool memory of their own) and with one stream
    // (the pools are per stream).
    const size_t y_size    = (size_t) ne12*ne13*ne11*ne10*sizeof(half);
    const size_t y_alloc   = y_size + (size_t) ne12*ne13*ne11*sizeof(float);
    const bool   use_cache = cache_ok && ctx.stream_context().concurrent_events.empty();
    const bool   cached    = use_cache && ctx.mmms_y_src == src1 && !ctx.mmms_y_ids && !ctx.mmms_y_natural && ctx.mmms_y;
    ggml_cuda_pool_alloc<char> y_tmp(ctx.pool());
    char * yb;
    if (cached) {
        yb = ctx.mmms_y->get();
    } else if (use_cache) {
        ctx.mmms_y.reset();
        ctx.mmms_y     = std::make_unique<ggml_cuda_pool_alloc<char>>(ctx.pool(), y_alloc);
        ctx.mmms_y_src = src1;
        ctx.mmms_y_ids = false;
        ctx.mmms_y_natural = false;
        ctx.mmms_y_i8 = 0;
        yb = ctx.mmms_y->get();
    } else {
        yb = y_tmp.alloc(y_alloc);
    }

    mmms_args a = {};
    a.x = (const char *) src0->data; a.y = (const half2 *) yb; a.inv_scale = (const float *) (yb + y_size);
    a.dst = (float *) dst->data; a.part = nullptr;
    a.ne00 = ne00; a.ne01 = ne01; a.s01 = nb01; a.s02 = nb02; a.s03 = nb03;
    a.ne1 = ne11; a.ne11_pad = ne11; a.ne12 = ne12; a.ne13 = ne13; a.r2 = ne12/ne02; a.r3 = ne13/ne03;
    a.s1 = nb1/sizeof(float); a.s2 = nb2/sizeof(float); a.s3 = nb3/sizeof(float);

    half2 * y_conv         = cached ? nullptr : (half2 *) yb;
    float * inv_scale_conv = cached ? nullptr : (float *) (yb + y_size);

    switch (src0->type) {
        case GGML_TYPE_MS_C1: mul_mat_ms_c_small_run<1>(ctx, a, src1, y_conv, inv_scale_conv); break;
        case GGML_TYPE_MS_C2: mul_mat_ms_c_small_run<2>(ctx, a, src1, y_conv, inv_scale_conv); break;
        case GGML_TYPE_MS_C3: mul_mat_ms_c_small_run<3>(ctx, a, src1, y_conv, inv_scale_conv); break;
        case GGML_TYPE_MS_C4: mul_mat_ms_c_small_run<4>(ctx, a, src1, y_conv, inv_scale_conv); break;
        case GGML_TYPE_MS_C5: mul_mat_ms_c_small_run<5>(ctx, a, src1, y_conv, inv_scale_conv); break;
        case GGML_TYPE_MS_C6: mul_mat_ms_c_small_run<6>(ctx, a, src1, y_conv, inv_scale_conv); break;
        default:
            GGML_ABORT("fatal error");
    }
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_should_use_mmms(enum ggml_type type, int cc, int64_t ne11) {
    switch (type) {
        case GGML_TYPE_MS_C1:
        case GGML_TYPE_MS_C2:
        case GGML_TYPE_MS_C3:
        case GGML_TYPE_MS_C4:
        case GGML_TYPE_MS_C5:
        case GGML_TYPE_MS_C6:
            break;
        default:
            return false;
    }
#ifdef GGML_CUDA_FORCE_CUBLAS
    return false;
#endif // GGML_CUDA_FORCE_CUBLAS
    static const bool disabled = getenv("GGML_CUDA_DISABLE_MMMS") != nullptr;
    const bool small = ne11 >= MMMS_SMALL_MIN_COLS && ne11 <= MMMS_SMALL_MAX_COLS;
    return !disabled && GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc) && (ne11 > MMVQ_MAX_BATCH_SIZE || small);
}

template <int k, int nwarps, int bn, bool acc_f16, bool glu = false, int k_up = k, bool ids = false, bool tc = true>
static void mul_mat_ms_c_launch(ggml_backend_cuda_context & ctx, mmms_args a, const bool stream_k) {
    cudaStream_t stream = ctx.stream();
    // ids: the columns of the tile after the y stages
    constexpr size_t nbytes_shared = mmms_nbytes_shared<bn>() + (ids ? 2*bn*sizeof(int) : 0);
    void (*kernel)(const mmms_args) = nullptr;
    if constexpr (ids && tc) {
        kernel = mul_mat_ms_c_tuned<k, k_up, nwarps, bn, acc_f16, glu, ids, tc>;
    } else {
        kernel = mul_mat_ms_c<k, k_up, nwarps, bn, acc_f16, glu, ids, tc>;
    }
    CUDA_SET_SHARED_MEMORY_LIMIT(kernel, nbytes_shared);

    const int id = ggml_cuda_get_device();
    static int occupancy[GGML_CUDA_MAX_DEVICES] = {0};
    if (occupancy[id] == 0) {
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy[id], kernel, nwarps*WARP_SIZE, nbytes_shared));
        occupancy[id] = std::max(occupancy[id], 1);
    }
    const int nslots = ggml_cuda_info().devices[id].nsm*occupancy[id];

    // stream-k when the last wave of tiles leaves blocks idle, unless there are fewer tiles than blocks and few chunks
    // of a wide tile: then nearly every tile is split and adding the parts costs more than the idle blocks.
    // Small n tiles (small batches) are always split, the parts are small and the weights are read once either way.
    const int    nchunks = a.ne00/MMMS_BK;
    const double eff     = (double) a.ntiles/((a.ntiles + nslots - 1)/nslots*nslots);
    const bool   use_sk  = stream_k && eff < 0.98 && (a.ntiles >= nslots || nchunks >= 64 || bn <= 64 || 2*a.ntiles <= nslots);

    const dim3 block(WARP_SIZE, nwarps, 1);
    if (!use_sk) {
        // one tile per block
        a.nblocks = a.ntiles;
        kernel<<<a.ntiles, block, nbytes_shared, stream>>>(a);
        return;
    }

    // at least MMMS_SK_MIN_CHUNKS chunks per block
    const int64_t total = (int64_t) a.ntiles*nchunks;
    a.nblocks = (int) std::max<int64_t>(1, std::min<int64_t>(nslots, total/MMMS_SK_MIN_CHUNKS));
    ggml_cuda_pool_alloc<float> part(ctx.pool(), (size_t) 2*a.nblocks*16*nwarps*bn);
    a.part = part.get();
    kernel<<<a.nblocks, block, nbytes_shared, stream>>>(a);
    mul_mat_ms_c_fixup<nwarps, bn><<<a.ntiles, block, 0, stream>>>(a);
}

// MUL_MAT_ID with a short K (the expert down projection): the y columns of the expert tile stay in smem for the whole block,
// which then runs nrt row tiles of 16*nwarps rows one after the other. No barrier in the main loop: each warp streams the
// code words of its rows two chunks ahead, also across row tiles. Same fragments and order of the mma of each sum as
// mul_mat_ms_c<k, k, nwarps, bn, false, false, true> (the same results, bit for bit). f32 sums.
#define MMMS_YS_MAX_K 1024 // longest K whose y tile (bn columns) stays in smem

template <int bn>
static constexpr size_t mmms_ys_nbytes_shared(const int ne00) {
    return (size_t) bn*(ne00 + 8)*sizeof(half) + 2*bn*sizeof(int);
}

template <int k, int nwarps, int bn, int nrt, bool acc_f16>
static __global__ void __launch_bounds__(nwarps*WARP_SIZE, 2)
mul_mat_ms_c_id_ys(const mmms_args a) {
#if defined(TURING_MMA_AVAILABLE)
    using bl = mmms_block<k>;
    constexpr int bm   = 16*nwarps;
    constexpr int nthr = nwarps*WARP_SIZE;
    constexpr int ntn  = bn/8;
    constexpr int cpb  = QK_MS/MMMS_BK;
    static_assert(ntn % 2 == 0, "bad tile");

    extern __shared__ half2 ys_tile[];
    const int    srow = a.ne00 + 8; // halves per y column in smem
    const unsigned int ty0 = (unsigned int) __cvta_generic_to_shared(ys_tile);
    int * ids_ycol = (int *) ((char *) ys_tile + (size_t) bn*srow*sizeof(half));
    int * ids_pair = ids_ycol + bn;

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp*WARP_SIZE + lane;
    const int g    = lane / 4;
    const int t    = lane % 4;

    const int nrg = (a.ntiles_m + nrt - 1)/nrt; // row groups
    const int tn  = blockIdx.x / nrg;
    const int rg  = blockIdx.x % nrg;
    const int tm0 = rg*nrt;
    const int tm1 = min(a.ntiles_m, tm0 + nrt);

    const ggml_cuda_mm_id_tile_spec ts = a.tile_spec[tn];
    if (ts.col_low == ts.col_high) {
        return;
    }
    const int ncols     = ts.col_high - ts.col_low;
    const int ncols_act = (ncols + 15)/16*16;
    for (int j = tid; j < bn; j += nthr) {
        const int pair = a.ids_dst[ts.col_low + min(j, ncols - 1)];
        const int iex  = pair % a.n_used;
        ids_ycol[j] = (pair / a.n_used)*a.ne11_src + iex % a.ne11_src;
        ids_pair[j] = pair;
    }
    __syncthreads();

    // the y columns of the tile, all of K
    {
        const int npc = a.ne00/8; // 16 byte pieces per column
        for (int p = tid; p < ncols_act*npc; p += nthr) {
            const int col  = p / npc;
            const int part = p % npc;
            const half2 * yc = a.y + (int64_t) ids_ycol[col]*(a.ne00/2);
            mmms_copy_16<true>(ty0 + (col*srow + 8*part)*sizeof(half), yc + 4*part);
        }
        mmms_cp_async_commit();
    }

    const char * x0 = a.x + (int64_t) ts.expert*a.s02;
    const int nchunks = a.ne00/MMMS_BK;
    const int nit     = (tm1 - tm0)*nchunks; // (row tile, chunk) iterations of the block

    // the words of iteration i (row tile tm0 + i/nchunks, chunk i % nchunks) of the rows of this thread
    auto row_ptrs = [&](const int i, const char * & xa, const char * & xb) {
        const int row0 = (tm0 + i/nchunks)*bm + 16*warp;
        xa = x0 + min(row0 + g + 0, a.ne01 - 1)*a.s01;
        xb = x0 + min(row0 + g + 8, a.ne01 - 1)*a.s01;
    };
    uint32_t wa[bl::nwl];
    uint32_t wb[bl::nwl];
    uint32_t wa2[bl::nwl];
    uint32_t wb2[bl::nwl];
    half2 da, db, da2, db2;
    auto load_words = [&](const int i, uint32_t (&wa_)[bl::nwl], uint32_t (&wb_)[bl::nwl], half2 & da_, half2 & db_) {
        const char * xa;
        const char * xb;
        row_ptrs(i, xa, xb);
        const int kc = i % nchunks;
        const int ib = kc / cpb;
        const int c  = kc % cpb;
        mmms_load_words<k>(xa, ib, c, t, wa_);
        mmms_load_words<k>(xb, ib, c, t, wb_);
        da_ = mmms_load_d(xa, ib, bl::bs);
        db_ = mmms_load_d(xb, ib, bl::bs);
    };
    load_words(0, wa, wb, da, db);
    load_words(min(1, nit - 1), wa2, wb2, da2, db2);

    mmms_cp_async_wait<0>();
    __syncthreads();

    float acc[ntn][4];
#pragma unroll
    for (int j = 0; j < ntn; ++j) {
        acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
    }

    for (int i = 0; i < nit; ++i) {
        const int kc = i % nchunks;

        uint32_t wna[bl::nwn];
        uint32_t wnb[bl::nwn];
        mmms_prep<k>(wa, kc % cpb, t, wna);
        mmms_prep<k>(wb, kc % cpb, t, wnb);
        const half2 dca = da;
        const half2 dcb = db;
#pragma unroll
        for (int q = 0; q < bl::nwl; ++q) {
            wa[q] = wa2[q];
            wb[q] = wb2[q];
        }
        da = da2;
        db = db2;
        load_words(min(i + 2, nit - 1), wa2, wb2, da2, db2);

        const unsigned int ty = ty0 + kc*MMMS_BK*sizeof(half);

        // f16 sums: per chunk, added to the f32 sums after it (as in mul_mat_ms_c_body)
        [[maybe_unused]] uint32_t hacc[ntn][2];
        static_for<0, MMMS_BK/16>([&](auto s_) {
            constexpr int s = decltype(s_)::value;
            uint32_t a0, a1, a2, a3;
            mmms_decode_step<k, s>(wna, dca, a0, a2);
            mmms_decode_step<k, s>(wnb, dcb, a1, a3);
#pragma unroll
            for (int j = 0; j < ntn; j += 2) {
                if (8*j >= ncols_act) {
                    break;
                }
                const int mi = lane / 8;
                const int n  = 8*(j + mi/2) + lane % 8;
                const unsigned int addr = ty + (n*srow + 16*s + 8*(mi % 2))*sizeof(half);
                uint32_t b[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                    : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(addr));
#pragma unroll
                for (int jj = 0; jj < 2; ++jj) {
                    if constexpr (acc_f16) {
                        mmms_mma_f16<s == 0>(hacc[j + jj][0], hacc[j + jj][1], a0, a1, a2, a3, b[2*jj + 0], b[2*jj + 1]);
                    } else {
                        mmms_mma_f32(acc[j + jj], a0, a1, a2, a3, b[2*jj + 0], b[2*jj + 1]);
                    }
                }
            }
        });
        if constexpr (acc_f16) {
#pragma unroll
            for (int j = 0; j < ntn; ++j) {
                if (8*j >= ncols_act) {
                    break;
                }
                const float2 lo = __half22float2(*(const half2 *) &hacc[j][0]);
                const float2 hi = __half22float2(*(const half2 *) &hacc[j][1]);
                acc[j][0] += lo.x;
                acc[j][1] += lo.y;
                acc[j][2] += hi.x;
                acc[j][3] += hi.y;
            }
        }

        if (kc == nchunks - 1) {
            // row tile done: write its dst values, start the next sums
            const int tm = tm0 + i/nchunks;
#pragma unroll
            for (int j = 0; j < ntn; ++j) {
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const int m = tm*bm + mmms_out_row(warp, lane, l);
                    const int n = mmms_out_col(lane, j, l);
                    if (m < a.ne01 && n < ncols) {
                        const int pair = ids_pair[n];
                        a.dst[(int64_t) (pair / a.n_used)*a.s2 + (pair % a.n_used)*a.s1 + m] = acc[j][l]*a.inv_scale[ids_ycol[n]];
                    }
                    acc[j][l] = 0.0f;
                }
            }
        }
    }
#else
    GGML_UNUSED(a);
    NO_DEVICE_CODE;
#endif // defined(TURING_MMA_AVAILABLE)
}

template <int k, int nwarps, int bn, int nrt, bool acc_f16>
static void mul_mat_ms_c_id_ys_launch_t(ggml_backend_cuda_context & ctx, mmms_args a) {
    const size_t nbytes_shared = mmms_ys_nbytes_shared<bn>(a.ne00);
    auto kernel = mul_mat_ms_c_id_ys<k, nwarps, bn, nrt, acc_f16>;
    const int id = ggml_cuda_get_device();
    CUDA_SET_SHARED_MEMORY_LIMIT(kernel, ggml_cuda_info().devices[id].smpbo);
    const int nrg = (a.ntiles_m + nrt - 1)/nrt;
    kernel<<<a.ntiles_n*nrg, dim3(WARP_SIZE, nwarps, 1), nbytes_shared, ctx.stream()>>>(a);
}

template <int k, int nwarps, int bn, int nrt>
static void mul_mat_ms_c_id_ys_launch(ggml_backend_cuda_context & ctx, const bool acc_f16, mmms_args a) {
    if (acc_f16) {
        mul_mat_ms_c_id_ys_launch_t<k, nwarps, bn, nrt, true>(ctx, a);
    } else {
        mul_mat_ms_c_id_ys_launch_t<k, nwarps, bn, nrt, false>(ctx, a);
    }
}

// ---- FP8 (E4M3) tensor core path for dense MS prompt matmuls (opt-in: GGML_CUDA_MMMS_FP8=1, LOSSY) ----
// The f16 operands of the exact path rounded to E4M3: the weights w = f16(v*d) times a power of two per row (c: the largest
// |w| of the row at most 448), the columns of y times the power of two of mmms_convert_y and 4 (|y| < 256); f32 sums of
// mma.m16n8k32.e4m3 (twice the f16 rate). Each E4M3 value carries 3 mantissa bits, so this path is NOT bit-identical; measure
// its KLD. Needs sm_89+ (Ada, Hopper, Blackwell; mma.sync on all of them; tcgen05/wgmma would be the faster datacenter path).
// k order of y8 within a group of MMMS_BK: k value p = 16*t + 8*s + 4*h + e at position 32*s + 16*h + 4*t + e, the slot of mma
// step s (k32) in which the run of 16 states of the threads with lane % 4 == t meets it (A: a0/a1 h = 0, a2/a3 h = 1).
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_ADA_LOVELACE
#define MMMS_FP8_AVAILABLE
#endif

#define MMMS_SROW8 (MMMS_BK + 16) // bytes per smem row of the y8 tile

static __device__ __forceinline__ uint32_t mmms_e4m3x4(const uint32_t f0, const uint32_t f1) {
#if defined(MMMS_FP8_AVAILABLE)
    uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(lo) : "r"(f0));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(hi) : "r"(f1));
    return (uint32_t) lo | ((uint32_t) hi << 16);
#else
    GGML_UNUSED_VARS(f0, f1);
    NO_DEVICE_CODE;
    return 0;
#endif
}

static __device__ __forceinline__ void mmms_mma_fp8(float (&d)[4],
        const uint32_t a0, const uint32_t a1, const uint32_t a2, const uint32_t a3, const uint32_t b0, const uint32_t b1) {
#if defined(MMMS_FP8_AVAILABLE)
    asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    GGML_UNUSED_VARS(d, a0, a1, a2, a3, b0, b1);
    NO_DEVICE_CODE;
#endif
}

// y as E4M3 in the k order above, one block per column, the column scale of mmms_convert_y times 4; inv_scale = 1/that
#define MMMS_CONVERT8_NT 256
static __global__ void __launch_bounds__(MMMS_CONVERT8_NT)
mmms_convert_y8(const float * __restrict__ x, uint4 * __restrict__ y, float * __restrict__ inv_scale,
        const int ne10, const int ne11, const int ne11_pad, const int ne12, const int64_t s11, const int64_t s12, const int64_t s13) {
#if defined(MMMS_FP8_AVAILABLE)
    const int64_t col = blockIdx.x;
    const int     i11 = col % ne11_pad;
    const int     i12 = (col / ne11_pad) % ne12;
    const int64_t i13 = (col / ne11_pad) / ne12;
    const int     tid = threadIdx.x;

    uint4 * yc = y + col*(ne10/16);
    if (i11 >= ne11) {
        for (int iq = tid; iq < ne10/16; iq += MMMS_CONVERT8_NT) {
            yc[iq] = make_uint4(0, 0, 0, 0);
        }
        if (tid == 0) {
            inv_scale[col] = 1.0f;
        }
        return;
    }
    const float * xc = x + i13*s13 + i12*s12 + i11*s11;

    float amax = 0.0f;
    for (int i = tid; i < ne10; i += MMMS_CONVERT8_NT) {
        amax = fmaxf(amax, fabsf(xc[i]));
    }
    amax = warp_reduce_max(amax);
    __shared__ float amax_warp[MMMS_CONVERT8_NT/WARP_SIZE];
    if (tid % WARP_SIZE == 0) {
        amax_warp[tid / WARP_SIZE] = amax;
    }
    __syncthreads();
    amax = 0.0f;
#pragma unroll
    for (int w = 0; w < MMMS_CONVERT8_NT/WARP_SIZE; ++w) {
        amax = fmaxf(amax, amax_warp[w]);
    }
    int e = 0;
    if (amax > 0.0f && isfinite(amax)) {
        frexpf(amax, &e);
        e = min(max(8 - e, -100), 100); // largest magnitude in [128, 256)
    } else {
        e = 0;
    }
    const float scale = ldexpf(1.0f, e/2)*ldexpf(1.0f, e - e/2);
    if (tid == 0) {
        inv_scale[col] = 1.0f/scale;
    }

    // 16 byte piece iq: group G = iq/4, q = iq%4 = 2*s + h: k values 64*G + 16*t + 8*s + 4*h + e, t, e = 0..3
    for (int iq = tid; iq < ne10/16; iq += MMMS_CONVERT8_NT) {
        const int G = iq / 4;
        const int q = iq % 4;
        const float * xq = xc + 64*G + 8*(q/2) + 4*(q%2);
        uint32_t w[4];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            uint16_t lo, hi;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(xq[16*t + 1]*scale), "f"(xq[16*t + 0]*scale));
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(xq[16*t + 3]*scale), "f"(xq[16*t + 2]*scale));
            w[t] = (uint32_t) lo | ((uint32_t) hi << 16);
        }
        yc[iq] = make_uint4(w[0], w[1], w[2], w[3]);
    }
#else
    GGML_UNUSED_VARS(x, y, inv_scale, ne10, ne11, ne11_pad, ne12, s11, s12, s13);
    NO_DEVICE_CODE;
#endif
}

// the power of two c of a row: the largest |w| = 510*max|d| of the row times c at most 448 (half2 of c)
template <int k>
static __device__ __forceinline__ half2 mmms_fp8_row_scale(const char * __restrict__ xr, const int nblocks) {
    using bl = mmms_block<k>;
    float dmax = 0.0f;
    for (int ib = 0; ib < nblocks; ++ib) {
        dmax = fmaxf(dmax, fabsf(__low2float(mmms_load_d(xr, ib, bl::bs))));
    }
    int e = 0;
    if (dmax > 0.0f && isfinite(dmax)) {
        frexpf(448.0f/(510.0f*dmax), &e);
        e = min(max(e - 1, -14), 15);
    }
    const float c = ldexpf(1.0f, e);
    return make_half2(c, c);
}

// dense tile kernel as mul_mat_ms_c<k, k, nwarps, bn, false> (same tiles, stream-k split, part layout), E4M3 operands
template <int k, int nwarps, int bn>
static __global__ void __launch_bounds__(nwarps*WARP_SIZE)
mul_mat_ms_c_fp8(const mmms_args a) {
#if defined(MMMS_FP8_AVAILABLE)
    using bl = mmms_block<k>;
    constexpr int bm      = 16*nwarps;
    constexpr int nthr    = nwarps*WARP_SIZE;
    constexpr int ntn     = bn/8;
    constexpr int npieces = bn*MMMS_BK/16;
    constexpr int cpb     = QK_MS/MMMS_BK;
    constexpr int sbytes  = bn*MMMS_SROW8;
    static_assert(ntn % 2 == 0 && npieces % nthr == 0, "bad tile");

    extern __shared__ half2 tile_y[];
    const unsigned int ty0 = (unsigned int) __cvta_generic_to_shared(tile_y);

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp*WARP_SIZE + lane;
    const int g    = lane / 4;
    const int t    = lane % 4;

    const int     nchunks = a.ne00/MMMS_BK;
    const int64_t total   = (int64_t) a.ntiles*nchunks;
    const int64_t it_end  = mmms_it_begin(blockIdx.x + 1, total, a.nblocks);
    int64_t it  = mmms_it_begin(blockIdx.x, total, a.nblocks);
    int     seg = 0;

    const char * y8 = (const char *) a.y;

    while (it < it_end) {
        const int tile = it / nchunks;
        const int kc0  = it % nchunks;
        const int kc1  = min((int64_t) nchunks, kc0 + (it_end - it));
        const int tn   = tile % a.ntiles_n;
        const int tm   = (tile / a.ntiles_n) % a.ntiles_m;
        const int iz   = tile / (a.ntiles_n*a.ntiles_m);
        const int i12  = iz % a.ne12;
        const int i13  = iz / a.ne12;
        const int col0 = tn*bn;
        const int row0 = tm*bm + 16*warp;

        const char * x0 = a.x + (i13/a.r3)*a.s03 + (i12/a.r2)*a.s02;
        const char * xa = x0 + min(row0 + g + 0, a.ne01 - 1)*a.s01;
        const char * xb = x0 + min(row0 + g + 8, a.ne01 - 1)*a.s01;
        const half2 ca = mmms_fp8_row_scale<k>(xa, a.ne00/QK_MS);
        const half2 cb = mmms_fp8_row_scale<k>(xb, a.ne00/QK_MS);

        const char * yz = y8 + ((int64_t) iz*a.ne11_pad + col0)*a.ne00;

        auto load_y = [&](const int kc) {
            const unsigned int dst_tile = ty0 + (kc % MMMS_NSTAGES)*sbytes;
#pragma unroll
            for (int i = 0; i < npieces/nthr; ++i) {
                const int p    = i*nthr + tid;
                const int col  = p / 4;
                const int part = p % 4;
                mmms_copy_16<true>(dst_tile + col*MMMS_SROW8 + 16*part, yz + (int64_t) col*a.ne00 + kc*MMMS_BK + 16*part);
            }
        };

        uint32_t wa[bl::nwl];
        uint32_t wb[bl::nwl];
        half2 da;
        half2 db;
        auto load_words = [&](const int kc) {
            const int ib = kc / cpb;
            const int c  = kc % cpb;
            mmms_load_words<k>(xa, ib, c, t, wa);
            mmms_load_words<k>(xb, ib, c, t, wb);
            da = mmms_load_d(xa, ib, bl::bs);
            db = mmms_load_d(xb, ib, bl::bs);
        };

        float acc[ntn][4];
#pragma unroll
        for (int j = 0; j < ntn; ++j) {
            acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
        }

        load_y(kc0);
        mmms_cp_async_commit();
        if (kc0 + 1 < kc1) {
            load_y(kc0 + 1);
        }
        mmms_cp_async_commit();
        load_words(kc0);

        for (int kc = kc0; kc < kc1; ++kc) {
            mmms_cp_async_wait<1>();
            __syncthreads();
            if (kc + 2 < kc1) {
                load_y(kc + 2);
            }
            mmms_cp_async_commit();

            uint32_t wna[bl::nwn];
            uint32_t wnb[bl::nwn];
            mmms_prep<k>(wa, kc % cpb, t, wna);
            mmms_prep<k>(wb, kc % cpb, t, wnb);
            const half2 dca = __hmul2(da, ca); // w*c = f16(v*d)*c, exact (powers of two)
            const half2 dcb = __hmul2(db, cb);
            load_words(min(kc + 1, kc1 - 1));

            const unsigned int ty = ty0 + (kc % MMMS_NSTAGES)*sbytes;

            static_for<0, MMMS_BK/32>([&](auto s_) {
                constexpr int s = decltype(s_)::value;
                uint32_t f0, f1, f2, f3;
                mmms_decode_step<k, 2*s + 0>(wna, dca, f0, f1);
                const uint32_t a0 = mmms_e4m3x4(f0, f1);
                mmms_decode_step<k, 2*s + 1>(wna, dca, f2, f3);
                const uint32_t a2 = mmms_e4m3x4(f2, f3);
                mmms_decode_step<k, 2*s + 0>(wnb, dcb, f0, f1);
                const uint32_t a1 = mmms_e4m3x4(f0, f1);
                mmms_decode_step<k, 2*s + 1>(wnb, dcb, f2, f3);
                const uint32_t a3 = mmms_e4m3x4(f2, f3);
#pragma unroll
                for (int j = 0; j < ntn; j += 2) {
                    const int mi = lane / 8;
                    const int n  = 8*(j + mi/2) + lane % 8;
                    const unsigned int addr = ty + n*MMMS_SROW8 + 32*s + 16*(mi % 2);
                    uint32_t b[4];
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                        : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(addr));
                    mmms_mma_fp8(acc[j + 0], a0, a1, a2, a3, b[0], b[1]);
                    mmms_mma_fp8(acc[j + 1], a0, a1, a2, a3, b[2], b[3]);
                }
            });
        }

        // undo the row scale here (the stream-k parts too), the column scale with the y scale
        const float ica = 1.0f/__low2float(ca);
        const float icb = 1.0f/__low2float(cb);
        if (kc0 == 0 && kc1 == nchunks) {
            float * dz = a.dst + i13*a.s3 + i12*a.s2;
#pragma unroll
            for (int j = 0; j < ntn; ++j) {
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const int m = tm*bm + mmms_out_row(warp, lane, l);
                    const int n = col0 + mmms_out_col(lane, j, l);
                    if (m < a.ne01 && n < a.ne1) {
                        dz[n*a.s1 + m] = acc[j][l]*(l < 2 ? ica : icb)*a.inv_scale[(int64_t) iz*a.ne11_pad + n];
                    }
                }
            }
        } else {
            float * p = a.part + ((int64_t) 2*blockIdx.x + (seg == 0 ? 0 : 1))*bm*bn;
#pragma unroll
            for (int j = 0; j < ntn; ++j) {
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    p[((warp*ntn + j)*4 + l)*WARP_SIZE + lane] = acc[j][l]*(l < 2 ? ica : icb);
                }
            }
        }

        it += kc1 - kc0;
        seg++;
        __syncthreads();
    }
#else
    GGML_UNUSED(a);
    NO_DEVICE_CODE;
#endif // defined(MMMS_FP8_AVAILABLE)
}

template <int k, int nwarps, int bn>
static void mul_mat_ms_c_fp8_launch(ggml_backend_cuda_context & ctx, mmms_args a) {
    cudaStream_t stream = ctx.stream();
    constexpr size_t nbytes_shared = MMMS_NSTAGES*bn*MMMS_SROW8;
    auto kernel = mul_mat_ms_c_fp8<k, nwarps, bn>;
    CUDA_SET_SHARED_MEMORY_LIMIT(kernel, nbytes_shared);

    const int id = ggml_cuda_get_device();
    static int occupancy[GGML_CUDA_MAX_DEVICES] = {0};
    if (occupancy[id] == 0) {
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy[id], kernel, nwarps*WARP_SIZE, nbytes_shared));
        occupancy[id] = std::max(occupancy[id], 1);
    }
    const int nslots = ggml_cuda_info().devices[id].nsm*occupancy[id];

    const int    nchunks = a.ne00/MMMS_BK;
    const double eff     = (double) a.ntiles/((a.ntiles + nslots - 1)/nslots*nslots);
    const bool   use_sk  = eff < 0.98 && (a.ntiles >= nslots || nchunks >= 64 || bn <= 64 || 2*a.ntiles <= nslots);

    const dim3 block(WARP_SIZE, nwarps, 1);
    if (!use_sk) {
        a.nblocks = a.ntiles;
        kernel<<<a.ntiles, block, nbytes_shared, stream>>>(a);
        return;
    }
    const int64_t total = (int64_t) a.ntiles*nchunks;
    a.nblocks = (int) std::max<int64_t>(1, std::min<int64_t>(nslots, total/MMMS_SK_MIN_CHUNKS));
    ggml_cuda_pool_alloc<float> part(ctx.pool(), (size_t) 2*a.nblocks*16*nwarps*bn);
    a.part = part.get();
    kernel<<<a.nblocks, block, nbytes_shared, stream>>>(a);
    mul_mat_ms_c_fixup<nwarps, bn><<<a.ntiles, block, 0, stream>>>(a);
}

// whether the opt-in FP8 path runs a dense prompt matmul: GGML_CUDA_MMMS_FP8=1, an FP8 tensor core GPU (sm_89+) and a build for one
static bool mmms_use_fp8(const int id) {
    static const bool env = getenv("GGML_CUDA_MMMS_FP8") != nullptr && atoi(getenv("GGML_CUDA_MMMS_FP8")) != 0;
    if (!env) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[id].cc;
    return fp8_mma_hardware_available(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_ADA_LOVELACE;
}

// the dense prompt matmul on the FP8 path: y8 (not kept), 128 column tiles of 16 or 8 warps as on the f16 path
static void ggml_cuda_mul_mat_ms_fp8(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst, const int nwarps) {
    GGML_TENSOR_BINARY_OP_LOCALS;
    cudaStream_t stream = ctx.stream();
    constexpr int bn = 128;
    const int64_t ne11_pad = GGML_PAD(ne11, bn);
    const size_t  y_size   = (size_t) ne12*ne13*ne11_pad*ne10;
    ggml_cuda_pool_alloc<char> yb(ctx.pool(), y_size + (size_t) ne12*ne13*ne11_pad*sizeof(float));
    float * inv_scale = (float *) (yb.get() + y_size);
    {
        const dim3 grid(ne12*ne13*ne11_pad);
        mmms_convert_y8<<<grid, MMMS_CONVERT8_NT, 0, stream>>>((const float *) src1->data, (uint4 *) yb.get(), inv_scale,
            ne10, ne11, ne11_pad, ne12, nb11/sizeof(float), nb12/sizeof(float), nb13/sizeof(float));
        CUDA_CHECK(cudaGetLastError());
    }
    mmms_args a = {};
    a.x = (const char *) src0->data; a.y = (const half2 *) yb.get(); a.inv_scale = inv_scale; a.dst = (float *) dst->data;
    a.ne00 = ne00; a.ne01 = ne01; a.s01 = nb01; a.s02 = nb02; a.s03 = nb03;
    a.ne1 = ne11; a.ne11_pad = ne11_pad; a.ne12 = ne12; a.ne13 = ne13; a.r2 = ne12/ne02; a.r3 = ne13/ne03;
    a.s1 = nb1/sizeof(float); a.s2 = nb2/sizeof(float); a.s3 = nb3/sizeof(float);
    a.ntiles_m = (ne01 + 16*nwarps - 1)/(16*nwarps);
    a.ntiles_n = ne11_pad/bn;
    a.ntiles   = a.ntiles_m*a.ntiles_n*ne12*ne13;
#define MMMS_FP8_CASE(k_) \
    case GGML_TYPE_MS_C##k_: \
        if (nwarps == 16) { mul_mat_ms_c_fp8_launch<k_, 16, bn>(ctx, a); } else { mul_mat_ms_c_fp8_launch<k_, 8, bn>(ctx, a); } \
        break;
    switch (src0->type) {
        MMMS_FP8_CASE(1) MMMS_FP8_CASE(2) MMMS_FP8_CASE(3) MMMS_FP8_CASE(4) MMMS_FP8_CASE(5) MMMS_FP8_CASE(6)
        default:
            GGML_ABORT("fatal error");
    }
#undef MMMS_FP8_CASE
    CUDA_CHECK(cudaGetLastError());
}

#define MMMS_GLU_MAX_DK 2 // gate/up types of a fused pair: up to MMMS_GLU_MAX_DK bits apart

// the bits per weight k of an MS_C type (0: not MS_C)
static int mmms_type_bits(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_MS_C1: return 1;
        case GGML_TYPE_MS_C2: return 2;
        case GGML_TYPE_MS_C3: return 3;
        case GGML_TYPE_MS_C4: return 4;
        case GGML_TYPE_MS_C5: return 5;
        case GGML_TYPE_MS_C6: return 6;
        default:              return 0;
    }
}

// The INT8 path needs cuBLASLt (CUDA 11.8+, the cublaslt_handle of the context) and sm_80 PTX: NVIDIA CUDA builds only;
// HIP and MUSA builds get the stubs at the end of the section (INT8 off). GGML_CUDA_NO_MMMS_INT8 compiles it out.
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080 && !defined(GGML_CUDA_NO_MMMS_INT8)
#define MMMS_INT8_AVAILABLE
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080 && !defined(GGML_CUDA_NO_MMMS_INT8)

#if defined(MMMS_INT8_AVAILABLE)

// ---- INT8 tensor core path for dense MS prompt matmuls (on by default, GGML_CUDA_MMMS_INT8=0 turns it off; LOSSY) ----
// W8A8: int8 x int8 products with int32 sums (mma.m16n8k32.s8, Ampere and newer: twice the FP8 rate with f32 sums on GeForce
// Ada, four times the f16 rate), one f32 scale per weight row and per column (token):
//  - weights: w = f16(v*d), the values of the exact path, s_w = max|w| of the row/127 (the true row max of the decoded weights,
//    mmms_i8_weight_scales: a pre-pass per tensor, cached), q_w = clamp(rint(w/s_w), -127, 127);
//  - activations: the f32 src1 (the rotated activations where the model rotates them), s_y = max|y| of the column/127,
//    q_y = clamp(rint(y/s_y), -127, 127);
//  - output: ((float) sum_k q_w*q_y)*s_w*s_y, f32, in that order. The int32 sum is exact for K <= MMMS_I8_MAX_K.
// rint rounds to nearest even, y/s and w/s are f32 divisions rounded to nearest (IEEE). The scales are s = max*(1.0f/127.0f),
// the product with the rounded reciprocal: what max/127.0f compiles to with -use_fast_math (the flags of ggml-cuda, so the
// measurement emulation GGML_CUDA_MMMS_EMU_W8=2, GGML_CUDA_MMMS_EMU_A8=8 has the same scales); the IEEE quotient differs from it
// in about 4.5% of the cases (1 ulp).
// The clamp never binds (|w| <= max), it is kept for the activations only. A zero row or column has s = 0 and gives 0; a column
// whose max is not finite gives nan.
// Tiles, stream-k split and the k order of the activations (y8) are those of the FP8 path (mul_mat_ms_c_fp8, mmms_convert_y8).
#define MMMS_I8_MAX_K 131072 // 127*127*K < 2^31

static __device__ __forceinline__ void mmms_mma_i8(int (&d)[4],
        const uint32_t a0, const uint32_t a1, const uint32_t a2, const uint32_t a3, const uint32_t b0, const uint32_t b1) {
#if defined(AMPERE_MMA_AVAILABLE)
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    GGML_UNUSED_VARS(d, a0, a1, a2, a3, b0, b1);
    NO_DEVICE_CODE;
#endif // defined(AMPERE_MMA_AVAILABLE)
}

// The weights f0 = (w0, w1), f1 = (w2, w3) (f16) as int8 q = rint(w/s) in bytes 0 .. 3, the fast way: rint(w*r) with r = 1/s
// rounded, from the low byte of fma(w, r, 1.5*2^23) (exact for |w*r| < 2^22). |w*r - w/s| <= 7.6e-6 and the f32 quotient is
// within 7.6e-6 of w/s (|w/s| <= 127.5), so the result is rint(w/s) unless w*r is within 2^-14 of a half integer: then near is
// set and the caller takes mmms_i8x4_exact (rare). The clamp to -127 .. 127 never binds (|w| <= the row max). s = 0 (a zero
// row): r = 0, q = 0.
// dmax: the running max of |w*r - rint(w*r)|; near a tie when it exceeds MMMS_I8_NEAR
#define MMMS_I8_NEAR (0.5f - 6.103515625e-05f)
static __device__ __forceinline__ uint32_t mmms_i8x4_fast(const uint32_t f0, const uint32_t f1, const float r, float & dmax) {
    const float2 a = __half22float2(*(const half2 *) &f0);
    const float2 b = __half22float2(*(const half2 *) &f1);
    const float v[4] = {a.x, a.y, b.x, b.y};
    uint32_t u[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float m = fmaf(v[e], r, 12582912.0f);
        const float c = m - 12582912.0f;
        dmax = fmaxf(dmax, fabsf(fmaf(v[e], r, -c)));
        u[e] = __float_as_uint(m);
    }
    return __byte_perm(__byte_perm(u[0], u[1], 0x0040), __byte_perm(u[2], u[3], 0x0040), 0x5410);
}

// the same with the IEEE quotient: q = rint(w/s)
static __device__ __forceinline__ uint32_t mmms_i8x4_exact(const uint32_t f0, const uint32_t f1, const float s) {
    const float2 a = __half22float2(*(const half2 *) &f0);
    const float2 b = __half22float2(*(const half2 *) &f1);
    const int q0 = __float2int_rn(__fdiv_rn(a.x, s));
    const int q1 = __float2int_rn(__fdiv_rn(a.y, s));
    const int q2 = __float2int_rn(__fdiv_rn(b.x, s));
    const int q3 = __float2int_rn(__fdiv_rn(b.y, s));
    return __byte_perm(__byte_perm(q0, q1, 0x0040), __byte_perm(q2, q3, 0x0040), 0x5410);
}

static __device__ __forceinline__ uint32_t mmms_i8x4(const uint32_t f0, const uint32_t f1, const float s, const float r) {
    float dmax = 0.0f;
    const uint32_t q = mmms_i8x4_fast(f0, f1, r, dmax);
    return dmax > MMMS_I8_NEAR ? mmms_i8x4_exact(f0, f1, s) : q;
}

// the scale s_w = max|f16(v*d)|/127 of each row of a weight tensor at s[row], 1/s_w (rounded) at s[nrows + row]; one warp per
// row, lane 4*c + t decodes the 16 states of thread t in chunk c of every block (as the matmul kernels do)
#define MMMS_I8_SCALES_NT 256
template <int k>
static __global__ void __launch_bounds__(MMMS_I8_SCALES_NT)
mmms_i8_row_scales(const char * __restrict__ x, float * __restrict__ s, const int64_t nrows, const int nblocks, const int64_t s01) {
    using bl = mmms_block<k>;
    const int64_t row = (int64_t) blockIdx.x*(MMMS_I8_SCALES_NT/WARP_SIZE) + threadIdx.x/WARP_SIZE;
    if (row >= nrows) {
        return;
    }
    const int lane = threadIdx.x % WARP_SIZE;
    const int c    = lane/4;
    const int t    = lane%4;
    const char * xr = x + row*s01;
    float m = 0.0f;
    for (int ib = 0; ib < nblocks; ++ib) {
        uint32_t w[bl::nwl];
        uint32_t wn[bl::nwn];
        mmms_load_words<k>(xr, ib, c, t, w);
        mmms_prep<k>(w, c, t, wn);
        const half2 d = mmms_load_d(xr, ib, bl::bs);
        static_for<0, 4>([&](auto s_) {
            constexpr int st = decltype(s_)::value;
            uint32_t f0, f1;
            mmms_decode_step<k, st>(wn, d, f0, f1);
            const float2 v0 = __half22float2(*(const half2 *) &f0);
            const float2 v1 = __half22float2(*(const half2 *) &f1);
            m = fmaxf(m, fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v1.x), fabsf(v1.y))));
        });
    }
    m = warp_reduce_max(m);
    if (lane == 0) {
        const float sw = m > 0.0f && isfinite(m) ? m*(1.0f/127.0f) : 0.0f;
        s[row]         = sw;
        s[nrows + row] = sw > 0.0f ? __frcp_rn(sw) : 0.0f;
    }
}

// y as int8 in the k order of mmms_convert_y8, one block per column, s_y of the column in scale (0 for the padding columns).
// bt = 0: column-major (column col at col*ne10); bt > 0: tile-major in tiles of bt columns (ne11_pad % bt == 0): the 64 k
// values of chunk c of column col at ((col/bt*(ne10/64) + c)*bt + col%bt)*64, so the tile of a chunk is contiguous.
#define MMMS_I8_QUANT_NT 256
static __global__ void __launch_bounds__(MMMS_I8_QUANT_NT)
mmms_i8_quantize_y(const float * __restrict__ x, uint4 * __restrict__ y, float * __restrict__ scale,
        const int ne10, const int ne11, const int ne11_pad, const int ne12, const int64_t s11, const int64_t s12, const int64_t s13,
        const int bt) {
    const int64_t col = blockIdx.x;
    const int     i11 = col % ne11_pad;
    const int     i12 = (col / ne11_pad) % ne12;
    const int64_t i13 = (col / ne11_pad) / ne12;
    const int     tid = threadIdx.x;

    // 16 byte piece iq of the column (4 per chunk)
    auto piece = [&](const int iq) -> uint4 & {
        if (bt == 0) {
            return y[col*(ne10/16) + iq];
        }
        return y[((col/bt*(ne10/MMMS_BK) + iq/4)*bt + col%bt)*4 + iq%4];
    };
    if (i11 >= ne11) {
        for (int iq = tid; iq < ne10/16; iq += MMMS_I8_QUANT_NT) {
            piece(iq) = make_uint4(0, 0, 0, 0);
        }
        if (tid == 0) {
            scale[col] = 0.0f;
        }
        return;
    }
    const float * xc = x + i13*s13 + i12*s12 + i11*s11;

    float amax = 0.0f;
    for (int i = tid; i < ne10; i += MMMS_I8_QUANT_NT) {
        amax = fmaxf(amax, fabsf(xc[i]));
    }
    amax = warp_reduce_max(amax);
    __shared__ float amax_warp[MMMS_I8_QUANT_NT/WARP_SIZE];
    if (tid % WARP_SIZE == 0) {
        amax_warp[tid / WARP_SIZE] = amax;
    }
    __syncthreads();
    amax = 0.0f;
#pragma unroll
    for (int w = 0; w < MMMS_I8_QUANT_NT/WARP_SIZE; ++w) {
        amax = fmaxf(amax, amax_warp[w]);
    }
    const float s  = amax*(1.0f/127.0f);
    const bool  ok = s > 0.0f && isfinite(s);
    if (tid == 0) {
        scale[col] = ok || s == 0.0f ? s : NAN;
    }

    // 16 byte piece iq: group G = iq/4, q = iq%4 = 2*s + h: k values 64*G + 16*t + 8*s + 4*h + e, t, e = 0..3
    for (int iq = tid; iq < ne10/16; iq += MMMS_I8_QUANT_NT) {
        const int G = iq / 4;
        const int q = iq % 4;
        const float * xq = xc + 64*G + 8*(q/2) + 4*(q%2);
        uint32_t w[4];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            int v[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                v[e] = ok ? min(max(__float2int_rn(__fdiv_rn(xq[16*t + e], s)), -127), 127) : 0;
            }
            w[t] = __byte_perm(__byte_perm(v[0], v[1], 0x0040), __byte_perm(v[2], v[3], 0x0040), 0x5410);
        }
        piece(iq) = make_uint4(w[0], w[1], w[2], w[3]);
    }
}

// the weight row of row pointer xr (contiguous weights)
static __device__ __forceinline__ int64_t mmms_i8_row(const mmms_args & a, const char * xr) {
    return (xr - a.x)/a.s01;
}

// dense tile kernel as mul_mat_ms_c_fp8<k, nwarps, bn> (same tiles, stream-k split, part layout), INT8 operands, int32 sums
template <int k, int nwarps, int bn>
static __global__ void __launch_bounds__(nwarps*WARP_SIZE)
mul_mat_ms_c_i8(const mmms_args a) {
#if defined(AMPERE_MMA_AVAILABLE)
    using bl = mmms_block<k>;
    constexpr int bm      = 16*nwarps;
    constexpr int nthr    = nwarps*WARP_SIZE;
    constexpr int ntn     = bn/8;
    constexpr int npieces = bn*MMMS_BK/16;
    constexpr int cpb     = QK_MS/MMMS_BK;
    constexpr int sbytes  = bn*MMMS_SROW8;
    static_assert(ntn % 2 == 0 && npieces % nthr == 0, "bad tile");

    extern __shared__ half2 tile_y[];
    const unsigned int ty0 = (unsigned int) __cvta_generic_to_shared(tile_y);

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp*WARP_SIZE + lane;
    const int g    = lane / 4;
    const int t    = lane % 4;

    const int     nchunks = a.ne00/MMMS_BK;
    const int64_t total   = (int64_t) a.ntiles*nchunks;
    const int64_t it_end  = mmms_it_begin(blockIdx.x + 1, total, a.nblocks);
    int64_t it  = mmms_it_begin(blockIdx.x, total, a.nblocks);
    int     seg = 0;

    const char * y8 = (const char *) a.y;

    while (it < it_end) {
        const int tile = it / nchunks;
        const int kc0  = it % nchunks;
        const int kc1  = min((int64_t) nchunks, kc0 + (it_end - it));
        const int tn   = tile % a.ntiles_n;
        const int tm   = (tile / a.ntiles_n) % a.ntiles_m;
        const int iz   = tile / (a.ntiles_n*a.ntiles_m);
        const int i12  = iz % a.ne12;
        const int i13  = iz / a.ne12;
        const int col0 = tn*bn;
        const int row0 = tm*bm + 16*warp;

        const char * x0 = a.x + (i13/a.r3)*a.s03 + (i12/a.r2)*a.s02;
        const char * xa = x0 + min(row0 + g + 0, a.ne01 - 1)*a.s01;
        const char * xb = x0 + min(row0 + g + 8, a.ne01 - 1)*a.s01;
        const int64_t ra = mmms_i8_row(a, xa);
        const int64_t rb = mmms_i8_row(a, xb);
        const float sa  = a.w_scale[ra];
        const float sb  = a.w_scale[rb];
        const float rsa = a.w_scale[a.w_nrows + ra];
        const float rsb = a.w_scale[a.w_nrows + rb];

        const char * yz = y8 + ((int64_t) iz*a.ne11_pad + col0)*a.ne00;

        auto load_y = [&](const int kc) {
            const unsigned int dst_tile = ty0 + (kc % MMMS_NSTAGES)*sbytes;
#pragma unroll
            for (int i = 0; i < npieces/nthr; ++i) {
                const int p    = i*nthr + tid;
                const int col  = p / 4;
                const int part = p % 4;
                mmms_copy_16<true>(dst_tile + col*MMMS_SROW8 + 16*part, yz + (int64_t) col*a.ne00 + kc*MMMS_BK + 16*part);
            }
        };

        uint32_t wa[bl::nwl];
        uint32_t wb[bl::nwl];
        half2 da;
        half2 db;
        auto load_words = [&](const int kc) {
            const int ib = kc / cpb;
            const int c  = kc % cpb;
            mmms_load_words<k>(xa, ib, c, t, wa);
            mmms_load_words<k>(xb, ib, c, t, wb);
            da = mmms_load_d(xa, ib, bl::bs);
            db = mmms_load_d(xb, ib, bl::bs);
        };

        int acc[ntn][4];
#pragma unroll
        for (int j = 0; j < ntn; ++j) {
            acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0;
        }

        load_y(kc0);
        mmms_cp_async_commit();
        if (kc0 + 1 < kc1) {
            load_y(kc0 + 1);
        }
        mmms_cp_async_commit();
        load_words(kc0);

        for (int kc = kc0; kc < kc1; ++kc) {
            mmms_cp_async_wait<1>();
            __syncthreads();
            if (kc + 2 < kc1) {
                load_y(kc + 2);
            }
            mmms_cp_async_commit();

            uint32_t wna[bl::nwn];
            uint32_t wnb[bl::nwn];
            mmms_prep<k>(wa, kc % cpb, t, wna);
            mmms_prep<k>(wb, kc % cpb, t, wnb);
            const half2 dca = da;
            const half2 dcb = db;
            load_words(min(kc + 1, kc1 - 1));

            const unsigned int ty = ty0 + (kc % MMMS_NSTAGES)*sbytes;

            static_for<0, MMMS_BK/32>([&](auto s_) {
                constexpr int s = decltype(s_)::value;
                uint32_t f0, f1, f2, f3;
                mmms_decode_step<k, 2*s + 0>(wna, dca, f0, f1);
                const uint32_t a0 = mmms_i8x4(f0, f1, sa, rsa);
                mmms_decode_step<k, 2*s + 1>(wna, dca, f2, f3);
                const uint32_t a2 = mmms_i8x4(f2, f3, sa, rsa);
                mmms_decode_step<k, 2*s + 0>(wnb, dcb, f0, f1);
                const uint32_t a1 = mmms_i8x4(f0, f1, sb, rsb);
                mmms_decode_step<k, 2*s + 1>(wnb, dcb, f2, f3);
                const uint32_t a3 = mmms_i8x4(f2, f3, sb, rsb);
#pragma unroll
                for (int j = 0; j < ntn; j += 2) {
                    const int mi = lane / 8;
                    const int n  = 8*(j + mi/2) + lane % 8;
                    const unsigned int addr = ty + n*MMMS_SROW8 + 32*s + 16*(mi % 2);
                    uint32_t b[4];
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                        : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(addr));
                    mmms_mma_i8(acc[j + 0], a0, a1, a2, a3, b[0], b[1]);
                    mmms_mma_i8(acc[j + 1], a0, a1, a2, a3, b[2], b[3]);
                }
            });
        }

        if (kc0 == 0 && kc1 == nchunks) {
            float * dz = a.dst + i13*a.s3 + i12*a.s2;
#pragma unroll
            for (int j = 0; j < ntn; ++j) {
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const int m = tm*bm + mmms_out_row(warp, lane, l);
                    const int n = col0 + mmms_out_col(lane, j, l);
                    if (m < a.ne01 && n < a.ne1) {
                        dz[n*a.s1 + m] = (float) acc[j][l]*(l < 2 ? sa : sb)*a.inv_scale[(int64_t) iz*a.ne11_pad + n];
                    }
                }
            }
        } else {
            // the exact int32 parts, added by mul_mat_ms_c_i8_fixup (so the split does not change the result)
            int * p = (int *) a.part + ((int64_t) 2*blockIdx.x + (seg == 0 ? 0 : 1))*bm*bn;
#pragma unroll
            for (int j = 0; j < ntn; ++j) {
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    p[((warp*ntn + j)*4 + l)*WARP_SIZE + lane] = acc[j][l];
                }
            }
        }

        it += kc1 - kc0;
        seg++;
        __syncthreads();
    }
#else
    GGML_UNUSED(a);
    NO_DEVICE_CODE;
#endif // defined(AMPERE_MMA_AVAILABLE)
}

// the int32 parts of the tiles that more than one block worked on (as mul_mat_ms_c_fixup), then the scales
template <int nwarps, int bn>
static __global__ void __launch_bounds__(nwarps*WARP_SIZE)
mul_mat_ms_c_i8_fixup(const mmms_args a) {
    constexpr int bm  = 16*nwarps;
    constexpr int ntn = bn/8;

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;

    const int     tile    = blockIdx.x;
    const int     nchunks = a.ne00/MMMS_BK;
    const int64_t total   = (int64_t) a.ntiles*nchunks;
    const int64_t it0     = (int64_t) tile*nchunks;
    const int64_t it1     = it0 + nchunks;

    int b = min((int64_t) a.nblocks - 1, it0*a.nblocks/total);
    while (b > 0 && mmms_it_begin(b, total, a.nblocks) > it0) {
        b--;
    }
    while (b + 1 < a.nblocks && mmms_it_begin(b + 1, total, a.nblocks) <= it0) {
        b++;
    }
    if (mmms_it_begin(b, total, a.nblocks) <= it0 && mmms_it_begin(b + 1, total, a.nblocks) >= it1) {
        return; // done by one block
    }

    int acc[ntn][4] = {};
    for (; b < a.nblocks; ++b) {
        const int64_t bb = mmms_it_begin(b, total, a.nblocks);
        const int64_t be = mmms_it_begin(b + 1, total, a.nblocks);
        if (bb >= it1) {
            break;
        }
        if (be <= bb) {
            continue; // no iterations
        }
        const int slot = bb / nchunks == tile ? 0 : 1; // first or last tile of block b
        const int * p = (const int *) a.part + ((int64_t) 2*b + slot)*bm*bn;
#pragma unroll
        for (int j = 0; j < ntn; ++j) {
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                acc[j][l] += p[((warp*ntn + j)*4 + l)*WARP_SIZE + lane];
            }
        }
    }

    const int tn  = tile % a.ntiles_n;
    const int tm  = (tile / a.ntiles_n) % a.ntiles_m;
    const int iz  = tile / (a.ntiles_n*a.ntiles_m);
    const int i12 = iz % a.ne12;
    const int i13 = iz / a.ne12;
    const char * x0 = a.x + (i13/a.r3)*a.s03 + (i12/a.r2)*a.s02;
    float * dz = a.dst + i13*a.s3 + i12*a.s2;
#pragma unroll
    for (int j = 0; j < ntn; ++j) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int m = tm*bm + mmms_out_row(warp, lane, l);
            const int n = tn*bn + mmms_out_col(lane, j, l);
            if (m < a.ne01 && n < a.ne1) {
                const float sw = a.w_scale[mmms_i8_row(a, x0 + m*a.s01)];
                dz[n*a.s1 + m] = (float) acc[j][l]*sw*a.inv_scale[(int64_t) iz*a.ne11_pad + n];
            }
        }
    }
}

template <int k, int nwarps, int bn>
static void mul_mat_ms_c_i8_launch(ggml_backend_cuda_context & ctx, mmms_args a) {
    cudaStream_t stream = ctx.stream();
    constexpr size_t nbytes_shared = MMMS_NSTAGES*bn*MMMS_SROW8;
    auto kernel = mul_mat_ms_c_i8<k, nwarps, bn>;
    CUDA_SET_SHARED_MEMORY_LIMIT(kernel, nbytes_shared);

    const int id = ggml_cuda_get_device();
    static int occupancy[GGML_CUDA_MAX_DEVICES] = {0};
    if (occupancy[id] == 0) {
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy[id], kernel, nwarps*WARP_SIZE, nbytes_shared));
        occupancy[id] = std::max(occupancy[id], 1);
    }
    const int nslots = ggml_cuda_info().devices[id].nsm*occupancy[id];

    const int    nchunks = a.ne00/MMMS_BK;
    const double eff     = (double) a.ntiles/((a.ntiles + nslots - 1)/nslots*nslots);
    const bool   use_sk  = eff < 0.98 && (a.ntiles >= nslots || nchunks >= 64 || bn <= 64 || 2*a.ntiles <= nslots);

    const dim3 block(WARP_SIZE, nwarps, 1);
    if (!use_sk) {
        a.nblocks = a.ntiles;
        kernel<<<a.ntiles, block, nbytes_shared, stream>>>(a);
        return;
    }
    const int64_t total = (int64_t) a.ntiles*nchunks;
    a.nblocks = (int) std::max<int64_t>(1, std::min<int64_t>(nslots, total/MMMS_SK_MIN_CHUNKS));
    ggml_cuda_pool_alloc<int> part(ctx.pool(), (size_t) 2*a.nblocks*16*nwarps*bn);
    a.part = (float *) part.get();
    kernel<<<a.nblocks, block, nbytes_shared, stream>>>(a);
    mul_mat_ms_c_i8_fixup<nwarps, bn><<<a.ntiles, block, 0, stream>>>(a);
}

// Warp-specialized INT8 kernel (the default INT8 kernel; GGML_CUDA_MMMS_INT8_KERNEL=1 selects mul_mat_ms_c_i8 above).
// Same arithmetic, operand values and output as mul_mat_ms_c_i8 (bit for bit): only who decodes and the tile change.
// Tile: bm rows x bn columns. Warps 0 .. 7 run the mma (bm/32 x 256/bm warps, warp tile 32 rows x bn/(256/bm) columns),
// the producer warps after them decode the weights of the tile and copy the y8 tile:
//  - a producer thread decodes rpt runs of 16 weights of one row per chunk (the runs t of the threads of
//    mul_mat_ms_c_i8), rounds them to int8 and stores them in an smem stage: row r holds the 4 words of step (s, h) at byte
//    32*s + 16*h, word t (the A fragment order of mma.m16n8k32 with the k order of y8). The code words of the next chunk
//    are loaded into registers while the current chunk is decoded;
//  - y8 is stored tile-major (mmms_i8_quantize_y with bt = bn): the tile of a chunk, bn columns x 64 bytes, is contiguous
//    and is copied with cp.async;
//  - MMMS_I8W_NS stages; per stage a "full" barrier (the producers arrive, the mma warps sync) and an "empty" barrier (the
//    mma warps arrive, the producers sync before they refill it). barrier.sync / barrier.arrive without .aligned, with the
//    thread count of both roles: the two roles reach them from different code. No block-wide barrier after the role split;
//  - each block works through its range of (tile, chunk) iterations as mul_mat_ms_c_i8 does (stream-k parts as int32).
// glu (gate/up fusion; gate and up may be of different MS types, up to MMMS_GLU_MAX_DK bits apart): rows 32*i + 0..15 of the
// tile are the gate rows 16*i + 0..15 of the output tile (bm/2 rows), rows 32*i + 16..31 the same rows of the up weights, so
// m tile 0 of an mma warp holds gate sums and m tile 1 the up sums of the same outputs; the tile is written as glu(gate, up)
// (each as the unfused matmul would write it). A producer warp is all gate or all up rows and decodes its own type.
#define MMMS_I8W_NMW  8   // mma warps
#define MMMS_I8W_NS   3
#define MMMS_I8W_SROW (MMMS_BK + 16) // bytes per smem row of a stage (the padding avoids ldmatrix bank conflicts)

// Test builds only: -DGGML_CUDA_MMMS_I8W_WATCHDOG=<ms> (at least 100). Each block of mul_mat_ms_c_i8w gets one more warp. If
// the block makes no progress for <ms> ms of %globaltimer, that warp traps, which aborts the kernel and the process with a
// CUDA error. A barrier hang in a soak test then ends in an error instead of a wedged GPU (WDDM cannot kill a running
// kernel). Progress means the chunks done by mma warp 0 plus the worker warps that are done; both are counted in 8 bytes of
// shared memory after the stages. The watchdog warp takes part in no named barrier; the barrier counts stay those of the
// worker warps. -DGGML_CUDA_MMMS_I8W_WATCHDOG_TEST_HANG additionally makes the producers of block 0 hang before their last
// chunk, to test the watchdog itself. Release builds define neither, and the code is then unchanged.
#if defined(GGML_CUDA_MMMS_I8W_WATCHDOG)
#if GGML_CUDA_MMMS_I8W_WATCHDOG < 100
#error "GGML_CUDA_MMMS_I8W_WATCHDOG=<ms>: the no-progress timeout in milliseconds, at least 100"
#endif
#define MMMS_I8W_NWD 1 // watchdog warps per block
#else
#define MMMS_I8W_NWD 0
#endif

template <int bm, int rpt>
static constexpr __host__ __device__ int mmms_i8w_nthreads() {
    return (MMMS_I8W_NMW + bm*4/(rpt*WARP_SIZE))*WARP_SIZE;
}

template <int bm, int bn>
static constexpr size_t mmms_i8w_nbytes_shared() {
    return (size_t) MMMS_I8W_NS*(bm + bn)*MMMS_I8W_SROW + MMMS_I8W_NWD*8;
}

static __device__ __forceinline__ void mmms_bar_sync(const int id, const int nthreads) {
    asm volatile("barrier.sync %0, %1;" : : "r"(id), "r"(nthreads) : "memory");
}
static __device__ __forceinline__ void mmms_bar_arrive(const int id, const int nthreads) {
    asm volatile("barrier.arrive %0, %1;" : : "r"(id), "r"(nthreads) : "memory");
}

#if defined(GGML_CUDA_MMMS_I8W_WATCHDOG)
static __device__ __forceinline__ unsigned int mmms_wd_load(const unsigned int addr) {
    unsigned int v;
    asm volatile("ld.volatile.shared.u32 %0, [%1];" : "=r"(v) : "r"(addr) : "memory");
    return v;
}
// lane 0 of a worker warp: one more chunk (mma warp 0) or one more warp done
static __device__ __forceinline__ void mmms_wd_add(const unsigned int addr) {
    asm volatile("red.shared.add.u32 [%0], 1;" : : "r"(addr) : "memory");
}
// the watchdog warp (lane 0 watches): returns once nw worker warps are done, traps after GGML_CUDA_MMMS_I8W_WATCHDOG ms
// without progress. sW: [0] chunks done by mma warp 0, [1] worker warps done.
static __device__ void mmms_i8w_watchdog(const unsigned int sW, const unsigned int nw) {
    if (threadIdx.x % WARP_SIZE != 0) {
        return;
    }
    unsigned int prog = 0xFFFFFFFFu;
    uint64_t t0 = 0;
    for (;;) {
        const unsigned int done = mmms_wd_load(sW + 4);
        if (done >= nw) {
            return;
        }
        const unsigned int p = mmms_wd_load(sW) + done;
        uint64_t now;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
        if (p != prog) {
            prog = p;
            t0   = now;
        } else if (now - t0 > (uint64_t) GGML_CUDA_MMMS_I8W_WATCHDOG*1000000ull) {
            printf("mul_mat_ms_c_i8w watchdog: block %d made no progress for %d ms (chunks %u, warps done %u of %u), trap\n",
                (int) blockIdx.x, (int) GGML_CUDA_MMMS_I8W_WATCHDOG, mmms_wd_load(sW), done, nw);
            __trap();
        }
        __nanosleep(100000);
    }
}
#endif // defined(GGML_CUDA_MMMS_I8W_WATCHDOG)

// the part slot of value l of n tile j, m tile mi of mma warp w (stream-k parts of mul_mat_ms_c_i8w)
template <int ntn>
static __device__ __forceinline__ int64_t mmms_i8w_part_idx(const int w, const int mi, const int j, const int l, const int lane) {
    return ((((int64_t) w*2 + mi)*ntn + j)*4 + l)*WARP_SIZE + lane;
}

// writes the sums of an mma warp of mul_mat_ms_c_i8w: ((float) acc*s_w)*s_y, with glu: glu(gate, up) of m tiles 0 and 1
template <int bm, int bn, int ntn, bool glu>
static __device__ __forceinline__ void mmms_i8w_store(const mmms_args & a, const int (&acc)[2][ntn][4],
        const int tm, const int tn, const int iz, const int wm, const int wnn, const int g, const int t) {
    constexpr int bmo = glu ? bm/2 : bm;
    constexpr int wtn = ntn*8;
    const int i12 = iz % a.ne12;
    const int i13 = iz / a.ne12;
    const int64_t r0 = mmms_i8_row(a, a.x + (i13/a.r3)*a.s03 + (i12/a.r2)*a.s02);
    const int64_t r0u = glu ? (a.x_up + (i13/a.r3)*a.s03_up + (i12/a.r2)*a.s02_up - a.x_up)/a.s01_up : 0;
    float * dz = a.dst + i13*a.s3 + i12*a.s2;
#pragma unroll
    for (int mi = 0; mi < (glu ? 1 : 2); ++mi) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int m = tm*bmo + (glu ? wm*16 : wm*32 + mi*16) + g + 8*h;
            if (m >= a.ne01) {
                continue;
            }
            const float sw  = a.w_scale[r0 + m];
            const float swu = glu ? a.w_scale_up[r0u + m] : 0.0f;
            GGML_UNUSED(swu);
#pragma unroll
            for (int j = 0; j < ntn; ++j) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int n = tn*bn + wnn*wtn + 8*j + 2*t + e;
                    if (n < a.ne1) {
                        const float sy = a.inv_scale[(int64_t) iz*a.ne11_pad + n];
                        const float v  = (float) acc[mi][j][2*h + e]*sw*sy;
                        if constexpr (glu) {
                            const float vu = (float) acc[1][j][2*h + e]*swu*sy;
                            dz[n*a.s1 + m] = ggml_cuda_op_glu_single((ggml_glu_op) a.glu_op, v, vu, a.glu_limit);
                        } else {
                            dz[n*a.s1 + m] = v;
                        }
                    }
                }
            }
        }
    }
}

// the producer warps of mul_mat_ms_c_i8w for weights of MS type k (with glu: the gate or the up rows of the tile, each of its
// own type): decode A, copy B. Chunk q (iteration it0 + q) goes to stage q % NS; the y8 tile of chunk q + 1 is copied while
// chunk q is decoded (its stage is free once the mma warps are done with chunk q + 1 - NS). p: the producer thread;
// xb, s01b, s02b, s03b, wsc: the weights of its row (a.x or a.x_up), their strides and scales.
template <int k, int bm, int bn, int rpt, bool glu>
static __device__ __forceinline__ void mmms_i8w_producer(const mmms_args & a, const unsigned int sA, const unsigned int sB, const int p,
        const int64_t it0, const int64_t nq, const char * __restrict__ xb, const int64_t s01b, const int64_t s02b, const int64_t s03b,
        const float * __restrict__ wsc) {
#if defined(AMPERE_MMA_AVAILABLE)
    using bl = mmms_block<k>;
    constexpr int nmw  = MMMS_I8W_NMW;
    constexpr int nt   = mmms_i8w_nthreads<bm, rpt>();
    constexpr int npt  = nt - nmw*WARP_SIZE;   // producer threads
    constexpr int tpr  = 4/rpt;                // producer threads per row
    constexpr int cpb  = QK_MS/MMMS_BK;
    constexpr int sa   = bm*MMMS_I8W_SROW;     // bytes of an A stage
    constexpr int sb   = bn*MMMS_I8W_SROW;     // bytes of a B stage
    constexpr int npieces = bn*MMMS_BK/16;     // 16 byte pieces of a y8 tile
    constexpr int bmo  = glu ? bm/2 : bm;      // output rows of the tile

    const int nchunks = a.ne00/MMMS_BK;
    const int row  = p / tpr;               // row of the tile
    const int t0   = (p % tpr)*rpt;         // first run
    const int orow = glu ? (row/32)*16 + row % 16 : row; // output row within the tile
    const char * y8 = (const char *) a.y;

    // the y8 tile of the copy position (tile tc, chunk kcc), tile-major; advanced chunk by chunk (no division per chunk)
    int tc  = it0 / nchunks;
    int kcc = it0 % nchunks;
    const char * yc = nullptr;
    auto y_tile = [&]() {
        const int tnq = tc % a.ntiles_n;
        const int izq = tc / (a.ntiles_n*a.ntiles_m);
        yc = y8 + ((int64_t) izq*a.ne11_pad + tnq*bn)*a.ne00 + (int64_t) kcc*bn*MMMS_BK;
    };
    auto copy_y = [&](const int stage) {
        const unsigned int dB = sB + stage*sb;
#pragma unroll
        for (int i = 0; i < npieces/npt; ++i) {
            const int pc = i*npt + p;
            mmms_copy_16<true>(dB + (pc/4)*MMMS_I8W_SROW + 16*(pc%4), yc + 16*pc);
        }
        yc += bn*MMMS_BK;
        if (++kcc == nchunks) {
            kcc = 0;
            tc++;
            y_tile();
        }
    };
    y_tile();
    copy_y(0);
    mmms_cp_async_commit();
    int td = it0 / nchunks; // decode position (tile td, chunk kc)
    int kc = it0 % nchunks;
    int stq = 0;            // stage of chunk q

    const char * xr = nullptr;
    float sw = 0.0f;
    float rw = 0.0f;
    uint32_t w[rpt][bl::nwl];
    half2 d;
    auto load_words = [&](const int kc) {
        const int ib = kc / cpb;
        const int c  = kc % cpb;
#pragma unroll
        for (int i = 0; i < rpt; ++i) {
            mmms_load_words<k>(xr, ib, c, t0 + i, w[i]);
        }
        d = mmms_load_d(xr, ib, bl::bs);
    };

    for (int64_t q = 0; q < nq; ++q) {
#if defined(GGML_CUDA_MMMS_I8W_WATCHDOG) && defined(GGML_CUDA_MMMS_I8W_WATCHDOG_TEST_HANG)
        if (blockIdx.x == 0 && q + 1 == nq) {
            for (;;) {
                __nanosleep(1000000); // the forced hang: chunk nq - 1 of block 0 never arrives
            }
        }
#endif
        if (q == 0 || kc == 0) {
            const int tile = td;
            const int tm   = (tile / a.ntiles_n) % a.ntiles_m;
            const int iz   = tile / (a.ntiles_n*a.ntiles_m);
            const int i12  = iz % a.ne12;
            const int i13  = iz / a.ne12;
            xr = xb + (i13/a.r3)*s03b + (i12/a.r2)*s02b + min(tm*bmo + orow, a.ne01 - 1)*s01b;
            const int64_t r = (xr - xb)/s01b; // weight row (contiguous weights)
            sw = wsc[r];
            rw = wsc[a.w_nrows + r];
            load_words(kc);
        }

        const int stn = stq + 1 == MMMS_I8W_NS ? 0 : stq + 1; // stage of chunk q + 1
        if (q + 1 < nq) {
            if (q + 1 >= MMMS_I8W_NS) {
                mmms_bar_sync(1 + MMMS_I8W_NS + stn, nt); // the mma warps are done with chunk q + 1 - NS
            }
            copy_y(stn);
        }
        mmms_cp_async_commit();

        uint32_t wn_[rpt][bl::nwn];
#pragma unroll
        for (int i = 0; i < rpt; ++i) {
            mmms_prep<k>(w[i], kc % cpb, t0 + i, wn_[i]);
        }
        const half2 dc = d;
        if (kc + 1 < nchunks && q + 1 < nq) {
            load_words(kc + 1);
        }

        // the weights straight-line (independent chains), the exact rounding only for a chunk with a near tie
        uint32_t f[rpt][8]; // [run][2*step + half]
        uint32_t o[4][rpt]; // [step][run]
        float dmax = 0.0f;
#pragma unroll
        for (int i = 0; i < rpt; ++i) {
            static_for<0, 4>([&](auto s_) {
                constexpr int s = decltype(s_)::value;
                mmms_decode_step<k, s>(wn_[i], dc, f[i][2*s + 0], f[i][2*s + 1]);
            });
        }
#pragma unroll
        for (int i = 0; i < rpt; ++i) {
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                o[s][i] = mmms_i8x4_fast(f[i][2*s + 0], f[i][2*s + 1], rw, dmax);
            }
        }
        if (dmax > MMMS_I8_NEAR) {
#pragma unroll
            for (int i = 0; i < rpt; ++i) {
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    o[s][i] = mmms_i8x4_exact(f[i][2*s + 0], f[i][2*s + 1], sw);
                }
            }
        }
        const int st = stq;
        const unsigned int dA = sA + st*sa + row*MMMS_I8W_SROW + 4*t0;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            if constexpr (rpt == 4) {
                asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};"
                    : : "r"(dA + 16*s), "r"(o[s][0]), "r"(o[s][1]), "r"(o[s][2]), "r"(o[s][3]) : "memory");
            } else if constexpr (rpt == 2) {
                asm volatile("st.shared.v2.u32 [%0], {%1, %2};" : : "r"(dA + 16*s), "r"(o[s][0]), "r"(o[s][1]) : "memory");
            } else {
                asm volatile("st.shared.u32 [%0], %1;" : : "r"(dA + 16*s), "r"(o[s][0]) : "memory");
            }
        }
        mmms_cp_async_wait<1>(); // the y8 tile of chunk q (the copy of chunk q + 1 may still run)
        mmms_bar_arrive(1 + st, nt); // chunk q is in stage st
        stq = stn;
        if (++kc == nchunks) {
            kc = 0;
            td++;
        }
    }
#else
    GGML_UNUSED_VARS(a, sA, sB, p, it0, nq, xb, s01b, s02b, s03b, wsc);
    NO_DEVICE_CODE;
#endif // defined(AMPERE_MMA_AVAILABLE)
}

// k_up: the MS type of the up weights with glu (gate and up of different types: the gate and the up producer warps decode
// their own type; the barriers and the mma warps do not depend on it), 0 without glu
template <int k, int bm, int bn, int rpt, int k_up>
static __global__ void __launch_bounds__(mmms_i8w_nthreads<bm, rpt>() + MMMS_I8W_NWD*WARP_SIZE, 1)
mul_mat_ms_c_i8w(const mmms_args a) {
#if defined(AMPERE_MMA_AVAILABLE)
    constexpr bool glu = k_up != 0;
    constexpr int nmw  = MMMS_I8W_NMW;
    constexpr int wmw  = bm/32;                // mma warps along m
    constexpr int wnw  = nmw/wmw;              // mma warps along n
    constexpr int nt   = mmms_i8w_nthreads<bm, rpt>();
    constexpr int npt  = nt - nmw*WARP_SIZE;   // producer threads
    constexpr int tpr  = 4/rpt;                // producer threads per row
    constexpr int wtn  = bn/wnw;               // columns per mma warp
    constexpr int ntn  = wtn/8;                // n8 tiles per mma warp
    constexpr int sa   = bm*MMMS_I8W_SROW;     // bytes of an A stage
    constexpr int sb   = bn*MMMS_I8W_SROW;     // bytes of a B stage
    constexpr int npieces = bn*MMMS_BK/16;     // 16 byte pieces of a y8 tile
    static_assert(wmw*wnw == nmw && ntn % 2 == 0 && npieces % npt == 0 && npt == bm*tpr, "bad tile");
    static_assert(!glu || tpr*16 % WARP_SIZE == 0, "glu: a producer warp is all gate or all up");

    extern __shared__ half2 tile_y[];
    const unsigned int sA = (unsigned int) __cvta_generic_to_shared(tile_y);
    const unsigned int sB = sA + MMMS_I8W_NS*sa;

    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;

    const int     nchunks = a.ne00/MMMS_BK;
    const int64_t total   = (int64_t) a.ntiles*nchunks;
    const int64_t it0     = mmms_it_begin(blockIdx.x, total, a.nblocks);
    const int64_t it_end  = mmms_it_begin(blockIdx.x + 1, total, a.nblocks);
    const int64_t nq      = it_end - it0; // chunks of this block

#if defined(GGML_CUDA_MMMS_I8W_WATCHDOG)
    const unsigned int sW = sB + MMMS_I8W_NS*sb; // the watchdog words
    if (threadIdx.x < 2) {
        asm volatile("st.shared.u32 [%0], 0;" : : "r"(sW + 4*threadIdx.x) : "memory");
    }
    __syncthreads(); // all warps incl. the watchdog, before the role split
    if (warp == nt/WARP_SIZE) {
        mmms_i8w_watchdog(sW, nt/WARP_SIZE);
        return;
    }
#define MMMS_I8W_WD_DONE() do { __syncwarp(); if (lane == 0) { mmms_wd_add(sW + 4); } } while (0)
#else
#define MMMS_I8W_WD_DONE() do { } while (0)
#endif

    if (warp >= nmw) {
        // ---- producers (with glu: rows 32*i + 16..31 of the tile are up rows)
        const int p = threadIdx.x - nmw*WARP_SIZE;
        if constexpr (glu) {
            if ((p / tpr) % 32 >= 16) {
                mmms_i8w_producer<k_up, bm, bn, rpt, glu>(a, sA, sB, p, it0, nq, a.x_up, a.s01_up, a.s02_up, a.s03_up, a.w_scale_up);
                MMMS_I8W_WD_DONE();
                return;
            }
        }
        mmms_i8w_producer<k, bm, bn, rpt, glu>(a, sA, sB, p, it0, nq, a.x, a.s01, a.s02, a.s03, a.w_scale);
        MMMS_I8W_WD_DONE();
        return;
    }

    // ---- mma warps
    const int wm  = warp % wmw; // rows wm*32 .. +31 of the tile
    const int wnn = warp / wmw; // columns wnn*wtn .. of the tile
    const int g   = lane / 4;
    const int t   = lane % 4;

    int64_t it  = it0;
    int64_t q   = 0;
    int     seg = 0;
    while (it < it_end) {
        const int tile = it / nchunks;
        const int kc0  = it % nchunks;
        const int kc1  = min((int64_t) nchunks, kc0 + (it_end - it));
        const int tn   = tile % a.ntiles_n;
        const int tm   = (tile / a.ntiles_n) % a.ntiles_m;
        const int iz   = tile / (a.ntiles_n*a.ntiles_m);

        int acc[2][ntn][4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int j = 0; j < ntn; ++j) {
                acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0;
            }
        }

        for (int kc = kc0; kc < kc1; ++kc, ++q) {
            const int st = q % MMMS_I8W_NS;
            mmms_bar_sync(1 + st, nt);
            const unsigned int tA = sA + st*sa + (wm*32 + (lane % 8) + 8*((lane / 8) % 2))*MMMS_I8W_SROW + 16*(lane / 16);
            const unsigned int tB = sB + st*sb + (wnn*wtn + lane % 8 + 8*(lane / 16))*MMMS_I8W_SROW + 16*((lane / 8) % 2);
#pragma unroll
            for (int s = 0; s < MMMS_BK/32; ++s) {
                uint32_t af[2][4];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                        : "=r"(af[mi][0]), "=r"(af[mi][1]), "=r"(af[mi][2]), "=r"(af[mi][3])
                        : "r"(tA + mi*16*MMMS_I8W_SROW + 32*s));
                }
#pragma unroll
                for (int j = 0; j < ntn; j += 2) {
                    uint32_t b[4];
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                        : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(tB + 8*j*MMMS_I8W_SROW + 32*s));
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        mmms_mma_i8(acc[mi][j + 0], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b[0], b[1]);
                        mmms_mma_i8(acc[mi][j + 1], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b[2], b[3]);
                    }
                }
            }
            if (q + MMMS_I8W_NS < nq) {
                mmms_bar_arrive(1 + MMMS_I8W_NS + st, nt); // stage st may be refilled
            }
#if defined(GGML_CUDA_MMMS_I8W_WATCHDOG)
            if (threadIdx.x == 0) {
                mmms_wd_add(sW);
            }
#endif
        }

        if (kc0 == 0 && kc1 == nchunks) {
            mmms_i8w_store<bm, bn, ntn, glu>(a, acc, tm, tn, iz, wm, wnn, g, t);
        } else {
            int * pp = (int *) a.part + ((int64_t) 2*blockIdx.x + (seg == 0 ? 0 : 1))*bm*bn;
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int j = 0; j < ntn; ++j) {
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        pp[mmms_i8w_part_idx<ntn>(warp, mi, j, l, lane)] = acc[mi][j][l];
                    }
                }
            }
        }
        it += kc1 - kc0;
        seg++;
    }
    MMMS_I8W_WD_DONE();
#undef MMMS_I8W_WD_DONE
#else
    GGML_UNUSED(a);
    NO_DEVICE_CODE;
#endif // defined(AMPERE_MMA_AVAILABLE)
}

// the int32 parts of the split tiles of mul_mat_ms_c_i8w (one block of its mma warps per tile), then the scales
template <int bm, int bn, bool glu>
static __global__ void __launch_bounds__(MMMS_I8W_NMW*WARP_SIZE)
mul_mat_ms_c_i8w_fixup(const mmms_args a) {
    constexpr int wmw = bm/32;
    constexpr int wnw = MMMS_I8W_NMW/wmw;
    constexpr int wtn = bn/wnw;
    constexpr int ntn = wtn/8;

    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    const int wm   = warp % wmw;
    const int wnn  = warp / wmw;
    const int g    = lane / 4;
    const int t    = lane % 4;

    const int     tile    = blockIdx.x;
    const int     nchunks = a.ne00/MMMS_BK;
    const int64_t total   = (int64_t) a.ntiles*nchunks;
    const int64_t it0     = (int64_t) tile*nchunks;
    const int64_t it1     = it0 + nchunks;

    int b = min((int64_t) a.nblocks - 1, it0*a.nblocks/total);
    while (b > 0 && mmms_it_begin(b, total, a.nblocks) > it0) {
        b--;
    }
    while (b + 1 < a.nblocks && mmms_it_begin(b + 1, total, a.nblocks) <= it0) {
        b++;
    }
    if (mmms_it_begin(b, total, a.nblocks) <= it0 && mmms_it_begin(b + 1, total, a.nblocks) >= it1) {
        return; // done by one block
    }

    int acc[2][ntn][4] = {};
    for (; b < a.nblocks; ++b) {
        const int64_t bb = mmms_it_begin(b, total, a.nblocks);
        const int64_t be = mmms_it_begin(b + 1, total, a.nblocks);
        if (bb >= it1) {
            break;
        }
        if (be <= bb) {
            continue;
        }
        const int slot = bb / nchunks == tile ? 0 : 1;
        const int * pp = (const int *) a.part + ((int64_t) 2*b + slot)*bm*bn;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int j = 0; j < ntn; ++j) {
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    acc[mi][j][l] += pp[mmms_i8w_part_idx<ntn>(warp, mi, j, l, lane)];
                }
            }
        }
    }

    const int tn  = tile % a.ntiles_n;
    const int tm  = (tile / a.ntiles_n) % a.ntiles_m;
    const int iz  = tile / (a.ntiles_n*a.ntiles_m);
    mmms_i8w_store<bm, bn, ntn, glu>(a, acc, tm, tn, iz, wm, wnn, g, t);
}

// k_up: the type of a.x_up with glu (gate/up fusion), 0 without
template <int k, int bm, int bn, int rpt, int k_up = 0>
static void mul_mat_ms_c_i8w_launch(ggml_backend_cuda_context & ctx, mmms_args a) {
    constexpr bool glu = k_up != 0;
    cudaStream_t stream = ctx.stream();
    constexpr size_t nbytes_shared = mmms_i8w_nbytes_shared<bm, bn>();
    constexpr int    nt            = mmms_i8w_nthreads<bm, rpt>() + MMMS_I8W_NWD*WARP_SIZE; // threads per block
    auto kernel = mul_mat_ms_c_i8w<k, bm, bn, rpt, k_up>;
    CUDA_SET_SHARED_MEMORY_LIMIT(kernel, nbytes_shared);

    const int id = ggml_cuda_get_device();
    static int occupancy[GGML_CUDA_MAX_DEVICES] = {0};
    if (occupancy[id] == 0) {
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy[id], kernel, nt, nbytes_shared));
        occupancy[id] = std::max(occupancy[id], 1);
    }
    const int nslots = ggml_cuda_info().devices[id].nsm*occupancy[id];

    constexpr int bmo = glu ? bm/2 : bm;
    a.ntiles_m = (a.ne01 + bmo - 1)/bmo;
    a.ntiles_n = a.ne11_pad/bn;
    a.ntiles   = a.ntiles_m*a.ntiles_n*a.ne12*a.ne13;

    const int    nchunks = a.ne00/MMMS_BK;
    const double eff     = (double) a.ntiles/((a.ntiles + nslots - 1)/nslots*nslots);
    const bool   use_sk  = eff < 0.98 && (a.ntiles >= nslots || nchunks >= 64 || 2*a.ntiles <= nslots);

    if (!use_sk) {
        a.nblocks = a.ntiles;
        kernel<<<a.ntiles, nt, nbytes_shared, stream>>>(a);
        return;
    }
    const int64_t total = (int64_t) a.ntiles*nchunks;
    a.nblocks = (int) std::max<int64_t>(1, std::min<int64_t>(nslots, total/MMMS_SK_MIN_CHUNKS));
    ggml_cuda_pool_alloc<int> part(ctx.pool(), (size_t) 2*a.nblocks*bm*bn);
    a.part = (float *) part.get();
    kernel<<<a.nblocks, nt, nbytes_shared, stream>>>(a);
    mul_mat_ms_c_i8w_fixup<bm, bn, glu><<<a.ntiles, MMMS_I8W_NMW*WARP_SIZE, 0, stream>>>(a);
}

// ---- INT8 sliced pipeline (the INT8 route of 2D dense matmuls) ----
// Decode once into L2, cuBLASLt for the GEMM: the weights of a slice (a row slice; for matrices much longer in K than in M at
// small batches, a K slice of all rows) are decoded to natural-order int8 (the q_w of the kernels above, bit for bit) into
// a ring slot sized to stay in L2, on a decode stream; the cuBLASLt int8 GEMM of the slice (int32 sums, exact) runs on one of
// the GEMM streams while the next slice is decoded; a scaling pass writes ((float) acc*s_w)*s_y (with glu: glu of the gate
// and up results, gate and up rows decoded into one slot) into dst. K slices accumulate in int32 (beta 1) on two chains, the
// scaling pass adds the two (exact). Activations: natural-order int8 + s_y (mmms_i8p_quantize_y), same q_y as the kernels.
// Streams: the decode stream (highest priority) and two more GEMM streams per device, forked from and joined to the compute
// stream with events (capture-safe).
#define MMMS_I8P_NT      256
#define MMMS_I8P_UNR     2
#define MMMS_I8P_MAXS    64   // slices per matmul (event pool)

// one task of mmms_i8p_decode: nu (<= MMMS_I8P_UNR) MS blocks of type k from xr (one row, MS block jb of the slice) -> orow
// (lane 4c + t: run t of chunk c of each block, one 16-byte store per block); sw, rw: s_w and 1/s_w of the row
template <int k>
static __device__ __forceinline__ void mmms_i8p_decode_task(const char * __restrict__ xr, const float sw, const float rw,
        uint4 * orow, const int nu, const int c, const int t, const uint64_t pol_ld, const uint64_t pol_st) {
    using bl = mmms_block<k>;
    constexpr int UNR = MMMS_I8P_UNR;
    const int b0w = (32 - GGML_MS_L + k*(c*MMMS_BK + 16*t))/32; // first code word of the run
    uint32_t w[UNR][bl::nwl];
    half2 d[UNR];
#pragma unroll
    for (int u = 0; u < UNR; ++u) {
        if (u < nu) {
            const uint32_t * wp = (const uint32_t *) (xr + (int64_t) u*bl::bs);
#pragma unroll
            for (int i = 0; i < bl::nwl; ++i) {
                asm volatile("ld.global.nc.L1::evict_first.L2::cache_hint.L2::256B.u32 %0, [%1], %2;"
                    : "=r"(w[u][i]) : "l"(wp + min(b0w + i, bl::wmax)), "l"(pol_ld));
            }
            uint32_t w0;
            asm volatile("ld.global.nc.L1::evict_first.L2::cache_hint.L2::256B.u32 %0, [%1], %2;" : "=r"(w0) : "l"(wp), "l"(pol_ld));
            const uint32_t d2 = __byte_perm(w0, 0, 0x1010);
            d[u] = *(const half2 *) &d2;
        }
    }
#pragma unroll
    for (int u = 0; u < UNR; ++u) {
        if (u >= nu) {
            break;
        }
        uint32_t wn[bl::nwn];
        mmms_prep<k>(w[u], c, t, wn);
        uint32_t f[8];
        uint32_t o[4];
        float dmax = 0.0f;
        static_for<0, 4>([&](auto s_) {
            constexpr int s = decltype(s_)::value;
            mmms_decode_step<k, s>(wn, d[u], f[2*s + 0], f[2*s + 1]);
            o[s] = mmms_i8x4_fast(f[2*s + 0], f[2*s + 1], rw, dmax);
        });
        if (dmax > MMMS_I8_NEAR) {
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                o[s] = mmms_i8x4_exact(f[2*s + 0], f[2*s + 1], sw);
            }
        }
        asm volatile("st.global.L2::cache_hint.v4.b32 [%0], {%1, %2, %3, %4}, %5;"
            : : "l"(orow + u*(QK_MS/16)), "r"(o[0]), "r"(o[1]), "r"(o[2]), "r"(o[3]), "l"(pol_st) : "memory");
    }
}

// rows r0 .. r0 + rows - 1 (with glu: then the same rows of x_up), MS blocks ib0 .. ib0 + nbs - 1 -> int8 out[R][k] (ld ldo);
// one warp per (row, MMMS_I8P_UNR blocks), lane 4c + t: run t of chunk c (16 weights, one 16-byte store). L2 policies: the
// code words are read once (evict first), the decoded slot is read by the GEMM next (evict last).
// k_up: the MS type of x_up with glu (gate and up may differ: each half of the slot is decoded with its own type, scales and
// row stride; a warp is all gate or all up), 0 without glu. Blocks per SM (registers): plain k <= 4 and same-type glu k <= 5:
// 6 (40, the occupancy of checkpoint 4's kernel); mixed pairs with a 6-bit side: 4 (64); the rest: 5 (48); no spills.
template <int k, int k_up>
static __global__ void __launch_bounds__(MMMS_I8P_NT,
    (k_up == 0 && k <= 4) || (k_up == k && k <= 5) ? 6 : k_up != 0 && k_up != k && (k == 6 || k_up == 6) ? 4 : 5)
mmms_i8p_decode(const mmms_args a, int8_t * __restrict__ out, const int r0, const int rows, const int ib0, const int nbs, const int64_t ldo) {
#if defined(AMPERE_MMA_AVAILABLE) // createpolicy, the L2 cache hints: sm_80 PTX
    constexpr bool glu = k_up != 0;
    constexpr int  UNR = MMMS_I8P_UNR;
    const int lane = threadIdx.x % WARP_SIZE;
    const int c    = lane / 4;
    const int t    = lane % 4;
    const int ntr  = (nbs + UNR - 1)/UNR;
    const int64_t ntask = (int64_t) (glu ? 2*rows : rows)*ntr;
    uint64_t pol_ld;
    uint64_t pol_st;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_ld));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_st));
    for (int64_t task = (int64_t) blockIdx.x*(MMMS_I8P_NT/WARP_SIZE) + threadIdx.x/WARP_SIZE; task < ntask;
            task += (int64_t) gridDim.x*(MMMS_I8P_NT/WARP_SIZE)) {
        const int  R    = (int) (task / ntr);
        const int  jb   = (int) (task % ntr)*UNR;
        const int  nu   = min(UNR, nbs - jb);
        const bool up   = glu && R >= rows;
        const int  wrow = r0 + (up ? R - rows : R);
        uint4 * orow = (uint4 *) (out + (int64_t) R*ldo + (int64_t) jb*QK_MS) + c*(MMMS_BK/16) + t;
        if constexpr (glu) {
            if (up) {
                const char * xr = a.x_up + (int64_t) wrow*a.s01_up + (int64_t) (ib0 + jb)*mmms_block<k_up>::bs;
                mmms_i8p_decode_task<k_up>(xr, a.w_scale_up[wrow], a.w_scale_up[a.w_nrows + wrow], orow, nu, c, t, pol_ld, pol_st);
                continue;
            }
        }
        const char * xr = a.x + (int64_t) wrow*a.s01 + (int64_t) (ib0 + jb)*mmms_block<k>::bs;
        mmms_i8p_decode_task<k>(xr, a.w_scale[wrow], a.w_scale[a.w_nrows + wrow], orow, nu, c, t, pol_ld, pol_st);
    }
#else
    GGML_UNUSED_VARS(a, out, r0, rows, ib0, nbs, ldo);
    NO_DEVICE_CODE;
#endif // defined(AMPERE_MMA_AVAILABLE)
}

// the decode kernel of a (gate type k, up type k_up) pair, k_up = 0 without glu; nullptr if the pair is not instantiated
typedef void (*mmms_i8p_decode_t)(const mmms_args, int8_t *, const int, const int, const int, const int, const int64_t);
template <int k>
static mmms_i8p_decode_t mmms_i8p_decode_kernel_k(const int k_up) {
#define MMMS_I8P_DEC_CASE(ku_) \
    if constexpr (ku_ == 0 || (ku_ >= k - MMMS_GLU_MAX_DK && ku_ <= k + MMMS_GLU_MAX_DK)) { \
        if (k_up == ku_) { \
            return mmms_i8p_decode<k, ku_>; \
        } \
    }
    MMMS_I8P_DEC_CASE(0) MMMS_I8P_DEC_CASE(1) MMMS_I8P_DEC_CASE(2) MMMS_I8P_DEC_CASE(3) MMMS_I8P_DEC_CASE(4) MMMS_I8P_DEC_CASE(5)
    MMMS_I8P_DEC_CASE(6)
#undef MMMS_I8P_DEC_CASE
    return nullptr;
}
static mmms_i8p_decode_t mmms_i8p_decode_kernel(const int k, const int k_up) {
    switch (k) {
        case 1: return mmms_i8p_decode_kernel_k<1>(k_up);
        case 2: return mmms_i8p_decode_kernel_k<2>(k_up);
        case 3: return mmms_i8p_decode_kernel_k<3>(k_up);
        case 4: return mmms_i8p_decode_kernel_k<4>(k_up);
        case 5: return mmms_i8p_decode_kernel_k<5>(k_up);
        case 6: return mmms_i8p_decode_kernel_k<6>(k_up);
        default: return nullptr;
    }
}

// natural-order int8 activations y[col][ne10] (ne11_pad columns, the padding zero) and s_y per column; the q_y of
// mmms_i8_quantize_y. 2D src1.
static __global__ void __launch_bounds__(MMMS_I8_QUANT_NT)
mmms_i8p_quantize_y(const float * __restrict__ x, int8_t * __restrict__ y, float * __restrict__ scale, const int ne10, const int ne11,
        const int64_t s11) {
    const int64_t col = blockIdx.x;
    const int     tid = threadIdx.x;
    int8_t * yc = y + col*ne10;
    if (col >= ne11) {
        for (int i = 4*tid; i < ne10; i += 4*MMMS_I8_QUANT_NT) {
            *(uint32_t *) (yc + i) = 0;
        }
        if (tid == 0) {
            scale[col] = 0.0f;
        }
        return;
    }
    const float * xc = x + col*s11;
    float amax = 0.0f;
    for (int i = tid; i < ne10; i += MMMS_I8_QUANT_NT) {
        amax = fmaxf(amax, fabsf(xc[i]));
    }
    amax = warp_reduce_max(amax);
    __shared__ float amax_warp[MMMS_I8_QUANT_NT/WARP_SIZE];
    if (tid % WARP_SIZE == 0) {
        amax_warp[tid / WARP_SIZE] = amax;
    }
    __syncthreads();
    amax = 0.0f;
#pragma unroll
    for (int w = 0; w < MMMS_I8_QUANT_NT/WARP_SIZE; ++w) {
        amax = fmaxf(amax, amax_warp[w]);
    }
    const float s  = amax*(1.0f/127.0f);
    const bool  ok = s > 0.0f && isfinite(s);
    if (tid == 0) {
        scale[col] = ok || s == 0.0f ? s : NAN;
    }
    for (int i = 4*tid; i < ne10; i += 4*MMMS_I8_QUANT_NT) {
        int v[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            v[e] = ok ? min(max(__float2int_rn(__fdiv_rn(xc[i + e], s)), -127), 127) : 0;
        }
        *(uint32_t *) (yc + i) = __byte_perm(__byte_perm(v[0], v[1], 0x0040), __byte_perm(v[2], v[3], 0x0040), 0x5410);
    }
}

// dst rows r0 .. r0 + rows - 1, columns 0 .. a.ne1 - 1, from the int32 sums acc[col][ldc] (+ acc2, the second K chain):
// ((float) acc*s_w)*s_y; with glu the up sums are rows rows .. 2*rows - 1 of acc and dst = glu(gate, up). 4 rows per thread.
template <bool glu>
static __global__ void __launch_bounds__(256)
mmms_i8p_scale(const int * __restrict__ acc, const int * __restrict__ acc2, const int64_t ldc, const mmms_args a, const int r0, const int rows) {
    const int r4 = rows/4;
    const int64_t total = (int64_t) r4*a.ne1;
    for (int64_t i = (int64_t) blockIdx.x*256 + threadIdx.x; i < total; i += (int64_t) gridDim.x*256) {
        const int j = (int) (i / r4);
        const int q = (int) (i % r4)*4;
        const float sy = a.inv_scale[j];
        int4 g = *(const int4 *) (acc + j*ldc + q);
        if (acc2) {
            const int4 g2 = *(const int4 *) (acc2 + j*ldc + q);
            g.x += g2.x; g.y += g2.y; g.z += g2.z; g.w += g2.w;
        }
        const float4 sg = *(const float4 *) (a.w_scale + r0 + q);
        float4 o = make_float4((float) g.x*sg.x*sy, (float) g.y*sg.y*sy, (float) g.z*sg.z*sy, (float) g.w*sg.w*sy);
        if constexpr (glu) {
            int4 u = *(const int4 *) (acc + j*ldc + rows + q);
            if (acc2) {
                const int4 u2 = *(const int4 *) (acc2 + j*ldc + rows + q);
                u.x += u2.x; u.y += u2.y; u.z += u2.z; u.w += u2.w;
            }
            const float4 su = *(const float4 *) (a.w_scale_up + r0 + q);
            const ggml_glu_op op = (ggml_glu_op) a.glu_op;
            o.x = ggml_cuda_op_glu_single(op, o.x, (float) u.x*su.x*sy, a.glu_limit);
            o.y = ggml_cuda_op_glu_single(op, o.y, (float) u.y*su.y*sy, a.glu_limit);
            o.z = ggml_cuda_op_glu_single(op, o.z, (float) u.z*su.z*sy, a.glu_limit);
            o.w = ggml_cuda_op_glu_single(op, o.w, (float) u.w*su.w*sy, a.glu_limit);
        }
        *(float4 *) (a.dst + j*a.s1 + r0 + q) = o;
    }
}

// drops n128 L2 lines of 128 bytes from p (dead data; the contents become undefined)
static __global__ void __launch_bounds__(256)
mmms_i8p_discard(char * __restrict__ p, const int64_t n128) {
#if defined(AMPERE_MMA_AVAILABLE) // discard.global.L2: sm_80 PTX
    for (int64_t i = (int64_t) blockIdx.x*256 + threadIdx.x; i < n128; i += (int64_t) gridDim.x*256) {
        asm volatile("discard.global.L2 [%0], 128;" : : "l"(p + 128*i) : "memory");
    }
#else
    GGML_UNUSED_VARS(p, n128);
    NO_DEVICE_CODE;
#endif // defined(AMPERE_MMA_AVAILABLE)
}

// cuBLASLt int8 GEMM plan: C[n][ldc] (int32, m rows) = A[m][kk] (int8, ld kk) x B[n][kk] (int8, ld ldb), cached per shape.
// Algorithm: the candidates are the heuristic's first MMMS_I8P_TOPN algorithms and its first MMMS_I8P_TOPN_NOSPLIT without a
// split-K reduction (the heuristic tends to pick split-K "_red" tiles for the short-M, long-K slices of ffn_down, which can
// lose to a plain tile when the slices of a matmul run on 2-3 streams). Outside a stream capture, the first use of a plan
// times the candidates (on the stream of the matmul, its own buffers) and keeps the fastest, for every plan of the same
// slice shape whose n is in the same power-of-two class (n of 128 or less: one class) when cuBLASLt accepts it for that n;
// inside a capture a plan not chosen yet runs the cached choice of its class, else the heuristic's first (and is timed at its
// next use outside a capture). The choice is fixed for the process. Candidates that cuBLASLt refuses with beta 0 or beta 1 (the
// K-slice chains accumulate with beta 1) are dropped. The int32 sums are exact, so every algorithm gives the same bits (checked
// with GGML_CUDA_MMMS_INT8_LT_ALGO=<i>: the i-th valid candidate of every plan, chosen outside a capture).
// Env: GGML_CUDA_MMMS_INT8_LT_TIME=0 (the heuristic's first, as before), GGML_CUDA_MMMS_INT8_LT_ALGO=<i> (candidate i; for
// checks), GGML_CUDA_MMMS_INT8_LT_LOG=1 (print the timings).
#define MMMS_I8P_WS            (4u << 20) // cuBLASLt workspace per GEMM stream
#define MMMS_I8P_TOPN          8
#define MMMS_I8P_TOPN_NOSPLIT  4
#define MMMS_I8P_NCAND         (MMMS_I8P_TOPN + MMMS_I8P_TOPN_NOSPLIT)
struct mmms_i8p_gemm {
    int64_t m, n, kk, ldb, ldc;
    cublasLtMatmulDesc_t   op;
    cublasLtMatrixLayout_t la, lb, lc;
    cublasLtMatmulAlgo_t   algo;   // in use
    bool                   chosen; // algo is final (timed, from its class, forced, or timing off)
    int                    ncand;
    cublasLtMatmulAlgo_t   cand[MMMS_I8P_NCAND];
};
// buffers and stream of a matmul for timing its plans (outside a capture): A, B, C, workspace of the plan's shape
struct mmms_i8p_timing {
    cudaStream_t stream; const int8_t * A; const int8_t * B; int * C; void * ws;
};

static int mmms_i8p_lt_env(const char * name, const int def) {
    const char * e = getenv(name);
    return e ? atoi(e) : def;
}

static void mmms_i8p_algo_desc(const cublasLtMatmulAlgo_t & algo, char * buf, const size_t nbuf) {
    int v[7] = {-1, -1, -1, -1, -1, -1, -1};
    const cublasLtMatmulAlgoConfigAttributes_t at[7] = {CUBLASLT_ALGO_CONFIG_ID, CUBLASLT_ALGO_CONFIG_TILE_ID,
        CUBLASLT_ALGO_CONFIG_STAGES_ID, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
        CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION};
    for (int i = 0; i < 7; ++i) {
        uint32_t x = 0;
        size_t   nw = 0;
        if (cublasLtMatmulAlgoConfigGetAttribute(&algo, at[i], &x, sizeof(x), &nw) == CUBLAS_STATUS_SUCCESS) {
            v[i] = (int) x;
        }
    }
    snprintf(buf, nbuf, "algo %d tile %d stages %d splitK %d red %d swz %d opt %d", v[0], v[1], v[2], v[3], v[4], v[5], v[6]);
}

// the class of a plan for the timed choice: the slice shape and the power-of-two class of n
static std::array<int64_t, 6> mmms_i8p_gemm_class(const int id, const int64_t m, const int64_t n, const int64_t kk, const int64_t ldb,
        const int64_t ldc) {
    int64_t nc = 128;
    while (nc < n) {
        nc *= 2;
    }
    return {(int64_t) id, m, kk, ldb, ldc == m ? 0 : ldc, nc};
}

// Returns a copy, taken under the mutex: a reference into the plan list would be left dangling when a later plan of the same
// matmul reallocates the list, and the algorithm of a plan not chosen yet may be changed by another thread while it is in use
// (the descriptors are never changed after creation; the copy holds their handles).
static mmms_i8p_gemm mmms_i8p_gemm_plan(ggml_backend_cuda_context & ctx, const int64_t m, const int64_t n, const int64_t kk,
        const int64_t ldb, const int64_t ldc, const mmms_i8p_timing * tm) {
    static std::mutex                 mtx;
    static std::vector<mmms_i8p_gemm> plans[GGML_CUDA_MAX_DEVICES];
    static std::map<std::array<int64_t, 6>, cublasLtMatmulAlgo_t> classes; // the timed choice per class
    static const int lt_time = mmms_i8p_lt_env("GGML_CUDA_MMMS_INT8_LT_TIME", 1);
    static const int lt_algo = mmms_i8p_lt_env("GGML_CUDA_MMMS_INT8_LT_ALGO", -1);
    static const int lt_log  = mmms_i8p_lt_env("GGML_CUDA_MMMS_INT8_LT_LOG", 0);
    const int id = ggml_cuda_get_device();
    std::lock_guard<std::mutex> lock(mtx);
    mmms_i8p_gemm * pp = nullptr;
    for (mmms_i8p_gemm & p : plans[id]) {
        if (p.m == m && p.n == n && p.kk == kk && p.ldb == ldb && p.ldc == ldc) {
            pp = &p;
            break;
        }
    }
    if (pp == nullptr) {
        mmms_i8p_gemm p = {};
        p.m = m; p.n = n; p.kk = kk; p.ldb = ldb; p.ldc = ldc;
        CUBLAS_CHECK(cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32I, CUDA_R_32I));
        const cublasOperation_t tA = CUBLAS_OP_T;
        const cublasOperation_t tB = CUBLAS_OP_N;
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &tA, sizeof(tA)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tB, sizeof(tB)));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.la, CUDA_R_8I,  kk, m, kk));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.lb, CUDA_R_8I,  kk, n, ldb));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.lc, CUDA_R_32I, m,  n, ldc));
        cublasLtMatmulPreference_t pref;
        CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        size_t ws = MMMS_I8P_WS;
        CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
        uint32_t al = 256;
        while ((ldb*sizeof(int8_t)) % al != 0 || (kk % al) != 0) {
            al >>= 1;
        }
        CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, &al, sizeof(al)));
        cublasLtMatmulHeuristicResult_t hr[MMMS_I8P_TOPN];
        int nres = 0;
        CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(ctx.cublaslt_handle(), p.op, p.la, p.lb, p.lc, p.lc, pref, MMMS_I8P_TOPN, hr, &nres));
        GGML_ASSERT(nres > 0 && "no cuBLASLt int8 algorithm");
        for (int i = 0; i < nres; ++i) {
            if (hr[i].state == CUBLAS_STATUS_SUCCESS && hr[i].workspaceSize <= MMMS_I8P_WS) {
                p.cand[p.ncand++] = hr[i].algo;
            }
        }
        // the first ones without split-K (no reduction scheme)
        const uint32_t red_none = CUBLASLT_REDUCTION_SCHEME_NONE;
        CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &red_none, sizeof(red_none)));
        nres = 0;
        if (cublasLtMatmulAlgoGetHeuristic(ctx.cublaslt_handle(), p.op, p.la, p.lb, p.lc, p.lc, pref, MMMS_I8P_TOPN_NOSPLIT, hr, &nres) !=
                CUBLAS_STATUS_SUCCESS) {
            nres = 0;
        }
        for (int i = 0; i < nres; ++i) {
            bool dup = hr[i].state != CUBLAS_STATUS_SUCCESS || hr[i].workspaceSize > MMMS_I8P_WS;
            for (int j = 0; j < p.ncand && !dup; ++j) {
                dup = memcmp(&p.cand[j], &hr[i].algo, sizeof(cublasLtMatmulAlgo_t)) == 0;
            }
            if (!dup) {
                p.cand[p.ncand++] = hr[i].algo;
            }
        }
        CUBLAS_CHECK(cublasLtMatmulPreferenceDestroy(pref));
        GGML_ASSERT(p.ncand > 0 && "no cuBLASLt int8 algorithm");
        p.algo = p.cand[0];
        p.chosen = (lt_time == 0 && lt_algo < 0) || p.ncand == 1;
        plans[id].push_back(p);
        pp = &plans[id].back();
    }
    mmms_i8p_gemm & p = *pp;
    if (p.chosen) {
        return p;
    }
    // the timed choice of the class, if cuBLASLt takes it for this plan's n
    const std::array<int64_t, 6> cls = mmms_i8p_gemm_class(id, m, n, kk, ldb, ldc);
    const auto it = lt_algo >= 0 ? classes.end() : classes.find(cls);
    if (it != classes.end()) {
        cublasLtMatmulHeuristicResult_t chk = {};
        if (cublasLtMatmulAlgoCheck(ctx.cublaslt_handle(), p.op, p.la, p.lb, p.lc, p.lc, &it->second, &chk) == CUBLAS_STATUS_SUCCESS &&
                chk.workspaceSize <= MMMS_I8P_WS) {
            p.algo = it->second;
        }
        p.chosen = true;
        return p;
    }
    if (tm == nullptr) {
        return p; // inside a capture: the heuristic's first for now
    }
    // validate the candidates (one run each with beta 0 and with beta 1: the K-slice chains accumulate with beta 1, which
    // cuBLASLt refuses for some split-K reductions), then time them: 3 rounds in rotating order of 2 runs each, the fastest
    // round counts
    constexpr int NR = 3;
    std::vector<cudaEvent_t> ev(2*p.ncand);
    for (cudaEvent_t & e : ev) {
        CUDA_CHECK(cudaEventCreate(&e));
    }
    const int32_t one  = 1;
    const int32_t zero = 0;
    std::vector<bool> ok(p.ncand, true); // a candidate that cuBLASLt refuses to run is skipped
    auto run = [&](const int c, const int32_t * beta) {
        if (ok[c] && cublasLtMatmul(ctx.cublaslt_handle(), p.op, &one, tm->A, p.la, tm->B, p.lb, beta, tm->C, p.lc, tm->C, p.lc,
                &p.cand[c], tm->ws, MMMS_I8P_WS, tm->stream) != CUBLAS_STATUS_SUCCESS) {
            ok[c] = false;
        }
    };
    for (int c = 0; c < p.ncand; ++c) {
        run(c, &zero);
        run(c, &one);
    }
    std::vector<float> best(p.ncand, 1e30f);
    for (int r = 0; r < NR; ++r) {
        for (int q = 0; q < p.ncand; ++q) {
            const int c = (q + r) % p.ncand;
            CUDA_CHECK(cudaEventRecord(ev[2*c], tm->stream));
            run(c, &zero);
            run(c, &zero);
            CUDA_CHECK(cudaEventRecord(ev[2*c + 1], tm->stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(tm->stream));
        for (int c = 0; c < p.ncand; ++c) {
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev[2*c], ev[2*c + 1]));
            best[c] = std::min(best[c], ms);
        }
    }
    for (cudaEvent_t & e : ev) {
        CUDA_CHECK(cudaEventDestroy(e));
    }
    int cb = 0;
    for (int c = 1; c < p.ncand; ++c) {
        if (ok[c] && (!ok[cb] || best[c] < best[cb])) {
            cb = c;
        }
    }
    if (lt_algo >= 0) { // GGML_CUDA_MMMS_INT8_LT_ALGO: the lt_algo-th of the validated candidates (or the last of them)
        for (int c = 0, i = 0; c < p.ncand; ++c) {
            if (ok[c] && i++ <= lt_algo) {
                cb = c;
            }
        }
    }
    if (lt_log) {
        for (int c = 0; c < p.ncand; ++c) {
            char d[128];
            mmms_i8p_algo_desc(p.cand[c], d, sizeof(d));
            GGML_LOG_INFO("mmms_i8p: GEMM m %lld n %lld k %lld ldb %lld ldc %lld | cand %2d %-58s %8.1f us%s%s\n", (long long) m,
                (long long) n, (long long) kk, (long long) ldb, (long long) ldc, c, d, ok[c] ? 500.0f*best[c] : -1.0f,
                c == 0 ? " (heuristic first)" : "", c == cb ? " <- chosen" : "");
        }
    }
    p.algo   = p.cand[cb];
    p.chosen = true;
    if (lt_algo < 0) {
        classes[cls] = p.algo;
    }
    return p;
}

// per backend context and device: the decode stream (highest priority), two more GEMM streams, the events of a matmul; one
// matmul enqueued at a time. Not shared between contexts: a stream that joins a stream capture (the pipeline forks onto these
// streams inside a ggml CUDA graph capture of the context's stream) stays in capture mode until that capture ends, so another
// context (another thread) must not enqueue on it in the meantime. Released with the context (ggml_cuda_mmms_i8p_release).
// graphs: the pipeline of a matmul captured as a CUDA graph, keyed by every pointer and size it was enqueued with:
// outside a stream capture a matmul seen before (the same tensors and pool buffers, as in each ubatch of a prompt) is one
// graph launch instead of 3 launches per slice (the launch cost would dominate small and mid-size matmuls). A matmul is
// captured the second time it is seen (seen: the keys of the matmuls run once): the last ubatch of a prompt is often never
// repeated, and capturing it would cost more than it saves and fill the cache. At most MMMS_I8P_GRAPHS graphs per context and
// device; when the cache is full it is emptied (also the seen keys at MMMS_I8P_SEEN).
#define MMMS_I8P_KEY    24
#define MMMS_I8P_GRAPHS 1024
#define MMMS_I8P_SEEN   8192
struct mmms_i8p_res {
    cudaStream_t sd = nullptr;
    cudaStream_t sg[2] = {nullptr, nullptr};
    cudaEvent_t  fork = nullptr;
    cudaEvent_t  join[3] = {nullptr, nullptr, nullptr};
    cudaEvent_t  ed[MMMS_I8P_MAXS];
    cudaEvent_t  eg[MMMS_I8P_MAXS];
    std::mutex   mtx;
    std::map<std::array<uint64_t, MMMS_I8P_KEY>, cudaGraphExec_t> graphs;
    std::set<std::array<uint64_t, MMMS_I8P_KEY>> seen;
};
struct mmms_i8p_ctx_res {
    std::map<int, std::unique_ptr<mmms_i8p_res>> dev; // by CUDA device
};
static mmms_i8p_res & mmms_i8p_resources(ggml_backend_cuda_context & ctx, const int id) {
    if (ctx.mmms_i8p == nullptr) {
        ctx.mmms_i8p = new mmms_i8p_ctx_res();
    }
    std::unique_ptr<mmms_i8p_res> & rp = ((mmms_i8p_ctx_res *) ctx.mmms_i8p)->dev[id];
    if (!rp) {
        rp = std::make_unique<mmms_i8p_res>();
        mmms_i8p_res & r = *rp;
        int lo = 0;
        int hi = 0;
        CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
        CUDA_CHECK(cudaStreamCreateWithPriority(&r.sd, cudaStreamNonBlocking, hi));
        CUDA_CHECK(cudaStreamCreateWithPriority(&r.sg[0], cudaStreamNonBlocking, lo));
        CUDA_CHECK(cudaStreamCreateWithPriority(&r.sg[1], cudaStreamNonBlocking, lo));
        CUDA_CHECK(cudaEventCreateWithFlags(&r.fork, cudaEventDisableTiming));
        for (cudaEvent_t & e : r.join) {
            CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        }
        for (int i = 0; i < MMMS_I8P_MAXS; ++i) {
            CUDA_CHECK(cudaEventCreateWithFlags(&r.ed[i], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&r.eg[i], cudaEventDisableTiming));
        }
    }
    return *rp;
}

void ggml_cuda_mmms_i8p_release(ggml_backend_cuda_context * ctx) {
    if (ctx->mmms_i8p == nullptr) {
        return;
    }
    mmms_i8p_ctx_res * cr = (mmms_i8p_ctx_res *) ctx->mmms_i8p;
    int prev = 0;
    CUDA_CHECK(cudaGetDevice(&prev));
    for (auto & d : cr->dev) {
        mmms_i8p_res & r = *d.second;
        CUDA_CHECK(cudaSetDevice(d.first));
        for (auto & e : r.graphs) {
            CUDA_CHECK(cudaGraphExecDestroy(e.second));
        }
        CUDA_CHECK(cudaStreamSynchronize(r.sd));
        CUDA_CHECK(cudaStreamSynchronize(r.sg[0]));
        CUDA_CHECK(cudaStreamSynchronize(r.sg[1]));
        CUDA_CHECK(cudaEventDestroy(r.fork));
        for (cudaEvent_t e : r.join) {
            CUDA_CHECK(cudaEventDestroy(e));
        }
        for (int i = 0; i < MMMS_I8P_MAXS; ++i) {
            CUDA_CHECK(cudaEventDestroy(r.ed[i]));
            CUDA_CHECK(cudaEventDestroy(r.eg[i]));
        }
        CUDA_CHECK(cudaStreamDestroy(r.sd));
        CUDA_CHECK(cudaStreamDestroy(r.sg[0]));
        CUDA_CHECK(cudaStreamDestroy(r.sg[1]));
    }
    CUDA_CHECK(cudaSetDevice(prev));
    delete cr;
    ctx->mmms_i8p = nullptr;
}

// slicing of a matmul that decodes m weight rows (with glu gate and up) of kk values for n columns (RTX 4080 SUPER, harness
// tpi8.cu, 27B FFN shapes): K slices of all rows (two int32 chains) for matrices at least twice as long in K as in M at up to
// 128 columns; else row slices of at most about 11 MiB of decoded weights (22 MiB for the K-long matrices) up to 256 columns,
// 6 MiB (11 MiB) above, a power of two of slices, at least 4; nb = 3 ring slots up to 1024 columns (2 for the 22 MiB
// slots: the ring stays in L2), else 2; ng GEMM streams
struct mmms_i8p_cfg {
    bool kslice; int nslices; int nb; int ng;
};
// GGML_CUDA_MMMS_INT8_SLOT_MB=<MiB> sets the slot size directly (row and K slices) for sweeps. The default is the 4080 SUPER
// rule on every GPU: scaling the slots with a smaller L2 was measured slower on a 24 MB-L2 GB10 (more slices cost more than
// L2 residency saves), so it is not done.
static mmms_i8p_cfg mmms_i8p_pick(const int64_t m, const int64_t kk, const int64_t n) {
    const int64_t nblk  = kk/QK_MS;
    const bool    klong = kk >= 2*m;
    const int64_t mib   = (int64_t) 1 << 20;
    static const double slot_mb = getenv("GGML_CUDA_MMMS_INT8_SLOT_MB") ? atof(getenv("GGML_CUDA_MMMS_INT8_SLOT_MB")) : 0.0;
    if (klong && n <= 128 && nblk >= 6) {
        // K slices of all rows: 6 by default; with SLOT_MB, as many as needed for slots of at most SLOT_MB
        int nks = 6;
        if (slot_mb > 0.0) {
            const int64_t kslot = (int64_t) (slot_mb*mib);
            while (nks < std::min<int64_t>(nblk, MMMS_I8P_MAXS) && m*kk/nks > kslot) {
                ++nks;
            }
        }
        return {true, nks, 2, 2};
    }
    const int64_t slot = slot_mb > 0.0 ? (int64_t) (slot_mb*mib) : (int64_t) (n <= 256 ? (klong ? 22 : 11) : (klong ? 11 : 6)) << 20;
    static const int maxs = getenv("GGML_CUDA_MMMS_INT8_MAXS") ? atoi(getenv("GGML_CUDA_MMMS_INT8_MAXS")) : MMMS_I8P_MAXS;
    const int64_t rows = std::max<int64_t>(128, slot/kk);
    int ns = 4;
    while (ns < std::min(maxs, MMMS_I8P_MAXS) && (int64_t) ns*rows < m) {
        ns *= 2;
    }
    return {false, ns, n <= 1024 && slot < ((int64_t) 16 << 20) ? 3 : 2, n <= 128 || n >= 1024 ? 2 : 3}; // ring of at most ~33 MiB
}

// a.x (and a.x_up with glu) 2D, a.w_scale(_up), a.dst (2D), a.ne1 columns; y = natural int8 [ne11_pad][ne00], sy its scales;
// k: the MS type of a.x, k_up: of a.x_up with glu (may differ from k), 0 without glu
static void mmms_i8p_run(ggml_backend_cuda_context & ctx, mmms_args a, const int8_t * y, const int64_t ne11_pad, const int k, const int k_up) {
    const int     id  = ggml_cuda_get_device();
    const int     nsm = ggml_cuda_info().devices[id].nsm;
    const bool    glu = k_up != 0;
    const int64_t m   = a.ne01;
    const int64_t kk  = a.ne00;
    const int64_t n   = a.ne1;
    const int     nbk = (int) (kk/QK_MS);
    const mmms_i8p_decode_t dec_kernel = mmms_i8p_decode_kernel(k, k_up);
    GGML_ASSERT(dec_kernel != nullptr);
    const mmms_i8p_cfg cfg = mmms_i8p_pick(glu ? 2*m : m, kk, n);
    mmms_i8p_res & r = mmms_i8p_resources(ctx, id);
    std::lock_guard<std::mutex> lock(r.mtx);

    cudaStream_t main = ctx.stream();
    cudaStream_t gs[3] = {main, r.sg[0], r.sg[1]};
    const int ng = cfg.ng;
    const int nb = cfg.nb;
    const int gm = glu ? 2 : 1;

    // slices: rows [r0, r0 + rows) x blocks [b0, b0 + nbs)
    struct slice { int r0, rows, b0, nbs; };
    std::vector<slice> sl;
    if (cfg.kslice) {
        for (int j = 0, b = 0; j < cfg.nslices; ++j) {
            const int nbs = nbk/cfg.nslices + (j < nbk % cfg.nslices ? 1 : 0);
            sl.push_back({0, (int) m, b, nbs});
            b += nbs;
        }
    } else {
        const int64_t rows = ((m + cfg.nslices - 1)/cfg.nslices + 15)/16*16;
        for (int64_t r0 = 0; r0 < m; r0 += rows) {
            sl.push_back({(int) r0, (int) std::min<int64_t>(rows, m - r0), 0, nbk});
        }
    }
    const int S = (int) sl.size();
    GGML_ASSERT(S <= MMMS_I8P_MAXS);
    int64_t slot_bytes = 0;
    for (const slice & s : sl) {
        slot_bytes = std::max<int64_t>(slot_bytes, (int64_t) gm*s.rows*s.nbs*QK_MS);
    }
    // the cuBLASLt operands start at 256-byte boundaries (the algorithms are chosen for that alignment; the pool aligns less)
    auto al256 = [](void * p) { return (void *) (((uintptr_t) p + 255) & ~(uintptr_t) 255); };
    ggml_cuda_pool_alloc<int8_t> abuf_(ctx.pool(), (size_t) nb*slot_bytes + 256);
    int8_t * abuf = (int8_t *) al256(abuf_.get());
    // int32 sums: K slices: two chains of [ne11_pad][gm*m]; row slices: ng slots of [ne11_pad][gm*rows]
    const int64_t ldc_k = gm*m;
    int64_t cslot = 0;
    for (const slice & s : sl) {
        cslot = std::max<int64_t>(cslot, (int64_t) gm*s.rows*ne11_pad);
    }
    ggml_cuda_pool_alloc<int> cbuf_(ctx.pool(), (cfg.kslice ? (size_t) 2*ldc_k*ne11_pad : (size_t) ng*cslot) + 64);
    int * cbuf = (int *) al256(cbuf_.get());
    ggml_cuda_pool_alloc<char> wsbuf_(ctx.pool(), (size_t) 3*MMMS_I8P_WS + 256);
    char * wsbuf = (char *) al256(wsbuf_.get());

    auto decode = [&](const slice & s, int8_t * out, cudaStream_t st) {
        const int64_t ntask = (int64_t) gm*s.rows*((s.nbs + MMMS_I8P_UNR - 1)/MMMS_I8P_UNR);
        const int grid = (int) std::min<int64_t>((ntask + MMMS_I8P_NT/WARP_SIZE - 1)/(MMMS_I8P_NT/WARP_SIZE), (int64_t) 8*nsm);
        dec_kernel<<<grid, MMMS_I8P_NT, 0, st>>>(a, out, s.r0, s.rows, s.b0, s.nbs, (int64_t) s.nbs*QK_MS);
        CUDA_CHECK(cudaGetLastError());
    };
    auto scale = [&](const int * c, const int * c2, const int64_t ldc, const int r0, const int rows, cudaStream_t st) {
        const int64_t total = (int64_t) rows/4*n;
        const int grid = (int) std::min<int64_t>((total + 255)/256, (int64_t) 8*nsm);
        if (glu) {
            mmms_i8p_scale<true><<<grid, 256, 0, st>>>(c, c2, ldc, a, r0, rows);
        } else {
            mmms_i8p_scale<false><<<grid, 256, 0, st>>>(c, c2, ldc, a, r0, rows);
        }
        CUDA_CHECK(cudaGetLastError());
    };
    const int32_t one = 1;
    const int32_t zero = 0;
    // the GEMM of a slice. cuBLASLt took the plan's candidates when the plan was made; should it refuse the plan's algorithm
    // here anyway, the first candidate it takes runs instead of an abort (a refused call enqueues nothing, also in a capture)
    auto gemm = [&](const mmms_i8p_gemm & p, const int8_t * A, const int8_t * B, const int32_t * beta, int * C, char * ws,
            cudaStream_t st) {
        cublasStatus_t stat = cublasLtMatmul(ctx.cublaslt_handle(), p.op, &one, A, p.la, B, p.lb, beta, C, p.lc, C, p.lc, &p.algo,
            ws, MMMS_I8P_WS, st);
        for (int c = 0; c < p.ncand && stat != CUBLAS_STATUS_SUCCESS; ++c) {
            stat = cublasLtMatmul(ctx.cublaslt_handle(), p.op, &one, A, p.la, B, p.lb, beta, C, p.lc, C, p.lc, &p.cand[c],
                ws, MMMS_I8P_WS, st);
            static std::atomic<bool> warned{false};
            if (stat == CUBLAS_STATUS_SUCCESS && !warned.exchange(true)) {
                GGML_LOG_WARN("%s: cuBLASLt refused the chosen int8 algorithm (m %lld n %lld k %lld), candidate %d runs instead\n",
                    __func__, (long long) p.m, (long long) p.n, (long long) p.kk, c);
            }
        }
        CUBLAS_CHECK(stat);
    };

    // replay the graph of this matmul when it was enqueued before with the same pointers and sizes, else capture it
    // (not while the compute stream is being captured: then the pipeline is part of that graph)
    static const bool graphs_env = !getenv("GGML_CUDA_MMMS_INT8_GRAPHS") || atoi(getenv("GGML_CUDA_MMMS_INT8_GRAPHS")) != 0;
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(main, &capture));
    bool use_graph = graphs_env && capture == cudaStreamCaptureStatusNone;
    std::array<uint64_t, MMMS_I8P_KEY> key = {};
    if (use_graph) {
        uint32_t lim;
        memcpy(&lim, &a.glu_limit, sizeof(lim));
        const uint64_t v[] = {(uint64_t) id, (uint64_t) k | (uint64_t) k_up << 8, (uint64_t) glu, (uint64_t) (uintptr_t) a.x,
            (uint64_t) (uintptr_t) a.x_up, (uint64_t) (uintptr_t) a.w_scale, (uint64_t) (uintptr_t) a.w_scale_up, (uint64_t) a.w_nrows,
            (uint64_t) (uintptr_t) a.inv_scale, (uint64_t) (uintptr_t) a.dst, (uint64_t) (uintptr_t) y, (uint64_t) (uintptr_t) abuf,
            (uint64_t) (uintptr_t) cbuf, (uint64_t) (uintptr_t) wsbuf, (uint64_t) m, (uint64_t) kk, (uint64_t) n, (uint64_t) ne11_pad,
            (uint64_t) a.s01, (uint64_t) a.s01_up, (uint64_t) a.s1, (uint64_t) a.glu_op, (uint64_t) lim, (uint64_t) (uintptr_t) main};
        static_assert(sizeof(v)/sizeof(v[0]) == MMMS_I8P_KEY, "key size");
        std::copy(std::begin(v), std::end(v), key.begin());
        const auto it = r.graphs.find(key);
        if (it != r.graphs.end()) {
            CUDA_CHECK(cudaGraphLaunch(it->second, main));
            return;
        }
        if (r.seen.insert(key).second) { // the first time: run it without a graph
            if (r.seen.size() > MMMS_I8P_SEEN) {
                r.seen.clear();
                r.seen.insert(key);
            }
            use_graph = false;
        }
    }

    // the GEMM plans of the slices; outside a capture their algorithms are timed here (on this matmul's buffers, before any of
    // its work is enqueued) the first time a plan of their class is used
    std::vector<mmms_i8p_gemm> plan(S);
    for (int g = 0; g < S; ++g) {
        const slice & s = sl[g];
        const int64_t kk_g  = cfg.kslice ? (int64_t) s.nbs*QK_MS : kk;
        const int64_t ldc_g = cfg.kslice ? ldc_k : (int64_t) gm*s.rows;
        const mmms_i8p_timing tm = {main, abuf, y + (int64_t) s.b0*QK_MS, cbuf, wsbuf};
        plan[g] = mmms_i8p_gemm_plan(ctx, (int64_t) gm*s.rows, ne11_pad, kk_g, kk, ldc_g,
            capture == cudaStreamCaptureStatusNone ? &tm : nullptr);
    }
    if (use_graph) {
        CUDA_CHECK(cudaStreamBeginCapture(main, cudaStreamCaptureModeRelaxed));
    }

    // fork
    CUDA_CHECK(cudaEventRecord(r.fork, main));
    CUDA_CHECK(cudaStreamWaitEvent(r.sd, r.fork, 0));
    for (int q = 1; q < 3; ++q) {
        CUDA_CHECK(cudaStreamWaitEvent(gs[q], r.fork, 0));
    }
    decode(sl[0], abuf, r.sd);
    CUDA_CHECK(cudaEventRecord(r.ed[0], r.sd));
    for (int g = 0; g < S; ++g) {
        const slice & s = sl[g];
        const mmms_i8p_gemm & p = plan[g];
        const int q = cfg.kslice ? (S > 1 ? g % 2 : 0) : g % ng;
        cudaStream_t st = gs[q];
        CUDA_CHECK(cudaStreamWaitEvent(st, r.ed[g], 0));
        int8_t * A = abuf + (int64_t) (g % nb)*slot_bytes;
        if (cfg.kslice) {
            int * C = cbuf + (int64_t) q*ldc_k*ne11_pad;
            gemm(p, A, y + (int64_t) s.b0*QK_MS, g >= 2 ? &one : &zero, C, wsbuf + (size_t) q*MMMS_I8P_WS, st);
            CUDA_CHECK(cudaEventRecord(r.eg[g], st));
            if (g == S - 1) {
                if (S > 1) {
                    CUDA_CHECK(cudaEventRecord(r.join[1], gs[1]));
                    CUDA_CHECK(cudaStreamWaitEvent(main, r.join[1], 0));
                }
                scale(cbuf, S > 1 ? cbuf + ldc_k*ne11_pad : nullptr, ldc_k, 0, (int) m, main);
            }
        } else {
            int * C = cbuf + (int64_t) q*cslot;
            gemm(p, A, y, &zero, C, wsbuf + (size_t) q*MMMS_I8P_WS, st);
            scale(C, nullptr, gm*s.rows, s.r0, s.rows, st);
            CUDA_CHECK(cudaEventRecord(r.eg[g], st));
        }
        if (g + 1 < S) {
            if (g + 1 - nb >= 0) {
                CUDA_CHECK(cudaStreamWaitEvent(r.sd, r.eg[g + 1 - nb], 0)); // the ring slot is free
            }
            decode(sl[g + 1], abuf + (int64_t) ((g + 1) % nb)*slot_bytes, r.sd);
            CUDA_CHECK(cudaEventRecord(r.ed[g + 1], r.sd));
        }
    }
    // join
    CUDA_CHECK(cudaEventRecord(r.join[0], r.sd));
    CUDA_CHECK(cudaStreamWaitEvent(main, r.join[0], 0));
    for (int q = 1; q < 3; ++q) {
        CUDA_CHECK(cudaEventRecord(r.join[q], gs[q]));
        CUDA_CHECK(cudaStreamWaitEvent(main, r.join[q], 0));
    }
    // the ring slots (evict-last lines) and the int32 sums are dead: drop them from L2 without writing them back
    const int64_t nla = (int64_t) nb*slot_bytes/128;
    const int64_t nlc = (int64_t) (cfg.kslice ? 2*ldc_k*ne11_pad : ng*cslot)*sizeof(int)/128;
    mmms_i8p_discard<<<(int) std::min<int64_t>((nla + 255)/256, 4*nsm), 256, 0, main>>>((char *) abuf, nla);
    mmms_i8p_discard<<<(int) std::min<int64_t>((nlc + 255)/256, 4*nsm), 256, 0, main>>>((char *) cbuf, nlc);
    CUDA_CHECK(cudaGetLastError());

    if (use_graph) {
        cudaGraph_t graph;
        CUDA_CHECK(cudaStreamEndCapture(main, &graph));
        cudaGraphExec_t exec;
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
        CUDA_CHECK(cudaGraphDestroy(graph));
        if (r.graphs.size() >= MMMS_I8P_GRAPHS) {
            CUDA_CHECK(cudaStreamSynchronize(main));
            for (auto & e : r.graphs) {
                CUDA_CHECK(cudaGraphExecDestroy(e.second));
            }
            r.graphs.clear();
        }
        r.graphs[key] = exec;
        CUDA_CHECK(cudaGraphLaunch(exec, main));
    }
}

// The INT8 path: dense MS prompt matmuls (contiguous weights) of more than GGML_CUDA_MMMS_INT8_MIN columns (default 64), on
// NVIDIA GPUs with int8 mma.m16n8k32 (compute capability 8.0 and newer) and a build for one. Token generation (mat-vec), the
// small batches (mul_mat_ms_c_small) and MUL_MAT_ID keep their paths; older GPUs and other backends are not affected.
// It is on by default only on the architectures where it was measured (bit-exact, sanitizer-clean, faster than the A16
// path): compute capability 8.9 (Ada, e.g. the RTX 40 series) and 12.1 (GB10). Elsewhere (Ampere, Hopper, B200, the RTX 50
// series, ...) GGML_CUDA_MMMS_INT8=1 turns it on until it has been measured there. B300 (cc 10.3, with its cut INT8
// throughput) is meant to run MSX8 as FP8 instead, so it stays off unless forced. GGML_CUDA_MMMS_INT8=0 turns it off
// everywhere. Without GGML_CUDA_MMMS_INT8, an explicit request for the opt-in FP8 path (GGML_CUDA_MMMS_FP8=1) or the activation
// emulation (GGML_CUDA_MMMS_EMU_A8) keeps INT8 off. The state of each device is logged once.
static bool mmms_int8_measured(const int cc) {
    return cc == GGML_CUDA_CC_ADA_LOVELACE || cc == 1210;
}
static bool mmms_use_int8(const int id, const int64_t ne11) {
    static const int env = [] { // -1: the default of the architecture, 0: off, 1: on
        const char * e = getenv("GGML_CUDA_MMMS_INT8");
        if (e != nullptr) {
            return atoi(e) != 0 ? 1 : 0;
        }
        const char * f8  = getenv("GGML_CUDA_MMMS_FP8");
        const char * emu = getenv("GGML_CUDA_MMMS_EMU_A8");
        return (f8 != nullptr && atoi(f8) != 0) || (emu != nullptr && atoi(emu) > 0) ? 0 : -1;
    }();
    static const int nmin = getenv("GGML_CUDA_MMMS_INT8_MIN") ? atoi(getenv("GGML_CUDA_MMMS_INT8_MIN")) : 64;
    if (env == 0 || ne11 <= std::max(nmin, MMMS_SMALL_MAX_COLS)) {
        return false;
    }
    static std::atomic<int> state[GGML_CUDA_MAX_DEVICES]; // 0: not decided yet, 1: on, 2: off
    int s = state[id].load(std::memory_order_relaxed);
    if (s == 0) {
        const int  cc      = ggml_cuda_info().devices[id].cc;
        const bool capable = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE &&
            ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_AMPERE;
        const bool on      = capable && (env == 1 || mmms_int8_measured(cc));
        int expected = 0;
        if (state[id].compare_exchange_strong(expected, on ? 1 : 2) && GGML_CUDA_CC_IS_NVIDIA(cc)) {
            GGML_LOG_INFO("%s: device %d (compute capability %d.%d): MSX8 INT8 prompt matmuls %s\n", __func__, id, cc/100, (cc%100)/10,
                !capable ? "not available (needs compute capability 8.0+ and a build for it)" :
                env == 1 ? "on (GGML_CUDA_MMMS_INT8=1)" :
                on       ? "on (measured on this architecture; GGML_CUDA_MMMS_INT8=0 turns it off)" :
                           "off: not measured on this architecture yet (GGML_CUDA_MMMS_INT8=1 turns it on)");
        }
        s = state[id].load(std::memory_order_relaxed);
    }
    return s == 1;
}

// the INT8 kernel of a matmul with ne11 columns: GGML_CUDA_MMMS_INT8_KERNEL=1 the simple kernel (128 columns, nwarps 8 or
// GGML_CUDA_MMMS_INT8_NW=16), else the warp-specialized one with the tile of the measurements on the RTX 4080 SUPER
// (bm x bn, rpt runs per producer thread): 64 x 256, rpt 1 above 128 columns, 128 x 128, rpt 2 up to 128
struct mmms_i8_cfg {
    bool ws; int bm; int bn; int rpt; int nwarps;
};
static mmms_i8_cfg mmms_i8_pick(const int64_t ne11) {
    static const int kernel_env = getenv("GGML_CUDA_MMMS_INT8_KERNEL") ? atoi(getenv("GGML_CUDA_MMMS_INT8_KERNEL")) : 2;
    static const int nwarps     = getenv("GGML_CUDA_MMMS_INT8_NW") ? atoi(getenv("GGML_CUDA_MMMS_INT8_NW")) : 8;
    GGML_ASSERT(nwarps == 8 || nwarps == 16);
    if (kernel_env == 1) {
        return {false, 16*nwarps, 128, 0, nwarps};
    }
    return ne11 > 128 ? mmms_i8_cfg{true, 64, 256, 1, 0} : mmms_i8_cfg{true, 128, 128, 2, 0};
}


// whether the INT8 path runs gate and up (and the glu) in one op: both paths (the pipeline and the warp-specialized kernel) take
// gate and up of MS types up to MMMS_GLU_MAX_DK bits apart (each decoded with its own type)
static bool mmms_i8_fuses(const ggml_tensor * gate, const ggml_tensor * up, const int64_t ne11) {
    const int kg = mmms_type_bits(gate->type);
    const int ku = mmms_type_bits(up->type);
    return mmms_i8_pick(ne11).ws && kg > 0 && ku > 0 && abs(kg - ku) <= MMMS_GLU_MAX_DK && ggml_is_contiguous(gate) &&
        ggml_is_contiguous(up);
}

// The weight scales of the INT8 path, per tensor: computed on first use (a pre-pass over the decoded weights) and kept until the
// tensor's memory is written or freed (ggml_cuda_mmms_i8_forget, called by the CUDA buffer functions).
struct mmms_i8_scales {
    int          device;
    const char * data;
    size_t       nbytes;
    ggml_type    type;
    int64_t      ne00;
    int64_t      nrows;
    float *      s; // 2*nrows: s_w, then 1/s_w
};
static std::mutex                  mmms_i8_mutex;
static std::vector<mmms_i8_scales> mmms_i8_cache;
static std::atomic<int>            mmms_i8_cache_size{0};

// The range alone identifies the tensors (device and pinned host addresses are unique in the unified address space): device
// is not compared, as the buffer functions pass the ggml device (a virtual device with GGML_CUDA_DEVICES) and the cache keeps
// the CUDA device; -1 for host buffers. The caller's current device is restored.
void ggml_cuda_mmms_i8_forget(const int device, const void * data, const size_t size) {
    GGML_UNUSED(device);
    if (mmms_i8_cache_size.load() == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(mmms_i8_mutex);
    const char * b = (const char *) data;
    const char * e = b + size;
    int prev = -1;
    for (size_t i = 0; i < mmms_i8_cache.size();) {
        const mmms_i8_scales & c = mmms_i8_cache[i];
        if (c.data < e && b < c.data + c.nbytes) {
            if (prev < 0) {
                CUDA_CHECK(cudaGetDevice(&prev));
            }
            CUDA_CHECK(cudaSetDevice(c.device));
            CUDA_CHECK(cudaFree(c.s));
            mmms_i8_cache.erase(mmms_i8_cache.begin() + i);
        } else {
            ++i;
        }
    }
    if (prev >= 0) {
        CUDA_CHECK(cudaSetDevice(prev));
    }
    mmms_i8_cache_size.store((int) mmms_i8_cache.size());
}

// the row scales of weight tensor w into s (2*nrows floats) on stream
static void mmms_i8_row_scales_launch(const ggml_tensor * w, float * s, cudaStream_t stream) {
    const int64_t nrows   = ggml_nrows(w);
    const int     nblocks = (int) (w->ne[0]/QK_MS);
    const dim3 grid((unsigned) ((nrows + MMMS_I8_SCALES_NT/WARP_SIZE - 1)/(MMMS_I8_SCALES_NT/WARP_SIZE)));
    const char * x = (const char *) w->data;
    switch (w->type) {
        case GGML_TYPE_MS_C1: mmms_i8_row_scales<1><<<grid, MMMS_I8_SCALES_NT, 0, stream>>>(x, s, nrows, nblocks, w->nb[1]); break;
        case GGML_TYPE_MS_C2: mmms_i8_row_scales<2><<<grid, MMMS_I8_SCALES_NT, 0, stream>>>(x, s, nrows, nblocks, w->nb[1]); break;
        case GGML_TYPE_MS_C3: mmms_i8_row_scales<3><<<grid, MMMS_I8_SCALES_NT, 0, stream>>>(x, s, nrows, nblocks, w->nb[1]); break;
        case GGML_TYPE_MS_C4: mmms_i8_row_scales<4><<<grid, MMMS_I8_SCALES_NT, 0, stream>>>(x, s, nrows, nblocks, w->nb[1]); break;
        case GGML_TYPE_MS_C5: mmms_i8_row_scales<5><<<grid, MMMS_I8_SCALES_NT, 0, stream>>>(x, s, nrows, nblocks, w->nb[1]); break;
        case GGML_TYPE_MS_C6: mmms_i8_row_scales<6><<<grid, MMMS_I8_SCALES_NT, 0, stream>>>(x, s, nrows, nblocks, w->nb[1]); break;
        default:
            GGML_ABORT("fatal error");
    }
    CUDA_CHECK(cudaGetLastError());
}

// The scales of a weight tensor in a model's weight buffer (GGML_BACKEND_BUFFER_USAGE_WEIGHTS: written when the model is
// loaded) are cached. The pre-pass runs on a stream of its own and is waited for, so the scales are complete before any use
// (also when the graph is being captured: the pass is then not part of the graph). The weights are written before the first
// matmul that reads them; outside of a capture the compute stream is synchronized first (pending asynchronous uploads).
// Any other weight tensor (e.g. the copy of a host weight that the scheduler uploads into the compute buffer at every
// evaluation with partial offload) gets its scales computed on the compute stream into pool memory (tmp) at every call: the
// next upload would free a cached array while a captured ggml CUDA graph still reads it.
static const float * mmms_i8_weight_scales(ggml_backend_cuda_context & ctx, const ggml_tensor * w, ggml_cuda_pool_alloc<float> & tmp) {
    GGML_ASSERT(ggml_is_contiguous(w));
    if (w->buffer == nullptr || ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        float * s = tmp.alloc(2*ggml_nrows(w));
        mmms_i8_row_scales_launch(w, s, ctx.stream());
        return s;
    }
    const int     id     = ggml_cuda_get_device();
    const int64_t nrows  = ggml_nrows(w);
    const size_t  nbytes = ggml_nbytes(w);
    std::lock_guard<std::mutex> lock(mmms_i8_mutex);
    for (const mmms_i8_scales & c : mmms_i8_cache) {
        if (c.device == id && c.data == (const char *) w->data && c.nbytes == nbytes && c.type == w->type &&
                c.ne00 == w->ne[0] && c.nrows == nrows) {
            return c.s;
        }
    }

    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture));
    if (capture == cudaStreamCaptureStatusNone) {
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    }
    static cudaStream_t streams[GGML_CUDA_MAX_DEVICES] = {};
    if (streams[id] == nullptr) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&streams[id], cudaStreamNonBlocking));
    }
    cudaStream_t stream = streams[id];

    float * s = nullptr;
    CUDA_CHECK(cudaMalloc(&s, 2*nrows*sizeof(float)));
    mmms_i8_row_scales_launch(w, s, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    mmms_i8_cache.push_back({id, (const char *) w->data, nbytes, w->type, w->ne[0], nrows, s});
    mmms_i8_cache_size.store((int) mmms_i8_cache.size());
    return s;
}

// whether a matmul can take the sliced pipeline: 2D contiguous weights (with glu: gate and up of the same shape, types up to
// MMMS_GLU_MAX_DK bits apart), 2D f32 src1, rows a multiple of 16, a 16-byte aligned dst with a row stride of a multiple of
// 4 floats; not while the graph runs branches on concurrent streams (the pipeline forks its own). GGML_CUDA_MMMS_INT8_PIPE=0:
// never (the fused kernels).
static bool mmms_i8p_applies(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src0_up,
        const ggml_tensor * src1, const ggml_tensor * dst) {
    static const bool env = !getenv("GGML_CUDA_MMMS_INT8_PIPE") || atoi(getenv("GGML_CUDA_MMMS_INT8_PIPE")) != 0;
    return env && ctx.stream_context().concurrent_events.empty() && ctx.curr_stream_no == 0 &&
        src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 && src1->type == GGML_TYPE_F32 &&
        src1->nb[0] == sizeof(float) && src1->nb[1] % sizeof(float) == 0 && ggml_is_contiguous(src0) &&
        (src0_up == nullptr || (ggml_is_contiguous(src0_up) && ggml_are_same_shape(src0, src0_up) &&
            mmms_i8p_decode_kernel(mmms_type_bits(src0->type), mmms_type_bits(src0_up->type)) != nullptr)) &&
        src0->ne[1] % 16 == 0 && dst->nb[0] == sizeof(float) && dst->nb[1] % (4*sizeof(float)) == 0 && (uintptr_t) dst->data % 16 == 0;
}

static void ggml_cuda_mul_mat_ms_i8p(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src0_up,
        const ggml_tensor * src1, ggml_tensor * dst, const bool cache_ok, const int glu_op, const float glu_limit) {
    GGML_TENSOR_BINARY_OP_LOCALS;
    cudaStream_t stream = ctx.stream();
    const int64_t ne11_pad = GGML_PAD(ne11, 16);
    const size_t  y_size   = (size_t) ne11_pad*ne10;
    const size_t  y_alloc  = y_size + (size_t) ne11_pad*sizeof(float) + 256;
    const bool    use_cache = cache_ok && ctx.stream_context().concurrent_events.empty();
    const bool    cached    = use_cache && ctx.mmms_y && ctx.mmms_y_i8 == 2 && ctx.mmms_y_src == src1;
    ggml_cuda_pool_alloc<char> y_tmp(ctx.pool());
    char * yb;
    if (cached) {
        yb = ctx.mmms_y->get();
    } else if (use_cache) {
        ctx.mmms_y.reset();
        ctx.mmms_y         = std::make_unique<ggml_cuda_pool_alloc<char>>(ctx.pool(), y_alloc);
        ctx.mmms_y_src     = src1;
        ctx.mmms_y_ids     = false;
        ctx.mmms_y_natural = false;
        ctx.mmms_y_i8      = 2;
        yb = ctx.mmms_y->get();
    } else {
        yb = y_tmp.alloc(y_alloc);
    }
    yb = (char *) (((uintptr_t) yb + 255) & ~(uintptr_t) 255); // cuBLASLt operand: 256-byte aligned
    float * y_scale = (float *) (yb + y_size);
    if (!cached) {
        mmms_i8p_quantize_y<<<(unsigned) ne11_pad, MMMS_I8_QUANT_NT, 0, stream>>>((const float *) src1->data, (int8_t *) yb, y_scale,
            (int) ne10, (int) ne11, nb11/sizeof(float));
        CUDA_CHECK(cudaGetLastError());
    }

    mmms_args a = {};
    ggml_cuda_pool_alloc<float> w_scale_tmp(ctx.pool()), w_scale_up_tmp(ctx.pool()); // scales not cached (mmms_i8_weight_scales)
    a.x = (const char *) src0->data; a.inv_scale = y_scale; a.dst = (float *) dst->data;
    a.w_scale = mmms_i8_weight_scales(ctx, src0, w_scale_tmp); a.w_nrows = ggml_nrows(src0);
    a.x_up = src0_up ? (const char *) src0_up->data : nullptr; a.glu_op = glu_op; a.glu_limit = glu_limit;
    a.s01_up = src0_up ? src0_up->nb[1] : 0;
    a.w_scale_up = src0_up ? mmms_i8_weight_scales(ctx, src0_up, w_scale_up_tmp) : nullptr;
    a.ne00 = ne00; a.ne01 = ne01; a.s01 = nb01;
    a.ne1 = ne11; a.ne11_pad = ne11_pad; a.ne12 = 1; a.ne13 = 1; a.r2 = 1; a.r3 = 1;
    a.s1 = nb1/sizeof(float);
    const int8_t * y = (const int8_t *) yb;
    mmms_i8p_run(ctx, a, y, ne11_pad, mmms_type_bits(src0->type), src0_up ? mmms_type_bits(src0_up->type) : 0);
}

// the DRAM bandwidth of device id (bytes/s) from a device-to-device copy of max(64 MiB, 4*L2) on a stream of its own (also
// possible while another stream is being captured); 0 if the buffers cannot be allocated
static double mmms_measure_dram_bw(const int id, const size_t l2) {
    const size_t nb = std::max<size_t>((size_t) 64 << 20, 4*l2);
    char * a = nullptr;
    char * b = nullptr;
    if (cudaMalloc(&a, nb) != cudaSuccess || cudaMalloc(&b, nb) != cudaSuccess) {
        (void) cudaGetLastError();
        if (a) {
            CUDA_CHECK(cudaFree(a));
        }
        return 0.0;
    }
    cudaStream_t st;
    CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaMemsetAsync(a, 1, nb, st));
    CUDA_CHECK(cudaMemcpyAsync(b, a, nb, cudaMemcpyDeviceToDevice, st));
    float best = 1e30f;
    for (int i = 0; i < 3; ++i) {
        CUDA_CHECK(cudaEventRecord(e0, st));
        CUDA_CHECK(cudaMemcpyAsync(i % 2 ? a : b, i % 2 ? b : a, nb, cudaMemcpyDeviceToDevice, st));
        CUDA_CHECK(cudaEventRecord(e1, st));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        best = std::min(best, ms);
    }
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    CUDA_CHECK(cudaStreamDestroy(st));
    CUDA_CHECK(cudaFree(a));
    CUDA_CHECK(cudaFree(b));
    GGML_UNUSED(id);
    return best > 0.0f ? 2.0*nb/(best*1e-3) : 0.0;
}

// Fused kernel or pipeline, for the 2D matmuls that both can run: the warp-specialized kernel (mul_mat_ms_c_i8w) up to
// n = mmms_i8_fused_max_n(device) columns, the sliced pipeline above. Their costs per weight:
//  - the pipeline decodes each weight once, but writes it as int8 to its ring and reads it back in the GEMM (2 bytes) and
//    writes and reads the int32 sums (8 bytes per output, 8n/K per weight). While the ring (12 .. 44 MiB, mmms_i8p_pick)
//    stays in L2 that round trip costs L2 bandwidth only; where it does not fit, it goes to DRAM;
//  - the fused kernel never writes the weights, but decodes them once per column tile (256 columns, 128 up to n = 128) on
//    producer warps next to the mma warps: SM cycles per weight and tile.
// So with at least 48 MiB of L2 (the largest ring and its int32 sums stay in L2) never fused: RTX 4080 SUPER (64 MB) measured
// the pipeline faster at every n (1.4 .. 1.8x on the 27B FFN shapes, strict harness). With less L2: fused up to the number of
// column tiles T at which the fused kernel's extra decode passes cost as much as the round trip at DRAM speed; T is about
// proportional to 1/B, B = DRAM bytes per SM cycle = bandwidth/(SMs*clock). Anchor: the GB10 (48 SMs, 24 MB L2, 273 GB/s
// LPDDR5x, B ~ 2.3) measured the fused kernel faster at n = 512 (27B MS4.3 pp512 966 vs 910 t/s) and slower at 2048
// (898 vs 1243 t/s), so T = 2 there. With two measured devices the rule is a step in B with bands a factor 1.5 wide around
// that anchor (the GB10 stays at 512 whatever clock it reports, within that factor): B <= 3.4: n <= 512 fused (2 tiles),
// B <= 6.8: n <= 256 (1 tile), above that never (DRAM fast per SM, e.g. HBM: the round trip costs less than the fused
// kernel's slower decode).
// Bandwidth: 2*memory clock*bus width (discrete GPUs); where that is missing or implausible, or the memory is shared with
// the CPU (integrated, e.g. the GB10: its memory clock attribute need not be the LPDDR data rate), a timed device copy once.
// Clock: the SM clock attribute (2 GHz if missing). GGML_CUDA_MMMS_INT8_FUSED_MAX_N=<n> overrides the rule (0: never fused,
// e.g. 1000000: always). The choice is logged once per device.
static int64_t mmms_i8_fused_max_n(const int id) {
    static std::mutex mtx;
    static int64_t    nmax[GGML_CUDA_MAX_DEVICES];
    static bool       done[GGML_CUDA_MAX_DEVICES] = {};
    std::lock_guard<std::mutex> lock(mtx);
    if (done[id]) {
        return nmax[id];
    }
    done[id] = true;
    const char * e = getenv("GGML_CUDA_MMMS_INT8_FUSED_MAX_N");
    if (e != nullptr) {
        nmax[id] = std::max<int64_t>(0, atoll(e));
        GGML_LOG_INFO("%s: device %d: INT8 fused kernel up to n = %lld (GGML_CUDA_MMMS_INT8_FUSED_MAX_N), pipeline above\n", __func__,
            id, (long long) nmax[id]);
        return nmax[id];
    }
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, id));
    int clk_khz = 0;
    int mem_khz = 0;
    int bus     = 0;
    if (cudaDeviceGetAttribute(&clk_khz, cudaDevAttrClockRate, id) != cudaSuccess ||
            cudaDeviceGetAttribute(&mem_khz, cudaDevAttrMemoryClockRate, id) != cudaSuccess ||
            cudaDeviceGetAttribute(&bus, cudaDevAttrGlobalMemoryBusWidth, id) != cudaSuccess) {
        (void) cudaGetLastError();
    }
    const size_t l2 = (size_t) std::max(prop.l2CacheSize, 0);
    double bw = 2.0*mem_khz*1e3*bus/8.0;
    const bool measure = prop.integrated != 0 || !(bw >= 20e9 && bw <= 20e12);
    if (measure && l2 < ((size_t) 48 << 20)) {
        bw = mmms_measure_dram_bw(id, l2);
    }
    const double clk = clk_khz > 0 ? clk_khz*1e3 : 2e9;
    const double B   = bw/(prop.multiProcessorCount*clk);
    int64_t n = 0;
    const int cc = ggml_cuda_info().devices[id].cc;
    if (cc != 1210) {
        n = 0; // the fused kernel is the default only where it was measured faster (cc 12.1); elsewhere the pipeline
    } else if (l2 >= ((size_t) 48 << 20) || bw <= 0.0) {
        n = 0; // the ring stays in L2 (or the bandwidth is unknown): the pipeline, as measured on the RTX 4080 SUPER
    } else {
        n = B <= 3.4 ? 512 : B <= 6.8 ? 256 : 0;
    }
    nmax[id] = n;
    GGML_LOG_INFO("%s: device %d (%s, cc %d.%d): L2 %.0f MiB, DRAM %.0f GB/s (%s), %d SMs at %.2f GHz: %.2f bytes per SM cycle -> INT8 "
        "fused kernel up to n = %lld%s, pipeline above\n", __func__, id, prop.name, cc/100, (cc%100)/10, l2/1048576.0, bw*1e-9,
        measure && l2 < ((size_t) 48 << 20) ? "measured" : "memory clock x bus width", prop.multiProcessorCount, clk*1e-9, B,
        (long long) n, cc != 1210 ? " (fused by default only on cc 12.1, where it was measured)" : "");
    return n;
}

// the warp-specialized kernel bm x bn (rpt) of gate type k and up type k_up (0: no glu)
template <int k, int bm, int bn, int rpt>
static void mul_mat_ms_c_i8w_switch(ggml_backend_cuda_context & ctx, const mmms_args & a, const int k_up) {
#define MMMS_I8W_KU(ku_) \
    if constexpr (ku_ == 0 || (ku_ >= k - MMMS_GLU_MAX_DK && ku_ <= k + MMMS_GLU_MAX_DK)) { \
        if (k_up == ku_) { \
            mul_mat_ms_c_i8w_launch<k, bm, bn, rpt, ku_>(ctx, a); \
            return; \
        } \
    }
    MMMS_I8W_KU(0) MMMS_I8W_KU(1) MMMS_I8W_KU(2) MMMS_I8W_KU(3) MMMS_I8W_KU(4) MMMS_I8W_KU(5) MMMS_I8W_KU(6)
#undef MMMS_I8W_KU
    GGML_ABORT("fatal error");
}

// the dense prompt matmul on the INT8 path (with src0_up: gate/up fusion, dst = glu(gate, up)): the int8 y is kept for the
// next matmuls of this graph evaluation that read src1
static void ggml_cuda_mul_mat_ms_i8(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src0_up,
        const ggml_tensor * src1, ggml_tensor * dst, const bool cache_ok, const int glu_op, const float glu_limit) {
    GGML_TENSOR_BINARY_OP_LOCALS;
    GGML_ASSERT(ne00 <= MMMS_I8_MAX_K);
    if (mmms_i8p_applies(ctx, src0, src0_up, src1, dst) && ne11 > mmms_i8_fused_max_n(ggml_cuda_get_device())) {
        ggml_cuda_mul_mat_ms_i8p(ctx, src0, src0_up, src1, dst, cache_ok, glu_op, glu_limit);
        return;
    }
    cudaStream_t stream = ctx.stream();
    const mmms_i8_cfg cfg = mmms_i8_pick(ne11);
    const int k_up = src0_up ? mmms_type_bits(src0_up->type) : 0;
    GGML_ASSERT(src0_up == nullptr || (cfg.ws && abs(k_up - mmms_type_bits(src0->type)) <= MMMS_GLU_MAX_DK));
    const int bn = cfg.bn;

    const int64_t ne11_pad = GGML_PAD(ne11, bn);
    const size_t  y_size   = (size_t) ne12*ne13*ne11_pad*ne10;
    const size_t  y_alloc  = y_size + (size_t) ne12*ne13*ne11_pad*sizeof(float);
    const bool    use_cache = cache_ok && ctx.stream_context().concurrent_events.empty();
    const bool    cached    = use_cache && ctx.mmms_y && ctx.mmms_y_i8 == 1 && ctx.mmms_y_src == src1;
    ggml_cuda_pool_alloc<char> y_tmp(ctx.pool());
    char * yb;
    if (cached) {
        yb = ctx.mmms_y->get();
    } else if (use_cache) {
        ctx.mmms_y.reset();
        ctx.mmms_y         = std::make_unique<ggml_cuda_pool_alloc<char>>(ctx.pool(), y_alloc);
        ctx.mmms_y_src     = src1;
        ctx.mmms_y_ids     = false;
        ctx.mmms_y_natural = false;
        ctx.mmms_y_i8      = 1;
        yb = ctx.mmms_y->get();
    } else {
        yb = y_tmp.alloc(y_alloc);
    }
    float * y_scale = (float *) (yb + y_size);
    if (!cached) {
        const dim3 grid(ne12*ne13*ne11_pad);
        mmms_i8_quantize_y<<<grid, MMMS_I8_QUANT_NT, 0, stream>>>((const float *) src1->data, (uint4 *) yb, y_scale,
            ne10, ne11, ne11_pad, ne12, nb11/sizeof(float), nb12/sizeof(float), nb13/sizeof(float), cfg.ws ? bn : 0);
        CUDA_CHECK(cudaGetLastError());
    }

    mmms_args a = {};
    ggml_cuda_pool_alloc<float> w_scale_tmp(ctx.pool()), w_scale_up_tmp(ctx.pool()); // scales not cached (mmms_i8_weight_scales)
    a.x = (const char *) src0->data; a.y = (const half2 *) yb; a.inv_scale = y_scale; a.dst = (float *) dst->data;
    a.w_scale = mmms_i8_weight_scales(ctx, src0, w_scale_tmp); a.w_nrows = ggml_nrows(src0);
    a.x_up = src0_up ? (const char *) src0_up->data : nullptr; a.glu_op = glu_op; a.glu_limit = glu_limit;
    a.s01_up = src0_up ? src0_up->nb[1] : 0; a.s02_up = src0_up ? src0_up->nb[2] : 0; a.s03_up = src0_up ? src0_up->nb[3] : 0;
    a.w_scale_up = src0_up ? mmms_i8_weight_scales(ctx, src0_up, w_scale_up_tmp) : nullptr;
    a.ne00 = ne00; a.ne01 = ne01; a.s01 = nb01; a.s02 = nb02; a.s03 = nb03;
    a.ne1 = ne11; a.ne11_pad = ne11_pad; a.ne12 = ne12; a.ne13 = ne13; a.r2 = ne12/ne02; a.r3 = ne13/ne03;
    a.s1 = nb1/sizeof(float); a.s2 = nb2/sizeof(float); a.s3 = nb3/sizeof(float);
    a.ntiles_m = (ne01 + cfg.bm - 1)/cfg.bm;
    a.ntiles_n = ne11_pad/bn;
    a.ntiles   = a.ntiles_m*a.ntiles_n*ne12*ne13;

#define MMMS_I8W_CFG(k_, bm_, bn_, rpt_) \
    if (cfg.bm == bm_ && cfg.bn == bn_ && cfg.rpt == rpt_) { \
        mul_mat_ms_c_i8w_switch<k_, bm_, bn_, rpt_>(ctx, a, k_up); \
        break; \
    }
#define MMMS_I8_CASE(k_) \
    case GGML_TYPE_MS_C##k_: \
        if (!cfg.ws) { \
            if (cfg.nwarps == 16) { mul_mat_ms_c_i8_launch<k_, 16, 128>(ctx, a); } else { mul_mat_ms_c_i8_launch<k_, 8, 128>(ctx, a); } \
            break; \
        } \
        MMMS_I8W_CFG(k_, 64, 256, 1) \
        MMMS_I8W_CFG(k_, 128, 128, 2) \
        GGML_ABORT("fatal error");
    switch (src0->type) {
        MMMS_I8_CASE(1) MMMS_I8_CASE(2) MMMS_I8_CASE(3) MMMS_I8_CASE(4) MMMS_I8_CASE(5) MMMS_I8_CASE(6)
        default:
            GGML_ABORT("fatal error");
    }
#undef MMMS_I8_CASE
#undef MMMS_I8W_CFG
    CUDA_CHECK(cudaGetLastError());
}

#else

static bool mmms_use_int8(const int id, const int64_t ne11) {
    GGML_UNUSED_VARS(id, ne11);
    return false;
}

static bool mmms_i8_fuses(const ggml_tensor * gate, const ggml_tensor * up, const int64_t ne11) {
    GGML_UNUSED_VARS(gate, up, ne11);
    return false;
}

static void ggml_cuda_mul_mat_ms_i8(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src0_up,
        const ggml_tensor * src1, ggml_tensor * dst, const bool cache_ok, const int glu_op, const float glu_limit) {
    GGML_UNUSED_VARS(ctx, src0, src0_up, src1, dst, cache_ok, glu_op, glu_limit);
    GGML_ABORT("fatal error");
}

void ggml_cuda_mmms_i8_forget(const int device, const void * data, const size_t size) {
    GGML_UNUSED_VARS(device, data, size);
}

void ggml_cuda_mmms_i8p_release(ggml_backend_cuda_context * ctx) {
    GGML_UNUSED(ctx);
}

#endif // defined(MMMS_INT8_AVAILABLE)

// gate/up fusion: the 128 column tile, nwarps/2 warps on the gate rows and as many on the same rows of the up weights
#define MMMS_GLU_BN 128

// nwarps 16: 128 output rows per tile, 8: 64 (the tile choice is in ggml_cuda_mul_mat_ms_impl)
template <int k, int k_up>
static void mul_mat_ms_c_glu(ggml_backend_cuda_context & ctx, const int nwarps, const bool acc_f16, mmms_args a) {
    a.ntiles_m = (a.ne01 + 8*nwarps - 1)/(8*nwarps);
    a.ntiles_n = a.ne11_pad/MMMS_GLU_BN;
    a.ntiles   = a.ntiles_m*a.ntiles_n*a.ne12*a.ne13;
    if (nwarps == 16) {
        if (acc_f16) { mul_mat_ms_c_launch<k, 16, MMMS_GLU_BN, true,  true, k_up>(ctx, a, false); }
        else         { mul_mat_ms_c_launch<k, 16, MMMS_GLU_BN, false, true, k_up>(ctx, a, false); }
    } else {
        if (acc_f16) { mul_mat_ms_c_launch<k,  8, MMMS_GLU_BN, true,  true, k_up>(ctx, a, false); }
        else         { mul_mat_ms_c_launch<k,  8, MMMS_GLU_BN, false, true, k_up>(ctx, a, false); }
    }
}

template <int k>
static void mul_mat_ms_c_glu_switch(ggml_backend_cuda_context & ctx, const int nwarps, const bool acc_f16, const int k_up, const mmms_args & a) {
#define MMMS_GLU_CASE(ku_) \
    if constexpr (ku_ >= k - MMMS_GLU_MAX_DK && ku_ <= k + MMMS_GLU_MAX_DK) { \
        if (k_up == ku_) { \
            mul_mat_ms_c_glu<k, ku_>(ctx, nwarps, acc_f16, a); \
            return; \
        } \
    }
    MMMS_GLU_CASE(1) MMMS_GLU_CASE(2) MMMS_GLU_CASE(3) MMMS_GLU_CASE(4) MMMS_GLU_CASE(5) MMMS_GLU_CASE(6)
#undef MMMS_GLU_CASE
    GGML_ABORT("fatal error");
}


template <int k>
static void mul_mat_ms_c_switch(ggml_backend_cuda_context & ctx, const int nwarps, const int bn, const bool acc_f16, const bool stream_k, mmms_args a) {
#define MMMS_CASE(nw_, bn_)                                                                   \
    if (nwarps == nw_ && bn == bn_) {                                                         \
        a.ntiles_m = (a.ne01 + 16*nw_ - 1)/(16*nw_);                                          \
        a.ntiles_n = a.ne11_pad/bn_;                                                          \
        a.ntiles   = a.ntiles_m*a.ntiles_n*a.ne12*a.ne13;                                     \
        if (acc_f16) { mul_mat_ms_c_launch<k, nw_, bn_, true >(ctx, a, stream_k); }           \
        else         { mul_mat_ms_c_launch<k, nw_, bn_, false>(ctx, a, stream_k); }           \
        return;                                                                               \
    }
    MMMS_CASE(16, 128) MMMS_CASE(8, 128) MMMS_CASE(8, 64) MMMS_CASE(4, 32) MMMS_CASE(4, 16)
#undef MMMS_CASE
    GGML_ABORT("fatal error");
}

// f16 sums per chunk (added to f32 sums) or f32 sums. The f32 sums are exact up to the f16 inputs (KLD ~1e-6 vs ~4e-6),
// GeForce and TITAN cards run them at half the tensor core rate, data center and workstation cards at full rate.
// The GB10 (DGX Spark, RTX Spark) measured as fast with f32 sums, so it keeps them. GGML_CUDA_MMMS_ACC=f16|f32 overrides the choice.
static bool mmms_use_f16_sums(const int id) {
    static int choice[GGML_CUDA_MAX_DEVICES] = {0}; // 0: not decided yet, 1: f16 sums, 2: f32 sums
    if (choice[id] == 0) {
        const char * e = getenv("GGML_CUDA_MMMS_ACC");
        if (e != nullptr && strcmp(e, "f32") == 0) {
            choice[id] = 2;
        } else if (e != nullptr && strcmp(e, "f16") == 0) {
            choice[id] = 1;
        } else {
            cudaDeviceProp prop;
            CUDA_CHECK(cudaGetDeviceProperties(&prop, id));
            const bool half_rate = strstr(prop.name, "GeForce") != nullptr || strstr(prop.name, "TITAN") != nullptr;
            choice[id] = half_rate ? 1 : 2;
        }
    }
    return choice[id] == 1;
}

// shared memory per SM, the part of it reserved per block, threads per SM (cudaDeviceProp, once per device)
struct mmms_sm_info {
    size_t smem_sm;
    size_t smem_rsv;
    int    threads_sm;
};
static const mmms_sm_info & mmms_sm(const int id) {
    static mmms_sm_info info[GGML_CUDA_MAX_DEVICES] = {};
    static bool         done[GGML_CUDA_MAX_DEVICES] = {};
    if (!done[id]) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, id));
        info[id].smem_rsv   = prop.reservedSharedMemPerBlock;
        info[id].threads_sm = prop.maxThreadsPerMultiProcessor;
        info[id].smem_sm    = prop.sharedMemPerMultiprocessor;
#else
        info[id] = {0, 0, 0}; // the MS tensor-core paths are NVIDIA-only: every gate fails
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        done[id] = true;
    }
    return info[id];
}

// The gate of the MUL_MAT_ID paths tuned on the GB10: nblocks blocks of nthreads threads and nbytes of dynamic shared memory
// fit on one SM of this device at the same time, the occupancy they were measured with (the registers for it are fixed by
// their __launch_bounds__, 64K per SM on every supported arch). Else the caller keeps the path of ms-frac-widths.
static bool mmms_occupancy_fits(const int id, const size_t nbytes, const int nthreads, const int nblocks) {
    const mmms_sm_info & s = mmms_sm(id);
    return nbytes <= ggml_cuda_info().devices[id].smpbo && (size_t) nblocks*(nbytes + s.smem_rsv) <= s.smem_sm &&
        nblocks*nthreads <= s.threads_sm;
}

// GGML_CUDA_MMMS_OLD_ID=1: MUL_MAT_ID as in ms-frac-widths (the ids helper per group, its tile widths, no gate/up fusion,
// no short-K kernel)
static bool mmms_old_id() {
    static const bool old = getenv("GGML_CUDA_MMMS_OLD_ID") != nullptr;
    return old;
}

// The tuned constants (the MUL_MAT_ID tile widths and warps, the code words two chunks ahead, 2-4 blocks per SM, the short-K
// kernel) run only on the hardware and sum mode they were measured on; elsewhere the constants of ms-frac-widths, so no device
// runs slower kernels than before:
// - compute capability 12.1 (GB10: RTX Spark, DGX Spark), f32 and f16 sums;
// - compute capability 8.9 with f16 sums (GeForce Ada). RTX 4080 SUPER (M1, 155d3bfa1, 3 alternating rounds): 35B MS2.7pe
//   pp512/pp2048 1.140/1.144 vs ms-frac-widths (untuned 1.110/1.106), tg 1.003; 27B MS2.7 1.000/0.999/1.001; byte-identical
//   logits; test-backend-ops ms_c 841/841. Ada with f32 sums (RTX 6000 Ada, L4, L40) was not measured.
// GGML_CUDA_MMMS_TUNED=0|1 overrides (to measure a new device).
static bool mmms_tuned(const int id, const bool acc_f16) {
    static int choice[GGML_CUDA_MAX_DEVICES] = {0}; // 0: not decided yet, 1: env on, 2: env off, 3: by device
    if (choice[id] == 0) {
        const char * e = getenv("GGML_CUDA_MMMS_TUNED");
        choice[id] = e == nullptr ? 3 : atoi(e) != 0 ? 1 : 2;
    }
    if (choice[id] != 3) {
        return choice[id] == 1;
    }
    const int cc = ggml_cuda_info().devices[id].cc;
    return cc == 1210 || (cc == 890 && acc_f16);
}

// the f16 y kept for src1 by an earlier op of this graph evaluation: the same tensor in the layout of this path, or the natural
// layout written by the input rotation (row r of the rotated tensor is column r) read through a contiguous view of the whole tensor
static bool mmms_y_hit(const ggml_backend_cuda_context & ctx, const ggml_tensor * src1, const bool ids_layout, const int64_t ne11_pad) {
    if (!ctx.mmms_y || ctx.mmms_y_src == nullptr || ctx.mmms_y_i8) {
        return false;
    }
    if (ctx.mmms_y_natural) {
        const ggml_tensor * t = ctx.mmms_y_src;
        const bool same = src1 == t || (src1->view_src == t && src1->view_offs == 0 && ggml_is_contiguous(src1) &&
            ggml_nelements(src1) == ggml_nelements(t));
        return same && src1->ne[0] == t->ne[0] && (ids_layout || ne11_pad == src1->ne[1]);
    }
    return ctx.mmms_y_src == src1 && ctx.mmms_y_ids == ids_layout;
}

// GGML_CUDA_MMMS_EMU_A8=1|32 (measurement only): the f16 y of the exact path from activations rounded to E4M3 first, with a power of
// two scale per column (1) or per 32 k values (32, as the block-scaled mxf8 MMA of sm_120): the accuracy of FP8 activations
// against exact weights (an FP8-native value table) without an FP8 kernel. One block per column, values in natural k order.
static __device__ __forceinline__ float mmms_emu_e4m3(const float x, const float s) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_ADA_LOVELACE
    uint16_t q;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q) : "f"(0.0f), "f"(x*s));
    uint32_t r;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(q));
    __half_raw hr;
    hr.x = (unsigned short) (r & 0xFFFF);
    return __half2float(__half(hr))/s;
#else
    GGML_UNUSED(s);
    return x;
#endif
}

static __device__ __forceinline__ float mmms_emu_scale(const float amax) {
    int e = 0;
    if (amax > 0.0f && isfinite(amax)) {
        frexpf(amax, &e);
        e = min(max(8 - e, -100), 100); // largest magnitude in [128, 256)
    }
    return ldexpf(1.0f, e/2)*ldexpf(1.0f, e - e/2);
}

// NVFP4-style activation rounding: E2M1 values times an E4M3 scale per 16 (amax/6 rounded to E4M3)
static __device__ __forceinline__ float mmms_emu_fp4(const float x, const float amax16) {
    if (!(amax16 > 0.0f) || !isfinite(amax16)) {
        return 0.0f;
    }
    const float s = mmms_emu_e4m3(amax16/6.0f, 1.0f);
    if (!(s > 0.0f)) {
        return 0.0f;
    }
    const float q = fabsf(x)/s;
    // nearest of 0, 0.5, 1, 1.5, 2, 3, 4, 6 (ties to the even code)
    float r;
    if      (q <= 0.25f) r = 0.0f;
    else if (q <  0.75f) r = 0.5f;
    else if (q <= 1.25f) r = 1.0f;
    else if (q <  1.75f) r = 1.5f;
    else if (q <= 2.5f)  r = 2.0f;
    else if (q <  3.5f)  r = 3.0f;
    else if (q <= 5.0f)  r = 4.0f;
    else                 r = 6.0f;
    return copysignf(r*s, x);
}

#define MMMS_EMU_NT 256
static __global__ void __launch_bounds__(MMMS_EMU_NT)
mmms_convert_y_emu_a8(const float * __restrict__ x, half * __restrict__ y, float * __restrict__ inv_scale, const int blk,
        const int ne10, const int ne11, const int ne11_pad, const int ne12, const int64_t s11, const int64_t s12, const int64_t s13) {
    const int64_t col = blockIdx.x;
    const int     i11 = col % ne11_pad;
    const int     i12 = (col / ne11_pad) % ne12;
    const int64_t i13 = (col / ne11_pad) / ne12;
    const int     tid = threadIdx.x;
    half * yc = y + col*ne10;
    if (i11 >= ne11) {
        for (int i = tid; i < ne10; i += MMMS_EMU_NT) {
            yc[i] = __float2half(0.0f);
        }
        if (tid == 0) {
            inv_scale[col] = 1.0f;
        }
        return;
    }
    const float * xc = x + i13*s13 + i12*s12 + i11*s11;
    __shared__ float red[MMMS_EMU_NT/WARP_SIZE];
    auto block_max = [&](float v) {
        v = warp_reduce_max(v);
        __syncthreads();
        if (tid % WARP_SIZE == 0) {
            red[tid / WARP_SIZE] = v;
        }
        __syncthreads();
        v = 0.0f;
#pragma unroll
        for (int w = 0; w < MMMS_EMU_NT/WARP_SIZE; ++w) {
            v = fmaxf(v, red[w]);
        }
        return v;
    };
    // the E4M3 scale: per column (blk == 0) or per blk values (one warp lane group of blk = 32 values)
    float sc = 1.0f;
    if (blk == 0) {
        float amax = 0.0f;
        for (int i = tid; i < ne10; i += MMMS_EMU_NT) {
            amax = fmaxf(amax, fabsf(xc[i]));
        }
        sc = mmms_emu_scale(block_max(amax));
    }
    // rounded values, then the column scale of mmms_convert_y on them
    float amax2 = 0.0f;
    for (int i0 = 0; i0 < ne10; i0 += MMMS_EMU_NT) {
        const int i = i0 + tid;
        float v = i < ne10 ? xc[i] : 0.0f;
        float s = sc;
        float vr;
        if (blk == 4) {
            vr = mmms_emu_fp4(v, warp_reduce_max<16>(fabsf(v))); // 16 consecutive values = half a warp
        } else {
            if (blk != 0) {
                s = mmms_emu_scale(warp_reduce_max(fabsf(v))); // 32 consecutive values = one warp
            }
            vr = mmms_emu_e4m3(v, s);
        }
        if (i < ne10) {
            amax2 = fmaxf(amax2, fabsf(vr));
        }
    }
    amax2 = block_max(amax2);
    int e = 0;
    if (amax2 > 0.0f && isfinite(amax2)) {
        frexpf(amax2, &e);
        e = min(max(6 - e, -100), 100);
    }
    const float scale = ldexpf(1.0f, e/2)*ldexpf(1.0f, e - e/2);
    if (tid == 0) {
        inv_scale[col] = 1.0f/scale;
    }
    for (int i0 = 0; i0 < ne10; i0 += MMMS_EMU_NT) {
        const int i = i0 + tid;
        float v = i < ne10 ? xc[i] : 0.0f;
        float s = sc;
        float vr;
        if (blk == 4) {
            vr = mmms_emu_fp4(v, warp_reduce_max<16>(fabsf(v)));
        } else {
            if (blk != 0) {
                s = mmms_emu_scale(warp_reduce_max(fabsf(v)));
            }
            vr = mmms_emu_e4m3(v, s);
        }
        if (i < ne10) {
            // position of k value i in the k order of mmms_convert_y
            const int p = i % MMMS_BK;
            const int pos = i - p + 16*((p/4) % 4) + 2*(p/16) + 8*((p/2) % 2) + p % 2;
            yc[pos] = __float2half_rn(vr*scale);
        }
    }
}

// src1 as the f16 y of the tensor core kernel: column (i13*ne12 + i12)*ne11_pad + i11, zero columns from ne11 to ne11_pad
static void mmms_convert_y_cuda(const ggml_tensor * src1, half2 * y, float * inv_scale, const int64_t ne11_pad, cudaStream_t stream) {
    GGML_TENSOR_LOCALS(int64_t, ne1, src1, ne);
    GGML_TENSOR_LOCALS(size_t,  nb1, src1, nb);

    const int r1 = (ne10/8 + MMMS_CONVERT1_NT - 1)/MMMS_CONVERT1_NT;
    const bool aligned = (uintptr_t) src1->data % 8 == 0 && nb11 % 8 == 0 && nb12 % 8 == 0 && nb13 % 8 == 0;
    const dim3 grid(ne12*ne13*ne11_pad);
#define MMMS_CONVERT1_CASE(r_) \
    if (r1 == r_) { \
        if (aligned) { mmms_convert_y1<true,  r_><<<grid, MMMS_CONVERT1_NT, 0, stream>>>((const float *) src1->data, (uint4 *) y, inv_scale, \
            ne10, ne11, ne11_pad, ne12, nb11/sizeof(float), nb12/sizeof(float), nb13/sizeof(float)); } \
        else         { mmms_convert_y1<false, r_><<<grid, MMMS_CONVERT1_NT, 0, stream>>>((const float *) src1->data, (uint4 *) y, inv_scale, \
            ne10, ne11, ne11_pad, ne12, nb11/sizeof(float), nb12/sizeof(float), nb13/sizeof(float)); } \
    } else
    MMMS_CONVERT1_CASE(1) MMMS_CONVERT1_CASE(2) MMMS_CONVERT1_CASE(3) MMMS_CONVERT1_CASE(4) MMMS_CONVERT1_CASE(5) MMMS_CONVERT1_CASE(6)
#undef MMMS_CONVERT1_CASE
    if (aligned) {
        mmms_convert_y<true><<<grid, MMMS_CONVERT_NT, 0, stream>>>((const float *) src1->data, (uint4 *) y, inv_scale,
            ne10, ne11, ne11_pad, ne12, nb11/sizeof(float), nb12/sizeof(float), nb13/sizeof(float));
    } else {
        mmms_convert_y<false><<<grid, MMMS_CONVERT_NT, 0, stream>>>((const float *) src1->data, (uint4 *) y, inv_scale,
            ne10, ne11, ne11_pad, ne12, nb11/sizeof(float), nb12/sizeof(float), nb13/sizeof(float));
    }
    CUDA_CHECK(cudaGetLastError());
}

// the activation rounding of the accuracy emulation: GGML_CUDA_MMMS_EMU_A8 = 1 (E4M3, scale per column), 32 (E4M3, per 32),
// 4 (E2M1 with E4M3 scales per 16, as NVFP4); for MS weights of at most GGML_CUDA_MMMS_EMU_A8_KMAX bits (4) whose name
// contains GGML_CUDA_MMMS_EMU_NAME (any)
static int mmms_emu_mode() {
    static const int mode = getenv("GGML_CUDA_MMMS_EMU_A8") ? atoi(getenv("GGML_CUDA_MMMS_EMU_A8")) : -1;
    return mode == 1 ? 0 : mode;
}

// (with a gate/up pair: both widths at most kmax, the name of either)
static bool mmms_emu_applies(const ggml_tensor * w, const ggml_tensor * w_up = nullptr) {
    static const int  mode = getenv("GGML_CUDA_MMMS_EMU_A8") ? atoi(getenv("GGML_CUDA_MMMS_EMU_A8")) : -1;
    static const int  kmax = getenv("GGML_CUDA_MMMS_EMU_A8_KMAX") ? atoi(getenv("GGML_CUDA_MMMS_EMU_A8_KMAX")) : 4;
    static const char * name = getenv("GGML_CUDA_MMMS_EMU_NAME");
    auto width_ok = [&](const ggml_tensor * t) { return mmms_type_bits(t->type) > 0 && mmms_type_bits(t->type) <= kmax; };
    auto name_ok  = [&](const ggml_tensor * t) { return name == nullptr || strstr(t->name, name) != nullptr; };
    return mode > 0 && width_ok(w) && (w_up == nullptr || width_ok(w_up)) && (name_ok(w) || (w_up != nullptr && name_ok(w_up)));
}

static void ggml_cuda_mul_mat_ms_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src0_up,
        const ggml_tensor * src1, ggml_tensor * dst, const bool cache_ok, const int glu_op, const float glu_limit) {
    GGML_TENSOR_BINARY_OP_LOCALS;

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(nb00 == ggml_type_size(src0->type));
    GGML_ASSERT(nb10 == sizeof(float));
    GGML_ASSERT(nb0  == sizeof(float));
    GGML_ASSERT(ne00 % QK_MS == 0 && ne00 == ne10);
    GGML_ASSERT(ne12 % ne02 == 0 && ne13 % ne03 == 0);

    if (ne11 <= MMMS_SMALL_MAX_COLS) {
        GGML_ASSERT(src0_up == nullptr);
        ggml_cuda_mul_mat_ms_small(ctx, src0, src1, dst, cache_ok);
        return;
    }

    cudaStream_t stream = ctx.stream();

    // n tile: the smallest that holds the batch (small batches waste less of the mma on padding columns)
    const int bn     = ne11 <= 16 ? 16 : ne11 <= 32 ? 32 : ne11 <= 64 ? 64 : 128;
    GGML_ASSERT(src0_up == nullptr || bn == MMMS_GLU_BN);

    const int  id      = ggml_cuda_get_device();
    const bool acc_f16 = mmms_use_f16_sums(id);

    // the 128 column tile: 16 warps (256 rows, or 128 gate + 128 up rows) halve the y traffic per weight, which pays where
    // the f32 sums run at the full rate (the f16 sums need 96 accumulator registers, more than the 128 per thread of a
    // 512 thread block leave room for) and the tiles still fill the GPU (one block per SM); else 8 warps.
    // GGML_CUDA_MMMS_ROWS=128|256 forces the rows of the plain tile (with glu: 64|128 output rows).
    int nwarps = bn <= 32 ? 4 : 8;
    if (bn == 128) {
        static const int rows_env = getenv("GGML_CUDA_MMMS_ROWS") ? atoi(getenv("GGML_CUDA_MMMS_ROWS")) : 0;
        const int64_t ntiles16 = (ne01 + (src0_up ? 127 : 255))/(src0_up ? 128 : 256) * ((ne11 + 127)/128) * ne12*ne13;
        const bool    wide     = rows_env ? rows_env == 256 : !acc_f16 && ntiles16 >= ggml_cuda_info().devices[id].nsm;
        nwarps = wide ? 16 : 8;
    }

    const bool stream_k = true;

    // INT8 tensor cores (lossy, on by default, GGML_CUDA_MMMS_INT8=0: off): dense matmuls of more than GGML_CUDA_MMMS_INT8_MIN columns
    if (mmms_use_int8(id, ne11) && ggml_is_contiguous(src0) && (src0_up == nullptr || mmms_i8_fuses(src0, src0_up, ne11))) {
        ggml_cuda_mul_mat_ms_i8(ctx, src0, src0_up, src1, dst, cache_ok, glu_op, glu_limit);
        return;
    }

    // opt-in FP8 tensor cores (lossy, GGML_CUDA_MMMS_FP8=1): dense 128 column tiles only
    if (src0_up == nullptr && bn == 128 && mmms_use_fp8(id)) {
        ggml_cuda_mul_mat_ms_fp8(ctx, src0, src1, dst, nwarps);
        return;
    }

    const int ne11_pad = GGML_PAD(ne11, bn);

    // the f16 y is kept for the next matmuls of this graph evaluation that read src1, as in ggml_cuda_mul_mat_ms_small
    // (a src1 always takes the same path, so the layouts of the two paths never mix)
    const size_t y_size    = (size_t) ne12*ne13*ne11_pad*ne10*sizeof(half);
    const size_t y_alloc   = y_size + (size_t) ne12*ne13*ne11_pad*sizeof(float);
    const bool   use_cache = cache_ok && ctx.stream_context().concurrent_events.empty();
    const bool   cached    = use_cache && mmms_y_hit(ctx, src1, false, ne11_pad);
    ggml_cuda_pool_alloc<char> y_tmp(ctx.pool());
    char * yb;
    if (cached) {
        yb = ctx.mmms_y->get();
    } else if (use_cache) {
        ctx.mmms_y.reset();
        ctx.mmms_y     = std::make_unique<ggml_cuda_pool_alloc<char>>(ctx.pool(), y_alloc);
        ctx.mmms_y_src = src1;
        ctx.mmms_y_ids = false;
        ctx.mmms_y_natural = false;
        ctx.mmms_y_i8 = 0;
        yb = ctx.mmms_y->get();
    } else {
        yb = y_tmp.alloc(y_alloc);
    }
    half2 * y         = (half2 *) yb;
    float * inv_scale = (float *) (yb + y_size);
    if (!cached) {
        mmms_convert_y_cuda(src1, y, inv_scale, ne11_pad, stream);
    }

    // measurement only: FP8-rounded activations for the weights of at most GGML_CUDA_MMMS_EMU_A8_KMAX bits (default 4)
    ggml_cuda_pool_alloc<char> y_emu(ctx.pool());
    if (mmms_emu_applies(src0, src0_up)) {
        y_emu.alloc(y_alloc);
        y         = (half2 *) y_emu.get();
        inv_scale = (float *) (y_emu.get() + y_size);
        mmms_convert_y_emu_a8<<<ne12*ne13*ne11_pad, MMMS_EMU_NT, 0, stream>>>((const float *) src1->data, (half *) y, inv_scale,
            mmms_emu_mode(), ne10, ne11, ne11_pad, ne12, nb11/sizeof(float), nb12/sizeof(float), nb13/sizeof(float));
        CUDA_CHECK(cudaGetLastError());
    }

    mmms_args a = {};
    a.x = (const char *) src0->data; a.y = y; a.inv_scale = inv_scale; a.dst = (float *) dst->data; a.part = nullptr;
    a.x_up = src0_up ? (const char *) src0_up->data : nullptr; a.glu_op = glu_op; a.glu_limit = glu_limit;
    a.s01_up = src0_up ? src0_up->nb[1] : 0; a.s02_up = src0_up ? src0_up->nb[2] : 0; a.s03_up = src0_up ? src0_up->nb[3] : 0;
    a.ne00 = ne00; a.ne01 = ne01; a.s01 = nb01; a.s02 = nb02; a.s03 = nb03;
    a.ne1 = ne11; a.ne11_pad = ne11_pad; a.ne12 = ne12; a.ne13 = ne13; a.r2 = ne12/ne02; a.r3 = ne13/ne03;
    a.s1 = nb1/sizeof(float); a.s2 = nb2/sizeof(float); a.s3 = nb3/sizeof(float);

    if (src0_up) {
        const int k_up = mmms_type_bits(src0_up->type);
        switch (src0->type) {
            case GGML_TYPE_MS_C1: mul_mat_ms_c_glu_switch<1>(ctx, nwarps, acc_f16, k_up, a); break;
            case GGML_TYPE_MS_C2: mul_mat_ms_c_glu_switch<2>(ctx, nwarps, acc_f16, k_up, a); break;
            case GGML_TYPE_MS_C3: mul_mat_ms_c_glu_switch<3>(ctx, nwarps, acc_f16, k_up, a); break;
            case GGML_TYPE_MS_C4: mul_mat_ms_c_glu_switch<4>(ctx, nwarps, acc_f16, k_up, a); break;
            case GGML_TYPE_MS_C5: mul_mat_ms_c_glu_switch<5>(ctx, nwarps, acc_f16, k_up, a); break;
            case GGML_TYPE_MS_C6: mul_mat_ms_c_glu_switch<6>(ctx, nwarps, acc_f16, k_up, a); break;
            default:
                GGML_ABORT("fatal error");
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    switch (src0->type) {
        case GGML_TYPE_MS_C1: mul_mat_ms_c_switch<1>(ctx, nwarps, bn, acc_f16, stream_k, a); break;
        case GGML_TYPE_MS_C2: mul_mat_ms_c_switch<2>(ctx, nwarps, bn, acc_f16, stream_k, a); break;
        case GGML_TYPE_MS_C3: mul_mat_ms_c_switch<3>(ctx, nwarps, bn, acc_f16, stream_k, a); break;
        case GGML_TYPE_MS_C4: mul_mat_ms_c_switch<4>(ctx, nwarps, bn, acc_f16, stream_k, a); break;
        case GGML_TYPE_MS_C5: mul_mat_ms_c_switch<5>(ctx, nwarps, bn, acc_f16, stream_k, a); break;
        case GGML_TYPE_MS_C6: mul_mat_ms_c_switch<6>(ctx, nwarps, bn, acc_f16, stream_k, a); break;
        default:
            GGML_ABORT("fatal error");
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_mul_mat_ms(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    // only a MUL_MAT node of the graph may keep its f16 y: the MUL_MAT_ID fallback calls this with slices that also have
    // op MUL_MAT (for their precision), but no sources, and it frees pool memory of its own after them
    const bool cache_ok = dst->op == GGML_OP_MUL_MAT && dst->src[0] == src0 && dst->src[1] == src1;
    ggml_cuda_mul_mat_ms_impl(ctx, src0, nullptr, src1, dst, cache_ok, -1, 0.0f);
}

// whether the f16 y of the MS prompt matmuls, natural layout, is the next one they keep (see mmms_y_hit): the first MS prompt
// matmul after node i_mm (or input rotation, which drops the kept y) reads mm, the rotation output, in the natural layout
bool ggml_cuda_mmms_y_wanted(const ggml_cgraph * cgraph, const int i_mm, const ggml_tensor * mm, const int cc) {
    if (ggml_nrows(mm) <= MMVQ_MAX_BATCH_SIZE || mm->ne[0] % QK_MS != 0 || !ggml_is_contiguous(mm)) {
        return false;
    }
    for (int i = i_mm + 1; i < cgraph->n_nodes && i <= i_mm + 24; ++i) {
        const ggml_tensor * n = cgraph->nodes[i];
        if (n->op == GGML_OP_MUL && i + 2 < cgraph->n_nodes && cgraph->nodes[i + 2]->op == GGML_OP_MUL_MAT &&
                ggml_get_op_params_i32(cgraph->nodes[i + 2], 1) == GGML_HINT_SRC0_IS_HADAMARD) {
            return false; // another rotation
        }
        if ((n->op != GGML_OP_MUL_MAT && n->op != GGML_OP_MUL_MAT_ID) || !ggml_cuda_type_is_ms_c(n->src[0]->type)) {
            continue;
        }
        const ggml_tensor * s1 = n->src[1];
        const bool reads_mm = s1 == mm || (s1->view_src == mm && s1->view_offs == 0 && ggml_is_contiguous(s1) &&
            ggml_nelements(s1) == ggml_nelements(mm));
        if (n->op == GGML_OP_MUL_MAT) {
            if (!ggml_cuda_should_use_mmms(n->src[0]->type, cc, s1->ne[1]) || s1->ne[1] <= MMMS_SMALL_MAX_COLS) {
                continue; // mat-vec, or the small batch kernel: no kept y
            }
            if (mmms_use_int8(ggml_cuda_get_device(), s1->ne[1]) && ggml_is_contiguous(n->src[0])) {
                return false; // the INT8 path keeps an int8 y of its own
            }
            const int64_t bn = s1->ne[1] <= 16 ? 16 : s1->ne[1] <= 32 ? 32 : s1->ne[1] <= 64 ? 64 : 128;
            return reads_mm && s1->ne[0] == mm->ne[0] && s1->ne[1] % bn == 0;
        }
        if (n->ne[2] <= MMVQ_MAX_BATCH_SIZE) {
            continue; // MUL_MAT_ID on MMVQ
        }
        return reads_mm && s1->ne[0] == mm->ne[0];
    }
    return false;
}

bool ggml_cuda_should_use_mmms_id(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, const int cc) {
    if (!ggml_cuda_should_use_mmms(src0->type, cc, MMVQ_MAX_BATCH_SIZE + 1)) {
        return false;
    }
    // one sample; rows of contiguous values; per token one src1 column, or one for each used expert; the limits of the ids helper
    return src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32 &&
        src0->ne[3] == 1 && src1->ne[3] == 1 && src0->ne[0] % QK_MS == 0 &&
        src0->nb[0] == ggml_type_size(src0->type) && src1->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float) &&
        ids->nb[0] == sizeof(int32_t) && (src1->ne[1] == 1 || src1->ne[1] == ids->ne[0]) &&
        ids->ne[0] < (1 << 10) && src1->ne[2] < (1 << 22);
}

template <int k>
static void mul_mat_ms_c_id_switch(ggml_backend_cuda_context & ctx, const int nwarps, const int bn, const bool acc_f16, const bool tn,
        const mmms_args & a) {
#define MMMS_ID_LAUNCH(nw_, bn_, tn_)                                                                              \
    if (acc_f16) { mul_mat_ms_c_launch<k, nw_, bn_, true,  false, k, true, tn_>(ctx, a, /*stream_k =*/ false); }   \
    else         { mul_mat_ms_c_launch<k, nw_, bn_, false, false, k, true, tn_>(ctx, a, /*stream_k =*/ false); }
#define MMMS_ID_CASE(nw_, bn_)                                                                                     \
    if (nwarps == nw_ && bn == bn_) {                                                                              \
        if (tn) { MMMS_ID_LAUNCH(nw_, bn_, true) } else { MMMS_ID_LAUNCH(nw_, bn_, false) }                        \
        return;                                                                                                    \
    }
    MMMS_ID_CASE(8, 128) MMMS_ID_CASE(8, 64) MMMS_ID_CASE(4, 32) MMMS_ID_CASE(4, 16)
    if (nwarps == 8 && bn == 32) {
        MMMS_ID_LAUNCH(8, 32, true)
        return;
    }
#undef MMMS_ID_CASE
#undef MMMS_ID_LAUNCH
    GGML_ABORT("fatal error");
}

// Sorts the (token, slot) pairs of a MUL_MAT_ID by expert (by token within an expert) into ids_dst and writes the column tiles
// of each expert group: the pairs of an expert in tiles of up to bn columns from its first pair (its weights are read once
// per bn pairs, not once per tile seam it crosses), the experts in their order in the group, then empty tiles up to ntj[g].
// With a second expert map (gate and up fused, each with its own groups) the groups are the pairs (gate group, up group):
// group ga*n_groups_b + gb, its experts in their gate order, tile.expert = the index in the gate group, tile.padding = the index
// in the up group. One warp per expert, every block counts all pairs. The results do not depend on the tiling (each column is
// its own sum).
#define MMMS_SORT_NT    1024
#define MMMS_SORT_CHUNK 4096 // expert ids of the pairs per smem stage of the scan
#define MMMS_SORT_MAX_GROUPS (GGML_MUL_MAT_ID_MAX_GROUPS*GGML_MUL_MAT_ID_MAX_GROUPS)

struct mmms_sort_args {
    ggml_cuda_mm_id_tile_spec * tile_spec[MMMS_SORT_MAX_GROUPS]; // nullptr: the group is not computed here
    int ntj[MMMS_SORT_MAX_GROUPS];
    int n_exp[MMMS_SORT_MAX_GROUPS]; // experts of the (gate) group
    int n_groups;   // n_groups_a*n_groups_b
    int n_groups_b; // 1 without a second map
};

// (group, index in the group, index in the up group) of expert e; group -1: not computed
static __device__ __forceinline__ void mmms_sort_group(const int32_t * __restrict__ map_a, const int32_t * __restrict__ map_b,
        const int n_groups_b, const int n_groups, const int e, int & g, int & la, int & lb) {
    const int ma = map_a ? map_a[e] : e;
    const int mb = map_b ? map_b[e] : (map_a ? 0 : e);
    g  = ma < 0 || mb < 0 ? -1 : (ma >> 16)*n_groups_b + (map_b ? (mb >> 16) : 0);
    g  = g >= n_groups ? -1 : g;
    la = ma & 0xFFFF;
    lb = map_b ? (mb & 0xFFFF) : la;
}

static __global__ void __launch_bounds__(MMMS_SORT_NT)
mmms_ids_sort(const int32_t * __restrict__ ids, const int32_t * __restrict__ map_a, const int32_t * __restrict__ map_b,
        int32_t * __restrict__ ids_dst, const mmms_sort_args sa, const int n_tokens, const int n_used, const int si1, const int n_expert,
        const int bn, const int chunk_n) {
#if defined(TURING_MMA_AVAILABLE)
    extern __shared__ int sort_sm[];
    int * hist  = sort_sm;                       // pairs per expert
    int * off   = hist  + n_expert;              // first sorted pair of the expert
    int * tbase = off   + n_expert;              // first tile of the expert in its group
    int * inv   = tbase + n_expert;              // [group][index in the (gate) group] -> expert
    int * chunk = inv   + sa.n_groups*n_expert;  // the expert ids of chunk_n pairs

    const int tid     = threadIdx.x;
    const int lane    = tid % WARP_SIZE;
    const int warp    = tid / WARP_SIZE;
    const int n_pairs = n_tokens*n_used;

    for (int e = tid; e < n_expert; e += MMMS_SORT_NT) {
        hist[e] = 0;
    }
    for (int i = tid; i < sa.n_groups*n_expert; i += MMMS_SORT_NT) {
        inv[i] = -1;
    }
    __syncthreads();
    for (int i = tid; i < n_pairs; i += MMMS_SORT_NT) {
        const int e = ids[(int64_t) (i / n_used)*si1 + i % n_used];
        if (e >= 0 && e < n_expert) {
            atomicAdd(&hist[e], 1);
        }
    }
    for (int e = tid; e < n_expert; e += MMMS_SORT_NT) {
        int g, la, lb;
        mmms_sort_group(map_a, map_b, sa.n_groups_b, sa.n_groups, e, g, la, lb);
        if (g >= 0 && la < n_expert) {
            inv[g*n_expert + la] = e;
        }
    }
    __syncthreads();

    // warp 0: the first pair of each expert; warp 1 + (g % 31): the first tile of each expert of group g, the empty tiles after
    // the last
    if (warp == 0) {
        int carry = 0;
        for (int e0 = 0; e0 < n_expert; e0 += WARP_SIZE) {
            const int e = e0 + lane;
            const int v = e < n_expert ? hist[e] : 0;
            int x = v;
#pragma unroll
            for (int o = 1; o < WARP_SIZE; o *= 2) {
                const int y = __shfl_up_sync(0xFFFFFFFF, x, o);
                x += lane >= o ? y : 0;
            }
            if (e < n_expert) {
                off[e] = carry + x - v;
            }
            carry += __shfl_sync(0xFFFFFFFF, x, WARP_SIZE - 1);
        }
    } else {
        for (int g = warp - 1; g < sa.n_groups; g += MMMS_SORT_NT/WARP_SIZE - 1) {
            if (sa.tile_spec[g] == nullptr) {
                continue;
            }
            int carry = 0;
            for (int l0 = 0; l0 < sa.n_exp[g]; l0 += WARP_SIZE) {
                const int l = l0 + lane;
                const int e = l < sa.n_exp[g] && l < n_expert ? inv[g*n_expert + l] : -1;
                const int v = e >= 0 ? (hist[e] + bn - 1)/bn : 0;
                int x = v;
#pragma unroll
                for (int o = 1; o < WARP_SIZE; o *= 2) {
                    const int y = __shfl_up_sync(0xFFFFFFFF, x, o);
                    x += lane >= o ? y : 0;
                }
                if (e >= 0) {
                    tbase[e] = carry + x - v;
                }
                carry += __shfl_sync(0xFFFFFFFF, x, WARP_SIZE - 1);
            }
            for (int j = carry + blockIdx.x*WARP_SIZE + lane; j < sa.ntj[g]; j += gridDim.x*WARP_SIZE) {
                sa.tile_spec[g][j] = {0, 0, 0, 0};
            }
        }
    }
    __syncthreads();

    // warp w: expert blockIdx.x*nwarps + w, its tiles and its sorted pairs
    const int  e     = blockIdx.x*(MMMS_SORT_NT/WARP_SIZE) + warp;
    const bool has_e = e < n_expert;
    const int  cnt   = has_e ? hist[e] : 0;
    const int  o     = has_e ? off[e]  : 0;
    if (has_e) {
        int g, la, lb;
        mmms_sort_group(map_a, map_b, sa.n_groups_b, sa.n_groups, e, g, la, lb);
        if (g >= 0 && sa.tile_spec[g] != nullptr) {
            const int nt = (cnt + bn - 1)/bn;
            const int tb = tbase[e];
            for (int t = lane; t < nt; t += WARP_SIZE) {
                sa.tile_spec[g][tb + t] = {la, o + t*bn, min(o + (t + 1)*bn, o + cnt), lb};
            }
        }
    }
    int done = 0;
    for (int c0 = 0; c0 < n_pairs; c0 += chunk_n) {
        const int c1 = min(n_pairs, c0 + chunk_n);
        __syncthreads();
        for (int i = c0 + tid; i < c1; i += MMMS_SORT_NT) {
            chunk[i - c0] = ids[(int64_t) (i / n_used)*si1 + i % n_used];
        }
        __syncthreads();
        if (done < cnt) {
            for (int i0 = c0; i0 < c1; i0 += WARP_SIZE) {
                const int  i   = i0 + lane;
                const bool hit = i < c1 && chunk[i - c0] == e;
                const unsigned int b = __ballot_sync(0xFFFFFFFF, hit);
                if (hit) {
                    ids_dst[o + done + __popc(b & ((1u << lane) - 1))] = i;
                }
                done += __popc(b);
            }
        }
    }
#else
    GGML_UNUSED_VARS(ids, map_a, map_b, ids_dst, sa, n_tokens, n_used, si1, n_expert, bn, chunk_n);
    NO_DEVICE_CODE;
#endif // defined(TURING_MMA_AVAILABLE)
}

// gate/up fusion of MUL_MAT_ID: 8 warps (4 on 64 gate rows, 4 on the same up rows), 32 or 64 column tiles
#define MMMS_ID_GLU_NW 8

template <int k, int k_up>
static void mul_mat_ms_c_id_glu(ggml_backend_cuda_context & ctx, const int nwarps, const int bn, const bool tn, const bool acc_f16,
        const mmms_args & a) {
    GGML_ASSERT(nwarps == MMMS_ID_GLU_NW && (bn == 32 || bn == 64));
    if (acc_f16) {
        // f16 sums (GeForce, TITAN): the constants of ms-frac-widths on every device
        if (bn == 32) { mul_mat_ms_c_launch<k, MMMS_ID_GLU_NW, 32, true, true, k_up, true, false>(ctx, a, /*stream_k =*/ false); }
        else          { mul_mat_ms_c_launch<k, MMMS_ID_GLU_NW, 64, true, true, k_up, true, false>(ctx, a, /*stream_k =*/ false); }
        return;
    }
    if (bn == 32) {
        if (tn) { mul_mat_ms_c_launch<k, MMMS_ID_GLU_NW, 32, false, true, k_up, true, true >(ctx, a, /*stream_k =*/ false); }
        else    { mul_mat_ms_c_launch<k, MMMS_ID_GLU_NW, 32, false, true, k_up, true, false>(ctx, a, /*stream_k =*/ false); }
    } else {
        if (tn) { mul_mat_ms_c_launch<k, MMMS_ID_GLU_NW, 64, false, true, k_up, true, true >(ctx, a, /*stream_k =*/ false); }
        else    { mul_mat_ms_c_launch<k, MMMS_ID_GLU_NW, 64, false, true, k_up, true, false>(ctx, a, /*stream_k =*/ false); }
    }
}

template <int k>
static void mul_mat_ms_c_id_glu_switch(ggml_backend_cuda_context & ctx, const int nwarps, const int bn, const bool tn, const bool acc_f16,
        const int k_up, const mmms_args & a) {
#define MMMS_ID_GLU_CASE(ku_) \
    if constexpr (ku_ >= k - MMMS_GLU_MAX_DK && ku_ <= k + MMMS_GLU_MAX_DK) { \
        if (k_up == ku_) { \
            mul_mat_ms_c_id_glu<k, ku_>(ctx, nwarps, bn, tn, acc_f16, a); \
            return; \
        } \
    }
    MMMS_ID_GLU_CASE(1) MMMS_ID_GLU_CASE(2) MMMS_ID_GLU_CASE(3) MMMS_ID_GLU_CASE(4) MMMS_ID_GLU_CASE(5) MMMS_ID_GLU_CASE(6)
#undef MMMS_ID_GLU_CASE
    GGML_ABORT("fatal error");
}

// the shared memory of mmms_ids_sort for n_groups groups of n_expert experts with the largest scan chunk (4096 .. 256 pair ids)
// that fits the device; false: it does not fit, or GGML_CUDA_MMMS_OLD_ID is set (the old ids helper runs per group instead)
static bool mmms_sort_plan(const int id, const int n_groups, const int64_t n_expert, int & chunk, size_t & nbytes) {
    if (mmms_old_id() || n_groups > MMMS_SORT_MAX_GROUPS) {
        return false;
    }
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;
    for (chunk = MMMS_SORT_CHUNK; chunk >= 256; chunk /= 2) {
        nbytes = ((size_t) (3 + n_groups)*n_expert + chunk)*sizeof(int);
        if (nbytes <= smpbo) {
            return true;
        }
    }
    return false;
}

// shared memory of the MUL_MAT_ID kernel with bn columns; the short-K kernel for K = ne00
static size_t mmms_id_nbytes(const int bn) {
    return (size_t) MMMS_NSTAGES*bn*MMMS_SROW*sizeof(half) + 2*bn*sizeof(int);
}

// the gate/up fusion of MUL_MAT_ID on this device: the sort fits and 2 blocks of the 8 warp kernel with 64 columns per SM
// (as measured on the GB10)
static bool mmms_id_glu_fits(const int id, const int n_groups, const int64_t n_expert) {
    int chunk; size_t nbytes;
    return mmms_sort_plan(id, n_groups, n_expert, chunk, nbytes) &&
        mmms_occupancy_fits(id, mmms_id_nbytes(64), MMMS_ID_GLU_NW*WARP_SIZE, 2);
}

// the column tile width of the MUL_MAT_ID kernel for n_pairs over n_expert experts (GGML_CUDA_MMMS_ID_BN overrides). With f32 sums
// (8 warps) twice the mean pairs per expert: the tiles start at an expert's first pair, the busy experts fit in one tile, and
// the n tiles past the last pair are skipped (GB10, Qwen3.6-35B-A3B prompt of 512: 32 columns 2400 tok/s, 64: 2340, 16: 2130).
// tuned: the 8 warp tile of the f32 sums, on mmms_tuned devices where it runs with the occupancy of the GB10 (2 blocks per SM up
// to 64 columns, 1 with 128); else the tile widths of ms-frac-widths (and its 4 warps up to 32 columns).
static bool mmms_id_tuned_fits(const int bn, const bool acc_f16) {
    const int id = ggml_cuda_get_device();
    return mmms_tuned(id, acc_f16) && mmms_occupancy_fits(id, mmms_id_nbytes(bn), 8*WARP_SIZE, bn <= 64 ? 2 : 1);
}

#ifndef MMMS_F16_TUNED_TILE
#define MMMS_F16_TUNED_TILE 1 // f16 sums on tuned devices: the tuned tile rule up to 32 columns (measured with GGML_CUDA_MMMS_ACC=f16)
#endif

// tuned_max: the widest tile the tuned rule may pick (0: the rule of ms-frac-widths only)
static int mmms_id_bn(const int64_t n_pairs, const int64_t n_expert, const int tuned_max, const bool acc_f16, bool * tuned = nullptr) {
    static const int bn_env = getenv("GGML_CUDA_MMMS_ID_BN") ? atoi(getenv("GGML_CUDA_MMMS_ID_BN")) : 0;
    if (tuned) {
        *tuned = false;
    }
    if (bn_env == 16 || bn_env == 32 || bn_env == 64 || bn_env == 128) {
        if (tuned) {
            *tuned = bn_env >= 32 && bn_env <= tuned_max && mmms_id_tuned_fits(bn_env, acc_f16);
        }
        return bn_env;
    }
    const int64_t mean = (n_pairs + n_expert - 1)/n_expert;
    {
        const int bn = mean <= 16 ? 32 : mean <= 32 ? 64 : 128;
        if (bn <= tuned_max && mmms_id_tuned_fits(bn, acc_f16)) {
            if (tuned) {
                *tuned = true;
            }
            return bn;
        }
    }
    return mean <= 16 ? 16 : mean <= 32 ? 32 : mean <= 64 ? 64 : 128;
}

// the ids path of ms-frac-widths: per group the generic ids helper (mmid.cu), column tiles of the mean pairs per expert, the
// tile shapes of that engine. Where the sort does not fit the device, or with GGML_CUDA_MMMS_OLD_ID=1.
static void ggml_cuda_mul_mat_ms_id_old(ggml_backend_cuda_context & ctx, const ggml_tensor * node, ggml_tensor * out,
        const unsigned int group_mask, const half2 * y, const float * inv_scale, const int64_t n_expert) {
    const ggml_tensor * src1 = node->src[1];
    const ggml_tensor * ids  = node->src[2];
    const ggml_tensor * map  = ggml_mul_mat_id_map(node);
    const int n_groups = ggml_mul_mat_id_n_groups(node);
    cudaStream_t stream = ctx.stream();

    const int64_t ne01    = node->src[0]->ne[1];
    const int64_t ne00    = node->src[0]->ne[0];
    const int64_t ne11    = src1->ne[1];
    const int64_t ne12    = src1->ne[2];
    const int     n_used  = ids->ne[0];
    const int     n_pairs = ne12*n_used;
    const bool    acc_f16 = mmms_use_f16_sums(ggml_cuda_get_device());
    const int     bn      = mmms_id_bn(n_pairs, n_expert, /*tuned_max =*/ 0, acc_f16);
    const int     nwarps  = bn <= 32 ? 4 : 8;

    int64_t ne02_max = 0;
    for (int g = 0; g < n_groups; ++g) {
        ne02_max = std::max(ne02_max, ggml_mul_mat_id_group(node, g)->ne[2]);
    }
    const int ntj_max = (n_pairs + bn - 1)/bn + (int) ne02_max;
    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), n_pairs);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), n_pairs);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), ntj_max);

    for (int g = 0; g < n_groups; ++g) {
        if (!((group_mask >> g) & 1)) {
            continue;
        }
        const ggml_tensor * s0 = ggml_mul_mat_id_group(node, g);
        GGML_ASSERT(s0->nb[0] == ggml_type_size(s0->type) && s0->ne[0] == ne00 && s0->ne[1] == ne01);
        const int ntj = (n_pairs + bn - 1)/bn + (int) s0->ne[2];
        CUDA_CHECK(cudaMemsetAsync(tile_spec.get(), 0, ntj*sizeof(ggml_cuda_mm_id_tile_spec), stream));
        ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), tile_spec.get(),
            (int) s0->ne[2], (int) ne12, n_used, (int) ne11, bn, (int) (ids->nb[1]/sizeof(int32_t)), (int) (src1->nb[2]/src1->nb[1]),
            /*write_inverse =*/ false, stream, map ? (const int32_t *) map->data : nullptr, g);
        CUDA_CHECK(cudaGetLastError());

        mmms_args a = {};
        a.x = (const char *) s0->data; a.y = y; a.inv_scale = inv_scale; a.dst = (float *) out->data; a.part = nullptr;
        a.ne00 = ne00; a.ne01 = ne01; a.s01 = s0->nb[1]; a.s02 = s0->nb[2]; a.s03 = s0->nb[3];
        a.ne1 = node->ne[1]; a.ne11_pad = ne11; a.ne12 = 1; a.ne13 = 1; a.r2 = 1; a.r3 = 1;
        a.s1 = out->nb[1]/sizeof(float); a.s2 = out->nb[2]/sizeof(float); a.s3 = out->nb[3]/sizeof(float);
        a.tile_spec = tile_spec.get(); a.ids_dst = ids_dst.get(); a.n_used = n_used; a.ne11_src = ne11;
        a.ntiles_m = (ne01 + 16*nwarps - 1)/(16*nwarps);
        a.ntiles_n = ntj;
        a.ntiles   = a.ntiles_m*ntj;
        switch (s0->type) {
            case GGML_TYPE_MS_C1: mul_mat_ms_c_id_switch<1>(ctx, nwarps, bn, acc_f16, false, a); break;
            case GGML_TYPE_MS_C2: mul_mat_ms_c_id_switch<2>(ctx, nwarps, bn, acc_f16, false, a); break;
            case GGML_TYPE_MS_C3: mul_mat_ms_c_id_switch<3>(ctx, nwarps, bn, acc_f16, false, a); break;
            case GGML_TYPE_MS_C4: mul_mat_ms_c_id_switch<4>(ctx, nwarps, bn, acc_f16, false, a); break;
            case GGML_TYPE_MS_C5: mul_mat_ms_c_id_switch<5>(ctx, nwarps, bn, acc_f16, false, a); break;
            case GGML_TYPE_MS_C6: mul_mat_ms_c_id_switch<6>(ctx, nwarps, bn, acc_f16, false, a); break;
            default:
                GGML_ABORT("fatal error");
        }
        CUDA_CHECK(cudaGetLastError());
    }
}

// MUL_MAT_ID over the groups in group_mask (the groups of a node read the same y and the same sorted pairs): one sort, then one
// launch per group. With node_up: node is the gate, node_up the up MUL_MAT_ID of the same src1 and ids, out = glu(gate, up),
// one launch per (gate group, up group).
static void ggml_cuda_mul_mat_ms_id_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * node, const ggml_tensor * node_up,
        ggml_tensor * out, const unsigned int group_mask, const int glu_op, const float glu_limit) {
    const ggml_tensor * src0 = node->src[0];
    const ggml_tensor * src1 = node->src[1];
    const ggml_tensor * ids  = node->src[2];
    const ggml_tensor * dst  = node;
    const ggml_tensor * map    = ggml_mul_mat_id_map(node);
    const ggml_tensor * map_up = node_up ? ggml_mul_mat_id_map(node_up) : nullptr;
    const int n_groups_a = ggml_mul_mat_id_n_groups(node);
    const int n_groups_b = node_up ? ggml_mul_mat_id_n_groups(node_up) : 1;

    GGML_TENSOR_BINARY_OP_LOCALS;

    GGML_ASSERT(src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32 && out->type == GGML_TYPE_F32);
    GGML_ASSERT(nb10 == sizeof(float) && out->nb[0] == sizeof(float) && ids->nb[0] == sizeof(int32_t));
    GGML_ASSERT(ne00 % QK_MS == 0 && ne00 == ne10);
    GGML_ASSERT(ne03 == 1 && ne13 == 1);
    GGML_ASSERT(node_up == nullptr || (node_up->src[1] == src1 && node_up->src[2] == ids && ggml_are_same_shape(node_up, node) &&
        ggml_mul_mat_id_n_expert(node_up) == ggml_mul_mat_id_n_expert(node)));

    cudaStream_t stream = ctx.stream();

    const int n_used  = ids->ne[0];
    const int n_pairs = ne12*n_used;
    GGML_ASSERT(ne1 == n_used && ne2 == ne12 && (ne11 == 1 || ne11 == n_used));

    const int64_t n_expert = map ? map->ne[0] : ne02;
    const int     id       = ggml_cuda_get_device();
    const bool    acc_f16  = mmms_use_f16_sums(id);
    const bool    tn       = mmms_tuned(id, acc_f16);
    bool          tuned    = false;
    const int     bn0      = mmms_id_bn(n_pairs, n_expert, !acc_f16 ? 128 : MMMS_F16_TUNED_TILE ? 32 : 0, acc_f16, &tuned);
    const int     bn       = node_up ? std::min(std::max(bn0, 32), 64) : bn0;
    static const int nw_env = getenv("GGML_CUDA_MMMS_ID_NW") ? atoi(getenv("GGML_CUDA_MMMS_ID_NW")) : 0;
    const bool    nw_valid = (nw_env == 8 && (bn == 32 || bn == 64)) || (nw_env == 4 && bn == 32); // GGML_CUDA_MMMS_ID_NW
    const int     nwarps   = node_up ? MMMS_ID_GLU_NW : nw_valid ? nw_env : tuned ? 8 : bn <= 32 ? 4 : 8;

    // the sort of all groups in one kernel where it fits the device (else the old path; never with node_up, see
    // ggml_cuda_should_fuse_mul_mat_ms_id)
    int    sort_chunk  = 0;
    size_t sort_nbytes = 0;
    const bool sort_ok = mmms_sort_plan(id, n_groups_a*n_groups_b, n_expert, sort_chunk, sort_nbytes);
    GGML_ASSERT(sort_ok || node_up == nullptr);

    // y: the src1 columns in their own order (a pair reads the column of its token and slot), kept for the next MUL_MAT_ID of
    // this graph evaluation that reads src1 (gate and up); allocated before the index buffers, which are freed first
    const int64_t ncols_y   = ne11*ne12;
    const size_t  y_size    = (size_t) ncols_y*ne10*sizeof(half);
    const size_t  y_alloc   = y_size + (size_t) ncols_y*sizeof(float);
    const bool    use_cache = ctx.stream_context().concurrent_events.empty();
    const bool    cached    = use_cache && mmms_y_hit(ctx, src1, true, 0);
    ggml_cuda_pool_alloc<char> y_tmp(ctx.pool());
    char * yb;
    if (cached) {
        yb = ctx.mmms_y->get();
    } else if (use_cache) {
        ctx.mmms_y.reset();
        ctx.mmms_y     = std::make_unique<ggml_cuda_pool_alloc<char>>(ctx.pool(), y_alloc);
        ctx.mmms_y_src = src1;
        ctx.mmms_y_ids = true;
        ctx.mmms_y_natural = false;
        ctx.mmms_y_i8 = 0;
        yb = ctx.mmms_y->get();
    } else {
        yb = y_tmp.alloc(y_alloc);
    }
    half2 * y         = (half2 *) yb;
    float * inv_scale = (float *) (yb + y_size);
    if (!cached) {
        mmms_convert_y_cuda(src1, y, inv_scale, ne11, stream);
    }

    if (!sort_ok) {
        ggml_cuda_mul_mat_ms_id_old(ctx, node, out, group_mask, y, inv_scale, n_expert);
        return;
    }

    // the sorted pairs and the column tiles of each group
    mmms_sort_args sa = {};
    sa.n_groups   = n_groups_a*n_groups_b;
    sa.n_groups_b = n_groups_b;
    int ntj_total = 0;
    for (int ga = 0; ga < n_groups_a; ++ga) {
        for (int gb = 0; gb < n_groups_b; ++gb) {
            const int g = ga*n_groups_b + gb;
            const int64_t na = ggml_mul_mat_id_group(node, ga)->ne[2];
            const int64_t nb = node_up ? ggml_mul_mat_id_group(node_up, gb)->ne[2] : na;
            sa.n_exp[g] = (int) na;
            sa.ntj[g]   = (group_mask >> ga) & 1 ? (n_pairs + bn - 1)/bn + (int) std::min(na, nb) : 0;
            ntj_total  += sa.ntj[g];
        }
    }
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), n_pairs);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), std::max(ntj_total, 1));
    {
        int off = 0;
        for (int g = 0; g < sa.n_groups; ++g) {
            sa.tile_spec[g] = sa.ntj[g] > 0 ? tile_spec.get() + off : nullptr;
            off += sa.ntj[g];
        }
        CUDA_SET_SHARED_MEMORY_LIMIT(mmms_ids_sort, ggml_cuda_info().devices[id].smpbo);
        const int nblocks = (int) ((n_expert + MMMS_SORT_NT/WARP_SIZE - 1)/(MMMS_SORT_NT/WARP_SIZE));
        mmms_ids_sort<<<nblocks, MMMS_SORT_NT, sort_nbytes, stream>>>((const int32_t *) ids->data,
            map ? (const int32_t *) map->data : nullptr, map_up ? (const int32_t *) map_up->data : nullptr, ids_dst.get(), sa,
            (int) ne12, n_used, (int) (ids->nb[1]/sizeof(int32_t)), (int) n_expert, bn, sort_chunk);
        CUDA_CHECK(cudaGetLastError());
    }

    static const bool no_ys = getenv("GGML_CUDA_MMMS_NO_YS") != nullptr;
    const bool ys_ok = tn && !no_ys && ne00 <= MMMS_YS_MAX_K && bn == 32 && nwarps == 8 &&
        mmms_occupancy_fits(id, mmms_ys_nbytes_shared<32>(ne00), 8*WARP_SIZE, 2);
    // accuracy emulation (GGML_CUDA_MMMS_EMU_A8): the y of the rounded activations for the groups it applies to
    ggml_cuda_pool_alloc<char> y_emu(ctx.pool());
    for (int ga = 0; ga < n_groups_a; ++ga) {
        for (int gb = 0; gb < n_groups_b; ++gb) {
            const int g = ga*n_groups_b + gb;
            if (sa.tile_spec[g] == nullptr) {
                continue;
            }
            const ggml_tensor * s0 = ggml_mul_mat_id_group(node, ga);
            const ggml_tensor * su = node_up ? ggml_mul_mat_id_group(node_up, gb) : nullptr;
            GGML_ASSERT(s0->nb[0] == ggml_type_size(s0->type) && s0->ne[0] == ne00 && s0->ne[1] == ne01);
            GGML_ASSERT(su == nullptr || (su->nb[0] == ggml_type_size(su->type) && su->ne[0] == ne00 && su->ne[1] == ne01));

            mmms_args a = {};
            a.x = (const char *) s0->data; a.y = y; a.inv_scale = inv_scale; a.dst = (float *) out->data; a.part = nullptr;
            if (mmms_emu_applies(s0, su)) {
                if (y_emu.get() == nullptr) {
                    y_emu.alloc(y_alloc);
                    mmms_convert_y_emu_a8<<<ncols_y, MMMS_EMU_NT, 0, stream>>>((const float *) src1->data, (half *) y_emu.get(),
                        (float *) (y_emu.get() + y_size), mmms_emu_mode(), ne10, ne11, ne11, ne12, nb11/sizeof(float), nb12/sizeof(float),
                        nb13/sizeof(float));
                    CUDA_CHECK(cudaGetLastError());
                }
                a.y = (const half2 *) y_emu.get(); a.inv_scale = (const float *) (y_emu.get() + y_size);
            }
            a.x_up = su ? (const char *) su->data : nullptr; a.glu_op = glu_op; a.glu_limit = glu_limit;
            a.s01_up = su ? su->nb[1] : 0; a.s02_up = su ? su->nb[2] : 0; a.s03_up = su ? su->nb[3] : 0;
            a.ne00 = ne00; a.ne01 = ne01; a.s01 = s0->nb[1]; a.s02 = s0->nb[2]; a.s03 = s0->nb[3];
            a.ne1 = ne1; a.ne11_pad = ne11; a.ne12 = 1; a.ne13 = 1; a.r2 = 1; a.r3 = 1;
            a.s1 = out->nb[1]/sizeof(float); a.s2 = out->nb[2]/sizeof(float); a.s3 = out->nb[3]/sizeof(float);
            a.tile_spec = sa.tile_spec[g]; a.ids_dst = ids_dst.get(); a.n_used = n_used; a.ne11_src = ne11;
            const int bm = su ? 8*nwarps : 16*nwarps;
            a.ntiles_m = (ne01 + bm - 1)/bm;
            a.ntiles_n = sa.ntj[g];
            a.ntiles   = a.ntiles_m*sa.ntj[g];

            if (su) {
                const int k_up = mmms_type_bits(su->type);
                switch (s0->type) {
                    case GGML_TYPE_MS_C1: mul_mat_ms_c_id_glu_switch<1>(ctx, nwarps, bn, tn, acc_f16, k_up, a); break;
                    case GGML_TYPE_MS_C2: mul_mat_ms_c_id_glu_switch<2>(ctx, nwarps, bn, tn, acc_f16, k_up, a); break;
                    case GGML_TYPE_MS_C3: mul_mat_ms_c_id_glu_switch<3>(ctx, nwarps, bn, tn, acc_f16, k_up, a); break;
                    case GGML_TYPE_MS_C4: mul_mat_ms_c_id_glu_switch<4>(ctx, nwarps, bn, tn, acc_f16, k_up, a); break;
                    case GGML_TYPE_MS_C5: mul_mat_ms_c_id_glu_switch<5>(ctx, nwarps, bn, tn, acc_f16, k_up, a); break;
                    case GGML_TYPE_MS_C6: mul_mat_ms_c_id_glu_switch<6>(ctx, nwarps, bn, tn, acc_f16, k_up, a); break;
                    default:
                        GGML_ABORT("fatal error");
                }
            } else if (ys_ok) {
                // short K (expert down): y of the tile in smem for 4 row tiles per block
                switch (s0->type) {
                    case GGML_TYPE_MS_C1: mul_mat_ms_c_id_ys_launch<1, 8, 32, 4>(ctx, acc_f16, a); break;
                    case GGML_TYPE_MS_C2: mul_mat_ms_c_id_ys_launch<2, 8, 32, 4>(ctx, acc_f16, a); break;
                    case GGML_TYPE_MS_C3: mul_mat_ms_c_id_ys_launch<3, 8, 32, 4>(ctx, acc_f16, a); break;
                    case GGML_TYPE_MS_C4: mul_mat_ms_c_id_ys_launch<4, 8, 32, 4>(ctx, acc_f16, a); break;
                    case GGML_TYPE_MS_C5: mul_mat_ms_c_id_ys_launch<5, 8, 32, 4>(ctx, acc_f16, a); break;
                    case GGML_TYPE_MS_C6: mul_mat_ms_c_id_ys_launch<6, 8, 32, 4>(ctx, acc_f16, a); break;
                    default:
                        GGML_ABORT("fatal error");
                }
            } else {
                switch (s0->type) {
                    case GGML_TYPE_MS_C1: mul_mat_ms_c_id_switch<1>(ctx, nwarps, bn, acc_f16, tn, a); break;
                    case GGML_TYPE_MS_C2: mul_mat_ms_c_id_switch<2>(ctx, nwarps, bn, acc_f16, tn, a); break;
                    case GGML_TYPE_MS_C3: mul_mat_ms_c_id_switch<3>(ctx, nwarps, bn, acc_f16, tn, a); break;
                    case GGML_TYPE_MS_C4: mul_mat_ms_c_id_switch<4>(ctx, nwarps, bn, acc_f16, tn, a); break;
                    case GGML_TYPE_MS_C5: mul_mat_ms_c_id_switch<5>(ctx, nwarps, bn, acc_f16, tn, a); break;
                    case GGML_TYPE_MS_C6: mul_mat_ms_c_id_switch<6>(ctx, nwarps, bn, acc_f16, tn, a); break;
                    default:
                        GGML_ABORT("fatal error");
                }
            }
            CUDA_CHECK(cudaGetLastError());
        }
    }
}

void ggml_cuda_mul_mat_ms_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const unsigned int group_mask) {
    ggml_cuda_mul_mat_ms_id_impl(ctx, dst, nullptr, dst, group_mask, -1, 0.0f);
}

// gate and up MUL_MAT_ID of MS_C expert groups (any grouping each) on the same src1 and ids, followed by SWIGLU/GEGLU, in one
// kernel per (gate group, up group) that writes the glu; prompt batches, f32 or f16 sums
bool ggml_cuda_should_fuse_mul_mat_ms_id(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, const int cc) {
    if (up->op != GGML_OP_MUL_MAT_ID || gate->op != GGML_OP_MUL_MAT_ID || glu->op != GGML_OP_GLU) {
        return false;
    }
    static const bool disabled = getenv("GGML_CUDA_MMMS_NO_ID_GLU") != nullptr;
    static const bool dbg = getenv("GGML_CUDA_MMMS_DEBUG") != nullptr;
#define MMMS_FUSE_NO(r) do { if (dbg) { fprintf(stderr, "mmms id glu: no (%s): %s %s %s\n", r, gate->name, up->name, glu->name); } return false; } while (0)
    if (disabled) {
        MMMS_FUSE_NO("disabled");
    }
    const ggml_tensor * src1 = up->src[1];
    const ggml_tensor * ids  = up->src[2];
    if (gate->src[1] != src1 || gate->src[2] != ids || !ggml_are_same_shape(up, gate) ||
            ggml_mul_mat_id_n_expert(up) != ggml_mul_mat_id_n_expert(gate) || up->ne[2] <= MMVQ_MAX_BATCH_SIZE) {
        MMMS_FUSE_NO("src1/ids/shape/batch");
    }
    if (!ggml_is_contiguous(glu) || glu->type != GGML_TYPE_F32 || ggml_get_op_params_i32(glu, 1) != 0 || !ggml_are_same_shape(glu, gate)) {
        MMMS_FUSE_NO("glu layout");
    }
    const ggml_glu_op op = ggml_get_glu_op(glu);
    if (op != GGML_GLU_OP_SWIGLU && op != GGML_GLU_OP_GEGLU) {
        MMMS_FUSE_NO("glu op");
    }
    if (glu->src[0] != gate || glu->src[1] != up) {
        MMMS_FUSE_NO("glu operands");
    }
    for (int ga = 0; ga < ggml_mul_mat_id_n_groups(gate); ++ga) {
        const ggml_tensor * a = ggml_mul_mat_id_group(gate, ga);
        if (!ggml_cuda_should_use_mmms_id(a, src1, ids, gate, cc)) {
            MMMS_FUSE_NO("gate group");
        }
        for (int gb = 0; gb < ggml_mul_mat_id_n_groups(up); ++gb) {
            const ggml_tensor * b = ggml_mul_mat_id_group(up, gb);
            const int dk = mmms_type_bits(b->type) - mmms_type_bits(a->type);
            if (!ggml_cuda_should_use_mmms_id(b, src1, ids, up, cc) || dk < -MMMS_GLU_MAX_DK || dk > MMMS_GLU_MAX_DK ||
                    a->ne[0] != b->ne[0] || a->ne[1] != b->ne[1]) {
                MMMS_FUSE_NO("up group");
            }
        }
    }
    const int ngroups = ggml_mul_mat_id_n_groups(gate)*ggml_mul_mat_id_n_groups(up);
    if (dbg) {
        fprintf(stderr, "mmms id glu: groups check %d\n", ngroups);
    }
    if (!mmms_id_glu_fits(ggml_cuda_get_device(), ngroups, ggml_mul_mat_id_n_expert(gate))) {
        MMMS_FUSE_NO("sort or fused kernel do not fit this device");
    }
    return true;
}
#undef MMMS_FUSE_NO

void ggml_cuda_mul_mat_ms_id_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * up, const ggml_tensor * gate, ggml_tensor * glu) {
    ggml_cuda_mul_mat_ms_id_impl(ctx, gate, up, glu, ~0u, (int) ggml_get_glu_op(glu), ggml_get_op_params_f32(glu, 3));
}

bool ggml_cuda_should_fuse_mul_mat_ms(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, const int cc) {
    if (up->op != GGML_OP_MUL_MAT || gate->op != GGML_OP_MUL_MAT || glu->op != GGML_OP_GLU) {
        return false;
    }
    const ggml_tensor * x_up   = up->src[0];
    const ggml_tensor * x_gate = gate->src[0];
    const int dk = mmms_type_bits(x_up->type) - mmms_type_bits(x_gate->type);
    if (!ggml_cuda_should_use_mmms(x_up->type, cc, up->src[1]->ne[1]) || !ggml_cuda_should_use_mmms(x_gate->type, cc, up->src[1]->ne[1]) ||
            dk < -MMMS_GLU_MAX_DK || dk > MMMS_GLU_MAX_DK ||
            up->src[1] != gate->src[1] || !ggml_are_same_shape(x_up, x_gate) ||
            ggml_get_op_params_i32(up, 1) != GGML_HINT_NONE || ggml_get_op_params_i32(gate, 1) != GGML_HINT_NONE) {
        return false;
    }
    // the 128 column tile only (the batches after the small ones); on the INT8 path gate and up of the same type (else they
    // run as two matmuls there)
    if (mmms_use_int8(ggml_cuda_get_device(), up->src[1]->ne[1]) && !mmms_i8_fuses(x_gate, x_up, up->src[1]->ne[1])) {
        return false;
    }
    if (up->src[1]->ne[1] <= 64 || up->src[1]->type != GGML_TYPE_F32 || !ggml_is_contiguous(glu) || glu->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_glu_op op = ggml_get_glu_op(glu);
    return op == GGML_GLU_OP_SWIGLU || op == GGML_GLU_OP_GEGLU;
}

void ggml_cuda_mul_mat_ms_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * up, const ggml_tensor * gate, ggml_tensor * glu) {
    ggml_cuda_mul_mat_ms_impl(ctx, gate->src[0], up->src[0], up->src[1], glu, true, (int) ggml_get_glu_op(glu), ggml_get_op_params_f32(glu, 3));
}
