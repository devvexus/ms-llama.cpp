#include "common.cuh"
#include "convert.cuh"
#include "fwht.cuh"
#include "quantize.cuh"

// wide FWHT blocks use one row per thread block with this many threads
#define GGML_CUDA_FWHT_BLOCK_NT 256

// the f16 y of the MS prompt matmuls (mmms.cu) for one row of N values (sh: N/2 floats of smem, free): the row scaled by a power of
// two so that its largest magnitude is in [32, 64), in the k order of mmms_convert_y (k value p = 16*t + 4*s + 2*h + e of a group of
// 64 at position 16*s + 2*t + 8*h + e); the same values as mmms_convert_y1 of the f32 row
static __device__ __forceinline__ float fwht_mmms_scale(float amax) {
    int e = 0;
    if (amax > 0.0f && isfinite(amax)) {
        frexpf(amax, &e);
        e = min(max(6 - e, -100), 100);
    } else {
        e = 0;
    }
    return ldexpf(1.0f, e/2)*ldexpf(1.0f, e - e/2);
}

// the fused kernels read src through a view: flat index i of the contiguous tensor -> element (i0, i1, i2, i3) of the view with
// these strides (in elements); off: not a view (src[i])
struct fwht_gather {
    bool    on;
    uint3   ne0, ne1, ne2; // fastdiv values
    int64_t s0, s1, s2, s3;
};

template <bool gath, typename T>
static __device__ __forceinline__ float fwht_load(const T * src, const int64_t i, const fwht_gather & gth) {
    if constexpr (!gath) {
        return ggml_cuda_cast<float>(src[i]);
    }
    const uint32_t f  = (uint32_t) i;
    const uint32_t q0 = fastdiv(f, gth.ne0);
    const uint32_t q1 = fastdiv(q0, gth.ne1);
    const uint32_t q2 = fastdiv(q1, gth.ne2);
    const int64_t  o  = (int64_t) (f - q0*gth.ne0.z)*gth.s0 + (int64_t) (q0 - q1*gth.ne1.z)*gth.s1 +
                        (int64_t) (q1 - q2*gth.ne2.z)*gth.s2 + (int64_t) q2*gth.s3;
    return ggml_cuda_cast<float>(src[o]);
}

static __device__ __forceinline__ int fwht_mmms_pos(const int k) {
    const int p = k % 64;
    return k - p + 16*((p/4) % 4) + 2*(p/16) + 8*((p/2) % 2) + p % 2;
}

// fused: multiply src by row r % v_rows of v before the transform, and also write the result to dst_q8_1 if it is not null
// (n_rows*N/QK8_1 q8_1 blocks, then as many block_y16 for the MS_C mat-vec), and the f16 y of the MS prompt matmuls to y16 and
// 1/scale to y_is if they are not null. y16w, gath: the y16 write and the view gather are compiled in (else the kernel is the one
// of ms-frac-widths, register for register)
template <int N, typename T, bool fused, bool y16w = false, bool gath = false>
__launch_bounds__(4*ggml_cuda_get_physical_warp_size(), 1)
__global__ void fwht_cuda(const T * src, float * dst, const int64_t n_rows, const float scale, const float * v, const int64_t v_rows,
        block_q8_1 * dst_q8_1, half * y16, float * y_is, const fwht_gather gth) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    const int64_t r = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;

    if (r >= n_rows) {
        return;
    }

    [[maybe_unused]] const int64_t i_row = r * N; // flat index of the first value of the row in src (gth)
    if constexpr (!gath) {
        src += r * N;
    }
    dst += r * N;
    if constexpr (fused) {
        v += (r % v_rows) * N;
    }

    static constexpr int el_w = N / warp_size;
    float     reg[el_w];
    const int lane = threadIdx.x;

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        float x = fwht_load<gath>(src, (gath ? i_row : 0) + i * warp_size + lane, gth);
        if constexpr (fused) {
            x *= v[i * warp_size + lane];
        }
        reg[i] = x * scale;
    }

#pragma unroll
    for (int h = 1; h < warp_size; h *= 2) {
#pragma unroll
        for (int j = 0; j < el_w; j++) {
            const float val  = reg[j];
            const float val2 = ggml_cuda_shfl_xor(val, h, warp_size);

            reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }

    // stages above the warp width: partner is another register of the same thread
    // one flat loop per stage: nvcc unrolls it fully, while nested loops left reg in local memory in the fused kernels
#pragma unroll
    for (int step = 1; step < el_w; step *= 2) {
#pragma unroll
        for (int j = 0; j < el_w; j++) {
            if ((j & step) == 0) {
                const float x = reg[j];
                const float y = reg[j + step];

                reg[j]        = x + y;
                reg[j + step] = x - y;
            }
        }
    }

#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        dst[i * warp_size + lane] = reg[i];
    }

    if constexpr (fused) {
        if (dst_q8_1 != nullptr) {
            block_y16 * y16b = (block_y16 *) (dst_q8_1 + n_rows * (N / QK8_1)) + r * (N / QK8_1);
            dst_q8_1 += r * (N / QK8_1);
#pragma unroll
            for (int i = 0; i < el_w; ++i) {
                quantize_q8_1_y16_value(dst_q8_1 + (i * warp_size + lane) / QK8_1, y16b + (i * warp_size + lane) / QK8_1, lane % QK8_1, reg[i]);
            }
        }
        if constexpr (N % 64 == 0 && y16w) {
            if (y16 != nullptr) {
                __shared__ half ysh[4][N];
                float amax = 0.0f;
#pragma unroll
                for (int i = 0; i < el_w; ++i) {
                    amax = fmaxf(amax, fabsf(reg[i]));
                }
                amax = warp_reduce_max<warp_size>(amax);
                const float ys = fwht_mmms_scale(amax);
                half * sh = ysh[threadIdx.y];
#pragma unroll
                for (int i = 0; i < el_w; ++i) {
                    sh[fwht_mmms_pos(i * warp_size + lane)] = __float2half_rn(reg[i]*ys);
                }
                __syncwarp();
                uint4 * yo = (uint4 *) (y16 + r * N);
                for (int j = lane; j < N/8; j += warp_size) {
                    yo[j] = ((const uint4 *) sh)[j];
                }
                if (lane == 0) {
                    y_is[r] = 1.0f/ys;
                }
            }
        }
    }
}

// Wide blocks: one row per thread block instead of per warp, so each thread keeps N/NT
// values rather than N/32. Stages below the warp width still shuffle, those up to the
// block width go through shared memory, and the rest stay in registers.
template <int N, int NT, typename T, bool fused, bool y16w = false, bool gath = false>
__launch_bounds__(NT, 1)
__global__ void fwht_cuda_block(const T * src, float * dst, const int64_t n_rows, const float scale, const float * v, const int64_t v_rows,
        block_q8_1 * dst_q8_1, half * y16, float * y_is, const fwht_gather gth) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int NE        = N / NT;
    static_assert(NE >= 1 && N % NT == 0 && NT % warp_size == 0, "bad FWHT block shape");

    __shared__ float s[N];

    const int64_t r = blockIdx.x;
    if (r >= n_rows) {
        return;
    }

    [[maybe_unused]] const int64_t i_row = r * N; // flat index of the first value of the row in src (gth)
    if constexpr (!gath) {
        src += r * N;
    }
    dst += r * N;
    if constexpr (fused) {
        v += (r % v_rows) * N;
    }

    const int tid  = threadIdx.x;
    const int lane = tid % warp_size;

    ggml_cuda_pdl_sync();

    float reg[NE];
#pragma unroll
    for (int i = 0; i < NE; ++i) {
        float x = fwht_load<gath>(src, (gath ? i_row : 0) + i * NT + tid, gth);
        if constexpr (fused) {
            x *= v[i * NT + tid];
        }
        reg[i] = x * scale;
    }

    // stages within a warp: partner differs in the lane bits
#pragma unroll
    for (int h = 1; h < warp_size; h *= 2) {
#pragma unroll
        for (int j = 0; j < NE; j++) {
            const float val  = reg[j];
            const float val2 = ggml_cuda_shfl_xor(val, h, warp_size);
            reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }

    // stages across warps: partner differs in the thread-index bits above the lane
#pragma unroll
    for (int h = warp_size; h < NT; h *= 2) {
#pragma unroll
        for (int j = 0; j < NE; j++) {
            s[j * NT + tid] = reg[j];
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < NE; j++) {
            const float val  = reg[j];
            const float val2 = s[j * NT + (tid ^ h)];
            reg[j] = (tid & h) == 0 ? val + val2 : val2 - val;
        }
        __syncthreads();
    }

    // stages above the block width: partner is another register of the same thread
    // one flat loop per stage, as in fwht_cuda
#pragma unroll
    for (int step = 1; step < NE; step *= 2) {
#pragma unroll
        for (int j = 0; j < NE; j++) {
            if ((j & step) == 0) {
                const float x = reg[j];
                const float y = reg[j + step];
                reg[j]        = x + y;
                reg[j + step] = x - y;
            }
        }
    }

#pragma unroll
    for (int i = 0; i < NE; ++i) {
        dst[i * NT + tid] = reg[i];
    }

    if constexpr (fused) {
        if (dst_q8_1 != nullptr) {
            block_y16 * y16b = (block_y16 *) (dst_q8_1 + n_rows * (N / QK8_1)) + r * (N / QK8_1);
            dst_q8_1 += r * (N / QK8_1);
#pragma unroll
            for (int i = 0; i < NE; ++i) {
                quantize_q8_1_y16_value(dst_q8_1 + (i * NT + tid) / QK8_1, y16b + (i * NT + tid) / QK8_1, tid % QK8_1, reg[i]);
            }
        }
        if constexpr (y16w) {
            __shared__ float wmax[NT/warp_size];
            float amax = 0.0f;
#pragma unroll
            for (int i = 0; i < NE; ++i) {
                amax = fmaxf(amax, fabsf(reg[i]));
            }
            amax = warp_reduce_max<warp_size>(amax);
            if (lane == 0) {
                wmax[tid / warp_size] = amax;
            }
            __syncthreads(); // also: all threads are done with s
            amax = 0.0f;
#pragma unroll
            for (int w = 0; w < NT/warp_size; ++w) {
                amax = fmaxf(amax, wmax[w]);
            }
            const float ys = fwht_mmms_scale(amax);
            half * sh = (half *) s;
#pragma unroll
            for (int i = 0; i < NE; ++i) {
                sh[fwht_mmms_pos(i * NT + tid)] = __float2half_rn(reg[i]*ys);
            }
            __syncthreads();
            uint4 * yo = (uint4 *) (y16 + r * N);
            for (int j = tid; j < N/8; j += NT) {
                yo[j] = ((const uint4 *) sh)[j];
            }
            if (tid == 0) {
                y_is[r] = 1.0f/ys;
            }
        }
    }
}

template <typename T, bool fused, bool y16w, bool gath>
static bool ggml_cuda_op_fwht_impl_t(ggml_backend_cuda_context & ctx, const T * src_d, ggml_tensor * dst, const float * v_d, const int64_t v_rows,
        block_q8_1 * dst_q8_1, half * y16, float * y_is, const fwht_gather gth) {
    const int     n    = dst->ne[0];
    const int64_t rows = ggml_nrows(dst);

    float *       dst_d = (float *) dst->data;

    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int rows_per_block = 4;

    const int64_t num_blocks = (rows + rows_per_block - 1) / rows_per_block;

    cudaStream_t                         stream = ctx.stream();
    dim3                                 grid_dims(num_blocks, 1, 1);
    dim3                                 block_dims(warp_size, rows_per_block, 1);
    const ggml_cuda_kernel_launch_params launch_params =
        ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);

    const float scale = 1 / sqrtf(n);

    switch (n) {
        case 64:
            ggml_cuda_kernel_launch(fwht_cuda<64, T, fused, y16w, gath>, launch_params, src_d, dst_d, rows, scale, v_d, v_rows, dst_q8_1, y16, y_is, gth);
            return true;
        case 128:
            ggml_cuda_kernel_launch(fwht_cuda<128, T, fused, y16w, gath>, launch_params, src_d, dst_d, rows, scale, v_d, v_rows, dst_q8_1, y16, y_is, gth);
            return true;
        case 256:
            ggml_cuda_kernel_launch(fwht_cuda<256, T, fused, y16w, gath>, launch_params, src_d, dst_d, rows, scale, v_d, v_rows, dst_q8_1, y16, y_is, gth);
            return true;
        case 512:
            ggml_cuda_kernel_launch(fwht_cuda<512, T, fused, y16w, gath>, launch_params, src_d, dst_d, rows, scale, v_d, v_rows, dst_q8_1, y16, y_is, gth);
            return true;
        default:
            break;
    }

    // wide blocks: one row per thread block
    {
        constexpr int nt = GGML_CUDA_FWHT_BLOCK_NT;

        dim3 grid_dims_w(rows, 1, 1);
        dim3 block_dims_w(nt, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params_w =
            ggml_cuda_kernel_launch_params(grid_dims_w, block_dims_w, 0, stream);

        switch (n) {
            case 1024:
                ggml_cuda_kernel_launch(fwht_cuda_block<1024, nt, T, fused, y16w, gath>, launch_params_w, src_d, dst_d, rows, scale, v_d, v_rows, dst_q8_1, y16, y_is, gth);
                return true;
            case 2048:
                ggml_cuda_kernel_launch(fwht_cuda_block<2048, nt, T, fused, y16w, gath>, launch_params_w, src_d, dst_d, rows, scale, v_d, v_rows, dst_q8_1, y16, y_is, gth);
                return true;
            case 4096:
                ggml_cuda_kernel_launch(fwht_cuda_block<4096, nt, T, fused, y16w, gath>, launch_params_w, src_d, dst_d, rows, scale, v_d, v_rows, dst_q8_1, y16, y_is, gth);
                return true;
#if !defined(GGML_USE_MUSA)
            // 32 KB of shared memory, above the MUSA limit; falls back there
            case 8192:
                ggml_cuda_kernel_launch(fwht_cuda_block<8192, nt, T, fused, y16w, gath>, launch_params_w, src_d, dst_d, rows, scale, v_d, v_rows, dst_q8_1, y16, y_is, gth);
                return true;
#endif // !defined(GGML_USE_MUSA)
            default:
                return false;
        }
    }
}

// the kernels with the y16 write / the view gather only where they are used
template <typename T, bool fused>
static bool ggml_cuda_op_fwht_impl(ggml_backend_cuda_context & ctx, const T * src_d, ggml_tensor * dst, const float * v_d, const int64_t v_rows,
        block_q8_1 * dst_q8_1, half * y16 = nullptr, float * y_is = nullptr, const fwht_gather gth = {}) {
    if constexpr (fused) {
        if (y16 != nullptr) {
            return gth.on ? ggml_cuda_op_fwht_impl_t<T, true, true, true >(ctx, src_d, dst, v_d, v_rows, dst_q8_1, y16, y_is, gth)
                          : ggml_cuda_op_fwht_impl_t<T, true, true, false>(ctx, src_d, dst, v_d, v_rows, dst_q8_1, y16, y_is, gth);
        }
        return gth.on ? ggml_cuda_op_fwht_impl_t<T, true, false, true >(ctx, src_d, dst, v_d, v_rows, dst_q8_1, y16, y_is, gth)
                      : ggml_cuda_op_fwht_impl_t<T, true, false, false>(ctx, src_d, dst, v_d, v_rows, dst_q8_1, y16, y_is, gth);
    } else {
        GGML_ASSERT(y16 == nullptr && !gth.on);
        return ggml_cuda_op_fwht_impl_t<T, false, false, false>(ctx, src_d, dst, v_d, v_rows, dst_q8_1, y16, y_is, gth);
    }
}

bool ggml_cuda_op_mul_mat_use_fwht(const struct ggml_tensor * op) {
    const struct ggml_tensor * a = op->src[0];
    const struct ggml_tensor * b = op->src[1];

    return op->op == GGML_OP_MUL_MAT && ggml_get_op_params_i32(op, 1) == GGML_HINT_SRC0_IS_HADAMARD &&
           a->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
           (b->type == GGML_TYPE_F32 || b->type == GGML_TYPE_F16) && ggml_is_contiguous(b) && ggml_is_contiguous(op) &&
           ggml_are_same_shape(b, op);
}

bool ggml_cuda_op_fwht(ggml_backend_cuda_context & ctx, const ggml_tensor * src, ggml_tensor * dst) {
    GGML_ASSERT(ggml_are_same_shape(src, dst));
    if (!ggml_is_contiguous(src) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32) {
        return false;
    }

    switch (src->type) {
        case GGML_TYPE_F32:
            return ggml_cuda_op_fwht_impl<float, false>(ctx, (const float *) src->data, dst, nullptr, 1, nullptr, nullptr, nullptr);
        case GGML_TYPE_F16:
            return ggml_cuda_op_fwht_impl<half, false>(ctx, (const half *) src->data, dst, nullptr, 1, nullptr, nullptr, nullptr);
        default:
            return false;
    }
}

// x is the operand with the shape of mul, v the vector that is broadcast over its rows
static void ggml_cuda_mul_fwht_operands(const ggml_tensor * mul, const ggml_tensor ** x, const ggml_tensor ** v) {
    *x = ggml_are_same_shape(mul, mul->src[0]) ? mul->src[0] : mul->src[1];
    *v = *x == mul->src[0] ? mul->src[1] : mul->src[0];
}

bool ggml_cuda_should_fuse_mul_fwht(const ggml_tensor * mul, const ggml_tensor * mm) {
    if (!ggml_cuda_op_mul_mat_use_fwht(mm)) {
        return false;
    }

    const ggml_tensor * x;
    const ggml_tensor * v;
    ggml_cuda_mul_fwht_operands(mul, &x, &v);

    return mul->type == GGML_TYPE_F32 && x->type == GGML_TYPE_F32 && v->type == GGML_TYPE_F32 &&
           ggml_are_same_shape(mul, x) && ggml_is_contiguous(x) && ggml_is_contiguous(v) &&
           v->ne[0] == x->ne[0] && ggml_nrows(v) == 1 && x->ne[0] % mm->ne[0] == 0;
}

bool ggml_cuda_op_mul_fwht(ggml_backend_cuda_context & ctx, const ggml_tensor * mul, ggml_tensor * mm, block_q8_1 * dst_q8_1,
        half * y16, float * y_is, const ggml_tensor * cont) {
    const ggml_tensor * x;
    const ggml_tensor * v;
    ggml_cuda_mul_fwht_operands(mul, &x, &v);

    if (cont == nullptr) {
        return ggml_cuda_op_fwht_impl<float, true>(ctx, (const float *) x->data, mm, (const float *) v->data, v->ne[0] / mm->ne[0], dst_q8_1,
            y16, y_is);
    }

    // x is a reshape of cont = CONT(view): read the values from the view
    const ggml_tensor * src = cont->src[0];
    fwht_gather gth = {};
    gth.on  = true;
    gth.ne0 = init_fastdiv_values((uint32_t) src->ne[0]);
    gth.ne1 = init_fastdiv_values((uint32_t) src->ne[1]);
    gth.ne2 = init_fastdiv_values((uint32_t) src->ne[2]);
    gth.s0  = src->nb[0]/sizeof(float);
    gth.s1  = src->nb[1]/sizeof(float);
    gth.s2  = src->nb[2]/sizeof(float);
    gth.s3  = src->nb[3]/sizeof(float);
    return ggml_cuda_op_fwht_impl<float, true>(ctx, (const float *) src->data, mm, (const float *) v->data, v->ne[0] / mm->ne[0], dst_q8_1,
        y16, y_is, gth);
}

// CONT of a float view (any strides, 32 bit flat index), RESHAPE, then the fused MUL + Hadamard MUL_MAT reading the CONT
bool ggml_cuda_should_fuse_cont_mul_fwht(const ggml_tensor * cont, const ggml_tensor * mul, const ggml_tensor * mm) {
    if (cont->op != GGML_OP_CONT || cont->type != GGML_TYPE_F32 || cont->src[0]->type != GGML_TYPE_F32 || !ggml_is_contiguous(cont)) {
        return false;
    }
    const ggml_tensor * src = cont->src[0];
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (src->nb[i] % sizeof(float) != 0) {
            return false;
        }
    }
    return ggml_nelements(cont) < INT32_MAX && src->ne[0] < INT32_MAX && src->ne[1] < INT32_MAX && src->ne[2] < INT32_MAX &&
           ggml_cuda_should_fuse_mul_fwht(mul, mm);
}
