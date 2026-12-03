#pragma once

#include "common.cuh"

// batched MS_C x f32 matrix multiplication on tensor cores (the batch sizes after MMVQ, and the small ones MMVQ is slow at)
bool ggml_cuda_should_use_mmms(enum ggml_type type, int cc, int64_t ne11);

void ggml_cuda_mul_mat_ms(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// MUL_MAT_ID of MS_C experts on tensor cores (the batches after MMVQ): the (token, slot) pairs of each expert in column tiles
bool ggml_cuda_should_use_mmms_id(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, int cc);

// the MUL_MAT_ID node dst over its expert groups in group_mask (bit g: group g; without expert groups: 1)
void ggml_cuda_mul_mat_ms_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst, unsigned int group_mask = 1);

// for the fused input rotation (node i_mm of cgraph, output mm): whether it should also write the f16 y of the MS prompt matmuls
bool ggml_cuda_mmms_y_wanted(const ggml_cgraph * cgraph, int i_mm, const ggml_tensor * mm, int cc);

// FFN gate and up of the same MS_C type in one kernel that writes glu(gate, up) (prompt batches)
bool ggml_cuda_should_fuse_mul_mat_ms(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, int cc);

void ggml_cuda_mul_mat_ms_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * up, const ggml_tensor * gate, ggml_tensor * glu);

// expert gate and up (MUL_MAT_ID, MS expert groups) and SWIGLU/GEGLU in one kernel per (gate group, up group) (prompt batches)
bool ggml_cuda_should_fuse_mul_mat_ms_id(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, int cc);

void ggml_cuda_mul_mat_ms_id_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * up, const ggml_tensor * gate, ggml_tensor * glu);

// drops the INT8 weight scales (GGML_CUDA_MMMS_INT8) of the tensors in [data, data + size) (device memory of device, or pinned
// host memory with device -1): the memory is written or freed
void ggml_cuda_mmms_i8_forget(int device, const void * data, size_t size);

// releases the INT8 pipeline resources of a backend context (its streams, events and graphs)
void ggml_cuda_mmms_i8p_release(ggml_backend_cuda_context * ctx);

// counts a stream capture of the INT8 pipeline with ggml's own (ggml-cuda.cu): +1 before it begins, -1 after it ends
void ggml_cuda_capture_count(int delta);
