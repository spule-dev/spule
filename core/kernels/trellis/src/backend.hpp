#pragma once
// Modified by spule-dev (2026): added get_device_weights() internal accessor, the grouped
// fused_both launch, fused-input completion prologues and the per-context fused_both LDS budget.
// Also included by host-compiler translation units (core/models): keep this header plain C++.
#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>
#include "strix_trellis.h"
namespace strix_trellis {
struct DeviceWeights {
    const uint32_t* trellis;
    const uint16_t* suh;
    const uint16_t* svh;
    const float* bias;
    int input;
    int output;
    int bits;
    int codebook;
    bool fused_output_capable = false;
    bool fused_both_capable = false;
    size_t fused_both_lds_budget = 49152;  // kFusedBothLdsBase, or 65536 for an opted-in context
};
bool get_device_weights(strix_weights w, DeviceWeights& out);
// Creation-time probe only; unknown HIP errors propagate to the caller.
hipError_t query_fused_output_resources(int expected_device,
    size_t shared_bytes,bool* supported);
// Complete operator, original-basis row-major FP32 tensors. No allocations,
// transfers or synchronization. Caller-owned 256-byte-aligned workspace.
// Integer bits 1..8 initially. bias is optional device FP32 [output].
size_t linear_workspace_bytes(const DeviceWeights& weights, int rows);
// K partitions of launch_linear; fixes the numerics of the partial sums.
int linear_split_count(const DeviceWeights& weights, int rows);
hipError_t launch_linear(const DeviceWeights& weights, const float* input,
    float* output, int rows, void* workspace, hipStream_t stream,
    float alpha, float beta, bool prefer_wmma);
// Completion counter words a prepared plan needs to run this call as one launch (0: not applicable).
// The counters must be zero before the first launch; every launch leaves them zero.
size_t linear_completion_counters(const DeviceWeights& weights, int rows, bool prefer_wmma);
// launch_linear with the output transform folded into the core for the cases above.
hipError_t launch_linear_completed(const DeviceWeights& weights, const float* input,
    float* output, int rows, void* workspace, uint32_t* counters, hipStream_t stream,
    float alpha, float beta, bool prefer_wmma);

// Grouped fused_both: up to kFusedBothGroupMax matrices sharing the input vector, input width,
// K and codebook mul1 run as one launch (alpha 1, beta 0). Each matrix computes exactly what the
// single-matrix fused_both kernel computes for it; for outputs below the fused_both dispatch
// threshold (4608) that differs in the last bits from the fused-input path launch_linear uses.
// y[i] is [rows, w[i]->output].
constexpr int kFusedBothGroupMax = 4;
bool fused_both_group_eligible(const DeviceWeights* const* w, float* const* y, int count,
    const float* x, int rows);
hipError_t launch_fused_both_group(const DeviceWeights* const* w, float* const* y, int count,
    const float* x, int rows, hipStream_t stream);
// Elementwise or per-64-column input operation folded into the fused-input completion core.
// kind 1: x -> (x <= 0 ? 0 : (clamp > 0 ? clamp*tanh(x/clamp) : x)^2).
// kind 2: x -> rmsnorm64(x * silu(gate)) * norm (per 64-column head, eps added to the mean).
// Bit-identical to running the standalone activation/normalization kernel first.
struct FusedInputPrologue {
    static constexpr int kReluSqr = 1;
    static constexpr int kGateRmsNorm64 = 2;
    int kind = 0;
    float clamp = 0.0f;
    const float* gate = nullptr;  // kind 2: [rows, input]
    const float* norm = nullptr;  // kind 2: [input]
    float eps = 0.0f;
};
// True when launch_linear_completed() would use the fused-input completion core for this
// shape, which is what launch_linear_completed_prologue() requires.
bool linear_prologue_eligible(const DeviceWeights& weights, int rows);
hipError_t launch_linear_completed_prologue(const DeviceWeights& weights, const float* input,
    float* output, int rows, void* workspace, uint32_t* counters, hipStream_t stream,
    float alpha, float beta, const FusedInputPrologue& prologue);

// Prefill fused FFN W1 -> clamped_relu_sqr -> W2 input_transform (writes FP16 [rows, w1.output])
// and pre-transformed WMMA GEMM (skips input_transform).
bool linear_fused_w1_relu2_eligible(const DeviceWeights& w1, const DeviceWeights& w2, int rows);
bool linear_pretransformed_no_partial(const DeviceWeights& weights, int rows);
bool linear_pretransformed_bf16_eligible(const DeviceWeights& weights, int rows);
hipError_t launch_linear_fused_w1_relu2(const DeviceWeights& w1, const DeviceWeights& w2,
    const float* input, void* out_w2_transformed_f16, int rows, float clamp_scale,
    void* workspace, hipStream_t stream);
hipError_t launch_linear_pretransformed(const DeviceWeights& weights, const void* transformed_f16,
    float* output, int rows, void* workspace, hipStream_t stream, float alpha, float beta);
hipError_t launch_linear_pretransformed_bf16(const DeviceWeights& weights, const void* transformed_f16,
    uint16_t* output_bf16, int rows, hipStream_t stream, float alpha = 1.0f);
hipError_t launch_input_transform_multi(const float* input, const uint16_t* const* suhs,
    void* const* outs_f16, int count, int input_size, int rows, hipStream_t stream);
}
