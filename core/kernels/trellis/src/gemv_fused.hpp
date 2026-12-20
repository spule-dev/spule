#pragma once
// Modified by spule-dev (2026): widened fused input/complete entrypoints to rows=1..4 for mul1 K=2..8,
// added the input-prologue completion entrypoint.
#include "backend.hpp"
namespace strix_trellis {
// Optional R1..R4 (R2..R4 for codebook==2, K=2..8, LDS<=32768). I/N positive multiples of 128, I <=8192.
// Original F32 input, signed suh, RN32 -> RN16 -> H128F32 -> RN16.
// Partial layout [splits,total_rows,N]; caller supplies the row offset.
// H128-aligned splits differ from the legacy I16 split reduction tree.
// No allocation, transfer or synchronization; output transform is separate.
hipError_t launch_gemv_fused_input(const DeviceWeights&,const float*,float*,
    int rows,int total_rows,int splits,hipStream_t);
// Diagnostic variant: block x=0 emits the entire transformed input once.
hipError_t launch_gemv_fused_input_debug(const DeviceWeights&,const float*,float*,
    int rows,int total_rows,int splits,hipStream_t,_Float16* a,float* h);
#ifdef STRIX_TRELLIS_PLAN_FUSED_COMPLETION
// R1..R4 with the output transform folded in: the last CTA of each 128-column group completes it.
// counters: output/128 entries 32 words apart (one 128-byte line each), zero before the launch; the kernel
// leaves them zero.
hipError_t launch_gemv_fused_complete(const DeviceWeights&,const float* x,float* partial,float* y,
    uint32_t* counters,int rows,int splits,hipStream_t,float alpha,float beta);
// launch_gemv_fused_complete with FusedInputPrologue applied to x as it is loaded (mul1, K=2..8).
hipError_t launch_gemv_fused_complete_prologue(const DeviceWeights&,const float* x,float* partial,float* y,
    uint32_t* counters,int rows,int splits,hipStream_t,float alpha,float beta,const FusedInputPrologue&);
#endif
}
