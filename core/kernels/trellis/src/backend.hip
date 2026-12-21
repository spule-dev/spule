// Modified by spule-dev (2026): widened fused_both and fused_input completion eligibility to rows=1..4,
// added the fused-input completion prologue entry point and the per-context fused_both LDS budget.
#include "backend.hpp"
#include "gemv_fused_both.hpp"
#include "fused_both_policy.hpp"
#include "trellis_device.hpp"
#include "transforms.hpp"
#include "gemm.hpp"
#include "wmma_tiled.hpp"
#include "gemv.hpp"
#include "gemv_lds.hpp"
#include "gemv_fused.hpp"
#include "launch_policy.hpp"
#include "gemv_policy.hpp"
#include "fused_output_policy.hpp"
#include "gemv_output_direct.hpp"
#include <algorithm>
#include <limits>

static_assert(strix_trellis::DeviceWeights{}.fused_both_lds_budget == strix_trellis::kFusedBothLdsBase,
              "DeviceWeights default LDS budget must match the fused_both policy");
namespace strix_trellis {
static_assert(sizeof(size_t)==8,"The HIP backend requires a 64-bit host");
// Split policy uses measured cold vector shapes and enough WMMA workgroups for
// narrow outputs. It is shared by query and submission, with no mutable tuning.
int linear_split_count(const DeviceWeights& weights,int rows) {
    int requested;
    if(rows>8) {
        int tile_m=wmma_tile_rows(weights,rows);
        size_t groups=((size_t(rows)+tile_m-1)/tile_m)*((size_t(weights.output)+63)/64);
        if(medium_prefill_candidate(weights,rows)) {
            // A narrow M64 grid needs more K partitions. A partial second/third
            // M64 block benefits from additional parallelism in the measured tails.
            if(weights.output>=32768) requested=rows<64?4:1;
            else {
                size_t target=rows>64 && rows%64?512:256;
                requested=1;
                while(groups*size_t(requested)<target && requested<16) requested*=2;
            }
        } else {
            requested=1;
            while(groups*size_t(requested)<160 && requested<32) requested*=2;
        }
    } else {
        requested=measured_vector_splits(weights.input,weights.output,
            weights.bits,weights.codebook,rows);
    }
    return std::min(requested,weights.input/16);
}
static size_t align256(size_t value) { return (value+255)&~size_t(255); }
size_t linear_workspace_bytes(const DeviceWeights& w,int rows) {
    if(rows==0) return 0;
    if(rows<0 || w.input<=0 || w.output<=0 || w.input%128 || w.output%128) return SIZE_MAX;
    const size_t limit=std::numeric_limits<size_t>::max();
    size_t input_elements=size_t(rows)*size_t(w.input);
    size_t partial_elements=size_t(rows)*size_t(w.output);
    int splits=linear_split_count(w,rows);
    if(input_elements>(limit-255)/2 || partial_elements>limit/4/size_t(splits)) return SIZE_MAX;
    // The transform dispatch processes four 128-value groups per block.
    if(input_elements/128>size_t(UINT32_MAX)*4 || partial_elements/128>size_t(UINT32_MAX)*4) return SIZE_MAX;
    size_t input_bytes=align256(input_elements*2),partial_bytes=partial_elements*4*size_t(splits);
    if(partial_bytes>limit-input_bytes) return SIZE_MAX;
    return input_bytes+partial_bytes;
}

// Eligible dense mul1 geometries for fused_both (output >= 4608 avoids 1024-thread tail cliff on 20 WGPs)
// and 128-thread fused_input completion (512 <= output <= 16384 when not fused_both_eligible), rows=1..4.
static bool fused_both_eligible(const DeviceWeights& w,int rows) {
    if(rows<1 || rows>4 || !fused_both_shape_ok(w.input,w.output,w.bits,w.codebook,w.fused_both_capable))
        return false;
    return fused_both_lds_fits(w.input,rows,w.fused_both_lds_budget);
}
static bool measured_fusion_rows(const DeviceWeights& w,int rows) {
    if(rows<1 || rows>4) return false;
    if(w.codebook!=2 || w.bits<2 || w.bits>8) return false;
    if(w.input<512 || w.input>8192 || (w.input%128)!=0) return false;
    if(w.output<512 || w.output>16384 || (w.output%128)!=0) return false;
    const int splits=linear_split_count(w,rows);
    if((w.input/128)<splits) return false;
    const size_t h_stride=size_t((w.input/128+splits-1)/splits)*128u;
    return size_t(rows)*h_stride*sizeof(_Float16)<=32768u;
}
#ifdef STRIX_TRELLIS_PLAN_FUSED_COMPLETION
static bool fused_input_eligible(const DeviceWeights& w,int rows,bool prefer_wmma,const float* input,float* output) {
    FusedBothLayout direct{};
    if(fused_both_layout(w.input,w.output,w.bits,w.codebook,rows,prefer_wmma,
            w.fused_both_capable,w.trellis,input,w.suh,w.svh,w.bias,output,direct,
            w.fused_both_lds_budget)) return false;
    return !prefer_wmma && measured_fusion_rows(w,rows) && w.svh;
}
#endif
size_t linear_completion_counters(const DeviceWeights& w,int rows,bool prefer_wmma) {
#ifdef STRIX_TRELLIS_PLAN_FUSED_COMPLETION
    // Shapes eligible for fused_both use that one-launch path without completion counters.
    if(!prefer_wmma && measured_fusion_rows(w,rows) && w.svh &&
       !fused_both_eligible(w,rows)) return size_t(w.output/128)*32;  // one 128-byte line per counter
#else
    (void)w;(void)rows;(void)prefer_wmma;
#endif
    return 0;
}
hipError_t launch_linear_completed(const DeviceWeights& w,const float* input,float* output,int rows,
    void* workspace,uint32_t* counters,hipStream_t stream,float alpha,float beta,bool prefer_wmma) {
#ifdef STRIX_TRELLIS_PLAN_FUSED_COMPLETION
    if(counters && fused_input_eligible(w,rows,prefer_wmma,input,output)) {
        size_t bytes=linear_workspace_bytes(w,rows);
        if(bytes==SIZE_MAX || !workspace) return hipErrorInvalidValue;
        auto* partial=reinterpret_cast<float*>(reinterpret_cast<char*>(workspace)+align256(size_t(rows)*w.input*2));
        return launch_gemv_fused_complete(w,input,partial,output,counters,rows,linear_split_count(w,rows),stream,alpha,beta);
    }
#else
    (void)counters;
#endif
    return launch_linear(w,input,output,rows,workspace,stream,alpha,beta,prefer_wmma);
}
bool linear_prologue_eligible(const DeviceWeights& w,int rows) {
#ifdef STRIX_TRELLIS_PLAN_FUSED_COMPLETION
    return w.codebook==2 && w.bits>=2 && w.bits<=8 && w.svh && measured_fusion_rows(w,rows) &&
        !fused_both_eligible(w,rows);
#else
    (void)w;(void)rows;
    return false;
#endif
}
hipError_t launch_linear_completed_prologue(const DeviceWeights& w,const float* input,float* output,int rows,
    void* workspace,uint32_t* counters,hipStream_t stream,float alpha,float beta,const FusedInputPrologue& pro) {
#ifdef STRIX_TRELLIS_PLAN_FUSED_COMPLETION
    if(!counters || !workspace || !linear_prologue_eligible(w,rows) ||
       !fused_input_eligible(w,rows,false,input,output)) return hipErrorNotSupported;
    const size_t bytes=linear_workspace_bytes(w,rows);
    if(bytes==SIZE_MAX) return hipErrorInvalidValue;
    auto* partial=reinterpret_cast<float*>(reinterpret_cast<char*>(workspace)+align256(size_t(rows)*w.input*2));
    return launch_gemv_fused_complete_prologue(w,input,partial,output,counters,rows,linear_split_count(w,rows),
        stream,alpha,beta,pro);
#else
    (void)w;(void)input;(void)output;(void)rows;(void)workspace;(void)counters;(void)stream;
    (void)alpha;(void)beta;(void)pro;
    return hipErrorNotSupported;
#endif
}
hipError_t launch_linear(const DeviceWeights& w,const float* input,float* output,int rows,
    void* workspace,hipStream_t stream,float alpha,float beta,bool prefer_wmma) {
    if(rows==0) return hipSuccess;
    size_t bytes=linear_workspace_bytes(w,rows);
    if(bytes==SIZE_MAX || !workspace || w.bits<1 || w.bits>8 || w.codebook<0 || w.codebook>2) return hipErrorInvalidValue;
    FusedBothLayout direct{};
    if(fused_both_layout(w.input,w.output,w.bits,w.codebook,rows,prefer_wmma,
            w.fused_both_capable,w.trellis,input,w.suh,w.svh,w.bias,output,direct,
            w.fused_both_lds_budget))
        return launch_fused_both_trusted(w,input,output,rows,prefer_wmma,stream,alpha,beta);
    auto* transformed=reinterpret_cast<_Float16*>(workspace);
    auto* partial=reinterpret_cast<float*>(reinterpret_cast<char*>(workspace)+align256(size_t(rows)*w.input*2));
    int splits=linear_split_count(w,rows);
    // Larger heads, other formats and GEMM retain the separately staged path.
    bool fused=!prefer_wmma && measured_fusion_rows(w,rows);
    hipError_t status;
    if(fused) {
        status=launch_gemv_fused_input(w,input,partial,rows,rows,splits,stream);
        if(status!=hipSuccess)return status;
    } else {
        input_transform<<<(size_t(rows)*(w.input/128)+3)/4,128,0,stream>>>(input,w.suh,transformed,w.input,rows);
        status=hipGetLastError();if(status!=hipSuccess)return status;
        if(fused_output_candidate(w.input,w.output,w.bits,w.codebook,rows,splits,
                prefer_wmma,w.fused_output_capable,
                transformed && !(reinterpret_cast<uintptr_t>(transformed)&3u)))
            return launch_fused_output_trusted(w,transformed,output,stream,alpha,beta);
        if(prefer_wmma) {
            // Tiled core: same accumulation order per output, so the same bits.
            // With one split it can also apply the output transform in its epilogue.
            status=hipErrorNotSupported;
            if(wmma_tiled_enabled()) {
                if(wmma_tiled_fuse_selected(w,rows,splits)) {
                    WmmaFusedOutput fused_out{output,alpha,beta};
                    status=launch_wmma_tiled(w,transformed,partial,rows,splits,stream,&fused_out);
                    if(status!=hipErrorNotSupported) return status;
                }
                status=launch_wmma_tiled(w,transformed,partial,rows,splits,stream);
            }
            if(status==hipErrorNotSupported) status=launch_wmma_core(w,transformed,partial,rows,splits,stream);
            if(status!=hipSuccess)return status;
        } else {
            for(int begin=0;begin<rows;begin+=8) {
                status=launch_gemv_lds_core(w,transformed+size_t(begin)*w.input,partial+size_t(begin)*w.output,
                    std::min(8,rows-begin),rows,splits,stream);
                if(status!=hipSuccess)return status;
            }
        }
    }
    output_transform<<<(size_t(rows)*(w.output/128)+3)/4,128,0,stream>>>(partial,w.svh,w.bias,output,w.output,rows,splits,alpha,beta);
    return hipGetLastError();
}

bool linear_fused_w1_relu2_eligible(const DeviceWeights& w1,const DeviceWeights& w2,int rows) {
    if(rows<256 || !wmma_tiled_enabled() || !wmma_tiled_fused_output_enabled()) return false;
    if(!w1.trellis || !w1.suh || !w1.svh || !w2.suh) return false;
    if(w1.codebook!=2 || w1.bits<2 || w1.bits>8) return false;
    if(w1.input<=0 || w1.output<=0 || (w1.input%128)!=0 || (w1.output%128)!=0) return false;
    if(w2.input!=w1.output) return false;
    const int splits=linear_split_count(w1,rows);
    if(splits!=1) return false;
    // Only tile 8 (256x128 512t single-buf) instantiates FusedRelu2=true.
    const long blks=((long(rows)+255)/256)*(w1.output/128);
    return blks>=40 && wmma_tiled_fuse_selected(w1,rows,splits);
}

bool linear_pretransformed_no_partial(const DeviceWeights& w,int rows) {
    if(rows<=0 || !wmma_tiled_enabled() || !wmma_tiled_fused_output_enabled()) return false;
    if(!w.trellis || !w.suh || !w.svh) return false;
    if(w.input<=0 || w.output<=0 || (w.input%128)!=0 || (w.output%128)!=0) return false;
    const int splits=linear_split_count(w,rows);
    return splits==1 && wmma_tiled_fuse_selected(w,rows,splits);
}

bool linear_pretransformed_bf16_eligible(const DeviceWeights& w,int rows) {
    if(rows<256 || !linear_pretransformed_no_partial(w,rows)) return false;
    if(w.codebook!=2 || w.bits<2 || w.bits>8) return false;
    const long blks=((long(rows)+255)/256)*(w.output/128);
    return blks>=40;
}

hipError_t launch_linear_fused_w1_relu2(const DeviceWeights& w1,const DeviceWeights& w2,
    const float* input,void* out_w2_transformed_f16,int rows,float clamp_scale,
    void* workspace,hipStream_t stream) {
    if(rows==0) return hipSuccess;
    if(!input || !out_w2_transformed_f16 || !workspace ||
       (reinterpret_cast<uintptr_t>(workspace)&15u)!=0u ||
       (reinterpret_cast<uintptr_t>(out_w2_transformed_f16)&15u)!=0u ||
       !linear_fused_w1_relu2_eligible(w1,w2,rows)) return hipErrorNotSupported;
    const size_t bytes=linear_workspace_bytes(w1,rows);
    if(bytes==SIZE_MAX) return hipErrorInvalidValue;
    auto* transformed=reinterpret_cast<_Float16*>(workspace);
    input_transform<<<(size_t(rows)*(w1.input/128)+3)/4,128,0,stream>>>(input,w1.suh,transformed,w1.input,rows);
    hipError_t status=hipGetLastError();
    if(status!=hipSuccess) return status;
    WmmaFusedOutput fused{};
    fused.relu2_out_f16=reinterpret_cast<_Float16*>(out_w2_transformed_f16);
    fused.w2_suh=w2.suh;
    fused.clamp_scale=clamp_scale;
    return launch_wmma_tiled(w1,transformed,nullptr,rows,1,stream,&fused,8);
}

hipError_t launch_linear_pretransformed(const DeviceWeights& w,const void* transformed_f16,
    float* output,int rows,void* workspace,hipStream_t stream,float alpha,float beta) {
    if(rows==0) return hipSuccess;
    if(!transformed_f16 || !output ||
       (reinterpret_cast<uintptr_t>(transformed_f16)&15u)!=0u) return hipErrorInvalidValue;
    const size_t bytes=linear_workspace_bytes(w,rows);
    if(bytes==SIZE_MAX || w.bits<1 || w.bits>8 || w.codebook<0 || w.codebook>2) return hipErrorInvalidValue;
    const auto* transformed=reinterpret_cast<const _Float16*>(transformed_f16);
    float* partial=workspace
        ? reinterpret_cast<float*>(reinterpret_cast<char*>(workspace)+align256(size_t(rows)*w.input*2))
        : nullptr;
    const int splits=linear_split_count(w,rows);
    hipError_t status=hipErrorNotSupported;
    if(wmma_tiled_enabled()) {
        if(wmma_tiled_fuse_selected(w,rows,splits)) {
            WmmaFusedOutput fused_out{};
            fused_out.output=output;
            fused_out.alpha=alpha;
            fused_out.beta=beta;
            status=launch_wmma_tiled(w,transformed,partial,rows,splits,stream,&fused_out);
            if(status!=hipErrorNotSupported) return status;
        }
        if(!partial) return hipErrorInvalidValue;
        status=launch_wmma_tiled(w,transformed,partial,rows,splits,stream);
    }
    if(status==hipErrorNotSupported) {
        if(!partial) return hipErrorInvalidValue;
        status=launch_wmma_core(w,transformed,partial,rows,splits,stream);
    }
    if(status!=hipSuccess) return status;
    output_transform<<<(size_t(rows)*(w.output/128)+3)/4,128,0,stream>>>(partial,w.svh,w.bias,output,w.output,rows,splits,alpha,beta);
    return hipGetLastError();
}

hipError_t launch_linear_pretransformed_bf16(const DeviceWeights& w,const void* transformed_f16,
    uint16_t* output_bf16,int rows,hipStream_t stream,float alpha) {
    if(rows==0) return hipSuccess;
    if(!transformed_f16 || !output_bf16 || (reinterpret_cast<uintptr_t>(transformed_f16)&15u)!=0u)
        return hipErrorInvalidValue;
    if(!linear_pretransformed_bf16_eligible(w,rows)) return hipErrorNotSupported;
    if(linear_workspace_bytes(w,rows)==SIZE_MAX) return hipErrorInvalidValue;
    WmmaFusedOutput fused_out{};
    fused_out.output_bf16=output_bf16;
    fused_out.alpha=alpha;
    fused_out.beta=0.0f;
    return launch_wmma_tiled(w,reinterpret_cast<const _Float16*>(transformed_f16),
        nullptr,rows,1,stream,&fused_out,8);
}

hipError_t launch_input_transform_multi(const float* input,const uint16_t* const* suhs,
    void* const* outs_f16,int count,int input_size,int rows,hipStream_t stream) {
    if(rows==0) return hipSuccess;
    if(!input || !suhs || !outs_f16 || count<2 || count>4 ||
       input_size<=0 || (input_size%128)!=0 || rows<0) return hipErrorInvalidValue;
    MultiTransformArgs args{};
    for(int i=0;i<count;++i) {
        if(!suhs[i] || !outs_f16[i] || (reinterpret_cast<uintptr_t>(outs_f16[i])&15u)!=0u)
            return hipErrorInvalidValue;
        args.suhs[i]=suhs[i];
        args.outs[i]=reinterpret_cast<_Float16*>(outs_f16[i]);
    }
    const size_t groups_per_row=static_cast<size_t>(input_size)/128u;
    if(static_cast<size_t>(rows)>SIZE_MAX/groups_per_row) return hipErrorInvalidValue;
    const size_t total_groups=static_cast<size_t>(rows)*groups_per_row;
    const size_t blocks=(total_groups+3u)/4u;
    if(blocks>UINT32_MAX) return hipErrorInvalidValue;
    if(count==2) input_transform_multi<2><<<static_cast<uint32_t>(blocks),128,0,stream>>>(input,args,input_size,rows);
    else if(count==3) input_transform_multi<3><<<static_cast<uint32_t>(blocks),128,0,stream>>>(input,args,input_size,rows);
    else input_transform_multi<4><<<static_cast<uint32_t>(blocks),128,0,stream>>>(input,args,input_size,rows);
    return hipGetLastError();
}
}
