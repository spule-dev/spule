// Independent optional original-F32 input fusion; no backend policy changes.
// Modified by spule-dev (2026): added SaddrLane 2-phase prefetch, scalarized tile_n, Rows=1..4 support,
// parallel multi-row completion epilogue, flattened multi-row prologue with overlapped first-tile prefetch,
// and relu^2 / gated-rmsnorm input prologues.
#include "gemv_fused.hpp"
#include "hadamard.hpp"
#include "packed_decoder.hpp"
#include "trellis_optimized.hpp"
#include <type_traits>
namespace strix_trellis {
using FusedPair = _Float16 __attribute__((ext_vector_type(2)));
// Optional completion (R1..R4, Complete=true): the last of the 2*splits CTAs that write one 128-column group folds
// that group's partials and applies the output transform, with the same code and order as output_transform
// (ascending splits from +0, H128, svh scale, bias, alpha, beta). counters: one per group, zero between launches.
// Completion counters are kFusedCounterStride words apart (one 128-byte line each).
constexpr int kFusedCounterStride = 32;
struct FusedCompletion {
    const uint16_t* svh=nullptr;const float* bias=nullptr;float* output=nullptr;uint32_t* counters=nullptr;
    float alpha=1,beta=0;
};
// Input prologue helpers: the same expressions as clamped_relu_sqr_kernel (core/kernels/common_ops.hip)
// and gdp_gate_rmsnorm_kernel (core/kernels/gdp.hip), whose originals were ported from
// nemochonk-gufo-extension (MIT). Keep both sides bit-identical (tests/gpu/test_trellis_parity.hip).
__device__ __forceinline__ float prologue_relu_sqr(float a,float clamp_limit) {
    if(a<=0.0f) return 0.0f;
    const float t=(clamp_limit>0.0f)?(clamp_limit*tanhf(a/clamp_limit)):a;
    return t*t;
}
__device__ __forceinline__ float prologue_silu(float x) { return x/(1.0f+__expf(-x)); }
__device__ __forceinline__ float prologue_wave32_sum(float v) {
    #pragma unroll
    for(int off=16;off>0;off>>=1) v+=__shfl_xor(v,off,32);
    return v;
}
template<int Bits, bool Mul1, bool Debug, bool Complete=false, int Rows=1, int Pro=0>
__global__ void fused_input_kernel(const uint32_t* __restrict__ packed,
    const float* __restrict__ original,const uint16_t* __restrict__ suh,
    float* __restrict__ partial,int input,int output,int total_rows,int splits,
    int codebook,_Float16* debug_a,float* debug_h,FusedCompletion done={},
    FusedInputPrologue pro={}) {
    extern __shared__ __attribute__((aligned(16))) _Float16 cache[];
    const int wave=threadIdx.x/32,lane=threadIdx.x&31;
    const int beginH=(input/128)*blockIdx.y/splits;
    const int endH=(input/128)*(blockIdx.y+1)/splits;
    const size_t h_stride=size_t((input/128+splits-1)/splits)*128u;
    const int begin=beginH*8,end=endH*8;
    int tile_n;
    if constexpr (Mul1 && Bits >= 2) {
        tile_n = __builtin_amdgcn_readfirstlane(int(blockIdx.x) * 4 + wave);
    } else {
        tile_n = blockIdx.x * 4 + wave;
    }
    struct EmptyPrefetch {};
    using PrefetchRaw = std::conditional_t<(Mul1 && Bits >= 2),
        typename packed_decode::SaddrLane<Bits>::Raw, EmptyPrefetch>;
    [[maybe_unused]] const size_t n_tiles = size_t(output / 16);
    [[maybe_unused]] const size_t tile_stride = n_tiles * (Bits * 8);
    [[maybe_unused]] const uint32_t* row = packed + (size_t(begin) * n_tiles + tile_n) * (Bits * 8);
    [[maybe_unused]] PrefetchRaw next{};
    // Overlap the first weight-tile DRAM fetch with the input prologue + __syncthreads().
    if constexpr (Mul1 && Bits >= 2) {
        if (begin < end) next = packed_decode::SaddrLane<Bits>::issue(row);
    }
    const int num_h=endH-beginH;
    if(num_h>0) {
        const int total_rh=Rows*num_h;
        for(int rh=wave;rh<total_rh;rh+=4) {
            int r=0,lh=rh;
            if constexpr(Rows>1) {
                #pragma unroll
                for(int k=1;k<Rows;++k) {
                    if(lh>=num_h) { lh-=num_h; ++r; }
                }
            }
            const int h=beginH+lh;
            const float* xrow=original+size_t(r)*size_t(input);
            _Float16* crow=cache+size_t(r)*h_stride;
            float values[4];
            if constexpr(Pro==0) {
                #pragma unroll
                for(int j=0;j<4;++j) {
                    int channel=h*128+lane+32*j;
                    float scaled=materialize_fp32(xrow[channel]*__half2float(__ushort_as_half(suh[channel])));
                    values[j]=float(_Float16(scaled));
                }
            } else {
                float xin[4];
                #pragma unroll
                for(int j=0;j<4;++j) xin[j]=xrow[h*128+lane+32*j];
                if constexpr(Pro==FusedInputPrologue::kReluSqr) {
                    #pragma unroll
                    for(int j=0;j<4;++j) xin[j]=prologue_relu_sqr(xin[j],pro.clamp);
                } else {
                    // One 128-column chunk holds two 64-column heads: j=0,1 and j=2,3. Each
                    // head sum adds the two 32-lane partials in the standalone kernel's order.
                    const float* grow=pro.gate+size_t(r)*size_t(input);
                    #pragma unroll
                    for(int j=0;j<4;++j) xin[j]=xin[j]*prologue_silu(grow[h*128+lane+32*j]);
                    const float s0=prologue_wave32_sum(xin[0]*xin[0]);
                    const float s1=prologue_wave32_sum(xin[1]*xin[1]);
                    const float s2=prologue_wave32_sum(xin[2]*xin[2]);
                    const float s3=prologue_wave32_sum(xin[3]*xin[3]);
                    const float inv_lo=rsqrtf((s0+s1)/64.0f+pro.eps);
                    const float inv_hi=rsqrtf((s2+s3)/64.0f+pro.eps);
                    #pragma unroll
                    for(int j=0;j<4;++j)
                        xin[j]=xin[j]*(j<2?inv_lo:inv_hi)*pro.norm[h*128+lane+32*j];
                }
                #pragma unroll
                for(int j=0;j<4;++j) {
                    int channel=h*128+lane+32*j;
                    float scaled=materialize_fp32(xin[j]*__half2float(__ushort_as_half(suh[channel])));
                    values[j]=float(_Float16(scaled));
                }
            }
            hadamard128(values);
            #pragma unroll
            for(int j=0;j<4;++j) {
                int local=(h-beginH)*128+lane+32*j;
                crow[local]=_Float16(values[j]);
                if constexpr(Debug) if(r==0 && blockIdx.x==0) {
                    if(debug_a) debug_a[beginH*128+local]=_Float16(values[j]);
                    if(debug_h) debug_h[beginH*128+local]=values[j];
                }
            }
        }
    }
    __syncthreads(); // All four waves, including empty H chunks.
    float sums[Rows][2] = {};
    if constexpr (Mul1 && Bits >= 2) {
        if (begin < end) {
            using Reader = packed_decode::SaddrLane<Bits>;
            for (int k = begin; k < end; ++k, row += tile_stride) {
                const Reader tile(next);
                if (k + 1 < end) next = Reader::issue(row + tile_stride);
                __builtin_amdgcn_sched_barrier(0);
                FusedPair activations[Rows][2];
                int channel = k * 16 + 2 * (lane & 3);
                #pragma unroll
                for (int r = 0; r < Rows; ++r) {
                    const _Float16* crow = cache + size_t(r) * h_stride;
                    __builtin_memcpy(&activations[r][0], crow + channel - begin * 16, sizeof(FusedPair));
                    __builtin_memcpy(&activations[r][1], crow + channel - begin * 16 + 8, sizeof(FusedPair));
                }
                #pragma unroll
                for (int pair = 0; pair < 4; ++pair) {
                    uint32_t a, b;
                    if (pair == 0) { a = tile.template state<0>(); b = tile.template state<1>(); }
                    else if (pair == 1) { a = tile.template state<2>(); b = tile.template state<3>(); }
                    else if (pair == 2) { a = tile.template state<4>(); b = tile.template state<5>(); }
                    else { a = tile.template state<6>(); b = tile.template state<7>(); }
                    FusedPair w = __builtin_bit_cast(FusedPair, packed_decode::mul1_half2(a, b));
                    #pragma unroll
                    for (int r = 0; r < Rows; ++r) {
                        sums[r][pair / 2] = __builtin_amdgcn_fdot2(w, activations[r][pair & 1], sums[r][pair / 2], false);
                    }
                }
            }
        }
    } else {
        for(int k=begin;k<end;++k) {
            optimized::AlignedLane<Bits,true> tile(packed+(size_t(k)*(output/16)+tile_n)*Bits*8);
            // Each activation pair is shared by the low and high output columns.
            FusedPair activations[Rows][2];
            #pragma unroll
            for(int r=0;r<Rows;++r) {
                int channel=k*16+2*(lane&3);
                const _Float16* crow=cache+size_t(r)*h_stride;
                __builtin_memcpy(&activations[r][0],crow+channel-begin*16,sizeof(FusedPair));
                __builtin_memcpy(&activations[r][1],crow+channel-begin*16+8,sizeof(FusedPair));
            }
            #pragma unroll
            for(int pair=0;pair<4;++pair) {
                uint32_t a,b;
                // Explicit instantiations keep bit offsets compile-time constants.
                if(pair==0) {a=tile.template state<0>();b=tile.template state<1>();}
                else if(pair==1) {a=tile.template state<2>();b=tile.template state<3>();}
                else if(pair==2) {a=tile.template state<4>();b=tile.template state<5>();}
                else {a=tile.template state<6>();b=tile.template state<7>();}
                FusedPair w;
                if constexpr(Mul1) {
                    __half2 decoded=optimized::mul1_half2(a,b);
                    w=__builtin_bit_cast(FusedPair,decoded);
                } else {w[0]=_Float16(codebook_value(a,codebook));w[1]=_Float16(codebook_value(b,codebook));}
                #pragma unroll
                for(int r=0;r<Rows;++r)
                    sums[r][pair/2]=__builtin_amdgcn_fdot2(w,activations[r][pair&1],sums[r][pair/2],false);
            }
        }
    }
    #pragma unroll
    for(int r=0;r<Rows;++r) {
        #pragma unroll
        for(int h=0;h<2;++h) {
            float v=sums[r][h];v+=__shfl_down(v,2,4);v+=__shfl_down(v,1,4);
            if(!(lane&3)) partial[(size_t(blockIdx.y)*total_rows+r)*output+tile_n*16+lane/4+h*8]=v;
        }
    }
    if constexpr(Complete) {
        __shared__ bool last;
        // gfx1151: agent-scope release drains wave GL0 writes before s_barrier; thread 0 uses a
        // GL2-coherent agent-scope ACQ_REL fetch_add and only the winning CTA issues ACQUIRE before
        // reading partials. Counter resets to 0 before exit for serialized plan launches.
        __builtin_amdgcn_fence(__ATOMIC_RELEASE,"agent");
        __syncthreads();
        const int group=blockIdx.x/2;
        uint32_t* counter=done.counters+size_t(group)*kFusedCounterStride;
        if(!threadIdx.x) {
            const auto old=__hip_atomic_fetch_add(counter,1u,__ATOMIC_ACQ_REL,__HIP_MEMORY_SCOPE_AGENT);
            last=old==unsigned(2*splits-1);
            if(last) __hip_atomic_store(counter,0u,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);
        }
        __syncthreads();
        if(!last) return;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE,"agent");
        // output_transform for rows 0..Rows-1 of this group. Reuse dead dynamic LDS cache[]
        // (no extra static LDS so occupancy stays intact), then up to 4 waves run H128 + svh
        // + store in parallel.
        static_assert(!Complete || Rows <= 4, "parallel completion epilogue assumes Rows <= 4 waves");
        float* folded=reinterpret_cast<float*>(cache);
        const int group_begin=group*128;
        const size_t stride=size_t(total_rows)*output;
        #pragma unroll
        for(int r=0;r<Rows;++r) {
            const float* column=partial+size_t(r)*output+group_begin+threadIdx.x;
            float sum=0;
            for(int s0=0;s0<splits;s0+=8) {
                float batch[8];
                #pragma unroll
                for(int k=0;k<8;++k) batch[k]=s0+k<splits ? column[size_t(s0+k)*stride] : 0.f;
                #pragma unroll
                for(int k=0;k<8;++k) if(s0+k<splits) sum+=batch[k];
            }
            folded[r*128+threadIdx.x]=sum;
        }
        __syncthreads();
        if(wave<Rows) {
            const int r=wave;
            float values[4];
            #pragma unroll
            for(int j=0;j<4;++j) values[j]=folded[r*128+lane+32*j];
            hadamard128(values);
            #pragma unroll
            for(int j=0;j<4;++j) {
                const int channel=group_begin+lane+32*j;
                const size_t yc=size_t(r)*size_t(output)+channel;
                float value=values[j]*__half2float(__ushort_as_half(done.svh[channel]));
                if(done.bias) value+=done.bias[channel];
                value*=done.alpha;
                if(done.beta!=0) value+=done.beta*done.output[yc];
                done.output[yc]=value;
            }
        }
    }
}
template<int Bits,bool Mul1,bool Debug,int Rows>
static hipError_t run(const DeviceWeights& w,const float* x,float* y,int total,int splits,
    hipStream_t stream,_Float16* a,float* h) {
    // ceil(H/splits) blocks per row; caller ensures LDS <= 32768 for Rows > 1.
    size_t lds=size_t(Rows)*size_t((w.input/128+splits-1)/splits)*128*2;
    const size_t fold_lds=size_t(Rows)*128u*sizeof(float);
    if(lds<fold_lds) lds=fold_lds;
    if(lds>32768u) return hipErrorInvalidValue;
    fused_input_kernel<Bits,Mul1,Debug,false,Rows><<<dim3(w.output/64,splits),128,lds,stream>>>(
        w.trellis,x,w.suh,y,w.input,w.output,total,splits,w.codebook,a,h);
    return hipGetLastError();
}
template<bool Debug>
static hipError_t dispatch(const DeviceWeights& w,const float* x,float* y,int rows,
    int total,int splits,hipStream_t stream,_Float16* a,float* h) {
    if(!w.trellis||!w.suh||!x||!y||rows<1||rows>4||total<rows||splits<1||splits>65535||
        w.input<=0||w.input>8192||w.output<=0||w.input%128||w.output%128||
        w.codebook<0||w.codebook>2) return hipErrorInvalidValue;
    if(rows>1 && (w.codebook!=2 || w.bits<2 || w.bits>8)) return hipErrorInvalidValue;
    if(rows==1) {
        #define CASE(B) case B:return w.codebook==2?run<B,true,Debug,1>(w,x,y,total,splits,stream,a,h):run<B,false,Debug,1>(w,x,y,total,splits,stream,a,h)
        switch(w.bits) {CASE(1);CASE(2);CASE(3);CASE(4);CASE(5);CASE(6);CASE(7);CASE(8);default:return hipErrorInvalidValue;}
        #undef CASE
    }
    #define CASE_R(B, R) case B:return run<B,true,Debug,R>(w,x,y,total,splits,stream,a,h)
    #define DISPATCH_R(R) case R: switch(w.bits) {CASE_R(2,R);CASE_R(3,R);CASE_R(4,R);CASE_R(5,R);CASE_R(6,R);CASE_R(7,R);CASE_R(8,R);default:return hipErrorInvalidValue;}
    switch(rows) {DISPATCH_R(2);DISPATCH_R(3);DISPATCH_R(4);default:return hipErrorInvalidValue;}
    #undef DISPATCH_R
    #undef CASE_R
}
hipError_t launch_gemv_fused_input(const DeviceWeights& w,const float* x,float* y,
    int rows,int total,int splits,hipStream_t stream) {
    return dispatch<false>(w,x,y,rows,total,splits,stream,nullptr,nullptr);
}
hipError_t launch_gemv_fused_input_debug(const DeviceWeights& w,const float* x,float* y,
    int rows,int total,int splits,hipStream_t stream,_Float16* a,float* h) {
    return dispatch<true>(w,x,y,rows,total,splits,stream,a,h);
}
#ifdef STRIX_TRELLIS_PLAN_FUSED_COMPLETION
template<int Bits,bool Mul1,int Rows>
static hipError_t run_complete(const DeviceWeights& w,const float* x,float* partial,int splits,
    hipStream_t stream,const FusedCompletion& done) {
    size_t lds=size_t(Rows)*size_t((w.input/128+splits-1)/splits)*128*2;
    const size_t fold_lds=size_t(Rows)*128u*sizeof(float);
    if(lds<fold_lds) lds=fold_lds;
    if(lds>32768u) return hipErrorInvalidValue;
    fused_input_kernel<Bits,Mul1,false,true,Rows><<<dim3(w.output/64,splits),128,lds,stream>>>(
        w.trellis,x,w.suh,partial,w.input,w.output,Rows,splits,w.codebook,nullptr,nullptr,done);
    return hipGetLastError();
}
hipError_t launch_gemv_fused_complete(const DeviceWeights& w,const float* x,float* partial,float* y,
    uint32_t* counters,int rows,int splits,hipStream_t stream,float alpha,float beta) {
    if(!w.trellis||!w.suh||!w.svh||!x||!partial||!y||!counters||rows<1||rows>4||splits<1||splits>65535||
        w.input<=0||w.input>8192||w.output<=0||w.input%128||w.output%128||
        w.codebook<0||w.codebook>2) return hipErrorInvalidValue;
    if(rows>1 && (w.codebook!=2 || w.bits<2 || w.bits>8)) return hipErrorInvalidValue;
    FusedCompletion done;
    done.svh=w.svh;done.bias=w.bias;done.output=y;done.counters=counters;done.alpha=alpha;done.beta=beta;
    if(rows==1) {
        #define CASE(B) case B:return w.codebook==2?run_complete<B,true,1>(w,x,partial,splits,stream,done):run_complete<B,false,1>(w,x,partial,splits,stream,done)
        switch(w.bits) {CASE(1);CASE(2);CASE(3);CASE(4);CASE(5);CASE(6);CASE(7);CASE(8);default:return hipErrorInvalidValue;}
        #undef CASE
    }
    #define CASE_RC(B, R) case B:return run_complete<B,true,R>(w,x,partial,splits,stream,done)
    #define DISPATCH_RC(R) case R: switch(w.bits) {CASE_RC(2,R);CASE_RC(3,R);CASE_RC(4,R);CASE_RC(5,R);CASE_RC(6,R);CASE_RC(7,R);CASE_RC(8,R);default:return hipErrorInvalidValue;}
    switch(rows) {DISPATCH_RC(2);DISPATCH_RC(3);DISPATCH_RC(4);default:return hipErrorInvalidValue;}
    #undef DISPATCH_RC
    #undef CASE_RC
}
template<int Bits,int Rows,int Pro>
static hipError_t run_complete_prologue(const DeviceWeights& w,const float* x,float* partial,int splits,
    hipStream_t stream,const FusedCompletion& done,const FusedInputPrologue& pro) {
    size_t lds=size_t(Rows)*size_t((w.input/128+splits-1)/splits)*128*2;
    const size_t fold_lds=size_t(Rows)*128u*sizeof(float);
    if(lds<fold_lds) lds=fold_lds;
    if(lds>32768u) return hipErrorInvalidValue;
    fused_input_kernel<Bits,true,false,true,Rows,Pro><<<dim3(w.output/64,splits),128,lds,stream>>>(
        w.trellis,x,w.suh,partial,w.input,w.output,Rows,splits,w.codebook,nullptr,nullptr,done,pro);
    return hipGetLastError();
}
hipError_t launch_gemv_fused_complete_prologue(const DeviceWeights& w,const float* x,float* partial,float* y,
    uint32_t* counters,int rows,int splits,hipStream_t stream,float alpha,float beta,
    const FusedInputPrologue& pro) {
    if(!w.trellis||!w.suh||!w.svh||!x||!partial||!y||!counters||rows<1||rows>4||splits<1||splits>65535||
        w.input<=0||w.input>8192||w.output<=0||w.input%128||w.output%128||
        w.codebook!=2||w.bits<2||w.bits>8) return hipErrorInvalidValue;
    constexpr int kRelu=FusedInputPrologue::kReluSqr, kGate=FusedInputPrologue::kGateRmsNorm64;
    if(pro.kind==kGate && (!pro.gate || !pro.norm)) return hipErrorInvalidValue;
    if(pro.kind!=kRelu && pro.kind!=kGate) return hipErrorInvalidValue;
    FusedCompletion done;
    done.svh=w.svh;done.bias=w.bias;done.output=y;done.counters=counters;done.alpha=alpha;done.beta=beta;
    #define CASE_PRO(B, R) case B: return pro.kind==kRelu \
        ? run_complete_prologue<B,R,kRelu>(w,x,partial,splits,stream,done,pro) \
        : run_complete_prologue<B,R,kGate>(w,x,partial,splits,stream,done,pro)
    #define DISPATCH_PRO(R) case R: switch(w.bits) {CASE_PRO(2,R);CASE_PRO(3,R);CASE_PRO(4,R);CASE_PRO(5,R);CASE_PRO(6,R);CASE_PRO(7,R);CASE_PRO(8,R);default:return hipErrorInvalidValue;}
    switch(rows) {DISPATCH_PRO(1);DISPATCH_PRO(2);DISPATCH_PRO(3);DISPATCH_PRO(4);default:return hipErrorInvalidValue;}
    #undef DISPATCH_PRO
    #undef CASE_PRO
}
#endif
}
