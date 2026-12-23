// Literal independent prototype b79f058; see reports/runtime-v15-candidate.md.
// Modified by spule-dev (2026): added 2-phase SaddrLane prefetch, K=2..8, Rows=1..4 multi-row support,
// flattened multi-row prologue with overlapped first-tile prefetch, grouped launch (both_group), and the
// opt-in 64 KiB LDS probe.
#include "gemv_fused_both.hpp"
#include "fused_both_policy.hpp"
#include "packed_decoder.hpp"
#include "hadamard.hpp"
namespace strix_trellis::fused_both {
using Pair = _Float16 __attribute__((ext_vector_type(2)));
static_assert(sizeof(Pair)==4);
// Body shared by the single-matrix kernel and the grouped launch; `block` is the 128-column
// group of this matrix (the grid x index for the single-matrix kernel).
template<int Bits,Mode M,int Rows>
__device__ __forceinline__ void both_body(const uint32_t* __restrict__ packed,
    const float* __restrict__ original,const uint16_t* __restrict__ suh,
    const uint16_t* __restrict__ svh,const float* __restrict__ bias,
    float* __restrict__ y,float* __restrict__ dump,_Float16* debug_a,
    float* debug_h,int input,int output,float alpha,float beta,int block) {
    extern __shared__ _Float16 cache[] __attribute__((aligned(16)));
    __shared__ float partial[Rows][4][128];
    const int lane=threadIdx.x&31;
    const int wave=__builtin_amdgcn_readfirstlane(int(threadIdx.x)/32);
    const int g=__builtin_amdgcn_readfirstlane(wave/8);
    const int nw=__builtin_amdgcn_readfirstlane(wave%8);
    const int tile=__builtin_amdgcn_readfirstlane(block*8+nw);
    const int H=input/128, stride=((H+3)/4)*128;
    const int Hbegin=H*g/4, Hend=H*(g+1)/4;
    const int kbegin=8*Hbegin, kend=8*Hend;
    const size_t n_tiles=size_t(output/16);
    const size_t tile_stride=n_tiles*(Bits*8);
    const uint32_t* row=packed+(size_t(kbegin)*n_tiles+tile)*Bits*8;
    using Reader=packed_decode::SaddrLane<Bits>;
    typename Reader::Raw next{};
    // Overlap the first weight-tile DRAM fetch with the H128 input prologue + B1 barrier.
    if(kbegin<kend) next=Reader::issue(row);
    const int num_h=Hend-Hbegin;
    if(num_h>0) {
        const int total_rh=Rows*num_h;
        for(int rh=nw;rh<total_rh;rh+=8) {
            int r=0,lh=rh;
            if constexpr(Rows>1) {
                #pragma unroll
                for(int k=1;k<Rows;++k) {
                    if(lh>=num_h) { lh-=num_h; ++r; }
                }
            }
            const int h=Hbegin+lh;
            const float* xrow=original+size_t(r)*size_t(input);
            float v[4];
            #pragma unroll
            for(int j=0;j<4;++j) {
                int c=h*128+lane+32*j;
                float scaled=materialize_fp32(xrow[c]*__half2float(__ushort_as_half(suh[c])));
                v[j]=float(_Float16(scaled));
            }
            hadamard128(v);
            #pragma unroll
            for(int j=0;j<4;++j) {
                int local=(h-Hbegin)*128+lane+32*j;
                cache[(r*4+g)*stride+local]=_Float16(v[j]);
                if constexpr(M==Mode::Diagnostic) if(r==0 && block==0) {
                    if(debug_a)debug_a[h*128+lane+32*j]=_Float16(v[j]);
                    if(debug_h)debug_h[h*128+lane+32*j]=v[j];
                }
            }
        }
    }
    __syncthreads(); // B1: all groups, including empty partitions.
    float acc[Rows][2]={};
    if(kbegin<kend) {
        for(int k=kbegin;k<kend;++k,row+=tile_stride) {
            const Reader reader(next);
            if(k+1<kend) next=Reader::issue(row+tile_stride);
            __builtin_amdgcn_sched_barrier(0);
            Pair av[Rows][2];
            int local=(k-kbegin)*16+2*(lane&3);
            #pragma unroll
            for(int r=0;r<Rows;++r) {
                __builtin_memcpy(&av[r][0],cache+(r*4+g)*stride+local,4);
                __builtin_memcpy(&av[r][1],cache+(r*4+g)*stride+local+8,4);
            }
            #pragma unroll
            for(int p=0;p<4;++p) {
                uint32_t a,b;
                if(p==0){a=reader.template state<0>();b=reader.template state<1>();}
                else if(p==1){a=reader.template state<2>();b=reader.template state<3>();}
                else if(p==2){a=reader.template state<4>();b=reader.template state<5>();}
                else {a=reader.template state<6>();b=reader.template state<7>();}
                Pair weight=__builtin_bit_cast(Pair,packed_decode::mul1_half2(a,b));
                #pragma unroll
                for(int r=0;r<Rows;++r)
                    acc[r][p/2]=__builtin_amdgcn_fdot2(weight,av[r][p&1],acc[r][p/2],false);
            }
        }
    }
    #pragma unroll
    for(int r=0;r<Rows;++r) {
        #pragma unroll
        for(int h=0;h<2;++h) {
            float v=acc[r][h];v+=__shfl_down(v,2,4);v+=__shfl_down(v,1,4);
            if((lane&3)==0) {
                int c=16*nw+lane/4+8*h;
                partial[r][g][c]=v;
                if constexpr(M!=Mode::Direct)
                    dump[(size_t(g)*Rows+r)*output+size_t(block)*128+c]=v;
            }
        }
    }
    __syncthreads(); // B2: publish P before any wave returns.
    if constexpr(M!=Mode::GlobalPartial) {
        if(wave>=Rows)return;
        const int r=wave;
        float v[4]={};
        for(int split=0;split<4;++split) {
            #pragma unroll
            for(int j=0;j<4;++j)v[j]+=partial[r][split][lane+32*j];
        }
        hadamard128(v);
        #pragma unroll
        for(int j=0;j<4;++j) {
            size_t col=size_t(block)*128+lane+32*j;
            size_t yc=size_t(r)*size_t(output)+col;
            float value=v[j]*__half2float(__ushort_as_half(svh[col]));
            if(bias)value+=bias[col];
            value*=alpha;
            if(beta!=0)value+=beta*y[yc];
            y[yc]=value;
        }
    }
}


template<int Bits,Mode M,int Rows=1>
__global__ __launch_bounds__(1024) void both(const uint32_t* __restrict__ packed,
    const float* __restrict__ original,const uint16_t* __restrict__ suh,
    const uint16_t* __restrict__ svh,const float* __restrict__ bias,
    float* __restrict__ y,float* __restrict__ dump,_Float16* debug_a,
    float* debug_h,int input,int output,float alpha,float beta) {
    both_body<Bits,M,Rows>(packed,original,suh,svh,bias,y,dump,debug_a,debug_h,
        input,output,alpha,beta,int(blockIdx.x));
}

// Grouped launch: up to kFusedBothGroupMax matrices that share the input vector, K and
// bits run as one grid. Each 1024-thread block owns 128 output columns of one matrix and
// executes exactly the single-matrix body, so every matrix keeps its single-launch bits.
struct GroupEntry {
    const uint32_t* packed;const uint16_t* suh;const uint16_t* svh;const float* bias;float* y;
    int output;int block_begin;
};
struct GroupArgs {
    GroupEntry e[kFusedBothGroupMax];
    const float* x;
    int count;
    int input;
};
template<int Bits,int Rows>
__global__ __launch_bounds__(1024) void both_group(GroupArgs args) {
    const int b=int(blockIdx.x);
    const uint32_t* packed=args.e[0].packed;
    const uint16_t* suh=args.e[0].suh;
    const uint16_t* svh=args.e[0].svh;
    const float* bias=args.e[0].bias;
    float* y=args.e[0].y;
    int output=args.e[0].output, begin=0;
    // Unrolled scalar selects (no dynamic kernarg indexing, so no private scratch).
    #pragma unroll
    for(int i=1;i<kFusedBothGroupMax;++i) {
        if(i<args.count && b>=args.e[i].block_begin) {
            packed=args.e[i].packed;suh=args.e[i].suh;svh=args.e[i].svh;bias=args.e[i].bias;
            y=args.e[i].y;output=args.e[i].output;begin=args.e[i].block_begin;
        }
    }
    both_body<Bits,Mode::Direct,Rows>(packed,args.x,suh,svh,bias,y,nullptr,nullptr,nullptr,
        args.input,output,1.0f,0.0f,b-begin);
}

const void* direct_function() { return reinterpret_cast<const void*>(both<5,Mode::Direct,1>); }
}
namespace strix_trellis {
hipError_t query_fused_both_resources(size_t shared,bool* supported,bool* wide) {
    if(!supported) return hipErrorInvalidValue;
    *supported=false;
    if(wide) *wide=false;
    struct Entry { const void* fn; size_t static_bytes; };
    const Entry fns[]={
        #define FB_ENTRY(B, R) { reinterpret_cast<const void*>(fused_both::both<B,fused_both::Mode::Direct,R>), fused_both_static_bytes(R) }
        #define FBG_ENTRY(B, R) { reinterpret_cast<const void*>(fused_both::both_group<B,R>), fused_both_static_bytes(R) }
        #define FB_ROW(R) FB_ENTRY(2,R), FB_ENTRY(3,R), FB_ENTRY(4,R), FB_ENTRY(5,R), FB_ENTRY(6,R), FB_ENTRY(7,R), FB_ENTRY(8,R), \
            FBG_ENTRY(2,R), FBG_ENTRY(3,R), FBG_ENTRY(4,R), FBG_ENTRY(5,R), FBG_ENTRY(6,R), FBG_ENTRY(7,R), FBG_ENTRY(8,R)
        FB_ROW(1), FB_ROW(2), FB_ROW(3), FB_ROW(4)
        #undef FB_ROW
        #undef FBG_ENTRY
        #undef FB_ENTRY
    };
    bool all_wide=true;
    for(const Entry& entry : fns) {
        bool ok=false;
        hipError_t e=probe_fused_both_image<hipError_t,hipFuncAttributes>(shared,&ok,
            hipSuccess,hipErrorInvalidValue,entry.fn,hipFuncGetAttributes,entry.static_bytes);
        if(e!=hipSuccess) return e;
        if(!ok) return hipSuccess;
        if(wide && all_wide) {
            bool ok_wide=false;
            e=probe_fused_both_image<hipError_t,hipFuncAttributes>(shared,&ok_wide,
                hipSuccess,hipErrorInvalidValue,entry.fn,hipFuncGetAttributes,entry.static_bytes,
                kFusedBothLdsWide);
            if(e!=hipSuccess) return e;
            all_wide=ok_wide;
        }
    }
    *supported=true;
    if(wide) *wide=all_wide;
    return hipSuccess;
}
hipError_t launch_fused_both_trusted(const DeviceWeights& w,const float* x,float* y,
    int rows,bool prefer_wmma,hipStream_t stream,float alpha,float beta) {
    FusedBothLayout layout{};
    if(!fused_both_layout(w.input,w.output,w.bits,w.codebook,rows,prefer_wmma,
        w.fused_both_capable,w.trellis,x,w.suh,w.svh,w.bias,y,layout,w.fused_both_lds_budget))
        return hipErrorInvalidValue;
    #define RUN_FB(B, R) case B: fused_both::both<B,fused_both::Mode::Direct,R><<<layout.blocks,1024,layout.dynamic_bytes,stream>>>(w.trellis,x,w.suh,w.svh,w.bias,y,nullptr,nullptr,nullptr,w.input,w.output,alpha,beta); break
    #define DISPATCH_FB_ROW(R) \
        case R: switch(w.bits) { \
            RUN_FB(2,R); RUN_FB(3,R); RUN_FB(4,R); RUN_FB(5,R); RUN_FB(6,R); RUN_FB(7,R); RUN_FB(8,R); \
            default: return hipErrorInvalidValue; \
        } break
    switch(rows) {
        DISPATCH_FB_ROW(1);
        DISPATCH_FB_ROW(2);
        DISPATCH_FB_ROW(3);
        DISPATCH_FB_ROW(4);
        default: return hipErrorInvalidValue;
    }
    #undef DISPATCH_FB_ROW
    #undef RUN_FB
    return hipGetLastError();
}

bool fused_both_group_eligible(const DeviceWeights* const* w,float* const* y,int count,
    const float* x,int rows) {
    if(!w || !y || count<1 || count>kFusedBothGroupMax || rows<1 || rows>4 ||
       !fused_both_aligned(x,4) || !w[0]) return false;
    const int input=w[0]->input, bits=w[0]->bits;
    size_t lds_budget=w[0]->fused_both_lds_budget;
    if(bits<2 || bits>8 || input<1024 || input>8192 || (input%128)!=0) return false;
    for(int i=0;i<count;++i) {
        if(!w[i]) return false;
        const DeviceWeights& d=*w[i];
        if(!d.fused_both_capable || d.codebook!=2 || d.bits!=bits || d.input!=input ||
           d.output<128 || d.output>16384 || (d.output%128)!=0 || !d.svh ||
           !fused_both_aligned(d.trellis,4) || !fused_both_aligned(y[i],4) ||
           !fused_both_aligned(d.suh,2) || !fused_both_aligned(d.svh,2) ||
           (d.bias && !fused_both_aligned(d.bias,4))) return false;
        if(d.fused_both_lds_budget<lds_budget) lds_budget=d.fused_both_lds_budget;
    }
    return fused_both_lds_fits(input,rows,lds_budget);
}
hipError_t launch_fused_both_group(const DeviceWeights* const* w,float* const* y,int count,
    const float* x,int rows,hipStream_t stream) {
    if(!fused_both_group_eligible(w,y,count,x,rows)) return hipErrorInvalidValue;
    fused_both::GroupArgs a{};
    int blocks=0;
    for(int i=0;i<count;++i) {
        a.e[i]=fused_both::GroupEntry{w[i]->trellis,w[i]->suh,w[i]->svh,w[i]->bias,y[i],
            w[i]->output,blocks};
        blocks+=w[i]->output/128;
    }
    a.x=x;a.count=count;a.input=w[0]->input;
    const size_t dynamic_bytes=fused_both_dynamic_bytes(a.input,rows);
    #define RUN_FBG(B, R) case B: fused_both::both_group<B,R><<<blocks,1024,dynamic_bytes,stream>>>(a); break
    #define DISPATCH_FBG_ROW(R) \
        case R: switch(w[0]->bits) { \
            RUN_FBG(2,R); RUN_FBG(3,R); RUN_FBG(4,R); RUN_FBG(5,R); RUN_FBG(6,R); RUN_FBG(7,R); RUN_FBG(8,R); \
            default: return hipErrorInvalidValue; \
        } break
    switch(rows) {
        DISPATCH_FBG_ROW(1);
        DISPATCH_FBG_ROW(2);
        DISPATCH_FBG_ROW(3);
        DISPATCH_FBG_ROW(4);
        default: return hipErrorInvalidValue;
    }
    #undef DISPATCH_FBG_ROW
    #undef RUN_FBG
    return hipGetLastError();
}
}
