// Modified by spule-dev (2026): added MultiTransformArgs and input_transform_multi<2..4>
// for shared-input prefill transforms across 2..4 sibling projections (M5.2).
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "hadamard.hpp"

namespace strix_trellis {

__global__ void input_transform(const float* input,const uint16_t* scales,
    _Float16* transformed,int input_size,int rows) {
    size_t group=size_t(blockIdx.x)*4+(threadIdx.x/32);
    int groups_per_row=input_size/128;
    if(group>=size_t(rows)*groups_per_row) return;
    int row=int(group/groups_per_row);
    int begin=(group%groups_per_row)*128;
    int lane=threadIdx.x&31;
    float values[4];
    #pragma unroll
    for(int j=0;j<4;++j) {
        int channel=begin+lane+32*j;
        float scaled=materialize_fp32(input[size_t(row)*input_size+channel]*__half2float(__ushort_as_half(scales[channel])));
        values[j]=float(_Float16(scaled));
    }
    hadamard128(values);
    #pragma unroll
    for(int j=0;j<4;++j) transformed[size_t(row)*input_size+begin+lane+32*j]=_Float16(values[j]);
}

struct MultiTransformArgs {
    const uint16_t* suhs[4];
    _Float16* outs[4];
};

template<int Count>
__global__ void input_transform_multi(const float* __restrict__ input,
    MultiTransformArgs args,int input_size,int rows) {
    static_assert(Count >= 2 && Count <= 4, "MultiTransformArgs holds up to 4 outputs");
    size_t group=size_t(blockIdx.x)*4+(threadIdx.x/32);
    int groups_per_row=input_size/128;
    if(group>=size_t(rows)*groups_per_row) return;
    int row=int(group/groups_per_row);
    int begin=(group%groups_per_row)*128;
    int lane=threadIdx.x&31;
    const size_t row_off=size_t(row)*input_size;
    float raw[4];
    #pragma unroll
    for(int j=0;j<4;++j) {
        raw[j]=input[row_off+begin+lane+32*j];
    }
    #pragma unroll
    for(int k=0;k<Count;++k) {
        const uint16_t* scales=args.suhs[k];
        _Float16* transformed=args.outs[k];
        float values[4];
        #pragma unroll
        for(int j=0;j<4;++j) {
            int channel=begin+lane+32*j;
            float scaled=materialize_fp32(raw[j]*__half2float(__ushort_as_half(scales[channel])));
            values[j]=float(_Float16(scaled));
        }
        hadamard128(values);
        #pragma unroll
        for(int j=0;j<4;++j) transformed[row_off+begin+lane+32*j]=_Float16(values[j]);
    }
}

__global__ void output_transform(const float* partial,const uint16_t* scales,
    const float* bias,float* output,int output_size,int rows,int splits,float alpha,float beta) {
    size_t group=size_t(blockIdx.x)*4+(threadIdx.x/32);
    int groups_per_row=output_size/128;
    if(group>=size_t(rows)*groups_per_row) return;
    int row=int(group/groups_per_row);
    int begin=(group%groups_per_row)*128;
    int lane=threadIdx.x&31;
    float values[4]={};
    for(int split=0;split<splits;++split) {
        #pragma unroll
        for(int j=0;j<4;++j) values[j]+=partial[(size_t(split)*rows+row)*output_size+begin+lane+32*j];
    }
    hadamard128(values);
    #pragma unroll
    for(int j=0;j<4;++j) {
        int channel=begin+lane+32*j;
        size_t index=size_t(row)*output_size+channel;
        float value=values[j]*__half2float(__ushort_as_half(scales[channel]));
        if(bias) value+=bias[channel];
        value*=alpha;
        if(beta!=0) value+=beta*output[index];
        output[index]=value;
    }
}
}
