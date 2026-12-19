#pragma once
// Modified by spule-dev (2026): widened fused_both_layout() to NemoChonk K=2..8 mul1 shapes and rows=1..4.
#include <cstddef>
#include <cstdint>
namespace strix_trellis {
struct FusedBothLayout {
    size_t blocks=0,dynamic_bytes=0,static_bytes=0;
};
inline bool fused_both_device_limits(int threads,int dimension_x,size_t shared) {
    return threads>=1024 && dimension_x>=1024 && shared>=49152;
}
inline bool fused_both_image_limits(int threads,size_t shared,size_t local,
    int dynamic,size_t available,size_t expected_static=2048) {
    return threads>=1024 && shared==expected_static && local==0 &&
        dynamic>=0 && expected_static<=49152u &&
        size_t(dynamic)>=49152u-expected_static && available>=49152u;
}
template<class Error,class Attributes,class GetAttributes>
Error probe_fused_both_image(size_t available,bool* supported,Error success,
    Error invalid,const void* function,GetAttributes get_attributes,
    size_t expected_static=2048) {
    if(!supported) return invalid;
    *supported=false;
    Attributes a{};
    Error e=get_attributes(&a,function);
    if(e!=success) return e;
    *supported=fused_both_image_limits(a.maxThreadsPerBlock,a.sharedSizeBytes,
        a.localSizeBytes,a.maxDynamicSharedSizeBytes,available,expected_static);
    return success;
}
inline bool fused_both_aligned(const void* p,uintptr_t alignment) {
    return p && !(reinterpret_cast<uintptr_t>(p)&(alignment-1));
}
inline bool fused_both_shape_ok(int input,int output,int bits,int codebook,bool capable) {
    return capable && codebook==2 && bits>=2 && bits<=8 &&
        input>=1024 && input<=8192 && (input%128)==0 &&
        output>=4608 && output<=16384 && (output%128)==0;
}
// Whole-operation R1..R4. Bounded before all size_t layout arithmetic.
// Allocation extents, aliasing, finite scalars and workspace remain C API duties.
inline bool fused_both_layout(int input,int output,int bits,int codebook,int rows,
    bool prefer_wmma,bool capable,const void* packed,const void* x,
    const void* suh,const void* svh,const void* bias,const void* y,FusedBothLayout& out) {
    out={};
    if(prefer_wmma || rows<1 || rows>4 || !fused_both_shape_ok(input,output,bits,codebook,capable) ||
       !fused_both_aligned(packed,4) ||
       !fused_both_aligned(x,4) || !fused_both_aligned(y,4) ||
       !fused_both_aligned(suh,2) || !fused_both_aligned(svh,2) ||
       (bias && !fused_both_aligned(bias,4))) return false;
    const size_t dynamic_bytes=size_t(rows)*4u*((size_t(input)/128u+3u)/4u)*128u*2u;
    const size_t static_bytes=size_t(rows)*2048u;
    if(dynamic_bytes+static_bytes>49152u) return false;
    out.blocks=size_t(output)/128;
    out.dynamic_bytes=dynamic_bytes;
    out.static_bytes=static_bytes;
    return true;
}
}
