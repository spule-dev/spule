#pragma once
// Modified by spule-dev (2026): widened fused_both_layout() to NemoChonk K=2..8 mul1 shapes and rows=1..4,
// shared the LDS budget helpers with the grouped launch, and made the LDS budget a parameter
// (48 KiB default, 64 KiB when the context opts in and the probe passes).
#include <cstddef>
#include <cstdint>
namespace strix_trellis {
inline constexpr size_t kFusedBothLdsBase=49152u;  // budget every gfx1151 image is validated for
inline constexpr size_t kFusedBothLdsWide=65536u;  // gfx1151 per-workgroup LDS limit (opt-in)
struct FusedBothLayout {
    size_t blocks=0,dynamic_bytes=0,static_bytes=0;
};
inline bool fused_both_device_limits(int threads,int dimension_x,size_t shared) {
    return threads>=1024 && dimension_x>=1024 && shared>=49152;
}
inline bool fused_both_image_limits(int threads,size_t shared,size_t local,
    int dynamic,size_t available,size_t expected_static=2048,size_t budget=kFusedBothLdsBase) {
    return threads>=1024 && shared==expected_static && local==0 &&
        dynamic>=0 && expected_static<=budget &&
        size_t(dynamic)>=budget-expected_static && available>=budget;
}
template<class Error,class Attributes,class GetAttributes>
Error probe_fused_both_image(size_t available,bool* supported,Error success,
    Error invalid,const void* function,GetAttributes get_attributes,
    size_t expected_static=2048,size_t budget=kFusedBothLdsBase) {
    if(!supported) return invalid;
    *supported=false;
    Attributes a{};
    Error e=get_attributes(&a,function);
    if(e!=success) return e;
    *supported=fused_both_image_limits(a.maxThreadsPerBlock,a.sharedSizeBytes,
        a.localSizeBytes,a.maxDynamicSharedSizeBytes,available,expected_static,budget);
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
// LDS budget shared by the single-matrix and grouped fused_both kernels: the FP16 input cache
// (dynamic) plus Rows*2048 B of static LDS must fit the budget the resource probe validated
// (kFusedBothLdsBase, or kFusedBothLdsWide for an opted-in context). Callers bound input (<= 8192)
// and rows (1..4) first.
inline size_t fused_both_dynamic_bytes(int input,int rows) {
    return size_t(rows)*4u*((size_t(input)/128u+3u)/4u)*128u*2u;
}
inline size_t fused_both_static_bytes(int rows) { return size_t(rows)*2048u; }
inline bool fused_both_lds_fits(int input,int rows,size_t budget=kFusedBothLdsBase) {
    return fused_both_dynamic_bytes(input,rows)+fused_both_static_bytes(rows)<=budget;
}
// Whole-operation R1..R4. Bounded before all size_t layout arithmetic.
// Allocation extents, aliasing, finite scalars and workspace remain C API duties.
inline bool fused_both_layout(int input,int output,int bits,int codebook,int rows,
    bool prefer_wmma,bool capable,const void* packed,const void* x,
    const void* suh,const void* svh,const void* bias,const void* y,FusedBothLayout& out,
    size_t lds_budget=kFusedBothLdsBase) {
    out={};
    if(prefer_wmma || rows<1 || rows>4 || !fused_both_shape_ok(input,output,bits,codebook,capable) ||
       !fused_both_aligned(packed,4) ||
       !fused_both_aligned(x,4) || !fused_both_aligned(y,4) ||
       !fused_both_aligned(suh,2) || !fused_both_aligned(svh,2) ||
       (bias && !fused_both_aligned(bias,4))) return false;
    if(!fused_both_lds_fits(input,rows,lds_budget)) return false;
    out.blocks=size_t(output)/128;
    out.dynamic_bytes=fused_both_dynamic_bytes(input,rows);
    out.static_bytes=fused_both_static_bytes(rows);
    return true;
}
}
