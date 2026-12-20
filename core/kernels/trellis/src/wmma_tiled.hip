// Register-blocked, double- or single-buffered WMMA prefill core for gfx1151.
// Modified by spule-dev (2026): extended policy_tile() dispatch for K=2..8, rows>=32,
// 40-block occupancy fallback, and single-buffered 512-thread 256x128 BK=64 XOR-swizzled tile (id 8).
// Numerics are those of wmma_core (gemm.hip): every output accumulates the
// split's K16 tiles in ascending order with v_wmma_f32_16x16x16_f16 from +0,
// on the same decoded FP16 Q and the same FP16 input. Only the decomposition
// changes: a block owns BM x BN outputs, decodes each Q tile once per block
// into LDS ([n][k], two K16 tiles per stage) and every wave reuses A and B
// fragments across its MT x NT accumulators.
#include "wmma_tiled.hpp"
#include "trellis_device.hpp"
#include "packed_decoder.hpp"
#include "hadamard.hpp"
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace strix_trellis {
namespace wmma_tiled {
namespace {
using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Half8 = _Float16 __attribute__((ext_vector_type(8)));
// A fragment is loaded as 8 dwords (2 x ds_load_b128) and bit-cast to Half16 only at
// the WMMA: loading <16 x half> directly makes gfx11 true16 codegen split and re-pack
// every dword (v_lshrrev_b32 + v_mov_b16 per dword). Bits are identical either way.
typedef uint32_t Frag __attribute__((ext_vector_type(8), aligned(16)));
using Float8 = float __attribute__((ext_vector_type(8)));
using U4 = uint32_t __attribute__((ext_vector_type(4)));

constexpr int KT = 2;            // K16 tiles per stage
constexpr int BK = 16 * KT;
constexpr int STRIDE = BK + 8;   // halves per LDS row: 80 B keeps b128 alignment

// The three ring words of one lane, loaded early and combined at decode time,
// so the loads stay in flight across a stage of WMMA. Same bit addressing as
// packed_decode::SaddrLane / optimized::AlignedLane<Bits,true>.
template<int Bits> struct RawLane {
    uint32_t a = 0, b = 0, c = 0;
    __device__ __forceinline__ void load(const uint32_t* data) {
        constexpr int count = Bits * 8;
        const int start = ((threadIdx.x & 31) * 8 + 1) * Bits + 256 * Bits - 16;
        const int index = start / 32 - count;
        a = data[index < 0 ? index + count : index];
        b = data[index + 1 >= count ? index + 1 - count : index + 1];
        c = data[index + 2 >= count ? index + 2 - count : index + 2];
    }
};
template<int Bits> struct Stream {
    uint32_t high, low, tail;
    __device__ __forceinline__ explicit Stream(const RawLane<Bits>& r) {
        const int shift = ((((threadIdx.x & 31) * 8 + 1) * Bits + 256 * Bits - 16) & 31);
        high = (r.a << shift) | (r.b >> (32 - shift));
        low = (r.b << shift) | (r.c >> (32 - shift));
        tail = r.c << shift;
    }
    template<int J> __device__ __forceinline__ uint32_t state() const {
        constexpr int offset = J * Bits;
        if constexpr (offset <= 16) return (high >> (16 - offset)) & 65535u;
        else if constexpr (offset < 32) return ((high << (offset - 16)) | (low >> (48 - offset))) & 65535u;
        else if constexpr (offset <= 48) return (low >> (48 - offset)) & 65535u;
        else return ((low << (offset - 48)) | (tail >> (80 - offset))) & 65535u;
    }
};
// Two consecutive K values of one column; low half = first state.
template<int CB> __device__ __forceinline__ uint32_t decode_pair(uint32_t first, uint32_t second) {
    if constexpr (CB == 2) {
        return __builtin_bit_cast(uint32_t, packed_decode::mul1_half2(first, second));
    } else {
        _Float16 x = _Float16(codebook_value(first, CB)), y = _Float16(codebook_value(second, CB));
        return uint32_t(__builtin_bit_cast(uint16_t, x)) | (uint32_t(__builtin_bit_cast(uint16_t, y)) << 16);
    }
}

template<int BM, int BN, int WM, int WN, bool SwizBk64 = false> struct Geometry {
    static constexpr int kt = SwizBk64 ? 4 : KT;
    static constexpr int bk = 16 * kt;
    static constexpr int stride = SwizBk64 ? bk : (bk + 8);
    static constexpr int waves_m = BM / WM, waves_n = BN / WN, waves = waves_m * waves_n;
    static constexpr int threads = waves * 32;
    static constexpr int MT = WM / 16, NT = WN / 16;
    static constexpr int a_chunks = BM * (bk / 8);            // 16-byte chunks per stage
    static constexpr int a_per_thread = (a_chunks + threads - 1) / threads;
    static constexpr int q_tiles = (BN / 16) * kt;            // packed tiles per stage
    static constexpr int q_per_wave = (q_tiles + waves - 1) / waves;
    static constexpr int stage_halves = (BM + BN) * stride;
    static_assert(BM % WM == 0 && BN % WN == 0 && WM % 16 == 0 && WN % 16 == 0);
};

// Probe (benchmark builds only, timing decomposition, wrong outputs):
// 1 = no Q decode/LDS store, 2 = no WMMA, 3 = WMMA + fragment reads only.
template<int Bits, int CB, int BM, int BN, int WM, int WN, bool Fused, int Probe = 0,
         bool SingleBuf = false, bool FusedRelu2 = false, bool SwizBk64 = false>
__global__ __launch_bounds__((Geometry<BM, BN, WM, WN, SwizBk64>::threads)) void tiled_core(
    const uint32_t* __restrict__ packed, const _Float16* __restrict__ input,
    float* __restrict__ partial, int inputs, int outputs, int rows, int splits,
    const uint16_t* __restrict__ scales, const float* __restrict__ bias,
    float* __restrict__ output, float alpha, float beta, int raster_m,
    _Float16* __restrict__ relu2_out = nullptr, const uint16_t* __restrict__ w2_suh = nullptr,
    float clamp_scale = 0.0f, uint16_t* __restrict__ output_bf16 = nullptr) {
    using G = Geometry<BM, BN, WM, WN, SwizBk64>;
    constexpr int MT = G::MT, NT = G::NT;
    constexpr int KT_L = G::kt, BK_L = G::bk, STRIDE_L = G::stride;
    constexpr int BUFS = SingleBuf ? 1 : 2;
    __shared__ __attribute__((aligned(16))) _Float16 lds[BUFS * G::stage_halves];
    const int thread = threadIdx.x, lane = thread & 31;
    const int wave = __builtin_amdgcn_readfirstlane(thread / 32);
    const int wave_m = wave / G::waves_n, wave_n = wave % G::waves_n;
    // Grouped rasterisation: consecutive blocks cover raster_m row blocks of one column
    // block, then the next column block, so resident blocks share A rows and Q slabs.
    // Only the block -> tile mapping changes; every tile is computed exactly as before.
    const int blocks_m = (rows + BM - 1) / BM;
    const int pid = int(blockIdx.x), per_group = raster_m * (outputs / BN);
    const int group = pid / per_group, first_m = group * raster_m;
    const int group_m = blocks_m - first_m < raster_m ? blocks_m - first_m : raster_m;
    const int local = pid - group * per_group;
    const int first_row = (first_m + local % group_m) * BM, first_col = (local / group_m) * BN;
    const int tiles_n = outputs / 16, tiles_k = inputs / 16;
    // Same split bounds as wmma_core. Pinned in SGPRs so LLVM cannot rematerialise the
    // 64-bit division inside the stage loop.
    int begin = int(int64_t(tiles_k) * blockIdx.z / splits);
    int end = int(int64_t(tiles_k) * (blockIdx.z + 1) / splits);
    asm volatile("" : "+s"(begin), "+s"(end));
    const int stages = (end - begin + KT_L - 1) / KT_L;

    U4 a_reg[G::a_per_thread];
    using QRegT = std::conditional_t<SwizBk64, typename packed_decode::SaddrLane<Bits>::Raw, RawLane<Bits>>;
    QRegT q_reg[G::q_per_wave];

    uint32_t probe_sink = 0;
    auto fetch = [&](int stage) {
        if constexpr (Probe == 3) return;
        const int k0 = begin + stage * KT_L;
        #pragma unroll
        for (int i = 0; i < G::a_per_thread; ++i) {
            const int chunk = thread + i * G::threads;
            const int r = chunk / (BK_L / 8), part = chunk % (BK_L / 8);
            const int row = first_row + r;
            const bool valid = chunk < G::a_chunks && row < rows && k0 + part / 2 < end;
            a_reg[i] = valid ? *reinterpret_cast<const U4*>(input + size_t(row) * inputs + size_t(k0) * 16 + part * 8) : U4{0, 0, 0, 0};
        }
        #pragma unroll
        for (int i = 0; i < G::q_per_wave; ++i) {
            const int t = wave + i * G::waves;            // wave-uniform
            const int kt = t / (BN / 16), nt = t % (BN / 16);
            if (t < G::q_tiles && k0 + kt < end && first_col / 16 + nt < tiles_n) {
                const uint32_t* qptr = packed + (size_t(k0 + kt) * tiles_n + first_col / 16 + nt) * (Bits * 8);
                if constexpr (SwizBk64) q_reg[i] = packed_decode::SaddrLane<Bits>::issue(qptr);
                else q_reg[i].load(qptr);
            }
        }
    };
    auto store = [&](int stage, int buffer) {
        if constexpr (Probe == 3) return;
        const int k0 = begin + stage * KT_L;
        _Float16* as = lds + buffer * G::stage_halves;
        _Float16* bs = as + BM * STRIDE_L;
        if constexpr (SwizBk64) {
            U4* as_u4 = reinterpret_cast<U4*>(as);
            U4* bs_u4 = reinterpret_cast<U4*>(bs);
            #pragma unroll
            for (int i = 0; i < G::a_per_thread; ++i) {
                const int chunk = thread + i * G::threads;
                if (chunk < G::a_chunks) {
                    const int r = chunk >> 3, part = chunk & 7;
                    as_u4[r * 8 + (part ^ (r & 7))] = a_reg[i];
                }
            }
            #pragma unroll
            for (int i = 0; i < G::q_per_wave; ++i) {
                const int t = wave + i * G::waves;
                const int kt = t / (BN / 16), nt = t % (BN / 16);
                if constexpr (Probe == 1) { probe_sink ^= q_reg[i].a ^ q_reg[i].b ^ q_reg[i].c; continue; }
                if (t < G::q_tiles && k0 + kt < end && first_col / 16 + nt < tiles_n) {
                    const packed_decode::SaddrLane<Bits> s(q_reg[i]);
                    const int r0 = lane & 3;
                    const int c0 = nt * 16 + (lane >> 2);
                    const int c1 = c0 + 8;
                    const int sw0 = (kt * 2) ^ (c0 & 7);
                    const int sw1 = (kt * 2 + 1) ^ (c0 & 7);
                    reinterpret_cast<uint32_t*>(&bs_u4[c0 * 8 + sw0])[r0] = decode_pair<CB>(s.template state<0>(), s.template state<1>());
                    reinterpret_cast<uint32_t*>(&bs_u4[c0 * 8 + sw1])[r0] = decode_pair<CB>(s.template state<2>(), s.template state<3>());
                    reinterpret_cast<uint32_t*>(&bs_u4[c1 * 8 + sw0])[r0] = decode_pair<CB>(s.template state<4>(), s.template state<5>());
                    reinterpret_cast<uint32_t*>(&bs_u4[c1 * 8 + sw1])[r0] = decode_pair<CB>(s.template state<6>(), s.template state<7>());
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < G::a_per_thread; ++i) {
                const int chunk = thread + i * G::threads;
                if (chunk < G::a_chunks) {
                    const int r = chunk / (BK_L / 8), part = chunk % (BK_L / 8);
                    *reinterpret_cast<U4*>(as + r * STRIDE_L + part * 8) = a_reg[i];
                }
            }
            #pragma unroll
            for (int i = 0; i < G::q_per_wave; ++i) {
                const int t = wave + i * G::waves;
                const int kt = t / (BN / 16), nt = t % (BN / 16);
                if constexpr (Probe == 1) { probe_sink ^= q_reg[i].a ^ q_reg[i].b ^ q_reg[i].c; continue; }
                if (t < G::q_tiles && k0 + kt < end && first_col / 16 + nt < tiles_n) {
                    Stream<Bits> s(q_reg[i]);
                    const int r0 = 2 * (lane % 4), c = lane / 4;
                    _Float16* base = bs + (nt * 16 + c) * STRIDE_L + kt * 16 + r0;
                    *reinterpret_cast<uint32_t*>(base) = decode_pair<CB>(s.template state<0>(), s.template state<1>());
                    *reinterpret_cast<uint32_t*>(base + 8) = decode_pair<CB>(s.template state<2>(), s.template state<3>());
                    *reinterpret_cast<uint32_t*>(base + 8 * STRIDE_L) = decode_pair<CB>(s.template state<4>(), s.template state<5>());
                    *reinterpret_cast<uint32_t*>(base + 8 * STRIDE_L + 8) = decode_pair<CB>(s.template state<6>(), s.template state<7>());
                }
            }
        }
    };

    if constexpr (Probe != 0) {
        for (int j = thread; j < BUFS * G::stage_halves; j += G::threads) lds[j] = _Float16(0.0f);
        __syncthreads();
    }
    Float8 acc[MT][NT] = {};
    auto load_swiz_frag = [](const U4* base_u4, int row, int kt) -> Frag {
        const int sw0 = (kt * 2) ^ (row & 7);
        const int sw1 = (kt * 2 + 1) ^ (row & 7);
        const U4 lo = base_u4[row * 8 + sw0];
        const U4 hi = base_u4[row * 8 + sw1];
        return Frag{lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]};
    };
    auto compute_stage = [&](int stage, int buffer) {
        const _Float16* as = lds + buffer * G::stage_halves;
        const _Float16* bs = as + BM * STRIDE_L;
        const int k0 = begin + stage * KT_L;
        #pragma unroll
        for (int kt = 0; kt < KT_L; ++kt) {
            if (k0 + kt < end) {                          // uniform; never multiply zeros into acc
                Frag right[NT];
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const int b_row = wave_n * WN + nt * 16 + (lane & 15);
                    if constexpr (SwizBk64) {
                        right[nt] = load_swiz_frag(reinterpret_cast<const U4*>(bs), b_row, kt);
                    } else {
                        const _Float16* p = bs + b_row * STRIDE_L + kt * 16;
                        right[nt] = *reinterpret_cast<const Frag*>(p);
                    }
                }
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const int a_row = wave_m * WM + mt * 16 + (lane & 15);
                    const Frag left = [&]() -> Frag {
                        if constexpr (SwizBk64) {
                            return load_swiz_frag(reinterpret_cast<const U4*>(as), a_row, kt);
                        } else {
                            const _Float16* p = as + a_row * STRIDE_L + kt * 16;
                            return *reinterpret_cast<const Frag*>(p);
                        }
                    }();
                    #pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        if constexpr (Probe == 2) {   // consume both whole fragments, no WMMA
                            Half16 x = __builtin_bit_cast(Half16, left) * __builtin_bit_cast(Half16, right[nt]);
                            acc[mt][nt][0] += float(x[0] + x[1] + x[2] + x[3] + x[4] + x[5] + x[6] + x[7] +
                                                    x[8] + x[9] + x[10] + x[11] + x[12] + x[13] + x[14] + x[15]);
                        }
                        else acc[mt][nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                            __builtin_bit_cast(Half16, left), __builtin_bit_cast(Half16, right[nt]), acc[mt][nt]);
                    }
                }
            }
        }
    };
    if constexpr (SingleBuf) {
        if (stages > 0) fetch(0);
        for (int stage = 0; stage < stages; ++stage) {
            store(stage, 0);
            __syncthreads();
            if (stage + 1 < stages) fetch(stage + 1);
            compute_stage(stage, 0);
            __syncthreads();
        }
    } else {
        if (stages > 0) {
            fetch(0);
            store(0, 0);
            __syncthreads();
        }
        for (int stage = 0; stage < stages; ++stage) {
            const int buffer = stage & 1;
            if (stage + 1 < stages) fetch(stage + 1);
            compute_stage(stage, buffer);
            if (stage + 1 < stages) store(stage + 1, buffer ^ 1);
            __syncthreads();
        }
    }

    if constexpr (Probe == 1) acc[0][0][0] += float(probe_sink & 1u);
    if constexpr (!Fused) {
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt)
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int col = first_col + wave_n * WN + nt * 16 + lane % 16;
                if (col < outputs) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int row = first_row + wave_m * WM + mt * 16 + 2 * j + lane / 16;
                        if (row < rows) partial[(size_t(blockIdx.z) * rows + row) * outputs + col] = acc[mt][nt][j];
                    }
                }
            }
    } else {
        // splits == 1, BN % 128 == 0 and outputs % BN == 0 (checked by the launcher).
        // Per 16-row slice of STEP_WM wave rows, stage FP32 [STEP_WM*16][BN] in LDS
        // and run output_transform's per-group arithmetic in its exact order.
        constexpr int FSTRIDE = BN + 4;
        constexpr int MAX_WM = (BUFS * G::stage_halves * 2) / (16 * FSTRIDE * 4);
        constexpr int STEP_WM = (MAX_WM >= G::waves_m) ? G::waves_m
                              : ((G::waves_m % 2 == 0 && MAX_WM >= G::waves_m / 2) ? (G::waves_m / 2) : 1);
        constexpr int SLICE = STEP_WM * 16;
        static_assert(G::waves_m % STEP_WM == 0 && SLICE * FSTRIDE * 4 <= BUFS * G::stage_halves * 2,
                      "epilogue staging exceeds LDS");
        float* f = reinterpret_cast<float*>(lds);
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            #pragma unroll
            for (int wm0 = 0; wm0 < G::waves_m; wm0 += STEP_WM) {
                if (wave_m >= wm0 && wave_m < wm0 + STEP_WM) {
                    #pragma unroll
                    for (int nt = 0; nt < NT; ++nt)
                        #pragma unroll
                        for (int j = 0; j < 8; ++j)
                            f[((wave_m - wm0) * 16 + 2 * j + lane / 16) * FSTRIDE + wave_n * WN + nt * 16 + lane % 16] = acc[mt][nt][j];
                }
                __syncthreads();
                constexpr int groups = SLICE * (BN / 128);
                for (int g = wave; g < groups; g += G::waves) {
                    const int local = g / (BN / 128), group = g % (BN / 128);
                    const int row = first_row + (wm0 + local / 16) * WM + mt * 16 + local % 16;
                    if (row < rows) {
                        const int begin_col = first_col + group * 128;
                        float values[4] = {};
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) values[j] += f[local * FSTRIDE + group * 128 + lane + 32 * j];
                        hadamard128(values);
                        if constexpr (FusedRelu2) {
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const int channel = begin_col + lane + 32 * j;
                                float value = values[j] * __half2float(__ushort_as_half(scales[channel]));
                                if (bias) value += bias[channel];
                                float act = 0.0f;
                                if (!(value <= 0.0f)) {
                                    const float t = (clamp_scale > 0.0f)
                                                        ? (clamp_scale * tanhf(value / clamp_scale))
                                                        : value;
                                    act = t * t;
                                }
                                const float scaled = materialize_fp32(
                                    act * __half2float(__ushort_as_half(w2_suh[channel])));
                                values[j] = float(_Float16(scaled));
                            }
                            hadamard128(values);
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const int channel = begin_col + lane + 32 * j;
                                relu2_out[size_t(row) * outputs + channel] = _Float16(values[j]);
                            }
                        } else if (SwizBk64 && output_bf16) {
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const int channel = begin_col + lane + 32 * j;
                                const size_t index = size_t(row) * outputs + channel;
                                float value = values[j] * __half2float(__ushort_as_half(scales[channel]));
                                if (bias) value += bias[channel];
                                value *= alpha;
                                uint32_t bits = __float_as_uint(value);
                                if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
                                    output_bf16[index] = 0x7FC0u;
                                } else {
                                    bits += 0x7FFFu + ((bits >> 16) & 1u);
                                    output_bf16[index] = static_cast<uint16_t>(bits >> 16);
                                }
                            }
                        } else {
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const int channel = begin_col + lane + 32 * j;
                                const size_t index = size_t(row) * outputs + channel;
                                float value = values[j] * __half2float(__ushort_as_half(scales[channel]));
                                if (bias) value += bias[channel];
                                value *= alpha;
                                if (beta != 0) value += beta * output[index];
                                output[index] = value;
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }
    }
}

// Row blocks per rasterisation group (block -> tile mapping only; bits unchanged).
// Default per tile (measured: 2 is best for the 128- and 256-row tiles at large K);
// STRIX_TRELLIS_WMMA_RASTER overrides it for measurements.
int raster_rows(int tile_default) {
    static const int value = [] {
        const char* v = std::getenv("STRIX_TRELLIS_WMMA_RASTER");
        int r = v ? std::atoi(v) : 0;
        return r >= 1 && r <= 64 ? r : 0;
    }();
    return value ? value : tile_default;
}
struct Config { int bm, bn, wm, wn, raster; bool single_buf; };
// Index = tile id accepted by launch_wmma_tiled(tile=...).
constexpr Config configs[] = {
    {128, 128, 64, 32, 2, false},   // 0: 8 waves
    {64, 128, 64, 32, 8, false},    // 1: 4 waves
    {128, 64, 64, 32, 8, false},    // 2: 4 waves
    {64, 64, 32, 32, 8, false},     // 3: 4 waves
    {256, 128, 64, 64, 2, false},   // 4: 8 waves, 16 accumulators per wave
    {128, 128, 64, 64, 8, false},   // 5: 4 waves, 16 accumulators per wave
    {128, 256, 64, 64, 8, false},   // 6: 8 waves
    {32, 128, 32, 32, 8, false},    // 7: 4 waves
    {256, 128, 64, 32, 2, true},    // 8: 16 waves (512t), single-buffered BK=64 XOR-swizzled 48 KiB LDS
};
constexpr int config_count = int(sizeof(configs) / sizeof(configs[0]));

template<int Bits, int CB, int BM, int BN, int WM, int WN, bool SingleBuf = false, bool SwizBk64 = false>
hipError_t launch_one(const DeviceWeights& w, const _Float16* input, float* partial, int rows, int splits,
                      hipStream_t stream, const WmmaFusedOutput* fused, int raster) {
    using G = Geometry<BM, BN, WM, WN, SwizBk64>;
    dim3 grid(((rows + BM - 1) / BM) * (w.output / BN), 1, splits);   // N % BN == 0 (launcher)
    if (fused && fused->relu2_out_f16 && fused->w2_suh) {
        if constexpr (SingleBuf && SwizBk64 && CB == 2 && Bits >= 2 && Bits <= 8 && BN % 128 == 0) {
            tiled_core<Bits, CB, BM, BN, WM, WN, true, 0, true, true, true><<<grid, G::threads, 0, stream>>>(
                w.trellis, input, partial, w.input, w.output, rows, splits, w.svh, w.bias,
                nullptr, 1.f, 0.f, raster, fused->relu2_out_f16, fused->w2_suh, fused->clamp_scale);
        } else {
            return hipErrorNotSupported;
        }
    } else if (fused && fused->output_bf16) {
        if constexpr (SingleBuf && SwizBk64 && CB == 2 && Bits >= 2 && Bits <= 8 && BN % 128 == 0) {
            if (fused->output != nullptr || fused->beta != 0.0f) return hipErrorNotSupported;
            tiled_core<Bits, CB, BM, BN, WM, WN, true, 0, true, false, true><<<grid, G::threads, 0, stream>>>(
                w.trellis, input, partial, w.input, w.output, rows, splits, w.svh, w.bias,
                nullptr, fused->alpha, 0.f, raster, nullptr, nullptr, 0.f, fused->output_bf16);
        } else {
            return hipErrorNotSupported;
        }
    } else if (fused && fused->output) {
        if constexpr (BN % 128 == 0)
            tiled_core<Bits, CB, BM, BN, WM, WN, true, 0, SingleBuf, false, SwizBk64><<<grid, G::threads, 0, stream>>>(w.trellis, input, partial,
                w.input, w.output, rows, splits, w.svh, w.bias, fused->output, fused->alpha, fused->beta, raster);
        else return hipErrorNotSupported;
    } else {
        tiled_core<Bits, CB, BM, BN, WM, WN, false, 0, SingleBuf, false, SwizBk64><<<grid, G::threads, 0, stream>>>(w.trellis, input, partial,
            w.input, w.output, rows, splits, nullptr, nullptr, nullptr, 1.f, 0.f, raster);
    }
    return hipGetLastError();
}
#ifdef STRIX_TRELLIS_WMMA_PROBE
template<int Bits, int BM, int BN, int WM, int WN>
hipError_t launch_probe_one(const DeviceWeights& w, const _Float16* input, float* partial, int rows, int splits,
                            hipStream_t stream, int probe, int raster) {
    using G = Geometry<BM, BN, WM, WN>;
    dim3 grid(((rows + BM - 1) / BM) * (w.output / BN), 1, splits);
#define PROBE_CASE(P) case P: tiled_core<Bits, 2, BM, BN, WM, WN, false, P><<<grid, G::threads, 0, stream>>>(w.trellis, input,         partial, w.input, w.output, rows, splits, nullptr, nullptr, nullptr, 1.f, 0.f, raster); break
    switch (probe) { PROBE_CASE(1); PROBE_CASE(2); PROBE_CASE(3); default: return hipErrorNotSupported; }
#undef PROBE_CASE
    return hipGetLastError();
}
template<int Bits>
hipError_t launch_probe_bits(const DeviceWeights& w, const _Float16* input, float* partial, int rows, int splits,
                             hipStream_t stream, int tile, int probe) {
    switch (tile) {
#define TILE_CASE(I) case I: return launch_probe_one<Bits, configs[I].bm, configs[I].bn, configs[I].wm, configs[I].wn>(w, input, partial, rows, splits, stream, probe, raster_rows(configs[I].raster))
    TILE_CASE(0); TILE_CASE(1); TILE_CASE(2); TILE_CASE(3); TILE_CASE(4); TILE_CASE(5); TILE_CASE(6); TILE_CASE(7);
#undef TILE_CASE
    }
    return hipErrorNotSupported;
}
#endif
template<int Bits, int CB>
hipError_t launch_bits(const DeviceWeights& w, const _Float16* input, float* partial, int rows, int splits,
                       hipStream_t stream, const WmmaFusedOutput* fused, int tile) {
    switch (tile) {
#define TILE_CASE(I) case I: return launch_one<Bits, CB, configs[I].bm, configs[I].bn, configs[I].wm, configs[I].wn, configs[I].single_buf>(w, input, partial, rows, splits, stream, fused, raster_rows(configs[I].raster))
    TILE_CASE(0); TILE_CASE(1); TILE_CASE(2); TILE_CASE(3); TILE_CASE(4); TILE_CASE(5); TILE_CASE(6); TILE_CASE(7);
    case 8:
        if constexpr (CB == 2 && Bits >= 2 && Bits <= 8)
            return launch_one<Bits, CB, configs[8].bm, configs[8].bn, configs[8].wm, configs[8].wn, true, true>(
                w, input, partial, rows, splits, stream, fused, raster_rows(configs[8].raster));
        return hipErrorNotSupported;
#undef TILE_CASE
    }
    return hipErrorNotSupported;
}
} // namespace

// Measured policy (7 EAQ tensors x M128-4096, cb2 K5/K6, every tile; README per-rank shapes
// confirmed in the final ABA) plus single-buffered 512-thread 256x128 tile (id 8, 48 KiB LDS)
// for rows >= 256. -1 = keep wmma_core (rows < 32).
int policy_tile(const DeviceWeights& w, int rows, int splits) {
    if (rows < 32 || w.codebook != 2 || w.bits < 2 || w.bits > 8) return -1;
    auto blk = [&](int t) -> long {
        const auto& c = configs[t];
        return (w.output % c.bn == 0)
                   ? ((long(rows) + c.bm - 1) / c.bm) * (w.output / c.bn) * splits
                   : 0L;
    };
    if (rows >= 256) {
        if (blk(8) >= 40) return 8;
        if (blk(0) >= 40) return 0;
        if (blk(1) >= 40) return 1;
        return 7;
    }
    if (rows >= 128) {
        if (w.output < 16384 && blk(6) >= 40) return 6;
        if (blk(0) >= 40) return 0;
        if (blk(1) >= 40) return 1;
        return 7;
    }
    if (rows >= 64) {
        return blk(1) >= 40 ? 1 : 7;
    }
    return 7;
}
} // namespace wmma_tiled

bool wmma_tiled_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("STRIX_TRELLIS_WMMA_TILED");
        return !(v && std::strcmp(v, "0") == 0);
    }();
    return enabled;
}
int wmma_tiled_fused_mode() {
    static const int mode = [] {
        // Default "auto": fused only when the grid has more blocks than CUs (one-wave grids keep the separate
        // transform). Measured over 12 process pairs on two devices: no fused cell significantly (95 %) and materially
        // (> 1 %) slower than the separate transform, pooled or per node.
        // "0" (or "off"/"false") restores the separate transform everywhere, "1" fuses whenever possible.
        // Same bits in every mode.
        const char* v = std::getenv("STRIX_TRELLIS_WMMA_TILED_FUSED");
        if (v && (std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "false") == 0)) return 0;
        if (v && std::strcmp(v, "1") == 0) return 1;
        return 2;
    }();
    return mode;
}
bool wmma_tiled_fused_output_enabled() { return wmma_tiled_fused_mode() != 0; }
static int fused_min_blocks() {
    // Default: more blocks than CUs (WGPs) on the current device. With one resident block per CU the fused
    // epilogue's serial tail is exposed (fused neutral up to 20 blocks on gfx1151, faster from 24-27 up).
    // Assumes one resident block per CU, true for the 8-wave policy tiles 0/4/6; cached per device id.
    static const int forced = [] {
        const char* v = std::getenv("STRIX_TRELLIS_WMMA_TILED_FUSED_MIN_BLOCKS");
        const int x = v ? std::atoi(v) : 0;
        return x > 0 ? x : 0;
    }();
    if (forced) return forced;
    static std::atomic<int> per_device[64] = {};   // CU count + 1 per device id, 0 = not queried yet
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) return 32;
    int n = per_device[dev].load(std::memory_order_relaxed);
    if (n == 0) {
        int cus = 0;
        n = hipDeviceGetAttribute(&cus, hipDeviceAttributeMultiprocessorCount, dev) == hipSuccess && cus > 0 ? cus + 1 : 32;
        per_device[dev].store(n, std::memory_order_relaxed);
    }
    return n;
}
static bool tiled_geometry_ok(const DeviceWeights& w, int rows, int splits) {
    return w.trellis && rows > 0 && splits > 0 && w.input > 0 && w.output > 0 &&
        w.input % 128 == 0 && w.output % 128 == 0 && w.bits >= 1 && w.bits <= 8 &&
        w.codebook >= 0 && w.codebook <= 2;
}
bool wmma_tiled_fuses_output(const DeviceWeights& w, int rows, int splits, int tile) {
    if (!tiled_geometry_ok(w, rows, splits) || splits != 1 || !w.svh) return false;
    if (tile < 0) tile = wmma_tiled::policy_tile(w, rows, splits);
    if (tile < 0 || tile >= wmma_tiled::config_count) return false;
    const auto& c = wmma_tiled::configs[tile];
    return c.bn % 128 == 0 && w.output % c.bn == 0;
}
bool wmma_tiled_fuse_selected(const DeviceWeights& w, int rows, int splits) {
    const int mode = wmma_tiled_fused_mode();
    if (mode == 0) return false;
    const int tile = wmma_tiled::policy_tile(w, rows, splits);
    if (!wmma_tiled_fuses_output(w, rows, splits, tile)) return false;
    if (mode == 1) return true;
    const auto& c = wmma_tiled::configs[tile];
    const long blocks = ((long(rows) + c.bm - 1) / c.bm) * (w.output / c.bn) * splits;
    return blocks >= fused_min_blocks();
}
#ifdef STRIX_TRELLIS_WMMA_PROBE
hipError_t launch_wmma_tiled_probe(const DeviceWeights& w, const _Float16* input, float* partial, int rows,
    int splits, hipStream_t stream, int tile, int probe) {
    if (!tiled_geometry_ok(w, rows, splits) || w.codebook != 2 || tile < 0 || tile >= wmma_tiled::config_count ||
        w.output % wmma_tiled::configs[tile].bn) return hipErrorNotSupported;
    if (w.bits == 4) return wmma_tiled::launch_probe_bits<4>(w, input, partial, rows, splits, stream, tile, probe);
    if (w.bits == 5) return wmma_tiled::launch_probe_bits<5>(w, input, partial, rows, splits, stream, tile, probe);
    if (w.bits == 6) return wmma_tiled::launch_probe_bits<6>(w, input, partial, rows, splits, stream, tile, probe);
    return hipErrorNotSupported;
}
#endif
hipError_t launch_wmma_tiled(const DeviceWeights& w, const _Float16* input, float* partial, int rows,
    int splits, hipStream_t stream, const WmmaFusedOutput* fused, int tile) {
    if (!tiled_geometry_ok(w, rows, splits) || !input || (uintptr_t(input) & 15u)) return hipErrorNotSupported;
    if (tile < 0) tile = wmma_tiled::policy_tile(w, rows, splits);
    if (tile < 0 || tile >= wmma_tiled::config_count) return hipErrorNotSupported;
    if (w.output % wmma_tiled::configs[tile].bn) return hipErrorNotSupported;   // whole N blocks only
    if (fused) {
        const bool has_relu2 = (fused->relu2_out_f16 != nullptr) || (fused->w2_suh != nullptr);
        if (has_relu2 && (!fused->relu2_out_f16 || !fused->w2_suh || fused->output || fused->output_bf16)) {
            return hipErrorNotSupported;
        }
        if (fused->output_bf16 && (fused->output || fused->beta != 0.0f)) {
            return hipErrorNotSupported;
        }
    }
    if (fused && (fused->output || fused->output_bf16 || (fused->relu2_out_f16 && fused->w2_suh))) {
        if (!wmma_tiled_fuses_output(w, rows, splits, tile)) return hipErrorNotSupported;
    } else if (!partial) return hipErrorNotSupported;
#define BITS_CASE(B) case B: switch (w.codebook) { \
        case 0: return wmma_tiled::launch_bits<B, 0>(w, input, partial, rows, splits, stream, fused, tile); \
        case 1: return wmma_tiled::launch_bits<B, 1>(w, input, partial, rows, splits, stream, fused, tile); \
        case 2: return wmma_tiled::launch_bits<B, 2>(w, input, partial, rows, splits, stream, fused, tile); } break
    switch (w.bits) {
        BITS_CASE(1); BITS_CASE(2); BITS_CASE(3); BITS_CASE(4);
        BITS_CASE(5); BITS_CASE(6); BITS_CASE(7); BITS_CASE(8);
    }
#undef BITS_CASE
    return hipErrorNotSupported;
}
} // namespace strix_trellis
