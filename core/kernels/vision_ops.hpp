// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

#ifndef SPULE_KERNELS_VISION_OPS_HPP
#define SPULE_KERNELS_VISION_OPS_HPP

#include <cstddef>
#include <cstdint>

#include <hip/hip_runtime.h>

namespace spule::kernels {

// Extracts RGB8 HWC pixels [height, width, 3] into normalized FP32 patch rows
// [hp * wp, padded_patch_dim] in CHW patch order:
//   col = (c * patch_size + ky) * patch_size + kx  for col < 3 * patch_size^2
//   0.0f                                           for col >= 3 * patch_size^2
// where normalized pixel value = (u8 / 255.0f - mean[c]) / std_dev[c].
bool launch_vision_patch_im2col(const std::uint8_t* d_rgb,
                                float* d_patches,
                                int height,
                                int width,
                                int patch_size,
                                int padded_patch_dim,
                                const float mean[3],
                                const float std_dev[3],
                                hipStream_t stream);

// Applies Pixtral interleaved 2D rotary embeddings in-place to Q and K
// [hp * wp, num_heads, head_dim].
// Pairs [0 .. head_dim/4 - 1] rotate by patch y using freqs[0::2];
// pairs [head_dim/4 .. head_dim/2 - 1] rotate by patch x using freqs[1::2].
bool launch_vision_2d_rope(float* d_q,
                           float* d_k,
                           int hp,
                           int wp,
                           int num_heads,
                           int head_dim,
                           float rope_theta,
                           hipStream_t stream);

// Non-causal bidirectional multi-head scaled dot-product attention for one image:
//   d_q, d_k, d_v, d_out: [n_patches, num_heads, head_dim] row-major FP32.
//   scale: typically 1.0f / sqrtf(head_dim).
// Uses gfx1151 FP16 WMMA FlashAttention for head_dim == 128 (O(N) memory, FP32 softmax/accum;
// expects |Q*scale|, |K|, |V| <= 65504 to avoid FP16 overflow) with a general Wave32 FP32 fallback.
bool launch_vision_flash_attn(const float* d_q,
                              const float* d_k,
                              const float* d_v,
                              float* d_out,
                              int n_patches,
                              int num_heads,
                              int head_dim,
                              float scale,
                              hipStream_t stream);

// Elementwise SwiGLU gate: out[i] = silu(a[i]) * b[i].
// Exact in-place alias (out == a or out == b) is allowed; partial overlaps are rejected.
bool launch_silu_mul(const float* a,
                     const float* b,
                     float* out,
                     std::size_t n,
                     hipStream_t stream);

// Channel-major spatial merge unfold matching PyTorch F.unfold(kernel_size=s, stride=s):
//   d_in:  [hp * wp, dim]
//   d_out: [(hp / s) * (wp / s), dim * s * s]
//   d_out[(my * wm + mx) * (dim * s * s) + c * (s * s) + ky * s + kx]
//       = d_in[((my * s + ky) * wp + (mx * s + kx)) * dim + c]
bool launch_vision_spatial_unfold(const float* d_in,
                                  float* d_out,
                                  int hp,
                                  int wp,
                                  int dim,
                                  int merge_size,
                                  hipStream_t stream);

// Elementwise PyTorch GELU (tanh approximation):
//   out[i] = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))).
// Exact in-place alias (out == x) is allowed; partial overlaps are rejected.
bool launch_gelu_tanh(const float* x,
                      float* out,
                      std::size_t n,
                      hipStream_t stream);

// Scatters projected image embeddings [hm * wm, hidden_size] into chunk buffer
// d_cur [chunk_len, hidden_size] for an image starting at `image_token_offset`
// within the prompt token sequence (hm rows of wm [IMG] tokens + 1 separator token).
// Only positions falling in [chunk_off, chunk_off + chunk_len) are written.
bool launch_scatter_image_embeds(float* d_cur,
                                 const float* d_img_embeds,
                                 std::size_t chunk_off,
                                 int chunk_len,
                                 std::size_t image_token_offset,
                                 int hm,
                                 int wm,
                                 int hidden_size,
                                 hipStream_t stream);

}  // namespace spule::kernels

#endif  // SPULE_KERNELS_VISION_OPS_HPP
