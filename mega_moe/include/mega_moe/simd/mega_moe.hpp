#pragma once

#include <mega_moe/ascend.hpp>
#include <mega_moe/layout/mega_moe.hpp>

#include <c_api/asc_simd.h>

namespace mega_moe::simd {

// Scale the Fixpipe output, then compute clamped SwiGLU and the BF16 row maxima
__aicore__ inline void vf_swiglu_subtile(__ubuf__ bfloat16_t* dst_bf16, __ubuf__ float* dst_tile_max, __ubuf__ half* src_f16,
                                         const __ubuf__ float* src_s_a1, uint32_t rows, float activation_clamp,
                                         __ubuf__ float* buf_f0, __ubuf__ float* buf_f1, __ubuf__ float* buf_brcb) {
    if (rows == 0)
        return;
    const uint32_t n_full = rows * layout::BLOCK_N;
    const uint32_t n_half = rows * (layout::BLOCK_N / 2);

    asc_half2float(buf_f0, src_f16, n_full);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(buf_brcb),
          reinterpret_cast<__ubuf__ uint32_t*>(const_cast<__ubuf__ float*>(src_s_a1)), 1, 8,
          static_cast<uint8_t>(ceil_div(rows, 8u)));
    asc_sync_pipe(PIPE_V);

    __ubuf__ float* buf_gate = buf_f1;
    __ubuf__ float* buf_up = buf_f1 + n_half;
    __ubuf__ float* buf_tmp = buf_f0;

    // Deinterleave gate/up while applying the row scale.
    set_vector_mask(~uint64_t{0}, ~uint64_t{0});
#pragma unroll
    for (uint32_t c = 0; c < 2; ++c) {
        const uint32_t off = c * 64;
        asc_mul(buf_gate + off, buf_f0 + off, buf_brcb, static_cast<uint8_t>(rows), 1, 1, 0, 16, 32, 1);
        asc_mul(buf_up + off, buf_f0 + layout::BLOCK_N / 2 + off, buf_brcb, static_cast<uint8_t>(rows), 1, 1, 0, 16, 32, 1);
    }
    asc_sync_pipe(PIPE_V);

    asc_min_scalar(buf_gate, buf_gate, activation_clamp, n_half);
    asc_min_scalar(buf_up, buf_up, activation_clamp, n_half);
    asc_sync_pipe(PIPE_V);
    asc_max_scalar(buf_up, buf_up, -activation_clamp, n_half);
    asc_mul_scalar(buf_tmp, buf_gate, -1.0f, n_half);
    asc_sync_pipe(PIPE_V);
    asc_exp(buf_tmp, buf_tmp, n_half);
    asc_sync_pipe(PIPE_V);
    asc_add_scalar(buf_tmp, buf_tmp, 1.0f, n_half);
    asc_sync_pipe(PIPE_V);
    asc_div(buf_tmp, buf_gate, buf_tmp, n_half);
    asc_sync_pipe(PIPE_V);
    asc_mul(buf_gate, buf_tmp, buf_up, n_half);
    asc_sync_pipe(PIPE_V);

    // Round to BF16 before reducing amax so dynamic INT8 scales match staged BF16 values
    asc_float2bfloat16_rn(dst_bf16, buf_gate, n_half);
    asc_sync_pipe(PIPE_V);
    asc_bfloat162float(buf_gate, dst_bf16, n_half);
    asc_sync_pipe(PIPE_V);

    asc_abs(buf_tmp, buf_gate, n_half);
    asc_sync_pipe(PIPE_V);
    set_vector_mask(~uint64_t{0}, ~uint64_t{0});
    asc_max(buf_gate, buf_tmp, buf_tmp + 64, static_cast<uint8_t>(rows), 1, 1, 1, 8, 16, 16);
    asc_sync_pipe(PIPE_V);
    asc_repeat_reduce_max_only_value(dst_tile_max, buf_gate, rows * 64);
    asc_sync_pipe(PIPE_V);
}

// Prepare per-row dequant scales (amax / 127) and vbrcb-broadcasted inv_scales (127 / max(amax, 1e-30)).
__aicore__ inline void vf_quant_scales(__ubuf__ float* dst_brcb, __ubuf__ float* dst_scale, __ubuf__ float* src_amax,
                                       __ubuf__ float* buf_tmp, uint32_t rows, bool write_scale) {
    const auto inv_scale = buf_tmp + layout::BLOCK_M;
    if (write_scale)
        asc_mul_scalar(dst_scale, src_amax, 1.0f / 127.0f, rows);
    asc_max_scalar(inv_scale, src_amax, 1e-30f, rows);
    asc_duplicate(buf_tmp, 127.0f, rows);
    asc_sync_pipe(PIPE_V);
    asc_div(inv_scale, buf_tmp, inv_scale, rows);
    asc_sync_pipe(PIPE_V);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(dst_brcb), reinterpret_cast<__ubuf__ uint32_t*>(inv_scale), 1, 8,
          static_cast<uint8_t>(rows / 8));
    asc_sync_pipe(PIPE_V);
}

// Quantize FP32 rows using the broadcast inverse scales. dst_i8 may reuse buf_fp32.
__aicore__ inline void vf_quant_int8(__ubuf__ int8_t* dst_i8, __ubuf__ float* buf_fp32, __ubuf__ float* src_brcb_inv,
                                     uint32_t rows, __ubuf__ half* buf_h0) {
    constexpr uint32_t kNumCols = layout::BLOCK_N / 2;
    const uint32_t total = rows * kNumCols;

    set_vector_mask(~uint64_t{0}, ~uint64_t{0});
#pragma unroll
    for (uint32_t c = 0; c < 2; ++c)
        asc_mul(buf_fp32 + c * 64, buf_fp32 + c * 64, src_brcb_inv, static_cast<uint8_t>(rows), 1, 1, 0, 16, 16, 1);
    asc_sync_pipe(PIPE_V);

    asc_min_scalar(buf_fp32, buf_fp32, 127.0f, total);
    asc_sync_pipe(PIPE_V);
    asc_max_scalar(buf_fp32, buf_fp32, -127.0f, total);
    asc_sync_pipe(PIPE_V);
    asc_float2float_rn(buf_fp32, buf_fp32, total);
    asc_sync_pipe(PIPE_V);
    asc_float2half_rn(buf_h0, buf_fp32, total);
    asc_sync_pipe(PIPE_V);
    asc_half2int8_rn(dst_i8, buf_h0, total);
    asc_sync_pipe(PIPE_V);
}

// Transpose the row-major C0 groups for one strided NZ store.
__aicore__ inline void vf_pack_int8_nz(__ubuf__ int8_t* dst_nz, __ubuf__ int8_t* src_nd, uint32_t rows) {
    constexpr uint32_t kC0 = get_frac_k<int8_t>();
    constexpr uint32_t kNumFracs = (layout::BLOCK_N / 2) / kC0;
#pragma unroll
    for (uint32_t k = 0; k < kNumFracs; ++k)
        asc_copy_ub2ub(dst_nz + k * rows * kC0, src_nd + k * kC0, static_cast<uint16_t>(rows), 1, kNumFracs - 1, 0);
    asc_sync_pipe(PIPE_V);
}

// Combine push: scale Fixpipe FP16 Linear2 row in FP32 and round to BF16
__aicore__ __forceinline__ void vf_scale_f16_to_bf16(__ubuf__ bfloat16_t* dst_bf16, __ubuf__ half* src_f16, float row_scale,
                                                     uint32_t num_elems, __ubuf__ float* buf_fp32) {
    asc_half2float(buf_fp32, src_f16, num_elems);
    asc_sync_pipe(PIPE_V);
    asc_mul_scalar(buf_fp32, buf_fp32, row_scale, num_elems);
    asc_sync_pipe(PIPE_V);
    asc_float2bfloat16_rn(dst_bf16, buf_fp32, num_elems);
    asc_sync_pipe(PIPE_V);
}

// Combine reduce: accumulate optional FP16 shared row + num_routed BF16 rows in FP32, round once to BF16
template <bool kHasShared>
__aicore__ inline void vf_combine_reduce(__ubuf__ bfloat16_t* inputs, uint32_t num_routed, uint32_t num_channels,
                                         float shared_scale, __ubuf__ float* buf_sum, __ubuf__ float* buf_t0,
                                         __ubuf__ float* buf_t1) {
    uint32_t i = 0;
    if constexpr (kHasShared) {
        asc_half2float(buf_sum, reinterpret_cast<__ubuf__ half*>(inputs + num_routed * num_channels), num_channels);
        asc_sync_pipe(PIPE_V);
        asc_mul_scalar(buf_sum, buf_sum, shared_scale, num_channels);
        if (num_routed > 0)
            asc_bfloat162float(buf_t0, inputs, num_channels);
        asc_sync_pipe(PIPE_V);
    } else {
        if (num_routed == 0) {
            asc_duplicate(inputs, static_cast<bfloat16_t>(0), num_channels);
            asc_sync_pipe(PIPE_V);
            return;
        }
        asc_bfloat162float(buf_sum, inputs, num_channels);
        i = 1;
        if (i < num_routed)
            asc_bfloat162float(buf_t0, inputs + i * num_channels, num_channels);
        asc_sync_pipe(PIPE_V);
    }

    for (; i + 1 < num_routed; ++i) {
        constexpr uint32_t kParity = kHasShared ? 0u : 1u;
        __ubuf__ float* cur = ((i & 1u) == kParity) ? buf_t0 : buf_t1;
        __ubuf__ float* nxt = ((i & 1u) == kParity) ? buf_t1 : buf_t0;
        asc_add(buf_sum, buf_sum, cur, num_channels);
        asc_bfloat162float(nxt, inputs + (i + 1) * num_channels, num_channels);
        asc_sync_pipe(PIPE_V);
    }
    if (i < num_routed) {
        constexpr uint32_t kParity = kHasShared ? 0u : 1u;
        asc_add(buf_sum, buf_sum, ((i & 1u) == kParity) ? buf_t0 : buf_t1, num_channels);
        asc_sync_pipe(PIPE_V);
    }
    asc_float2bfloat16_rn(inputs, buf_sum, num_channels);
    asc_sync_pipe(PIPE_V);
}

} // namespace mega_moe::simd
