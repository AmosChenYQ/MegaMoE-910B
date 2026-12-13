#pragma once

#include <c_api/asc_simd.h>
#include <mega_moe/common.hpp>
#include <mega_moe/ascend/cann_compat.hpp>
#include <mega_moe/ascend/tile_ptr.hpp>

// dav-2201 has no per-instruction L2 hint field. Like AscendC/PTO, use
// runtime-provided GM aliases for NOTALLOC; normal retention priorities all
// use the normal address on this architecture. KEEP/CLEAN/DROP coalesce here.
struct MegaMoEL2CacheRuntimeConfig {
    uint64_t l2Cacheoffset;
};
inline __gm__ MegaMoEL2CacheRuntimeConfig g_opL2CacheHintCfg = {0};
struct MegaMoEL2CacheFeature {
    uint16_t type;
    uint16_t len;
    uint32_t feature;
};
static const MegaMoEL2CacheFeature mega_moe_l2_cache_feature __attribute__((used, section(".ascend.meta"))) = {4, 4, 3};

namespace mega_moe {

template <typename T>
__aicore__ __forceinline__ __gm__ T* apply_l2_hint(__gm__ T* ptr, asc_load_l2_cache_mode hint) {
    const auto mode = static_cast<uint8_t>(hint);
    if (mode > 6 or mode == 3)
        trap();
    return reinterpret_cast<__gm__ T*>(reinterpret_cast<uintptr_t>(ptr) +
                                       (mode >= 4 ? g_opL2CacheHintCfg.l2Cacheoffset : 0ull));
}

template <typename T>
__aicore__ __forceinline__ __gm__ T* apply_l2_hint(__gm__ T* ptr, asc_store_l2_cache_mode hint) {
    const auto mode = static_cast<uint8_t>(hint);
    // In particular, 950's undocumented write-through-share value 12 is not supported.
    if (mode > 4 or mode == 3)
        trap();
    return reinterpret_cast<__gm__ T*>(reinterpret_cast<uintptr_t>(ptr) +
                                       (mode == 4 ? g_opL2CacheHintCfg.l2Cacheoffset : 0ull));
}

namespace detail {

// DeepGEMM byte pitches, with the 910C aligned DMA fast path. Unaligned GM
// addresses and metadata tails require byte-masked copies. UB rows use 32B padding.
template <typename T>
__aicore__ __forceinline__ void gm_to_ub(__ubuf__ T* dst, const __gm__ T* src, uint64_t rows, uint64_t row_bytes,
                                         uint64_t src_pitch, uint64_t dst_pitch, asc_load_l2_cache_mode hint) {
    if ASCEND_IS_AIV {
        auto gm = const_cast<__gm__ T*>(apply_l2_hint(src, hint));
        if ((reinterpret_cast<uintptr_t>(gm) | row_bytes | src_pitch | dst_pitch) % 32 == 0) {
            copy_gm_to_ubuf(dst, gm, 0, static_cast<uint16_t>(rows), static_cast<uint16_t>(row_bytes / 32),
                            static_cast<uint16_t>((src_pitch - row_bytes) / 32),
                            static_cast<uint16_t>((dst_pitch - row_bytes) / 32));
        } else {
            asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(dst), reinterpret_cast<__gm__ uint8_t*>(gm),
                                 static_cast<uint16_t>(rows), static_cast<uint32_t>(row_bytes), 0, 0,
                                 static_cast<uint32_t>(src_pitch - row_bytes),
                                 rows > 1 ? static_cast<uint32_t>((dst_pitch - aligned(row_bytes, 32ull)) / 32) : 0);
        }
    }
}

template <typename T>
__aicore__ __forceinline__ void ub_to_gm(__gm__ T* dst, const __ubuf__ T* src, uint64_t rows, uint64_t row_bytes,
                                         uint64_t dst_pitch, uint64_t src_pitch, asc_store_l2_cache_mode hint) {
    if ASCEND_IS_AIV {
        auto gm = apply_l2_hint(dst, hint);
        auto ub = const_cast<__ubuf__ T*>(src);
        if ((reinterpret_cast<uintptr_t>(gm) | row_bytes | src_pitch | dst_pitch) % 32 == 0) {
            copy_ubuf_to_gm(gm, ub, 0, static_cast<uint16_t>(rows), static_cast<uint16_t>(row_bytes / 32),
                            static_cast<uint16_t>((src_pitch - row_bytes) / 32),
                            static_cast<uint16_t>((dst_pitch - row_bytes) / 32));
        } else {
            asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(gm), reinterpret_cast<__ubuf__ uint8_t*>(ub),
                                 static_cast<uint16_t>(rows), static_cast<uint32_t>(row_bytes), 0, 0,
                                 rows > 1 ? static_cast<uint32_t>((src_pitch - aligned(row_bytes, 32ull)) / 32) : 0,
                                 static_cast<uint32_t>(dst_pitch - row_bytes));
        }
    }
}

} // namespace detail

// DeepGEMM raw-pointer API: shapes in elements, GM pitch in bytes, packed UB rows.
template <typename T>
__aicore__ __forceinline__ void copy_gm_to_ub(__ubuf__ T* dst, const __gm__ T* src, uint64_t rows, uint64_t cols,
                                              uint64_t src_stride_bytes,
                                              asc_load_l2_cache_mode hint = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM) {
    detail::gm_to_ub(dst, src, rows, cols * sizeof(T), src_stride_bytes, aligned(cols * sizeof(T), 32ull), hint);
}

template <typename T>
__aicore__ __forceinline__ void copy_gm_to_ub(ub_ptr<T> dst, const __gm__ T* src, uint64_t src_stride_bytes,
                                              asc_load_l2_cache_mode hint = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM) {
    detail::gm_to_ub(dst.ptr(), src, dst.shape_m, dst.shape_n * sizeof(T), src_stride_bytes, dst.shape_n * sizeof(T), hint);
}

template <typename T>
__aicore__ __forceinline__ void copy_ub_to_gm(__gm__ T* dst, const __ubuf__ T* src, uint64_t rows, uint64_t cols,
                                              uint64_t dst_stride_bytes,
                                              asc_store_l2_cache_mode hint = asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM) {
    detail::ub_to_gm(dst, src, rows, cols * sizeof(T), dst_stride_bytes, aligned(cols * sizeof(T), 32ull), hint);
}

template <typename T>
__aicore__ __forceinline__ void copy_ub_to_gm(__gm__ T* dst, ub_ptr<T> src, uint32_t rows, uint32_t cols,
                                              uint64_t dst_stride_bytes,
                                              asc_store_l2_cache_mode hint = asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM) {

    detail::ub_to_gm(dst, src.ptr(), rows, cols * sizeof(T), dst_stride_bytes, src.shape_n * sizeof(T), hint);
}

// Contiguous 32B-aligned GM -> L1 copy (for pre-formatted NZ weight blocks and VDEQF16 scale tables)
template <typename T, Major M>
__aicore__ __forceinline__ void copy_gm_to_l1(l1_ptr<T, M> dst, const __gm__ T* src, uint64_t num_bytes = 0,
                                              asc_load_l2_cache_mode hint = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM) {
    if ASCEND_IS_AIC {
        const uint64_t bytes = num_bytes ? num_bytes : dst.size_per_stage();
        copy_gm_to_cbuf(dst.template ptr<void>(),
                        const_cast<__gm__ void*>(reinterpret_cast<const __gm__ void*>(apply_l2_hint(src, hint))),
                        static_cast<int8_t>(0), 1, static_cast<uint16_t>(bytes / 32), 0, 0, static_cast<pad_t>(0));
    }
}

// GM -> L1 activation copy: kSrcIsNZ copies pre-formatted NZ slabs; otherwise hardware ND2NZ
template <bool kSrcIsNZ = false, typename T, Major M>
__aicore__ __forceinline__ void copy_gm_to_l1(l1_ptr<T, M> dst, gm_ptr<T, M> src, uint32_t actual_mn, uint32_t actual_k,
                                              asc_load_l2_cache_mode hint = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM) {
    static_assert(M == Major::K, "910C Mega-MoE operands use K-major storage");
    if ASCEND_IS_AIC {
        src.addr = reinterpret_cast<uintptr_t>(apply_l2_hint(src.ptr(), hint));
        if constexpr (kSrcIsNZ) {
            const uint32_t aligned_mn = aligned(actual_mn, FRAC_MN);
            const uint32_t gm_block_mn = static_cast<uint32_t>(src.stride_outer);
            if (aligned_mn == gm_block_mn) {
                copy_gm_to_cbuf(dst.template ptr<void>(), src.template ptr<void>(), static_cast<int8_t>(0), 1,
                                static_cast<uint16_t>((gm_block_mn * actual_k * sizeof(T)) / 32), 0, 0, static_cast<pad_t>(0));
            } else {
                copy_gm_to_cbuf(dst.template ptr<void>(), src.template ptr<void>(), static_cast<int8_t>(0),
                                static_cast<uint16_t>((actual_k * sizeof(T)) / 32), static_cast<uint16_t>(aligned_mn),
                                static_cast<uint16_t>(gm_block_mn - aligned_mn), 0, static_cast<pad_t>(0));
            }
        } else {
            asc_copy_gm2l1_nd2nz(dst.ptr(), src.ptr(),
                                 /*nd_num=*/1,
                                 /*n_value=*/static_cast<uint16_t>(actual_mn),
                                 /*d_value=*/static_cast<uint16_t>(actual_k),
                                 /*src_nd_matrix_stride=*/0,
                                 /*src_d_value=*/static_cast<uint16_t>(src.stride_outer),
                                 /*dst_nz_c0_stride=*/static_cast<uint16_t>(dst.shape_mn),
                                 /*dst_nz_n_stride=*/1,
                                 /*dst_nz_matrix_stride=*/0);
        }
    }
}

// L1 NZ [K/FRAC_K, src_M/16, 16, FRAC_K] -> L0A ZZ [dst_M/16, dst_K/FRAC_K, 16, FRAC_K]
template <typename T>
__aicore__ __forceinline__ void copy_l1_to_l0a(l0a_ptr<T> dst, l1_ptr<T, Major::K> src, uint64_t m_idx, uint64_t k_idx) {
    constexpr uint32_t FRAC_K = get_frac_k<T>();
    const uint16_t src_m_fracs = static_cast<uint16_t>(src.shape_mn / FRAC_MN);
    const uint16_t dst_m_fracs = static_cast<uint16_t>(dst.shape_mn / FRAC_MN);
    const uint8_t dst_k_fracs = static_cast<uint8_t>(dst.shape_k / FRAC_K);
    const uint16_t start_m_f = static_cast<uint16_t>(m_idx / FRAC_MN);
    const uint16_t start_k_f = static_cast<uint16_t>(k_idx / FRAC_K);

    for (uint16_t m_f = 0; m_f < dst_m_fracs; ++m_f) {
        const auto dst_ptr = dst.offset_bytes(static_cast<uint64_t>(m_f) * dst_k_fracs * FRAC_BYTES).ptr();
        const uint16_t start_index = static_cast<uint16_t>(start_k_f * src_m_fracs + start_m_f + m_f);
        asc_copy_l12l0a(dst_ptr, src.ptr(), start_index, dst_k_fracs, src_m_fracs, /*dst_gap=*/0);
    }
}

// L1 NZ [K/FRAC_K, src_N/16, 16, FRAC_K] -> L0B ZN [dst_K/FRAC_K, dst_N/16, 16, FRAC_K]
template <typename T>
__aicore__ __forceinline__ void copy_l1_to_l0b(l0b_ptr<T> dst, l1_ptr<T, Major::K> src, uint64_t n_idx, uint64_t k_idx) {
    constexpr uint32_t FRAC_K = get_frac_k<T>();
    const uint16_t src_n_fracs = static_cast<uint16_t>(src.shape_mn / FRAC_MN);
    const uint16_t dst_n_fracs = static_cast<uint16_t>(dst.shape_mn / FRAC_MN);
    const uint16_t dst_k_fracs = static_cast<uint16_t>(dst.shape_k / FRAC_K);
    const uint16_t start_n_f = static_cast<uint16_t>(n_idx / FRAC_MN);
    const uint16_t start_k_f = static_cast<uint16_t>(k_idx / FRAC_K);

    if (dst_n_fracs == src_n_fracs and start_n_f == 0) {
        asc_copy_l12l0b(dst.ptr(), src.ptr(), static_cast<uint16_t>(start_k_f * src_n_fracs),
                        static_cast<uint8_t>(dst_k_fracs * dst_n_fracs),
                        /*src_stride=*/1, /*dst_gap=*/0);
    } else {
#pragma unroll
        for (uint16_t k_f = 0; k_f < dst_k_fracs; ++k_f) {
            const auto dst_ptr = dst.offset_bytes(static_cast<uint64_t>(k_f) * dst_n_fracs * FRAC_BYTES).ptr();
            const uint16_t start_index = static_cast<uint16_t>((start_k_f + k_f) * src_n_fracs + start_n_f);
            asc_copy_l12l0b(dst_ptr, src.ptr(), start_index, static_cast<uint8_t>(dst_n_fracs),
                            /*src_stride=*/1, /*dst_gap=*/0);
        }
    }
}

// INT8 Cube matrix multiply-accumulate -> INT32 L0C
template <typename TA, typename TB, typename TC>
__aicore__ __forceinline__ void mad(l0c_ptr<TC> l0c, l0a_ptr<TA> l0a, l0b_ptr<TB> l0b, uint32_t shape_m, uint32_t shape_n,
                                    uint32_t shape_k, asc_unit_flag_mode unit_flag, bool clear_c = false) {
    asc_mmad(l0c.ptr(), l0a.ptr(), l0b.ptr(), static_cast<uint16_t>(shape_m), static_cast<uint16_t>(shape_k),
             static_cast<uint16_t>(shape_n), unit_flag,
             /*k_direction_align=*/false, /*c_matrix_source=*/false, clear_c);
}

// Load 128B-aligned uint64_t VDEQF16 scale table from L1 into Fixpipe fbuf[0]
__aicore__ __forceinline__ void load_l1_to_fbuf(__cbuf__ const uint64_t* l1_deq, uint32_t num_channels) {
    if ASCEND_IS_AIC {
        asc_sync_pipe(PIPE_FIX);
        copy_cbuf_to_fbuf(reinterpret_cast<__fbuf__ void*>(0),
                          const_cast<__cbuf__ void*>(reinterpret_cast<__cbuf__ const void*>(l1_deq)), 1,
                          static_cast<uint16_t>((num_channels * sizeof(uint64_t)) / 128), 0, 0);
        asc_sync_pipe(PIPE_FIX);
    }
}

// On-the-fly Fixpipe VDEQF16 dequantization: L0C (int32_t) * fbuf[n] -> GM (half) with NZ2ND conversion
__aicore__ __forceinline__ void copy_l0c_to_gm(__gm__ half* dst, l0c_ptr<int32_t> src, uint32_t m_elems, uint32_t n_elems,
                                               uint64_t dst_stride_elems,
                                               asc_store_l2_cache_mode hint = asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                                               asc_quant_mode quant_mode = asc_quant_mode::VDEQF16, bool relu = false,
                                               bool transpose_out = false,
                                               asc_unit_flag_mode unit_flag = asc_unit_flag_mode::ENABLE_UPDATE) {
    if ASCEND_IS_AIC {
        // This 910C W8A8 epilogue uses row-major FP16 output and L1 fbuf scales.
        if (transpose_out or quant_mode != asc_quant_mode::VDEQF16)
            trap();
        asc_copy_l0c2gm(apply_l2_hint(dst, hint), src.ptr(), static_cast<uint16_t>(n_elems), static_cast<uint16_t>(m_elems),
                        dst_stride_elems, static_cast<uint16_t>(src.shape_m), static_cast<uint8_t>(unit_flag),
                        static_cast<uint64_t>(quant_mode),
                        /*relu_pre=*/relu ? 1 : 0,
                        /*channel_split=*/false,
                        /*nz2nd_en=*/true);
    }
}

} // namespace mega_moe
