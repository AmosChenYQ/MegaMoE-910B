#pragma once

#include <c_api/asc_simd.h>
#include <c_api/cache_ctrl/cache_ctrl.h>
#include <mega_moe/ascend/cann_compat.hpp>
#include <mega_moe/ascend/tile_ptr.hpp>

namespace mega_moe {

// Directed PIPE event; base + stage_idx selects a staged hardware event
template <pipe_t kSrc, pipe_t kDst>
struct PipeEvent {
    uint32_t base;
};

template <pipe_t kSrc, pipe_t kDst, uint32_t kNumStages = 1>
__aicore__ __forceinline__ void notify(PipeEvent<kSrc, kDst> event, uint32_t stage_idx = 0) {
#pragma unroll
    for (uint32_t i = 0; i < kNumStages; ++i)
        asc_sync_notify(kSrc, kDst, static_cast<event_t>(event.base + stage_idx + i));
}

template <pipe_t kSrc, pipe_t kDst, uint32_t kNumStages = 1>
__aicore__ __forceinline__ void wait(PipeEvent<kSrc, kDst> event, uint32_t stage_idx = 0) {
#pragma unroll
    for (uint32_t i = 0; i < kNumStages; ++i)
        asc_sync_wait(kSrc, kDst, static_cast<event_t>(event.base + stage_idx + i));
}

// Intra-group (1 AIC <-> 2 paired AIVs) FFTS mode-2 synchronization on Ascend 910C
struct BlockSyncEvent {
    uint32_t base;
};

template <pipe_t kPipe, uint32_t kNumStages = 1>
__aicore__ __forceinline__ void notify_block_sync(BlockSyncEvent event, uint32_t stage_idx = 0) {
#pragma unroll
    for (uint32_t i = 0; i < kNumStages; ++i)
        asc_sync_block_arrive(kPipe, static_cast<int64_t>(event.base + stage_idx + i));
}

template <pipe_t kPipe, uint32_t kNumStages = 1>
__aicore__ __forceinline__ void wait_block_sync(BlockSyncEvent event, uint32_t stage_idx = 0) {
#pragma unroll
    for (uint32_t i = 0; i < kNumStages; ++i)
        asc_sync_block_wait(kPipe, static_cast<int64_t>(event.base + stage_idx + i));
}

// Reserved AIV event 7 for synchronous scalar store_gm / atomic_add_gm helpers
inline constexpr PipeEvent<PIPE_S, PIPE_MTE3> kSyncStoreReady{7};
inline constexpr PipeEvent<PIPE_MTE3, PIPE_S> kSyncStoreDone{7};

// Cache-coherent GM load/store on Ascend 910C (dav-2201):
// AIV stores use byte-masked MTE3 DMA from UB[0..32) to avoid 64B Scalar D-Cache false sharing.
template <typename T>
__aicore__ __forceinline__ T load_gm(const __gm__ T* ptr) {
    dcci(const_cast<__gm__ void*>(reinterpret_cast<const __gm__ void*>(ptr)), cache_line_t::SINGLE_CACHE_LINE,
         dcci_dst_t::CACHELINE_OUT);
    return *reinterpret_cast<const volatile __gm__ T*>(ptr);
}

template <typename T>
__aicore__ __forceinline__ void store_gm(__gm__ T* ptr, T val) {
    if ASCEND_IS_AIV {
        constexpr ub_ptr<T> ub_slot(1, 1, kUBStoreSlotAddr);
        *ub_slot.ptr() = val;
        mega_moe_dcci_ub(ub_slot.template ptr<void>());
        notify<PIPE_S, PIPE_MTE3>(kSyncStoreReady);
        wait<PIPE_S, PIPE_MTE3>(kSyncStoreReady);
        asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(ptr), ub_slot.template ptr<uint8_t>(), 1, sizeof(T), 0, 0, 0, 0);
        notify<PIPE_MTE3, PIPE_S>(kSyncStoreDone);
        wait<PIPE_MTE3, PIPE_S>(kSyncStoreDone);
    } else {
        *reinterpret_cast<volatile __gm__ T*>(ptr) = val;
        dcci(reinterpret_cast<__gm__ void*>(ptr), cache_line_t::SINGLE_CACHE_LINE, dcci_dst_t::CACHELINE_OUT);
    }
}

__aicore__ __forceinline__ void atomic_add_gm(__gm__ int32_t* dst_gm, int32_t delta, __ubuf__ int32_t* ub_slot_32b) {
    if ASCEND_IS_AIV {
        *ub_slot_32b = delta;
        mega_moe_dcci_ub(reinterpret_cast<__ubuf__ void*>(ub_slot_32b));
        notify<PIPE_S, PIPE_MTE3>(kSyncStoreReady);
        wait<PIPE_S, PIPE_MTE3>(kSyncStoreReady);
        mega_moe_set_atomic_add_int32();
        asc_copy_ub2gm_align(dst_gm, ub_slot_32b, 1, sizeof(int32_t), 0, 0, 0, 0);
        mega_moe_clear_dma_atomic();
        notify<PIPE_MTE3, PIPE_S>(kSyncStoreDone);
        wait<PIPE_MTE3, PIPE_S>(kSyncStoreDone);
    }
}

__aicore__ __forceinline__ void atomic_add_gm(__gm__ uint32_t* dst_gm, uint32_t delta, __ubuf__ int32_t* ub_slot_32b) {
    atomic_add_gm(reinterpret_cast<__gm__ int32_t*>(dst_gm), static_cast<int32_t>(delta), ub_slot_32b);
}

// Asynchronous MTE3 atomic +1 using a pre-flushed constant-1 UB slot
__aicore__ __forceinline__ void atomic_inc_gm(__gm__ uint32_t* dst_gm, const __ubuf__ int32_t* ub_const_one) {
    if ASCEND_IS_AIV {
        mega_moe_set_atomic_add_int32();
        asc_copy_ub2gm_align(reinterpret_cast<__gm__ int32_t*>(dst_gm), const_cast<__ubuf__ int32_t*>(ub_const_one), 1,
                             sizeof(int32_t), 0, 0, 0, 0);
        mega_moe_clear_dma_atomic();
    }
}

} // namespace mega_moe
