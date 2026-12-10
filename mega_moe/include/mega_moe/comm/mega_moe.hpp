#pragma once

#include <mega_moe/ascend.hpp>
#include <mega_moe/layout/mega_moe.hpp>

#include <c_api/asc_simd.h>
#include <c_api/cache_ctrl/cache_ctrl.h>

namespace mega_moe::comm {

template <typename pred_t>
__aicore__ __forceinline__ void wait_until(const pred_t& pred) {
    constexpr uint64_t kNumTimeoutCycles = 60ull * kSystemClockHz;
    const auto start_cycle = static_cast<uint64_t>(asc_get_system_cycle());
    while (not pred()) {
        if (static_cast<uint64_t>(asc_get_system_cycle()) - start_cycle >= kNumTimeoutCycles)
            trap();
#pragma unroll
        for (int i = 0; i < 16; ++ i)
            asm volatile("nop");
    }
}

__aicore__ __forceinline__ void all_aiv_barrier() {
    asc_sync_data_barrier(DSB_DDR);
    asc_sync_pipe(PIPE_ALL);
    asc_sync_inter_arrive(PIPE_MTE3, 14);
    asc_sync_inter_wait(PIPE_S, 14);
    asc_sync_pipe(PIPE_ALL);
}

// Clear only the exact progress slots touched by this step after combine_reduce finishes
template <const auto& workspace>
__aicore__ inline void clear_progress(__gm__ uint8_t* buffer, uint32_t num_tokens, uint32_t num_total_m_blocks,
                                      uint32_t aiv_idx) {
    constexpr auto& config = workspace.config;
    constexpr bool kHasSharedExperts = config.num_shared_experts > 0;
    constexpr uint32_t kZeroChunkBytes = 4096;
    constexpr uint32_t kZeroChunkU32 = kZeroChunkBytes / sizeof(uint32_t);
    constexpr ub_ptr<uint32_t> ub_zeros(1, kZeroChunkU32, kUBScratchBaseAddr);

    constexpr PipeEvent<PIPE_V, PIPE_MTE3> kZeroReady{6};
    constexpr PipeEvent<PIPE_MTE3, PIPE_S> kZeroDone{6};

    // Drain prior combine_reduce PIPE_MTE3 reads from UB before reusing UB scratch for zeros
    asc_sync_pipe(PIPE_ALL);
    asc_duplicate(ub_zeros.ptr(), uint32_t{0}, kZeroChunkU32);
    notify<PIPE_V, PIPE_MTE3>(kZeroReady);
    wait<PIPE_V, PIPE_MTE3>(kZeroReady);

    const auto clear_range = [&](__gm__ uint8_t* base, uint64_t total_bytes) __aicore__ {
        if (total_bytes == 0)
            return;
        const uint64_t num_chunks = ceil_div(total_bytes, static_cast<uint64_t>(kZeroChunkBytes));
        for (uint64_t c = aiv_idx; c < num_chunks; c += kNumAIVs) {
            const uint64_t off = c * kZeroChunkBytes;
            const uint64_t bytes = min(static_cast<uint64_t>(kZeroChunkBytes), total_bytes - off);
            copy_ub_to_gm(base + off, ub_zeros.template ptr<uint8_t>(), 1, bytes, bytes);
        }
    };

    const uint32_t num_shared_m_blocks = kHasSharedExperts ? ceil_div(num_tokens, layout::BLOCK_M) : 0;
    const uint64_t active_slots = min(static_cast<uint64_t>(workspace.num_progress_counters_per_stage),
                                      static_cast<uint64_t>(num_shared_m_blocks) + num_total_m_blocks);

    if (aiv_idx == 0) {
        constexpr uint64_t kFixedBytes = (kNumAICores + 1) * kL2SectorBytes;
        static_assert(kFixedBytes <= kZeroChunkBytes);
        copy_ub_to_gm(reinterpret_cast<__gm__ uint8_t*>(workspace.progress.num_issued_gemms.get_ptr(buffer)),
                      ub_zeros.template ptr<uint8_t>(), 1, kFixedBytes, kFixedBytes);
    }
    clear_range(reinterpret_cast<__gm__ uint8_t*>(workspace.progress.blocks.get_ptr(buffer)),
                active_slots * layout::kNumProgressStages * kL2SectorBytes);
    clear_range(reinterpret_cast<__gm__ uint8_t*>(workspace.progress.row_max.get_ptr(buffer)),
                active_slots * layout::BLOCK_M * sizeof(float));

    notify<PIPE_MTE3, PIPE_S>(kZeroDone);
    wait<PIPE_MTE3, PIPE_S>(kZeroDone);
    asc_sync_data_barrier(DSB_DDR);
}

template <const auto& workspace, uint32_t kBarrierIdx = 0>
__aicore__ __forceinline__ void rank_barrier(__gm__ uint8_t* buffer, const layout::SymBuffer<>& sym_buffer,
                                             uint32_t aiv_idx) {
    constexpr auto& config = workspace.config;
    // Drain prior local writes before signaling peers
    all_aiv_barrier();
    if constexpr (config.num_ranks == 1)
        return;
    const uint32_t rank_idx = sym_buffer.rank_idx;
    for (uint32_t peer = aiv_idx; peer < config.num_ranks; peer += kNumAIVs) {
        if (peer == rank_idx)
            continue;
        const auto epoch_ptr =
            workspace.sync.barrier_epochs.get_ptr(buffer, workspace.get_barrier_signal_idx(kBarrierIdx, peer));
        const uint64_t epoch = load_gm(epoch_ptr) + 1;
        const auto remote_buf = sym_buffer.map(buffer, peer);
        const auto remote_sig =
            workspace.sync.barrier_signals.get_ptr(remote_buf, workspace.get_barrier_signal_idx(kBarrierIdx, rank_idx));
        store_gm(remote_sig, epoch);
        store_gm(epoch_ptr, epoch);
    }
    for (uint32_t peer = aiv_idx; peer < config.num_ranks; peer += kNumAIVs) {
        if (peer == rank_idx)
            continue;
        const auto epoch_ptr =
            workspace.sync.barrier_epochs.get_ptr(buffer, workspace.get_barrier_signal_idx(kBarrierIdx, peer));
        const uint64_t epoch = load_gm(epoch_ptr);
        const auto local_sig =
            workspace.sync.barrier_signals.get_ptr(buffer, workspace.get_barrier_signal_idx(kBarrierIdx, peer));
        wait_until([&]() __aicore__ { return load_gm(local_sig) >= epoch; });
    }
    all_aiv_barrier();
}

template <const auto& workspace>
__aicore__ __forceinline__ bool is_block_ready(__gm__ uint8_t* buffer, layout::ProgressStage stage,
                                               uint32_t progress_slot_idx, uint32_t num_expected_completions) {
    const auto completion =
        workspace.progress.blocks.get_ptr(buffer, workspace.get_progress_idx(stage, progress_slot_idx));
    return load_gm(completion) >= num_expected_completions;
}

template <const auto& workspace>
__aicore__ __forceinline__ void wait_for_block(__gm__ uint8_t* buffer, layout::ProgressStage stage,
                                               uint32_t progress_slot_idx, uint32_t num_expected_completions) {
    wait_until([&]() __aicore__ {
        return is_block_ready<workspace>(buffer, stage, progress_slot_idx, num_expected_completions);
    });
}

// Collective 48-AIV dispatch metadata builder: histograms routes, assigns slots, and ships remote route descriptors
template <const auto& workspace>
__aicore__ inline void build_dispatch_metadata(__gm__ uint8_t* buffer, uint32_t num_tokens, uint32_t aiv_idx,
                                               const layout::SymBuffer<>& sym_buffer) {
    constexpr auto& config = workspace.config;
    constexpr uint32_t kNumExperts = config.num_experts;
    constexpr uint32_t kNumExpertsPerRank = config.num_experts / config.num_ranks;
    constexpr uint32_t kNumStageRingSlots = 64;
    constexpr uint32_t kBucketWidth = 8;
    constexpr uint32_t kShipBatch = 1024;
    constexpr uint32_t kPaddedExperts = aligned(kNumExperts, 8u);

    constexpr PipeEvent<PIPE_S, PIPE_MTE3> kMetaStoreReady{6};
    constexpr PipeEvent<PIPE_MTE3, PIPE_S> kMetaStoreDone{6};
    constexpr PipeEvent<PIPE_MTE2, PIPE_S> kMetaLoadDone{6};
    constexpr PipeEvent<PIPE_MTE2, PIPE_MTE3> kPeerCountsReady{6};
    constexpr PipeEvent<PIPE_MTE2, PIPE_V> kMetaCountsReady{6};
    constexpr PipeEvent<PIPE_V, PIPE_MTE2> kMetaCountsFree{6};
    constexpr PipeEvent<PIPE_V, PIPE_S> kMetaVecDone{6};
    constexpr PipeEvent<PIPE_V, PIPE_MTE3> kMetaCountsStored{6};

    constexpr ub_ptr<uint32_t> ub_expert_count(1, kPaddedExperts, kUBScratchBaseAddr);
    constexpr ub_ptr<int32_t> ub_prefix(1, kPaddedExperts, ub_expert_count.offset(1));
    constexpr uintptr_t kPhaseScratchAddr = aligned(ub_prefix.offset(1), kUBAlignBytes);

    // Chunk prefix-sum loads across AIV rows when kNumExperts is large
    constexpr uint32_t kMaxAIVRowsInUB =
        static_cast<uint32_t>((UBSizeBytes - kPhaseScratchAddr) / (static_cast<uint64_t>(kPaddedExperts) * sizeof(int32_t)));
    constexpr uint32_t kPrefixChunkAIVs = kMaxAIVRowsInUB < kNumAIVs ? kMaxAIVRowsInUB : kNumAIVs;
    static_assert(kPrefixChunkAIVs >= 1, "Dispatch metadata prefix-sum UB overflow");
    constexpr ub_ptr<int32_t> ub_all_counts(kPrefixChunkAIVs, kPaddedExperts, kPhaseScratchAddr);

    constexpr ub_ptr<uint32_t> ub_stage_ring(kNumStageRingSlots, kBucketWidth, kPhaseScratchAddr);
    constexpr ub_ptr<uint32_t> ub_buckets(kNumExperts, kBucketWidth, ub_stage_ring.offset(1));
    constexpr ub_ptr<uint8_t> ub_bucket_len(1, aligned(kNumExperts, kUBAlignBytes), ub_buckets.offset(1));
    static_assert(ub_bucket_len.offset(1) <= UBSizeBytes, "Dispatch metadata bucket UB overflow");

    constexpr ub_ptr<uint32_t> ub_idx_batch(1, kShipBatch, kPhaseScratchAddr);
    constexpr ub_ptr<uint64_t> ub_ship_out(1, kShipBatch, ub_idx_batch.offset(1));
    static_assert(ub_ship_out.offset(1) <= UBSizeBytes, "Dispatch metadata ship UB overflow");

    const uint32_t rank_idx = sym_buffer.rank_idx;
    const auto topk_idx = workspace.input.topk_idx.get_ptr(buffer);
    const auto topk_weights = workspace.input.topk_weights.template get_ptr<uint32_t>(buffer);
    const auto worker_expert_count = workspace.metadata.worker_expert_count.get_ptr(buffer);
    const auto total_expert_count = workspace.metadata.total_expert_count.get_ptr(buffer);
    const auto staged_token_topk_idx = workspace.metadata.staged_token_topk_idx.get_ptr(buffer);
    const uint32_t num_token_topk = num_tokens * config.num_topk;

    asc_duplicate(ub_expert_count.ptr(), uint32_t{0}, kPaddedExperts);
    notify<PIPE_V, PIPE_S>(kMetaVecDone);
    wait<PIPE_V, PIPE_S>(kMetaVecDone);
    asc_dcci_entire_ub();

    asc_dcci_entire_out();
    const uint32_t routes_per_aiv = aligned(ceil_div(num_token_topk, kNumAIVs), 8u);
    const uint32_t idx_begin = min(num_token_topk, aiv_idx * routes_per_aiv);
    const uint32_t idx_end = min(num_token_topk, idx_begin + routes_per_aiv);

    for (uint32_t idx = idx_begin; idx < idx_end; ++ idx) {
        const auto expert_idx = static_cast<uint64_t>(topk_idx[idx]);
        if (expert_idx < kNumExperts)
            ++ ub_expert_count.ptr()[expert_idx];
    }

    asc_dcci_entire_ub();
    notify<PIPE_S, PIPE_MTE3>(kMetaStoreReady);
    wait<PIPE_S, PIPE_MTE3>(kMetaStoreReady);
    copy_ub_to_gm(worker_expert_count + static_cast<uint64_t>(aiv_idx) * kPaddedExperts, ub_expert_count.ptr(), 1,
                  kPaddedExperts, kPaddedExperts * sizeof(uint32_t));
    notify<PIPE_MTE3, PIPE_S>(kMetaStoreDone);
    wait<PIPE_MTE3, PIPE_S>(kMetaStoreDone);
    all_aiv_barrier();

    // Accumulate expert columns across preceding AIVs
    asc_duplicate(ub_prefix.ptr(), int32_t{0}, kPaddedExperts);
    asc_sync_pipe(PIPE_V);
    for (uint32_t prev_base = 0; prev_base < aiv_idx; prev_base += kPrefixChunkAIVs) {
        const uint32_t chunk_aivs = min(kPrefixChunkAIVs, aiv_idx - prev_base);
        copy_gm_to_ub(ub_all_counts.template ptr<uint32_t>(),
                      worker_expert_count + static_cast<uint64_t>(prev_base) * kPaddedExperts, chunk_aivs, kPaddedExperts,
                      kPaddedExperts * sizeof(uint32_t));
        notify<PIPE_MTE2, PIPE_V>(kMetaCountsReady);
        wait<PIPE_MTE2, PIPE_V>(kMetaCountsReady);
        for (uint32_t c = 0; c < chunk_aivs; ++ c) {
            asc_add(ub_prefix.ptr(), ub_prefix.ptr(), ub_all_counts.ptr() + static_cast<uint64_t>(c) * kPaddedExperts,
                    kPaddedExperts);
            asc_sync_pipe(PIPE_V);
        }
        if (prev_base + kPrefixChunkAIVs < aiv_idx) {
            notify<PIPE_V, PIPE_MTE2>(kMetaCountsFree);
            wait<PIPE_V, PIPE_MTE2>(kMetaCountsFree);
        }
    }
    if (aiv_idx == kNumAIVs - 1) {
        asc_add(ub_expert_count.template ptr<int32_t>(), ub_expert_count.template ptr<int32_t>(), ub_prefix.ptr(),
                kPaddedExperts);
        notify<PIPE_V, PIPE_MTE3>(kMetaCountsStored);
        wait<PIPE_V, PIPE_MTE3>(kMetaCountsStored);
        copy_ub_to_gm(total_expert_count, ub_expert_count.ptr(), 1, kNumExperts, kNumExperts * sizeof(uint32_t));
        notify<PIPE_MTE3, PIPE_S>(kMetaStoreDone);
        wait<PIPE_MTE3, PIPE_S>(kMetaStoreDone);
    }
    asc_copy_ub2ub(ub_expert_count.ptr(), ub_prefix.ptr(), 1, kPaddedExperts / 8, 0, 0);
    asc_duplicate(ub_bucket_len.template ptr<uint32_t>(), uint32_t{0}, aligned(kNumExperts, kUBAlignBytes) / 4);
    notify<PIPE_V, PIPE_S>(kMetaVecDone);
    wait<PIPE_V, PIPE_S>(kMetaVecDone);
    asc_dcci_entire_ub();

    // Coalesce 8 route indices (32B) per expert in UB before issuing MTE3 bursts
    uint64_t batch_gm_offsets[kNumStageRingSlots];
    uint32_t batch_elems[kNumStageRingSlots];
    uint32_t ring_pos = 0;

    const auto flush_stage_ring = [&]() __aicore__ {
        if (ring_pos == 0)
            return;
        asc_dcci_entire_ub();
        notify<PIPE_S, PIPE_MTE3>(kMetaStoreReady);
        wait<PIPE_S, PIPE_MTE3>(kMetaStoreReady);
        for (uint32_t r = 0; r < ring_pos; ++ r)
            copy_ub_to_gm(staged_token_topk_idx + batch_gm_offsets[r], ub_stage_ring.ptr() + r * kBucketWidth, 1,
                          batch_elems[r], batch_elems[r] * sizeof(uint32_t));
        notify<PIPE_MTE3, PIPE_S>(kMetaStoreDone);
        wait<PIPE_MTE3, PIPE_S>(kMetaStoreDone);
        ring_pos = 0;
    };

    const auto push_bucket = [&](uint32_t e, uint32_t len) __aicore__ {
        for (uint32_t k = 0; k < len; ++ k)
            ub_stage_ring.ptr()[ring_pos * kBucketWidth + k] = ub_buckets.ptr()[e * kBucketWidth + k];
        batch_gm_offsets[ring_pos] = static_cast<uint64_t>(e) * workspace.num_src_slots_per_expert + ub_expert_count.ptr()[e];
        batch_elems[ring_pos] = len;
        ub_expert_count.ptr()[e] += len;
        if (++ ring_pos == kNumStageRingSlots)
            flush_stage_ring();
    };

    for (uint32_t idx = idx_begin; idx < idx_end; ++ idx) {
        const auto expert_idx = static_cast<uint64_t>(topk_idx[idx]);
        if (expert_idx < kNumExperts) {
            const uint32_t e = static_cast<uint32_t>(expert_idx);
            const uint32_t len = ub_bucket_len.ptr()[e];
            ub_buckets.ptr()[e * kBucketWidth + len] = idx;
            if (len + 1 == kBucketWidth) {
                ub_bucket_len.ptr()[e] = 0;
                push_bucket(e, kBucketWidth);
            } else {
                ub_bucket_len.ptr()[e] = static_cast<uint8_t>(len + 1);
            }
        }
    }
    for (uint32_t e = 0; e < kNumExperts; ++ e) {
        if (ub_bucket_len.ptr()[e] > 0)
            push_bucket(e, ub_bucket_len.ptr()[e]);
    }
    flush_stage_ring();
    // Peers may still be reducing a previous call that shared this SymmBuffer
    rank_barrier<workspace, 0>(buffer, sym_buffer, aiv_idx);

    // Ship packed (weight_bits << 32 | token_topk_idx) to destination ranks in 8 KiB bursts
    asc_dcci_entire_out();
    for (uint32_t e = aiv_idx; e < kNumExperts; e += kNumAIVs) {
        const uint32_t count = total_expert_count[e];
        if (count == 0)
            continue;
        const uint32_t dst_rank_idx = e / kNumExpertsPerRank;
        const uint32_t local_expert_idx = e % kNumExpertsPerRank;
        const auto remote_buf = sym_buffer.map(buffer, dst_rank_idx);
        const auto remote_metadata = workspace.metadata.src_token_metadata.get_ptr(
            remote_buf, workspace.get_src_metadata_idx(local_expert_idx, rank_idx, 0));
        const auto staged_indices = workspace.metadata.staged_token_topk_idx.get_ptr(
            buffer, static_cast<uint64_t>(e) * workspace.num_src_slots_per_expert);

        for (uint32_t base_slot = 0; base_slot < count; base_slot += kShipBatch) {
            const uint32_t n_batch = min(kShipBatch, count - base_slot);
            copy_gm_to_ub(ub_idx_batch.ptr(), staged_indices + base_slot, 1, n_batch, n_batch * sizeof(uint32_t));
            notify<PIPE_MTE2, PIPE_S>(kMetaLoadDone);
            wait<PIPE_MTE2, PIPE_S>(kMetaLoadDone);
            asc_dcci_entire_ub();

            for (uint32_t i = 0; i < n_batch; ++ i) {
                const uint32_t token_topk_idx = ub_idx_batch.ptr()[i];
                ub_ship_out.ptr()[i] = (static_cast<uint64_t>(topk_weights[token_topk_idx]) << 32) | token_topk_idx;
            }
            asc_dcci_entire_ub();
            notify<PIPE_S, PIPE_MTE3>(kMetaStoreReady);
            wait<PIPE_S, PIPE_MTE3>(kMetaStoreReady);
            copy_ub_to_gm(remote_metadata + base_slot, ub_ship_out.ptr(), 1, n_batch, n_batch * sizeof(uint64_t));
            notify<PIPE_MTE3, PIPE_S>(kMetaStoreDone);
            wait<PIPE_MTE3, PIPE_S>(kMetaStoreDone);
        }
    }

    // Each source rank writes one complete count row to each peer
    for (uint32_t peer = aiv_idx; peer < config.num_ranks; peer += kNumAIVs) {
        const auto count_row = workspace.metadata.expert_recv_count.get_ptr(
            sym_buffer.map(buffer, peer), workspace.get_expert_recv_idx(rank_idx, 0));
        copy_gm_to_ub(ub_idx_batch.ptr(), total_expert_count + peer * kNumExpertsPerRank, 1, kNumExpertsPerRank,
                      kNumExpertsPerRank * sizeof(uint32_t));
        notify<PIPE_MTE2, PIPE_MTE3>(kPeerCountsReady);
        wait<PIPE_MTE2, PIPE_MTE3>(kPeerCountsReady);
        copy_ub_to_gm(count_row, ub_idx_batch.ptr(), 1, kNumExpertsPerRank, kNumExpertsPerRank * sizeof(uint32_t));
        notify<PIPE_MTE3, PIPE_S>(kMetaStoreDone);
        wait<PIPE_MTE3, PIPE_S>(kMetaStoreDone);
    }
}

template <const auto& workspace>
__aicore__ inline uint32_t finish_dispatch_metadata(__gm__ uint8_t* buffer, uint32_t aiv_idx,
                                                    const layout::SymBuffer<>& sym_buffer,
                                                    __gm__ int32_t* cumulative_local_expert_recv_stats,
                                                    __ubuf__ int32_t* ub_atomic_slot) {
    constexpr auto& config = workspace.config;
    constexpr uint32_t kNumExperts = config.num_experts;
    constexpr uint32_t kNumExpertsPerRank = config.num_experts / config.num_ranks;
    constexpr PipeEvent<PIPE_MTE2, PIPE_S> kCountsLoaded{6};
    constexpr PipeEvent<PIPE_S, PIPE_MTE3> kSumsReady{6};
    constexpr PipeEvent<PIPE_MTE3, PIPE_S> kSumsStored{6};
    constexpr ub_ptr<uint32_t> ub_count_rows(1, aligned(kNumExperts, 8u), kUBScratchBaseAddr);
    constexpr ub_ptr<uint32_t> ub_sums(1, aligned(kNumExpertsPerRank, 8u), ub_count_rows.offset(1));
    const auto num_routed_m_blocks = workspace.metadata.num_routed_m_blocks.get_ptr(buffer);

    // The peer signals publish both the count rows and their route descriptors
    rank_barrier<workspace, 0>(buffer, sym_buffer, aiv_idx);
    if (aiv_idx == 0) {
        copy_gm_to_ub(ub_count_rows.ptr(), workspace.metadata.expert_recv_count.get_ptr(buffer), 1, kNumExperts,
                      kNumExperts * sizeof(uint32_t));
        notify<PIPE_MTE2, PIPE_S>(kCountsLoaded);
        wait<PIPE_MTE2, PIPE_S>(kCountsLoaded);
        asc_dcci_entire_ub();

        uint32_t num_m_blocks = 0;
        for (uint32_t e = 0; e < kNumExpertsPerRank; ++ e) {
            uint32_t count = 0;
            for (uint32_t peer = 0; peer < config.num_ranks; ++ peer)
                count += ub_count_rows.ptr()[peer * kNumExpertsPerRank + e];
            ub_sums.ptr()[e] = count;
            num_m_blocks += ceil_div(count, layout::BLOCK_M);
            if (cumulative_local_expert_recv_stats != nullptr and count != 0)
                atomic_add_gm(cumulative_local_expert_recv_stats + e, static_cast<int32_t>(count), ub_atomic_slot);
        }

        asc_dcci_entire_ub();
        notify<PIPE_S, PIPE_MTE3>(kSumsReady);
        wait<PIPE_S, PIPE_MTE3>(kSumsReady);
        copy_ub_to_gm(workspace.metadata.expert_recv_count_sum.get_ptr(buffer), ub_sums.ptr(), 1, kNumExpertsPerRank,
                      kNumExpertsPerRank * sizeof(uint32_t));
        notify<PIPE_MTE3, PIPE_S>(kSumsStored);
        wait<PIPE_MTE3, PIPE_S>(kSumsStored);
        store_gm(num_routed_m_blocks, num_m_blocks);
        asc_sync_data_barrier(DSB_DDR);
        store_gm(workspace.progress.metadata_ready.get_ptr(buffer), 1u);
    }
    all_aiv_barrier();
    return load_gm(num_routed_m_blocks);
}

} // namespace mega_moe::comm
