#pragma once

#include <mega_moe/ascend.hpp>
#include <mega_moe/comm/mega_moe.hpp>
#include <mega_moe/layout/mega_moe.hpp>
#include <mega_moe/scheduler/mega_moe.hpp>
#include <mega_moe/simd/mega_moe.hpp>
#include <mega_moe/utils/math.hpp>

#include <c_api/asc_simd.h>
#include <c_api/cache_ctrl/cache_ctrl.h>

namespace mega_moe {

using layout::BLOCK_M;
using layout::BLOCK_N;
using layout::kNumFixStages;

// Double-buffer L0A and L0B. L0C holds the accumulators for a full output tile.
constexpr uint32_t kNumL0Stages = 2;
constexpr uint32_t kNumL1AStages = 4;
constexpr uint32_t kNumL1BStages = 4;
constexpr uint32_t kNumDeqStages = 2;
static_assert(kNumL1AStages + kNumL1BStages <= kNumPipeEvents, "AIC MTE2<->MTE1 event overflow");

// W8A8 compute shape on Ascend 910C (dav-2201)
// BLOCK_M  BLOCK_N  BLOCK_K  MAD_M  MAD_N  MAD_K
//     128      256      256     64    128    256
struct MMAConfig {
    static constexpr uint32_t BLOCK_M = layout::BLOCK_M;
    static constexpr uint32_t BLOCK_N = layout::BLOCK_N;
    static constexpr uint32_t BLOCK_K = 256;
    static constexpr uint32_t MAD_M = 64;
    static constexpr uint32_t MAD_K = BLOCK_K;
    static constexpr uint32_t MAD_N = L0BSizeBytes / kNumL0Stages / MAD_K;
    static_assert(BLOCK_M % MAD_M == 0);
    static_assert(BLOCK_N % MAD_N == 0);
    static constexpr uint32_t kNumMadM = BLOCK_M / MAD_M;
    static constexpr uint32_t kNumMadN = BLOCK_N / MAD_N;
};

// AIC pipe events.
constexpr PipeEvent<PIPE_MTE2, PIPE_MTE1> kL1AFull{0}, kL1BFull{kNumL1AStages};
constexpr PipeEvent<PIPE_MTE1, PIPE_MTE2> kL1AEmpty{0}, kL1BEmpty{kNumL1AStages};
constexpr PipeEvent<PIPE_MTE1, PIPE_M> kL0BFull{0};
constexpr PipeEvent<PIPE_M, PIPE_MTE1> kL0AEmpty{0}, kL0BEmpty{2};
constexpr PipeEvent<PIPE_MTE2, PIPE_FIX> kDeqFull{0};
constexpr PipeEvent<PIPE_FIX, PIPE_MTE2> kDeqEmpty{0};

// AIV pipe events. IDs 6 and 7 are reserved for metadata and scalar DMA helpers.
constexpr PipeEvent<PIPE_MTE2, PIPE_V> kCompFull{0};
constexpr PipeEvent<PIPE_V, PIPE_MTE3> kCompOutFull{0};
constexpr PipeEvent<PIPE_MTE2, PIPE_S> kScalarLoadDone{1};
constexpr PipeEvent<PIPE_S, PIPE_MTE3> kScalarStoreReady{1};
constexpr PipeEvent<PIPE_MTE3, PIPE_S> kStoresDone{1};
constexpr PipeEvent<PIPE_V, PIPE_S> kVecDone{1};

constexpr uint32_t kNumCommAIVs = kNumAICores;
constexpr uint32_t kNumEpilogueStages = 2;
constexpr PipeEvent<PIPE_MTE2, PIPE_V> kEpiInputReady{2};
constexpr PipeEvent<PIPE_V, PIPE_MTE2> kEpiInputFree{2};
constexpr PipeEvent<PIPE_V, PIPE_MTE3> kEpiOutputReady{2};
constexpr PipeEvent<PIPE_MTE3, PIPE_V> kEpiOutputFree{2};

constexpr uint32_t kNumPushStages = 2;
constexpr PipeEvent<PIPE_MTE2, PIPE_V> kPushFull{2};
constexpr PipeEvent<PIPE_V, PIPE_MTE3> kPushOutFull{2};
constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> kPushEmpty{2};

constexpr uint32_t kNumPullStages = 2;
constexpr PipeEvent<PIPE_MTE2, PIPE_MTE3> kPullFull{4};
constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> kPullEmpty{4};
constexpr PipeEvent<PIPE_S, PIPE_MTE3> kPullMetaFull{4};
constexpr PipeEvent<PIPE_MTE3, PIPE_S> kPullMetaEmpty{4};

constexpr uint32_t kNumReduceStages = 2;
constexpr PipeEvent<PIPE_MTE2, PIPE_V> kReduceFull{0};
constexpr PipeEvent<PIPE_V, PIPE_MTE3> kReduceOutputFull{0};
constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> kReduceEmpty{0};

// Intra-group (1 AIC <-> 2 paired AIVs) FFTS mode-2 flags (0..12; ID 14 reserved for all_aiv_barrier)
constexpr BlockSyncEvent kFixFull{0};       // Flags 0..5: AIC PIPE_FIX -> AIV0+AIV1 PIPE_MTE2
constexpr BlockSyncEvent kFixEmpty{6};      // Flags 6..11: AIV0+AIV1 PIPE_MTE2 -> AIC PIPE_FIX
constexpr BlockSyncEvent kCombineDone{12};  // Flag 12: AIV0+AIV1 PIPE_MTE3 -> AIC PIPE_S on exit

// Combine routed BF16 partials and the optional shared FP16 row in FP32, then round to BF16
template <const auto& workspace>
__aicore__ inline void combine_reduce(__gm__ uint8_t* buffer, __gm__ bfloat16_t* output, uint32_t num_tokens,
                                      uint32_t aiv_idx, const layout::SymBuffer<>& sym_buffer) {
    constexpr auto& config = workspace.config;
    constexpr bool kHasSharedExperts = config.num_shared_experts > 0;
    constexpr uint32_t kMaxReduceInputs = config.num_topk + (kHasSharedExperts ? 1u : 0u);
    constexpr uint32_t kMaxReduceChunkC = kMaxReduceInputs <= 16 ? 2048u : 1024u;
    constexpr uint32_t kReduceChunkC = config.hidden <= kMaxReduceChunkC ? config.hidden : kMaxReduceChunkC;

    constexpr ub_ptr<bfloat16_t> ub_reduce_in(kMaxReduceInputs, aligned(kReduceChunkC, 128u),
                                              aligned(kUBScratchBaseAddr, 256u));
    constexpr ub_ptr<float> ub_reduce_sum(1, kReduceChunkC, aligned(ub_reduce_in.offset(kNumReduceStages), 256u));
    constexpr ub_ptr<float> ub_reduce_t0(1, kReduceChunkC, ub_reduce_sum.offset(1));
    constexpr ub_ptr<float> ub_reduce_t1(1, kReduceChunkC, ub_reduce_t0.offset(1));
    static_assert(ub_reduce_t1.offset(1) <= UBSizeBytes, "Combine Reduce UB overflow");

    comm::rank_barrier<workspace, 1>(buffer, sym_buffer, aiv_idx);
    if (num_tokens == 0)
        return;

    const auto combine_input = workspace.combine_input.get_ptr(buffer);
    const auto shared_l2_out = workspace.shared.l2_out.get_ptr(buffer);
    const auto shared_l2_sf = workspace.shared.l2_acts_sf.get_ptr(buffer);
    const auto topk_idx = workspace.input.topk_idx.get_ptr(buffer);
    asc_dcci_entire_out();
    notify<PIPE_MTE3, PIPE_MTE2, kNumReduceStages>(kReduceEmpty);

    uint32_t stage_idx = 0;
    uint32_t active_slots[config.num_topk];
    for (uint32_t token_idx = aiv_idx; token_idx < num_tokens; token_idx += kNumAIVs) {
        uint32_t num_routed = 0;
        for (uint32_t slot_idx = 0; slot_idx < config.num_topk; ++ slot_idx) {
            const auto expert_idx = static_cast<uint64_t>(topk_idx[static_cast<uint64_t>(token_idx) * config.num_topk + slot_idx]);
            if (expert_idx < config.num_experts)
                active_slots[num_routed ++] = slot_idx;
        }
        const float shared_scale = kHasSharedExperts ? (layout::kVdeqPostScale * load_gm(shared_l2_sf + token_idx)) : 0.0f;

        for (uint32_t channel_base = 0; channel_base < config.hidden; channel_base += kReduceChunkC) {
            const uint32_t num_channels = min(kReduceChunkC, config.hidden - channel_base);
            const auto ub_slot = ub_reduce_in[stage_idx];

            wait<PIPE_MTE3, PIPE_MTE2>(kReduceEmpty, stage_idx);
            if (num_routed == config.num_topk) {
                const auto src = combine_input + workspace.get_combine_m_idx(0, token_idx) * config.hidden + channel_base;
                copy_gm_to_ub(ub_slot.ptr(), src, config.num_topk, num_channels, config.hidden * sizeof(bfloat16_t));
            } else {
                for (uint32_t i = 0; i < num_routed; ++i) {
                    const auto src =
                        combine_input + workspace.get_combine_m_idx(active_slots[i], token_idx) * config.hidden + channel_base;
                    copy_gm_to_ub(ub_slot.ptr() + i * num_channels, src, 1, num_channels, num_channels * sizeof(bfloat16_t));
                }
            }
            if constexpr (kHasSharedExperts) {
                const auto shared_src = shared_l2_out + static_cast<uint64_t>(token_idx) * config.hidden + channel_base;
                copy_gm_to_ub(ub_slot.template ptr<half>() + num_routed * num_channels, shared_src, 1, num_channels,
                              num_channels * sizeof(half));
            }
            notify<PIPE_MTE2, PIPE_V>(kReduceFull, stage_idx);
            wait<PIPE_MTE2, PIPE_V>(kReduceFull, stage_idx);

            simd::vf_combine_reduce<kHasSharedExperts>(ub_slot.ptr(), num_routed, num_channels, shared_scale,
                                                       ub_reduce_sum.ptr(), ub_reduce_t0.ptr(), ub_reduce_t1.ptr());
            notify<PIPE_V, PIPE_MTE3>(kReduceOutputFull, stage_idx);
            wait<PIPE_V, PIPE_MTE3>(kReduceOutputFull, stage_idx);

            copy_ub_to_gm(output + static_cast<uint64_t>(token_idx) * config.hidden + channel_base, ub_slot.ptr(), 1,
                          num_channels, num_channels * sizeof(bfloat16_t));
            notify<PIPE_MTE3, PIPE_MTE2>(kReduceEmpty, stage_idx);
            stage_idx = (stage_idx + 1) % kNumReduceStages;
        }
    }
    wait<PIPE_MTE3, PIPE_MTE2, kNumReduceStages>(kReduceEmpty);
}

// Run shared and routed W8A8 GEMMs with Fixpipe VDEQF16 output.
template <const auto& workspace>
__aicore__ inline void aic_gemm_pipeline(__gm__ uint8_t* sym_buffer, uint32_t num_tokens, const layout::Weights& weights,
                                         uint32_t core_idx) {
    constexpr auto& config = workspace.config;
    constexpr uint32_t kNumLinear1NBlocks = config.num_l1_n_blocks;
    constexpr uint32_t kNumLinear2NBlocks = config.num_l2_n_blocks;
    constexpr uint32_t kNumSharedLinear1NBlocks = config.num_shared_l1_n_blocks;
    constexpr uint32_t kNumRingBlocks = workspace.get_num_ring_blocks();
    constexpr bool kHasSharedExperts = config.num_shared_experts > 0;

    constexpr l1_ptr<int8_t, Major::K> l1a(BLOCK_M, MMAConfig::BLOCK_K, 0);
    // Split the N halves in L1 so each L0B tile takes one copy.
    static_assert(MMAConfig::kNumMadN == 2);
    constexpr l1_ptr<int8_t, Major::K> l1b(MMAConfig::MAD_N, MMAConfig::BLOCK_K, l1a.offset(kNumL1AStages));
    constexpr l1_ptr<uint64_t, Major::MN> l1_deq(BLOCK_N, 1, l1b.offset(kNumL1BStages * MMAConfig::kNumMadN));
    static_assert(l1_deq.offset(kNumDeqStages) <= L1SizeBytes, "AIC L1 overflow");

    constexpr l0a_ptr<int8_t> l0a(BLOCK_M, MMAConfig::MAD_K);
    constexpr l0b_ptr<int8_t> l0b(MMAConfig::MAD_N, MMAConfig::MAD_K);
    constexpr l0c_ptr<int32_t> l0c(MMAConfig::MAD_M, MMAConfig::MAD_N);
    static_assert(l0a.offset(kNumL0Stages) <= L0ASizeBytes, "AIC L0A overflow");
    static_assert(l0b.offset(kNumL0Stages) <= L0BSizeBytes, "AIC L0B overflow");
    static_assert(l0c.offset(MMAConfig::kNumMadM * MMAConfig::kNumMadN) <= L0CSizeBytes, "AIC L0C overflow");

    const uint32_t num_shared_m_blocks = kHasSharedExperts ? ceil_div(num_tokens, BLOCK_M) : 0;
    const auto fixpipe_base = workspace.scratch.fixpipe_staging.get_ptr(sym_buffer) +
                              static_cast<uint64_t>(core_idx) * kNumFixStages * BLOCK_M * BLOCK_N;
    const auto num_issued_gemms_ptr = workspace.progress.num_issued_gemms.get_ptr(sym_buffer, core_idx);
    const auto metadata_ready_ptr = workspace.progress.metadata_ready.get_ptr(sym_buffer);
    const auto num_routed_m_blocks = workspace.metadata.num_routed_m_blocks.get_ptr(sym_buffer);

    // Initialize SRAM reuse credits.
    set_fpc(0);
    set_nd_para(1ULL);
    asc_set_mmad_direction_n();
    notify<PIPE_MTE1, PIPE_MTE2, kNumL1AStages>(kL1AEmpty);
    notify<PIPE_MTE1, PIPE_MTE2, kNumL1BStages>(kL1BEmpty);
    notify<PIPE_M, PIPE_MTE1, kNumL0Stages>(kL0AEmpty);
    notify<PIPE_M, PIPE_MTE1, kNumL0Stages>(kL0BEmpty);
    notify<PIPE_FIX, PIPE_MTE2, kNumDeqStages>(kDeqEmpty);

    sched::LinearTaskState schedule;
    sched::ExpertCursor<workspace> expert_cursors[2]{};
    uint32_t l1a_stage_idx = 0, l1b_stage_idx = 0;
    uint32_t l0a_stage_idx = 0, deq_stage_idx = 0;
    uint32_t num_issued_gemms = 0;
    uint32_t num_total_m_blocks = 0;
    bool metadata_ready = false;

    while (true) {
        sched::BlockPhase block_phase = sched::BlockPhase::kNone;
        const uint32_t task_idx =
            sched::take_linear_task<workspace>(num_tokens, num_total_m_blocks, schedule, core_idx, block_phase, metadata_ready);
        if (block_phase == sched::BlockPhase::kNone) {
            if (metadata_ready)
                break;
            comm::wait_until([&]() __aicore__ { return load_gm(metadata_ready_ptr) != 0; });
            num_total_m_blocks = load_gm(num_routed_m_blocks);
            asc_dcci_entire_out();
            metadata_ready = true;
            continue;
        }

        // Decode the GEMM task.
        const bool is_shared =
            block_phase == sched::BlockPhase::kSharedLinear1 or block_phase == sched::BlockPhase::kSharedLinear2;
        const bool is_linear1 = block_phase == sched::BlockPhase::kLinear1 or block_phase == sched::BlockPhase::kSharedLinear1;
        const uint32_t num_n_blocks =
            is_linear1 ? (is_shared ? kNumSharedLinear1NBlocks : kNumLinear1NBlocks) : kNumLinear2NBlocks;
        const uint32_t num_k =
            is_linear1 ? config.hidden : (is_shared ? config.shared_intermediate_hidden : config.intermediate_hidden);
        const uint32_t pool_block_idx = task_idx / num_n_blocks;
        const uint32_t n_block_idx = task_idx % num_n_blocks;
        const uint32_t layer_idx = is_linear1 ? 0 : 1;
        const uint32_t valid_m = is_shared ? min(num_tokens - pool_block_idx * BLOCK_M, BLOCK_M)
                                           : expert_cursors[layer_idx].advance_to(sym_buffer, pool_block_idx);
        const uint32_t aligned_valid_m = aligned(valid_m, FRAC_MN);

        const uint64_t weight_block_idx =
            is_shared ? n_block_idx
                      : static_cast<uint64_t>(expert_cursors[layer_idx].local_expert_idx) * num_n_blocks + n_block_idx;
        const auto& task_weights =
            is_linear1 ? (is_shared ? weights.shared_l1 : weights.l1) : (is_shared ? weights.shared_l2 : weights.l2);
        // A single M block does not reuse weights, so avoid allocating them in L2.
        const bool bypass_b_l2 = (is_shared ? num_tokens : expert_cursors[layer_idx].num_expert_tokens) <= BLOCK_M;
        // Read runtime cache metadata once per GEMM, outside the K/prefetch loop.
        const auto weight_base =
            apply_l2_hint(task_weights.data + weight_block_idx * BLOCK_N * num_k,
                          bypass_b_l2 ? asc_load_l2_cache_mode::NOTALLOC_KEEP : asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
        const auto deq_ptr = task_weights.deq_scale + weight_block_idx * BLOCK_N;

        const uint64_t input_m_idx =
            is_shared ? static_cast<uint64_t>(pool_block_idx) * BLOCK_M : layout::get_ring_m_idx<workspace>(pool_block_idx);
        const __gm__ int8_t* act_base = is_linear1
                                            ? (is_shared ? workspace.input.x.get_ptr(sym_buffer, input_m_idx * num_k)
                                                         : workspace.routed.l1_acts.get_ptr(sym_buffer, input_m_idx * num_k))
                                            : (is_shared ? workspace.shared.l2_acts.get_ptr(sym_buffer, input_m_idx * num_k)
                                                         : workspace.routed.l2_acts.get_ptr(sym_buffer, input_m_idx * num_k));

        const uint32_t fix_stage_idx = num_issued_gemms % kNumFixStages;
        __gm__ half* out_dst =
            is_linear1
                ? (fixpipe_base + static_cast<uint64_t>(fix_stage_idx) * BLOCK_M * BLOCK_N)
                : (is_shared ? workspace.shared.l2_out.get_ptr(sym_buffer, input_m_idx * config.hidden +
                                                                               static_cast<uint64_t>(n_block_idx) * BLOCK_N)
                             : workspace.routed.output.get_ptr(sym_buffer, input_m_idx * config.hidden +
                                                                               static_cast<uint64_t>(n_block_idx) * BLOCK_N));
        const uint32_t out_stride_elems = is_linear1 ? BLOCK_N : config.hidden;

        // Stage per-channel VDEQF16 scales into L1.
        wait<PIPE_FIX, PIPE_MTE2>(kDeqEmpty, deq_stage_idx);
        copy_gm_to_l1(l1_deq[deq_stage_idx], deq_ptr);
        notify<PIPE_MTE2, PIPE_FIX>(kDeqFull, deq_stage_idx);

        for (uint32_t k_idx = 0; k_idx < num_k; k_idx += MMAConfig::BLOCK_K) {
            const uint32_t valid_k = min(MMAConfig::BLOCK_K, num_k - k_idx);
            const bool first_k = k_idx == 0;
            const bool last_k = k_idx + MMAConfig::BLOCK_K >= num_k;
            const auto cur_l1a = l1a[l1a_stage_idx].as_mad_aligned(aligned_valid_m, valid_k);
            const uint32_t b_slot = l1b_stage_idx * MMAConfig::kNumMadN;
            const auto weight_tile = weight_base + static_cast<uint64_t>(MMAConfig::BLOCK_N) * k_idx;
            const auto load_b_half = [&](uint32_t n_half) __aicore__ {
                constexpr uint32_t kFracK = get_frac_k<int8_t>();
                constexpr uint32_t kStripeBytes = MMAConfig::MAD_N * kFracK;
                copy_gm_to_l1<true>(l1b[b_slot + n_half],
                                    gm_ptr<int8_t, Major::K>(MMAConfig::BLOCK_N,
                                                             reinterpret_cast<uintptr_t>(weight_tile + n_half * kStripeBytes)),
                                    MMAConfig::MAD_N, valid_k);
            };

            // Prefetch the first half before waiting on activations.
            wait<PIPE_MTE1, PIPE_MTE2>(kL1BEmpty, l1b_stage_idx);
            load_b_half(0);

            if (first_k and (not is_shared or not is_linear1))
                comm::wait_for_block<workspace>(sym_buffer, is_linear1 ? layout::kDispatched : layout::kL2ActsReady,
                                                (is_shared ? 0 : num_shared_m_blocks) + pool_block_idx,
                                                is_linear1 ? kNumCommAIVs
                                                           : (is_shared ? kNumSharedLinear1NBlocks : kNumLinear1NBlocks));

            // Load shared Linear1 activations from ND and the remaining activations from Fractal-NZ.
            wait<PIPE_MTE1, PIPE_MTE2>(kL1AEmpty, l1a_stage_idx);
            if (is_shared and is_linear1) {
                copy_gm_to_l1<false>(cur_l1a, gm_ptr<int8_t, Major::K>(num_k, reinterpret_cast<uintptr_t>(act_base + k_idx)),
                                     valid_m, valid_k);
            } else {
                copy_gm_to_l1<true>(cur_l1a,
                                    gm_ptr<int8_t, Major::K>(BLOCK_M, reinterpret_cast<uintptr_t>(
                                                                          act_base + static_cast<uint64_t>(BLOCK_M) * k_idx)),
                                    valid_m, valid_k);
            }
            notify<PIPE_MTE2, PIPE_MTE1>(kL1AFull, l1a_stage_idx);
            load_b_half(1);
            notify<PIPE_MTE2, PIPE_MTE1>(kL1BFull, l1b_stage_idx);

            // Keep both M slices of A in L0 and reuse them across N.
            wait<PIPE_MTE2, PIPE_MTE1>(kL1AFull, l1a_stage_idx);
            wait<PIPE_M, PIPE_MTE1>(kL0AEmpty, l0a_stage_idx);
            const auto l0a_tile = l0a[l0a_stage_idx];
            for (uint32_t m = 0; m < aligned_valid_m; m += MMAConfig::MAD_M) {
                const uint32_t rows = min(MMAConfig::MAD_M, aligned_valid_m - m);
                const auto l0a_mad = l0a_tile.offset_bytes(m * MMAConfig::MAD_K).as_mad_aligned(rows, MMAConfig::MAD_K);
                copy_l1_to_l0a(l0a_mad, cur_l1a, m, 0);
            }
            notify<PIPE_MTE1, PIPE_MTE2>(kL1AEmpty, l1a_stage_idx);
            l1a_stage_idx = (l1a_stage_idx + 1) % kNumL1AStages;

            for (uint32_t n = 0; n < MMAConfig::kNumMadN; ++n) {
                const uint32_t n_offset = n * MMAConfig::MAD_N;
                const bool last_n = n + 1 == MMAConfig::kNumMadN;
                wait<PIPE_M, PIPE_MTE1>(kL0BEmpty, n);
                if (last_n)
                    wait<PIPE_MTE2, PIPE_MTE1>(kL1BFull, l1b_stage_idx);
                copy_l1_to_l0b(l0b[n], l1b[b_slot + n], 0, 0);
                notify<PIPE_MTE1, PIPE_M>(kL0BFull, n);
                if (last_n)
                    notify<PIPE_MTE1, PIPE_MTE2>(kL1BEmpty, l1b_stage_idx);

                // One L0B load feeds every M slice for this K and N.
                wait<PIPE_MTE1, PIPE_M>(kL0BFull, n);
                for (uint32_t m = 0; m < aligned_valid_m; m += MMAConfig::MAD_M) {
                    const uint32_t rows = min(MMAConfig::MAD_M, aligned_valid_m - m);
                    const auto l0a_mad = l0a_tile.offset_bytes(m * MMAConfig::MAD_K).as_mad_aligned(rows, MMAConfig::MAD_K);
                    const auto l0c_mad = l0c[n * MMAConfig::kNumMadM + m / MMAConfig::MAD_M];
                    mad(l0c_mad, l0a_mad, l0b[n], rows, MMAConfig::MAD_N, MMAConfig::MAD_K,
                        last_k ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP, first_k);
                }
                notify<PIPE_M, PIPE_MTE1>(kL0BEmpty, n);
                if (last_n)
                    notify<PIPE_M, PIPE_MTE1>(kL0AEmpty, l0a_stage_idx);
                if (not last_k)
                    continue;

                if (n == 0) {
                    // Reuse routed Linear2 output rows after Combine Push completes.
                    if (block_phase == sched::BlockPhase::kLinear2 and pool_block_idx >= kNumRingBlocks)
                        comm::wait_for_block<workspace>(sym_buffer, layout::kCombineSent,
                                                        num_shared_m_blocks + pool_block_idx - kNumRingBlocks, kNumCommAIVs);
                    wait<PIPE_MTE2, PIPE_FIX>(kDeqFull, deq_stage_idx);
                    wait_block_sync<PIPE_FIX>(kFixEmpty, fix_stage_idx);
                }
                load_l1_to_fbuf(l1_deq[deq_stage_idx].offset_bytes(n_offset * sizeof(uint64_t)).template ptr<uint64_t>(),
                                MMAConfig::MAD_N);
                // Drain padded rows as well so UnitFlag releases all L0C fractals.
                for (uint32_t m = 0; m < aligned_valid_m; m += MMAConfig::MAD_M) {
                    const uint32_t rows = min(MMAConfig::MAD_M, aligned_valid_m - m);
                    const auto l0c_mad =
                        l0c[n * MMAConfig::kNumMadM + m / MMAConfig::MAD_M].as_mad_aligned(rows, MMAConfig::MAD_N);
                    copy_l0c_to_gm(out_dst + m * out_stride_elems + n_offset, l0c_mad, rows, MMAConfig::MAD_N,
                                   out_stride_elems);
                }
                if (last_n) {
                    notify<PIPE_FIX, PIPE_MTE2>(kDeqEmpty, deq_stage_idx);
                    notify_block_sync<PIPE_FIX>(kFixFull, fix_stage_idx);
                    deq_stage_idx = (deq_stage_idx + 1) % kNumDeqStages;
                }
            }
            l0a_stage_idx = (l0a_stage_idx + 1) % kNumL0Stages;
            l1b_stage_idx = (l1b_stage_idx + 1) % kNumL1BStages;
        }

        store_gm(num_issued_gemms_ptr, ++num_issued_gemms);
    }

    wait<PIPE_FIX, PIPE_MTE2, kNumDeqStages>(kDeqEmpty);
    wait<PIPE_M, PIPE_MTE1, kNumL0Stages>(kL0AEmpty);
    wait<PIPE_M, PIPE_MTE1, kNumL0Stages>(kL0BEmpty);
    wait<PIPE_MTE1, PIPE_MTE2, kNumL1AStages>(kL1AEmpty);
    wait<PIPE_MTE1, PIPE_MTE2, kNumL1BStages>(kL1BEmpty);
    wait_block_sync<PIPE_FIX, kNumFixStages>(kFixEmpty);
    asc_sync_data_barrier(DSB_DDR);
}

constexpr ub_ptr<int32_t> kProgressDelta(1, 8, kUBScratchBaseAddr);

__aicore__ __forceinline__ void init_aiv_progress() {
    *kProgressDelta.ptr() = 1;
    dcci(kProgressDelta.ptr<void>(), cache_line_t::SINGLE_CACHE_LINE);
    notify<PIPE_S, PIPE_MTE3>(kScalarStoreReady);
    wait<PIPE_S, PIPE_MTE3>(kScalarStoreReady);
    asc_dcci_entire_out();
}

template <const auto& workspace>
__aicore__ __forceinline__ void publish_block_progress(__gm__ uint8_t* meta_buffer, layout::ProgressStage stage,
                                                       uint32_t slot_idx, bool wait_stores = true) {
    if (wait_stores) {
        notify<PIPE_MTE3, PIPE_S>(kStoresDone);
        wait<PIPE_MTE3, PIPE_S>(kStoresDone);
    }
    atomic_inc_gm(workspace.progress.blocks.get_ptr(meta_buffer, workspace.get_progress_idx(stage, slot_idx)),
                  kProgressDelta.ptr());
}

// AIV0 owns the whole Linear1 tile and publishes the quantized input to Linear2
template <const auto& workspace>
__aicore__ inline void aiv_epilogue(__gm__ uint8_t* buffer, uint32_t num_tokens, uint32_t num_total_m_blocks,
                                    float activation_clamp, uint32_t core_idx) {
    constexpr auto& config = workspace.config;
    constexpr uint32_t kNumLinear1NBlocks = config.num_l1_n_blocks;
    constexpr uint32_t kNumLinear2NBlocks = config.num_l2_n_blocks;
    constexpr uint32_t kNumSharedLinear1NBlocks = config.num_shared_l1_n_blocks;
    constexpr uint32_t kNumRingBlocks = workspace.get_num_ring_blocks();
    constexpr bool kHasSharedExperts = config.num_shared_experts > 0;
    constexpr uint32_t kSubtileRows = 16;
    constexpr uint32_t kQuantRows = 32;
    constexpr uint32_t kQuantCols = BLOCK_N / 2;
    constexpr uint32_t kQuantC0 = get_frac_k<int8_t>();

    constexpr ub_ptr<float> ub_epi_scale(1, kSubtileRows, aligned(kProgressDelta.offset(1), kUBAlignBytes));
    constexpr ub_ptr<float> ub_epi_amax(1, BLOCK_M, ub_epi_scale.offset(kNumEpilogueStages));
    constexpr ub_ptr<float> ub_epi_brcb(kSubtileRows, 8, ub_epi_amax.offset(1));
    constexpr uintptr_t kWorkScratchAddr = aligned(ub_epi_brcb.offset(1), 256u);

    // SwiGLU and quantization share transient UB and double-buffer events.
    constexpr ub_ptr<half> ub_epi_f16(kSubtileRows, BLOCK_N, kWorkScratchAddr);
    constexpr ub_ptr<float> ub_epi_f0(kSubtileRows, BLOCK_N, ub_epi_f16.offset(kNumEpilogueStages));
    constexpr ub_ptr<float> ub_epi_f1(kSubtileRows, BLOCK_N, ub_epi_f0.offset(1));
    constexpr ub_ptr<bfloat16_t> ub_epi_out(kSubtileRows, BLOCK_N / 2, ub_epi_f1.offset(1));

    constexpr ub_ptr<float> ub_quant_scale(1, BLOCK_M, kWorkScratchAddr);
    constexpr ub_ptr<float> ub_quant_brcb(BLOCK_M, 8, ub_quant_scale.offset(1));
    constexpr ub_ptr<bfloat16_t> ub_quant_bf16(kQuantRows, kQuantCols, ub_quant_brcb.offset(1));
    constexpr ub_ptr<float> ub_quant_fp32(kQuantRows, kQuantCols, ub_quant_bf16.offset(kNumEpilogueStages));
    constexpr ub_ptr<half> ub_quant_f16(kQuantRows, kQuantCols, ub_quant_fp32.offset(1));
    constexpr ub_ptr<int8_t> ub_quant_nz(kQuantRows, kQuantCols, ub_quant_f16.offset(1));

    constexpr uintptr_t kSwiGLUEnd = ub_epi_out.offset(kNumEpilogueStages);
    constexpr uintptr_t kQuantEnd = ub_quant_nz.offset(kNumEpilogueStages);
    constexpr uintptr_t kScratchEndAddr = kSwiGLUEnd > kQuantEnd ? kSwiGLUEnd : kQuantEnd;
    // Keep BF16 activations resident in the remaining UB.
    constexpr ub_ptr<bfloat16_t> ub_resident(BLOCK_M, BLOCK_N / 2, aligned(kScratchEndAddr, 256u));
    static_assert(ub_resident.addr <= UBSizeBytes, "AIV transient scratch overflow");
    constexpr uint32_t kResidentSlots = (UBSizeBytes - ub_resident.addr) / ub_resident.size_per_stage();
    static_assert(kResidentSlots >= 4, "Insufficient resident BF16 tile slots");
    uint32_t resident_keys[kResidentSlots];
    for (uint32_t i = 0; i < kResidentSlots; ++i)
        resident_keys[i] = ~uint32_t{0};

    const uint32_t num_shared_m_blocks = kHasSharedExperts ? ceil_div(num_tokens, BLOCK_M) : 0;

    init_aiv_progress();
    notify<PIPE_V, PIPE_MTE2, kNumEpilogueStages>(kEpiInputFree);
    notify<PIPE_MTE3, PIPE_V, kNumEpilogueStages>(kEpiOutputFree);

    const auto fixpipe_base = workspace.scratch.fixpipe_staging.get_ptr(buffer) +
                              static_cast<uint64_t>(core_idx) * kNumFixStages * BLOCK_M * BLOCK_N;
    const auto num_issued_gemms_ptr = workspace.progress.num_issued_gemms.get_ptr(buffer, core_idx);

    const auto row_max_ptr = [&](uint32_t slot_idx) __aicore__ {
        return workspace.progress.row_max.get_ptr(buffer, static_cast<uint64_t>(slot_idx) * BLOCK_M);
    };
    const auto tile_key = [&](bool is_shared, uint32_t pool_block_idx, uint32_t n_block_idx) __aicore__ {
        return is_shared ? pool_block_idx * kNumSharedLinear1NBlocks + n_block_idx
                         : num_shared_m_blocks * kNumSharedLinear1NBlocks + pool_block_idx * kNumLinear1NBlocks + n_block_idx;
    };

    // Track Linear1 SwiGLU and Linear2 Fixpipe completion.
    struct EpilogueState {
        sched::LinearTaskState schedule;
        sched::ExpertCursor<workspace> l1_expert;
        uint32_t task_idx = ~uint32_t{0};
        sched::BlockPhase phase = sched::BlockPhase::kNone;
        uint32_t num_completed_gemms = 0;
        bool done = false;
    } epilogue;

    // Replay the epilogue schedule to find resident and spilled tiles.
    sched::LinearTaskState quant_schedule;
    sched::ExpertCursor<workspace> quant_expert;
    sched::BlockPhase quant_phase = sched::BlockPhase::kNone;
    uint32_t quant_task_idx = 0, quant_completed_tasks = 0;

    const auto advance_l2_quant = [&]() __aicore__ {
        if (quant_completed_tasks == epilogue.num_completed_gemms)
            return;
        if (quant_phase == sched::BlockPhase::kNone)
            quant_task_idx =
                sched::take_linear_task<workspace>(num_tokens, num_total_m_blocks, quant_schedule, core_idx, quant_phase);
        const bool is_shared = quant_phase == sched::BlockPhase::kSharedLinear1;
        if (quant_phase != sched::BlockPhase::kLinear1 and not is_shared) {
            ++quant_completed_tasks;
            quant_phase = sched::BlockPhase::kNone;
            return;
        }
        const uint32_t num_n_blocks = is_shared ? kNumSharedLinear1NBlocks : kNumLinear1NBlocks;
        const uint32_t pool_block_idx = quant_task_idx / num_n_blocks, n_block_idx = quant_task_idx % num_n_blocks;
        const uint32_t slot_idx = (is_shared ? 0 : num_shared_m_blocks) + pool_block_idx;

        // Every N tile must contribute to the row max before quantization
        if (not comm::is_block_ready<workspace>(buffer, layout::kLinear1SwigluDone, slot_idx, num_n_blocks))
            return;
        if (not is_shared and pool_block_idx >= kNumRingBlocks and
            not comm::is_block_ready<workspace>(buffer, layout::kLinear2Ready,
                                                num_shared_m_blocks + pool_block_idx - kNumRingBlocks, kNumLinear2NBlocks))
            return;

        const uint32_t num_rows = is_shared ? min(num_tokens - pool_block_idx * BLOCK_M, BLOCK_M)
                                            : quant_expert.advance_to(buffer, pool_block_idx);
        const uint32_t width = is_shared ? config.shared_intermediate_hidden : config.intermediate_hidden;
        const uint64_t m_begin =
            is_shared ? static_cast<uint64_t>(pool_block_idx) * BLOCK_M : layout::get_ring_m_idx<workspace>(pool_block_idx);
        const uint32_t key = tile_key(is_shared, pool_block_idx, n_block_idx);
        uint32_t cache_slot = kResidentSlots;
        for (uint32_t i = 0; i < kResidentSlots; ++ i)
            if (resident_keys[i] == key)
                cache_slot = i;

        const auto retained = cache_slot < kResidentSlots ? ub_resident[cache_slot].ptr() : nullptr;
        const auto spill_base = (is_shared ? workspace.shared.swiglu_staging : workspace.routed.swiglu_staging)
                                    .get_ptr(buffer, m_begin * width + n_block_idx * kQuantCols);
        const auto dst_base = (is_shared ? workspace.shared.l2_acts : workspace.routed.l2_acts)
                                  .get_ptr(buffer, m_begin * width + n_block_idx * BLOCK_M * kQuantCols);
        const auto load_subtile = [&](uint32_t row, uint32_t stage_idx) __aicore__ {
            wait<PIPE_V, PIPE_MTE2>(kEpiInputFree, stage_idx);
            copy_gm_to_ub(ub_quant_bf16[stage_idx].ptr(), spill_base + static_cast<uint64_t>(row) * width,
                          min(kQuantRows, num_rows - row), kQuantCols, width * sizeof(bfloat16_t));
            notify<PIPE_MTE2, PIPE_V>(kEpiInputReady, stage_idx);
        };

        if (num_rows > 0) {
            const uint32_t scale_rows = aligned(num_rows, 8u);
            const bool write_scale = n_block_idx == 0;
            copy_gm_to_ub(ub_epi_amax.ptr(), row_max_ptr(slot_idx), 1, scale_rows, scale_rows * sizeof(float));
            notify<PIPE_MTE2, PIPE_V>(kCompFull);
            if (not retained)
                load_subtile(0, 0);
            wait<PIPE_MTE2, PIPE_V>(kCompFull);
            simd::vf_quant_scales(ub_quant_brcb.ptr(), ub_quant_scale.ptr(), ub_epi_amax.ptr(), ub_quant_fp32.ptr(), scale_rows,
                                  write_scale);
            if (write_scale) {
                notify<PIPE_V, PIPE_MTE3>(kCompOutFull);
                wait<PIPE_V, PIPE_MTE3>(kCompOutFull);
                const auto sf = (is_shared ? workspace.shared.l2_acts_sf : workspace.routed.l2_acts_sf)
                                    .get_ptr(buffer, static_cast<uint64_t>(pool_block_idx) * BLOCK_M);
                copy_ub_to_gm(sf, ub_quant_scale.ptr(), 1, scale_rows, scale_rows * sizeof(float));
            }
        }

        for (uint32_t row = 0; row < num_rows; row += kQuantRows) {
            const uint32_t stage_idx = row / kQuantRows % kNumEpilogueStages;
            if (not retained and row + kQuantRows < num_rows)
                load_subtile(row + kQuantRows, (stage_idx + 1) % kNumEpilogueStages);
            const uint32_t slice_rows = min(kQuantRows, num_rows - row);
            const auto src = retained ? retained + row * kQuantCols : ub_quant_bf16[stage_idx].ptr();
            if (not retained)
                wait<PIPE_MTE2, PIPE_V>(kEpiInputReady, stage_idx);

            // The cast is the last read from the staged BF16 input.
            asc_bfloat162float(ub_quant_fp32.ptr(), src, slice_rows * kQuantCols);
            if (not retained)
                notify<PIPE_V, PIPE_MTE2>(kEpiInputFree, stage_idx);
            asc_sync_pipe(PIPE_V);
            const auto quant_nd = ub_quant_fp32.ptr<int8_t>();
            simd::vf_quant_int8(quant_nd, ub_quant_fp32.ptr(), ub_quant_brcb.ptr() + row * 8, slice_rows, ub_quant_f16.ptr());

            // Only packing needs the NZ buffer from the previous store.
            const auto dst_nz = ub_quant_nz[stage_idx].ptr();
            wait<PIPE_MTE3, PIPE_V>(kEpiOutputFree, stage_idx);
            simd::vf_pack_int8_nz(dst_nz, quant_nd, slice_rows);
            notify<PIPE_V, PIPE_MTE3>(kEpiOutputReady, stage_idx);
            wait<PIPE_V, PIPE_MTE3>(kEpiOutputReady, stage_idx);
            copy_ub_to_gm(dst_base + row * kQuantC0, dst_nz, kQuantCols / kQuantC0, slice_rows * kQuantC0,
                          (BLOCK_M * kQuantC0) * sizeof(int8_t));
            notify<PIPE_MTE3, PIPE_V>(kEpiOutputFree, stage_idx);
        }
        publish_block_progress<workspace>(buffer, layout::kL2ActsReady, slot_idx, num_rows > 0);
        if (retained)
            resident_keys[cache_slot] = ~uint32_t{0};
        ++quant_completed_tasks;
        quant_phase = sched::BlockPhase::kNone;
    };

    const auto advance_epilogue = [&]() __aicore__ {
        if (epilogue.done)
            return;
        if (epilogue.phase == sched::BlockPhase::kNone) {
            epilogue.task_idx =
                sched::take_linear_task<workspace>(num_tokens, num_total_m_blocks, epilogue.schedule, core_idx, epilogue.phase);
            if (epilogue.phase == sched::BlockPhase::kNone) {
                epilogue.done = true;
                return;
            }
        }
        if (load_gm(num_issued_gemms_ptr) <= epilogue.num_completed_gemms)
            return;

        const bool is_shared =
            epilogue.phase == sched::BlockPhase::kSharedLinear1 or epilogue.phase == sched::BlockPhase::kSharedLinear2;
        const bool is_linear1 =
            epilogue.phase == sched::BlockPhase::kLinear1 or epilogue.phase == sched::BlockPhase::kSharedLinear1;
        const uint32_t num_n_blocks =
            is_linear1 ? (is_shared ? kNumSharedLinear1NBlocks : kNumLinear1NBlocks) : kNumLinear2NBlocks;
        const uint32_t pool_block_idx = epilogue.task_idx / num_n_blocks;
        const uint32_t n_block_idx = epilogue.task_idx % num_n_blocks;
        const uint32_t fix_stage_idx = epilogue.num_completed_gemms % kNumFixStages;
        const uint32_t slot_idx = (is_shared ? 0 : num_shared_m_blocks) + pool_block_idx;

        if (not is_linear1) {
            wait_block_sync<PIPE_MTE2>(kFixFull, fix_stage_idx);
            notify_block_sync<PIPE_MTE2>(kFixEmpty, fix_stage_idx);
            notify<PIPE_MTE2, PIPE_S>(kScalarLoadDone);
            wait<PIPE_MTE2, PIPE_S>(kScalarLoadDone);
            publish_block_progress<workspace>(buffer, layout::kLinear2Ready, slot_idx, false);
            ++epilogue.num_completed_gemms;
            epilogue.phase = sched::BlockPhase::kNone;
            return;
        }

        if (not is_shared and pool_block_idx >= kNumRingBlocks and
            not comm::is_block_ready<workspace>(buffer, layout::kL2ActsReady,
                                                num_shared_m_blocks + pool_block_idx - kNumRingBlocks, kNumLinear1NBlocks))
            return;

        const uint32_t valid_m = is_shared ? min(num_tokens - pool_block_idx * BLOCK_M, BLOCK_M)
                                           : epilogue.l1_expert.advance_to(buffer, pool_block_idx);
        const __gm__ half* fix_src = fixpipe_base + static_cast<uint64_t>(fix_stage_idx) * BLOCK_M * BLOCK_N;

        wait_block_sync<PIPE_MTE2>(kFixFull, fix_stage_idx);

        // Use the first free UB slot. The sentinel selects GM staging when the cache is full
        uint32_t cache_slot = kResidentSlots;
        for (uint32_t i = 0; i < kResidentSlots; ++ i)
            if (resident_keys[i] == ~uint32_t{0} and cache_slot == kResidentSlots)
                cache_slot = i;
        if (valid_m > 0 and cache_slot < kResidentSlots)
            resident_keys[cache_slot] = tile_key(is_shared, pool_block_idx, n_block_idx);

        const uint32_t width = is_shared ? config.shared_intermediate_hidden : config.intermediate_hidden;
        const uint64_t m_begin =
            is_shared ? static_cast<uint64_t>(pool_block_idx) * BLOCK_M : layout::get_ring_m_idx<workspace>(pool_block_idx);
        const auto scale_base =
            (is_shared ? workspace.input.x_sf : workspace.routed.l1_acts_sf).get_ptr(buffer, m_begin);
        const auto spill_base = (is_shared ? workspace.shared.swiglu_staging : workspace.routed.swiglu_staging)
                                    .get_ptr(buffer, m_begin * width + n_block_idx * (BLOCK_N / 2));
        const auto load_subtile = [&](uint32_t row, uint32_t stage_idx) __aicore__ {
            wait<PIPE_V, PIPE_MTE2>(kEpiInputFree, stage_idx);
            copy_gm_to_ub(ub_epi_scale[stage_idx].ptr(), scale_base + row, 1, kSubtileRows, kSubtileRows * sizeof(float));
            copy_gm_to_ub(ub_epi_f16[stage_idx].ptr(), fix_src + row * BLOCK_N, min(kSubtileRows, valid_m - row), BLOCK_N,
                          BLOCK_N * sizeof(half));
            notify<PIPE_MTE2, PIPE_V>(kEpiInputReady, stage_idx);
        };

        if (valid_m > 0)
            load_subtile(0, 0);
        for (uint32_t row = 0, stage_idx = 0; row < valid_m; row += kSubtileRows) {
            const uint32_t next_stage = (stage_idx + 1) % kNumEpilogueStages;
            if (row + kSubtileRows < valid_m)
                load_subtile(row + kSubtileRows, next_stage);
            const uint32_t slice_rows = min(kSubtileRows, valid_m - row);
            const auto maxima = ub_epi_amax.ptr() + row;
            const auto scale = ub_epi_scale[stage_idx].ptr();
            const auto retained = cache_slot < kResidentSlots ? ub_resident[cache_slot].ptr() + row * (BLOCK_N / 2) : nullptr;
            const auto output = retained ? retained : ub_epi_out[stage_idx].ptr();

            wait<PIPE_MTE2, PIPE_V>(kEpiInputReady, stage_idx);
            asc_mul_scalar(scale, scale, layout::kVdeqPostScale, kSubtileRows);
            asc_duplicate(maxima, 0.0f, kSubtileRows);
            asc_sync_pipe(PIPE_V);
            if (not retained)
                wait<PIPE_MTE3, PIPE_V>(kEpiOutputFree, stage_idx);
            simd::vf_swiglu_subtile(output, maxima, ub_epi_f16[stage_idx].ptr(), scale, slice_rows, activation_clamp,
                                    ub_epi_f0.ptr(), ub_epi_f1.ptr(), ub_epi_brcb.ptr());
            notify<PIPE_V, PIPE_MTE2>(kEpiInputFree, stage_idx);

            if (not retained) {
                notify<PIPE_V, PIPE_MTE3>(kEpiOutputReady, stage_idx);
                wait<PIPE_V, PIPE_MTE3>(kEpiOutputReady, stage_idx);
                copy_ub_to_gm(spill_base + static_cast<uint64_t>(row) * width, output, slice_rows, BLOCK_N / 2,
                              width * sizeof(bfloat16_t));
                notify<PIPE_MTE3, PIPE_V>(kEpiOutputFree, stage_idx);
            }
            stage_idx = next_stage;
        }
        notify_block_sync<PIPE_MTE2>(kFixEmpty, fix_stage_idx);
        if (valid_m > 0) {
            // Merge this N tile's row maxima directly into the GEMM block's GM row maxima.
            notify<PIPE_V, PIPE_MTE3>(kCompOutFull);
            wait<PIPE_V, PIPE_MTE3>(kCompOutFull);
            asc_set_atomic_max_float();
            copy_ub_to_gm(row_max_ptr(slot_idx), ub_epi_amax.ptr(), 1, aligned(valid_m, kSubtileRows),
                          (aligned(valid_m, kSubtileRows)) * sizeof(float));
            asc_disable_dma_atomic();
        }
        publish_block_progress<workspace>(buffer, layout::kLinear1SwigluDone, slot_idx, valid_m > 0);
        ++epilogue.num_completed_gemms;
        epilogue.phase = sched::BlockPhase::kNone;
    };

    comm::wait_until([&]() __aicore__ {
        advance_l2_quant();
        advance_epilogue();
        return epilogue.done and quant_completed_tasks == epilogue.num_completed_gemms;
    });
    wait<PIPE_V, PIPE_MTE2, kNumEpilogueStages>(kEpiInputFree);
    wait<PIPE_MTE3, PIPE_V, kNumEpilogueStages>(kEpiOutputFree);
}

// AIV1 dispatches activations and combines the routed results
template <const auto& workspace>
__aicore__ inline void aiv_dispatch_combine(__gm__ uint8_t* buffer, uint32_t num_tokens, uint32_t num_total_m_blocks,
                                            float routed_scaling_factor, const layout::SymBuffer<>& sym_buffer,
                                            uint32_t core_idx) {
    constexpr auto& config = workspace.config;
    constexpr uint32_t kNumLinear1NBlocks = config.num_l1_n_blocks;
    constexpr uint32_t kNumLinear2NBlocks = config.num_l2_n_blocks;
    constexpr uint32_t kNumRingBlocks = workspace.get_num_ring_blocks();
    constexpr bool kHasSharedExperts = config.num_shared_experts > 0;
    constexpr uint32_t kCommRowsPerStep = 2;

    constexpr ub_ptr<uint32_t> ub_src_m_begin(1, aligned(config.num_ranks, 8u), aligned(kProgressDelta.offset(1), kUBAlignBytes));
    constexpr ub_ptr<uint32_t> ub_src_m_end(1, aligned(config.num_ranks, 8u), ub_src_m_begin.offset(1));
    constexpr ub_ptr<uint32_t> ub_pull_weight_slot(1, 16, aligned(ub_src_m_end.offset(1), kDCacheLineBytes));
    constexpr ub_ptr<uint32_t> ub_pull_meta_slot(1, 16, ub_pull_weight_slot.offset(kNumPullStages));
    constexpr ub_ptr<float> ub_pull_sf(1, 16, ub_pull_meta_slot.offset(kNumPullStages));
    constexpr ub_ptr<int8_t> ub_pull_token(1, config.hidden, aligned(ub_pull_sf.offset(kNumPullStages), kUBAlignBytes));
    constexpr ub_ptr<bfloat16_t> ub_push_token(1, config.hidden, aligned(ub_pull_token.offset(kNumPullStages), kUBAlignBytes));

    constexpr ub_ptr<float> ub_push_fp32(1, config.hidden, ub_push_token.offset(kNumPushStages));
    static_assert(ub_push_fp32.offset(1) <= UBSizeBytes, "Combine Push scratch overflow");

    const uint32_t num_shared_m_blocks = kHasSharedExperts ? ceil_div(num_tokens, BLOCK_M) : 0;

    init_aiv_progress();

    notify<PIPE_MTE3, PIPE_MTE2, kNumPushStages>(kPushEmpty);
    notify<PIPE_MTE3, PIPE_MTE2, kNumPullStages>(kPullEmpty);
    notify<PIPE_MTE3, PIPE_S, kNumPullStages>(kPullMetaEmpty);

    const auto num_issued_gemms_ptr = workspace.progress.num_issued_gemms.get_ptr(buffer, core_idx);
    sched::LinearTaskState fixpipe_schedule;
    sched::BlockPhase fixpipe_phase = sched::BlockPhase::kNone;
    uint32_t num_completed_gemms = 0;
    bool fixpipe_done = false;

    // Mode 2 requires both AIVs to acknowledge each Fixpipe stage
    const auto acknowledge_fixpipe = [&]() __aicore__ -> bool {
        if (fixpipe_done)
            return false;
        if (fixpipe_phase == sched::BlockPhase::kNone) {
            sched::take_linear_task<workspace>(num_tokens, num_total_m_blocks, fixpipe_schedule, core_idx, fixpipe_phase);
            if (fixpipe_phase == sched::BlockPhase::kNone) {
                fixpipe_done = true;
                return false;
            }
        }
        if (load_gm(num_issued_gemms_ptr) <= num_completed_gemms)
            return false;

        const uint32_t stage_idx = num_completed_gemms % kNumFixStages;
        wait_block_sync<PIPE_MTE2>(kFixFull, stage_idx);
        notify_block_sync<PIPE_MTE2>(kFixEmpty, stage_idx);
        ++ num_completed_gemms;
        fixpipe_phase = sched::BlockPhase::kNone;
        return true;
    };

    // Pull remote INT8 tokens and scales directly into the dispatch ring
    struct DispatchPullState {
        uint32_t pool_block_idx = 0;
        uint32_t m_idx_in_block;
        uint32_t valid_m = 0;
        uint32_t stage_idx = 0;
        sched::ExpertCursor<workspace> expert;
        uint32_t src_m_idx = 0, src_m_stride = 0, src_m_step = 0;
        uint32_t src_rank_idx = 0;
    } pull{.m_idx_in_block = core_idx};

    const auto routed_l1_acts = workspace.routed.l1_acts.get_ptr(buffer);
    const auto routed_l1_sf = workspace.routed.l1_acts_sf.get_ptr(buffer);
    const auto routed_l2_sf = workspace.routed.l2_acts_sf.get_ptr(buffer);
    const auto routed_weights = workspace.routed.topk_weights.get_ptr(buffer);
    const auto routed_src_meta = workspace.routed.src_metadata.get_ptr(buffer);
    const auto src_token_metadata = workspace.metadata.src_token_metadata.get_ptr(buffer);

    const auto advance_dispatch_pull = [&]() __aicore__ -> bool {
        if (pull.pool_block_idx == num_total_m_blocks)
            return false;

        if (pull.m_idx_in_block == core_idx) {
            if (pull.pool_block_idx >= kNumRingBlocks and
                not comm::is_block_ready<workspace>(buffer, layout::kLinear1SwigluDone,
                                                    num_shared_m_blocks + pull.pool_block_idx - kNumRingBlocks,
                                                    kNumLinear1NBlocks))
                return false;

            while (pull.pool_block_idx >= pull.expert.pool_block_end) {
                const uint32_t next_expert_idx = pull.expert.local_expert_idx + 1;
                uint32_t num_expert_tokens = 0, num_sources = 0;
                for (uint32_t src_rank_idx = 0; src_rank_idx < config.num_ranks; ++ src_rank_idx) {
                    const uint32_t count = workspace.metadata.expert_recv_count.get_ptr(
                        buffer, workspace.get_expert_recv_idx(src_rank_idx, next_expert_idx))[0];
                    ub_src_m_begin.ptr()[src_rank_idx] = num_expert_tokens;
                    num_expert_tokens += count;
                    ub_src_m_end.ptr()[src_rank_idx] = num_expert_tokens;
                    num_sources += (count != 0);
                }
                pull.expert.next_expert(num_expert_tokens);
                pull.src_rank_idx = 0;
                if (num_expert_tokens != 0) {
                    pull.src_m_stride =
                        next_coprime(ceil_div(num_expert_tokens, num_sources), num_expert_tokens) % num_expert_tokens;
                    if (pull.src_m_stride == 0)
                        pull.src_m_stride = 1;
                    pull.src_m_step = (kNumCommAIVs * pull.src_m_stride) % num_expert_tokens;
                }
            }
            uint32_t expert_m_begin = 0;
            pull.valid_m = pull.expert.get_m_block_range(pull.pool_block_idx, expert_m_begin);
            if (expert_m_begin + core_idx < pull.expert.num_expert_tokens) {
                pull.src_m_idx =
                    static_cast<uint64_t>(expert_m_begin + core_idx) * pull.src_m_stride % pull.expert.num_expert_tokens;
                pull.src_rank_idx = 0;
            }
        }

        const uint64_t ring_block_idx = layout::get_ring_block_idx<workspace>(pull.pool_block_idx);
        __gm__ int8_t* dst_block = routed_l1_acts + ring_block_idx * BLOCK_M * config.hidden;
        bool pulled_any = false;

        for (uint32_t row = 0; row < kCommRowsPerStep and pull.m_idx_in_block < pull.valid_m; ++ row) {
            const uint32_t m_idx_in_block = pull.m_idx_in_block;
            pull.m_idx_in_block += kNumCommAIVs;
            const uint64_t pool_m_idx = static_cast<uint64_t>(pull.pool_block_idx) * BLOCK_M + m_idx_in_block;
            const uint64_t ring_m_idx = ring_block_idx * BLOCK_M + m_idx_in_block;

            while (pull.src_m_idx >= ub_src_m_end.ptr()[pull.src_rank_idx])
                ++ pull.src_rank_idx;
            const uint32_t src_rank_idx = pull.src_rank_idx;
            const uint32_t src_slot_idx = pull.src_m_idx - ub_src_m_begin.ptr()[src_rank_idx];

            pull.src_m_idx += pull.src_m_step;
            if (pull.src_m_idx >= pull.expert.num_expert_tokens) {
                pull.src_m_idx -= pull.expert.num_expert_tokens;
                pull.src_rank_idx = 0;
            }

            const uint64_t token_metadata =
                src_token_metadata[workspace.get_src_metadata_idx(pull.expert.local_expert_idx, src_rank_idx, src_slot_idx)];
            const uint32_t token_topk_idx = static_cast<uint32_t>(token_metadata);
            const uint32_t src_token_idx = token_topk_idx / config.num_topk;
            const uint32_t src_topk_idx = token_topk_idx % config.num_topk;

            const uint32_t stage_idx = pull.stage_idx;
            pull.stage_idx = (stage_idx + 1) % kNumPullStages;
            const auto slot_w = ub_pull_weight_slot[stage_idx];
            const auto slot_m = ub_pull_meta_slot[stage_idx];

            wait<PIPE_MTE3, PIPE_S>(kPullMetaEmpty, stage_idx);
            *slot_w.ptr() = static_cast<uint32_t>(token_metadata >> 32);
            *slot_m.ptr() =
                static_cast<uint32_t>(workspace.get_combine_m_idx(src_topk_idx, src_token_idx)) | (src_rank_idx << 24);
            dcci(slot_w.template ptr<void>(), cache_line_t::SINGLE_CACHE_LINE);
            dcci(slot_m.template ptr<void>(), cache_line_t::SINGLE_CACHE_LINE);
            notify<PIPE_S, PIPE_MTE3>(kPullMetaFull, stage_idx);

            const auto remote_base = sym_buffer.map(buffer, src_rank_idx);
            wait<PIPE_MTE3, PIPE_MTE2>(kPullEmpty, stage_idx);
            copy_gm_to_ub(ub_pull_token[stage_idx].ptr(),
                          workspace.input.x.get_ptr(remote_base, static_cast<uint64_t>(src_token_idx) * config.hidden), 1,
                          config.hidden, config.hidden * sizeof(int8_t));
            copy_gm_to_ub(ub_pull_sf[stage_idx].ptr(), workspace.input.x_sf.get_ptr(remote_base, src_token_idx), 1, 1,
                          1 * sizeof(float));
            notify<PIPE_MTE2, PIPE_MTE3>(kPullFull, stage_idx);

            wait<PIPE_S, PIPE_MTE3>(kPullMetaFull, stage_idx);
            wait<PIPE_MTE2, PIPE_MTE3>(kPullFull, stage_idx);
            copy_ub_to_gm(dst_block + m_idx_in_block * 32, ub_pull_token[stage_idx].ptr(), config.hidden / 32, 32,
                          (BLOCK_M * 32) * sizeof(int8_t));
            copy_ub_to_gm(routed_l1_sf + ring_m_idx, ub_pull_sf[stage_idx].ptr(), 1, 1, 1 * sizeof(float));
            copy_ub_to_gm(routed_weights + pool_m_idx, slot_w.template ptr<float>(), 1, 1, 1 * sizeof(float));
            copy_ub_to_gm(routed_src_meta + pool_m_idx, slot_m.ptr(), 1, 1, 1 * sizeof(uint32_t));
            notify<PIPE_MTE3, PIPE_MTE2>(kPullEmpty, stage_idx);
            notify<PIPE_MTE3, PIPE_S>(kPullMetaEmpty, stage_idx);
            pulled_any = true;
        }

        if (pull.m_idx_in_block < pull.valid_m)
            return true;

        publish_block_progress<workspace>(buffer, layout::kDispatched, num_shared_m_blocks + pull.pool_block_idx, pulled_any);
        ++ pull.pool_block_idx;
        pull.m_idx_in_block = core_idx;
        return true;
    };

    // Scale Linear2 FP16 rows to BF16 and push them to source ranks
    struct CombinePushState {
        sched::ExpertCursor<workspace> expert;
        uint32_t pool_block_idx = 0;
        uint32_t num_completed_m_blocks = 0;
        uint32_t m_idx_in_block;
        uint32_t valid_m = 0;
        uint32_t stage_idx = 0;
        bool pending_fence = false;
    } push{.m_idx_in_block = core_idx};

    const auto routed_output = workspace.routed.output.get_ptr(buffer);

    const auto advance_combine_push = [&]() __aicore__ -> bool {
        constexpr uint32_t kNumMBlocksPerSync = kNumRingBlocks >= kNumAICores ? 4u : 1u;
        if (push.pool_block_idx == num_total_m_blocks)
            return false;
        if (push.m_idx_in_block == core_idx) {
            if (not comm::is_block_ready<workspace>(buffer, layout::kLinear2Ready,
                                                    num_shared_m_blocks + push.pool_block_idx, kNumLinear2NBlocks))
                return false;
            push.valid_m = push.expert.advance_to(buffer, push.pool_block_idx);
        }

        bool pushed_any = false;
        for (uint32_t row = 0; row < kCommRowsPerStep and push.m_idx_in_block < push.valid_m; ++ row) {
            const uint32_t m_idx_in_block = push.m_idx_in_block;
            push.m_idx_in_block += kNumCommAIVs;
            const uint64_t pool_m_idx = static_cast<uint64_t>(push.pool_block_idx) * BLOCK_M + m_idx_in_block;
            const uint32_t combine_metadata = load_gm(routed_src_meta + pool_m_idx);
            const uint32_t combine_m_idx = combine_metadata & 0x00ffffffu;
            const uint32_t dst_rank_idx = combine_metadata >> 24;
            const float row_scale = (layout::kVdeqPostScale * routed_scaling_factor) * load_gm(routed_l2_sf + pool_m_idx) *
                                    load_gm(routed_weights + pool_m_idx);

            const __gm__ half* src_row =
                routed_output + layout::get_ring_m_idx<workspace>(push.pool_block_idx, m_idx_in_block) * config.hidden;
            __gm__ bfloat16_t* dst_row = sym_buffer.map(
                workspace.combine_input.get_ptr(buffer, static_cast<uint64_t>(combine_m_idx) * config.hidden), dst_rank_idx);

            const uint32_t stage_idx = push.stage_idx;
            push.stage_idx = (stage_idx + 1) % kNumPushStages;
            const auto ub_slot = ub_push_token[stage_idx];

            wait<PIPE_MTE3, PIPE_MTE2>(kPushEmpty, stage_idx);
            copy_gm_to_ub(ub_slot.template ptr<half>(), src_row, 1, config.hidden, config.hidden * sizeof(half));
            notify<PIPE_MTE2, PIPE_V>(kPushFull, stage_idx);
            wait<PIPE_MTE2, PIPE_V>(kPushFull, stage_idx);

            simd::vf_scale_f16_to_bf16(ub_slot.ptr(), ub_slot.template ptr<half>(), row_scale, config.hidden,
                                       ub_push_fp32.ptr());
            notify<PIPE_V, PIPE_MTE3>(kPushOutFull, stage_idx);
            wait<PIPE_V, PIPE_MTE3>(kPushOutFull, stage_idx);

            copy_ub_to_gm(dst_row, ub_slot.ptr(), 1, config.hidden, config.hidden * sizeof(bfloat16_t));
            notify<PIPE_MTE3, PIPE_MTE2>(kPushEmpty, stage_idx);
            pushed_any = true;
            push.pending_fence = true;
        }
        if (pushed_any) {
            notify<PIPE_V, PIPE_S>(kVecDone);
            wait<PIPE_V, PIPE_S>(kVecDone);
        }

        if (push.m_idx_in_block < push.valid_m)
            return true;

        ++ push.pool_block_idx;
        push.m_idx_in_block = core_idx;
        if (push.pool_block_idx % kNumMBlocksPerSync == 0 or push.pool_block_idx == num_total_m_blocks) {
            if (push.pending_fence) {
                notify<PIPE_MTE3, PIPE_S>(kStoresDone);
                wait<PIPE_MTE3, PIPE_S>(kStoresDone);
                push.pending_fence = false;
            }
            for (uint32_t b = push.num_completed_m_blocks; b < push.pool_block_idx; ++ b)
                publish_block_progress<workspace>(buffer, layout::kCombineSent, num_shared_m_blocks + b, false);
            push.num_completed_m_blocks = push.pool_block_idx;
        }
        return true;
    };

    bool prefer_push = false;
    comm::wait_until([&]() __aicore__ {
        for (uint32_t i = 0; i < kNumFixStages and acknowledge_fixpipe(); ++ i) {}
        const bool pull_finished = pull.pool_block_idx == num_total_m_blocks;
        if ((prefer_push or pull_finished) and advance_combine_push()) {
            prefer_push = false;
        } else if (not pull_finished) {
            advance_dispatch_pull();
            prefer_push = true;
        }
        return fixpipe_done and pull_finished and push.pool_block_idx == num_total_m_blocks;
    });

    wait<PIPE_MTE3, PIPE_MTE2, kNumPushStages>(kPushEmpty);
    wait<PIPE_MTE3, PIPE_MTE2, kNumPullStages>(kPullEmpty);
    wait<PIPE_MTE3, PIPE_S, kNumPullStages>(kPullMetaEmpty);
}

template <uint32_t kNumRanks, uint32_t kNumExperts, uint32_t kNumSharedExperts,
          uint32_t kNumMaxTokensPerRank, uint32_t kNumTopk, uint32_t kHidden, uint32_t kIntermediateHidden>
__global__ __mix__(1, 2) void mega_moe_impl(__gm__ bfloat16_t* output, __gm__ int32_t* cumulative_local_expert_recv_stats,
                                            __gm__ const int8_t* l1_weights, __gm__ const uint64_t* l1_deq_scale,
                                            __gm__ const int8_t* l2_weights, __gm__ const uint64_t* l2_deq_scale,
                                            __gm__ const int8_t* shared_l1_weights, __gm__ const uint64_t* shared_l1_deq_scale,
                                            __gm__ const int8_t* shared_l2_weights, __gm__ const uint64_t* shared_l2_deq_scale,
                                            uint32_t num_tokens, float activation_clamp, float routed_scaling_factor,
                                            layout::SymBuffer<> sym_buffer) {
    constexpr auto& workspace = layout::kWorkspace<kNumRanks, kNumExperts, kNumSharedExperts,
                                                   kNumMaxTokensPerRank, kNumTopk, kHidden, kIntermediateHidden>;

    asc_init();
    asc_dcci_entire_out();
    const uint32_t core_idx = static_cast<uint32_t>(block_idx);
    const auto buffer = sym_buffer.get_base_ptr<__gm__ uint8_t*>();

    const layout::Weights weights{
        {l1_weights, l1_deq_scale},
        {l2_weights, l2_deq_scale},
        {shared_l1_weights, shared_l1_deq_scale},
        {shared_l2_weights, shared_l2_deq_scale},
    };

    // AIC starts GEMMs immediately (SymmBuffer starts zeroed and progress is cleared at step exit)
    if ASCEND_IS_AIC {
        aic_gemm_pipeline<workspace>(buffer, num_tokens, weights, core_idx);
        wait_block_sync<PIPE_S>(kCombineDone);
        return;
    }

    const uint32_t subblock_idx = static_cast<uint32_t>(asc_get_sub_block_id());
    const uint32_t aiv_idx = 2 * core_idx + subblock_idx;
    constexpr ub_ptr<int32_t> ub_atomic_slot(1, 8, kUBAtomicSlotAddr);

    notify_block_sync<PIPE_MTE2, kNumFixStages>(kFixEmpty);

    comm::build_dispatch_metadata<workspace>(buffer, num_tokens, aiv_idx, sym_buffer);
    const uint32_t num_total_m_blocks = comm::finish_dispatch_metadata<workspace>(
        buffer, aiv_idx, sym_buffer, cumulative_local_expert_recv_stats, ub_atomic_slot.ptr());

    if (subblock_idx == 0)
        aiv_epilogue<workspace>(buffer, num_tokens, num_total_m_blocks, activation_clamp, core_idx);
    else
        aiv_dispatch_combine<workspace>(buffer, num_tokens, num_total_m_blocks, routed_scaling_factor, sym_buffer, core_idx);

    combine_reduce<workspace>(buffer, output, num_tokens, aiv_idx, sym_buffer);
    comm::clear_progress<workspace>(buffer, num_tokens, num_total_m_blocks, aiv_idx);
    notify_block_sync<PIPE_MTE3>(kCombineDone);
}

} // namespace mega_moe
