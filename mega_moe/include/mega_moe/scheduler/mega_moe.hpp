#pragma once

#include <mega_moe/ascend.hpp>
#include <mega_moe/layout/mega_moe.hpp>

namespace mega_moe::sched {

// kNone means no current task
enum class BlockPhase : uint32_t { kNone, kLinear1, kLinear2, kSharedLinear1, kSharedLinear2 };

struct LinearTaskState {
    uint32_t shared_l1_task_base = 0;
    uint32_t l1_task_base = 0;
    uint32_t l2_task_base = 0;
    uint32_t shared_l2_task_base = 0;
};

// Swizzle aligned M-groups of kGroupM blocks (M fast within kGroupM, N slow) for L2 A/B reuse
template <uint32_t kNumNBlocks, uint32_t kGroupM = 4>
__aicore__ __forceinline__ uint32_t swizzle_task(uint32_t task_idx, uint32_t num_m_blocks) {
    static_assert((kGroupM & (kGroupM - 1)) == 0);
    if constexpr (kNumNBlocks == 0)
        return task_idx;
    const uint32_t aligned_tasks = (num_m_blocks & ~(kGroupM - 1)) * kNumNBlocks;
    if (task_idx >= aligned_tasks)
        return task_idx;

    constexpr uint32_t kSuperrowTasks = kGroupM * kNumNBlocks;
    const uint32_t superrow = task_idx / kSuperrowTasks;
    const uint32_t within = task_idx - superrow * kSuperrowTasks;
    const uint32_t m_block_idx = superrow * kGroupM + (within & (kGroupM - 1));
    const uint32_t n_block_idx = within / kGroupM;
    return m_block_idx * kNumNBlocks + n_block_idx;
}

// Map logical M-blocks to nonempty local experts
template <const auto& workspace>
struct ExpertCursor {
    uint32_t pool_block_begin = 0;
    uint32_t pool_block_end = 0;               // Exclusive M-block end
    uint32_t local_expert_idx = ~uint32_t{0};  // First increment wraps to expert 0
    uint32_t num_expert_tokens = 0;

    __aicore__ void next_expert(uint32_t num_tokens) {
        ++local_expert_idx;
        num_expert_tokens = num_tokens;
        pool_block_begin = pool_block_end;
        pool_block_end += ceil_div(num_tokens, layout::BLOCK_M);
    }

    // Balance FRAC_MN groups; expert M is compact, pool blocks keep the BLOCK_M stride
    __aicore__ uint32_t get_m_block_range(uint32_t pool_block_idx, uint32_t& expert_m_begin) const {
        const uint32_t num_expert_m_blocks = pool_block_end - pool_block_begin;
        const uint32_t expert_m_block_idx = pool_block_idx - pool_block_begin;
        const uint32_t num_m_groups = ceil_div(num_expert_tokens, FRAC_MN);
        const uint32_t num_groups_per_block = num_m_groups / num_expert_m_blocks;
        const uint32_t num_larger_m_blocks = num_m_groups % num_expert_m_blocks;

        expert_m_begin = (expert_m_block_idx * num_groups_per_block + min(expert_m_block_idx, num_larger_m_blocks)) * FRAC_MN;
        const uint32_t aligned_valid_m = (num_groups_per_block + (expert_m_block_idx < num_larger_m_blocks)) * FRAC_MN;
        return min(aligned_valid_m, num_expert_tokens - expert_m_begin);
    }

    // Advance the expert cursor (rewinding if M wraps within a swizzled superrow) and return valid rows
    __aicore__ uint32_t advance_to(__gm__ uint8_t* meta_buffer, uint32_t pool_block_idx) {
        if (pool_block_idx < pool_block_begin) {
            pool_block_begin = 0;
            pool_block_end = 0;
            local_expert_idx = ~uint32_t{0};
            num_expert_tokens = 0;
        }
        while (pool_block_idx >= pool_block_end) {
            const uint32_t raw = *workspace.metadata.expert_recv_count_sum.get_ptr(meta_buffer, local_expert_idx + 1);
            next_expert(raw);
        }

        uint32_t expert_m_begin;
        return get_m_block_range(pool_block_idx, expert_m_begin);
    }
};

// Replay the same task order on AIC and AIVs; metadata_ready distinguishes pending from exhausted
template <const auto& workspace>
__aicore__ inline uint32_t take_linear_task(uint32_t num_shared_tokens, uint32_t num_total_m_blocks, LinearTaskState& state,
                                            uint32_t core_idx, BlockPhase& block_phase, bool metadata_ready = true) {
    constexpr auto& config = workspace.config;
    constexpr uint32_t kNumLinear1NBlocks = config.num_l1_n_blocks;
    constexpr uint32_t kNumLinear2NBlocks = config.num_l2_n_blocks;
    constexpr uint32_t kNumSharedLinear1NBlocks = config.num_shared_l1_n_blocks;
    constexpr uint32_t kNumRingBlocks = workspace.get_num_ring_blocks();
    constexpr bool kHasSharedExperts = config.num_shared_experts > 0;
    constexpr uint32_t kGroupM = 4;
    constexpr uint32_t kLinear1LeadGroups = 2;

    // Schedule shared Linear1 before shared Linear2
    if constexpr (kHasSharedExperts) {
        const uint32_t num_shared_m_blocks = ceil_div(num_shared_tokens, layout::BLOCK_M);
#pragma unroll
        for (uint32_t layer_idx = 0; layer_idx < 2; ++layer_idx) {
            auto& task_base = layer_idx == 0 ? state.shared_l1_task_base : state.shared_l2_task_base;
            const uint32_t num_tasks = num_shared_m_blocks * (layer_idx == 0 ? kNumSharedLinear1NBlocks : kNumLinear2NBlocks);
            while (task_base < num_tasks) {
                const uint32_t raw_idx = task_base + core_idx;
                task_base += kNumAICores;
                if (raw_idx < num_tasks) {
                    block_phase = layer_idx == 0 ? BlockPhase::kSharedLinear1 : BlockPhase::kSharedLinear2;
                    return layer_idx == 0 ? swizzle_task<kNumSharedLinear1NBlocks, kGroupM>(raw_idx, num_shared_m_blocks)
                                          : swizzle_task<kNumLinear2NBlocks, kGroupM>(raw_idx, num_shared_m_blocks);
                }
            }
        }
    }

    // Routed tasks require dispatch metadata
    if (not metadata_ready) {
        block_phase = BlockPhase::kNone;
        return ~uint32_t{0};
    }

    // Give SwiGLU and row-wise quantization time to finish before Linear2 consumes the group.
    const uint32_t num_routed_tasks[2]{
        num_total_m_blocks * kNumLinear1NBlocks,
        num_total_m_blocks * kNumLinear2NBlocks,
    };
    const uint32_t aligned_m = num_total_m_blocks & ~(kGroupM - 1);

    while (state.l1_task_base < num_routed_tasks[0] or state.l2_task_base < num_routed_tasks[1]) {
        bool is_linear1 = state.l2_task_base >= num_routed_tasks[1];
        if (not is_linear1 and state.l1_task_base < num_routed_tasks[0]) {
            const uint32_t l2_m_begin = (state.l2_task_base / kNumLinear2NBlocks) & ~(kGroupM - 1);
            const uint32_t l2_m_raw = ceil_div(min(state.l2_task_base + kNumAICores, num_routed_tasks[1]), kNumLinear2NBlocks);
            const uint32_t l2_m_end = l2_m_raw <= aligned_m ? aligned(l2_m_raw, kGroupM) : l2_m_raw;
            uint32_t req_l1_m =
                min(num_total_m_blocks, min(l2_m_end + kLinear1LeadGroups * kGroupM, l2_m_begin + kNumRingBlocks));
            if (req_l1_m < aligned_m)
                req_l1_m = aligned(req_l1_m, kGroupM);
            is_linear1 = state.l1_task_base < req_l1_m * kNumLinear1NBlocks;
        }

        const uint32_t layer_idx = is_linear1 ? 0 : 1;
        auto& task_base = is_linear1 ? state.l1_task_base : state.l2_task_base;
        const uint32_t raw_idx = task_base + core_idx;
        task_base += kNumAICores;
        if (raw_idx < num_routed_tasks[layer_idx]) {
            block_phase = is_linear1 ? BlockPhase::kLinear1 : BlockPhase::kLinear2;
            return is_linear1 ? swizzle_task<kNumLinear1NBlocks, kGroupM>(raw_idx, num_total_m_blocks)
                              : swizzle_task<kNumLinear2NBlocks, kGroupM>(raw_idx, num_total_m_blocks);
        }
    }

    block_phase = BlockPhase::kNone;
    return ~uint32_t{0};
}

} // namespace mega_moe::sched
