#pragma once

#include <cstdint>
#include <type_traits>

#include <mega_moe/common.hpp>
#include <mega_moe/layout/sym_buffer.hpp>

namespace mega_moe::layout {

// Outer tile geometry on Ascend 910C (dav-2201):
// BLOCK_M = 128 tokens, BLOCK_N = 256 columns ([128 Gate | 128 Up] in Linear1; 256 Hidden in Linear2)
constexpr uint32_t BLOCK_M = 128;
constexpr uint32_t BLOCK_N = 256;
constexpr uint32_t kNumFixStages = 6;
constexpr uint32_t kMaxHidden = 8192;

// Fixpipe VDEQF16 pre-scales weight scales by 2^-4 to avoid FP16 overflow; AIV post-scales by 16
constexpr float kVdeqPostScale = 16.0f;

// GM buffer alignment, not the 128-byte L2 cache sector
constexpr uint64_t kNumBufferAlignmentBytes = 512;

// Packed combine destination: source rank [31:24], row [23:0]
constexpr uint32_t kPackedRowLimit = 1u << 24;

// Routed progress counts workers or GEMM N blocks
enum ProgressStage : uint32_t {
    kDispatched = 0,
    kLinear1SwigluDone = 1,
    kL2ActsReady = 2,
    kLinear2Ready = 3,
    kCombineSent = 4,
    kNumProgressStages = 5
};

// Fixed shape and registered token capacity
struct Config {
    uint32_t num_ranks;
    uint32_t num_experts;
    uint32_t num_shared_experts;
    uint32_t num_max_tokens_per_rank;
    uint32_t num_topk;
    uint32_t hidden;
    uint32_t intermediate_hidden;

    const uint32_t shared_intermediate_hidden = num_shared_experts * intermediate_hidden;
    const uint32_t num_l1_n_blocks = intermediate_hidden / (BLOCK_N / 2);
    const uint32_t num_l2_n_blocks = hidden / BLOCK_N;
    const uint32_t num_shared_l1_n_blocks = shared_intermediate_hidden / (BLOCK_N / 2);
};

// Typed GM range with a fixed byte stride
template <typename dtype_t, uint64_t kStrideBytes = sizeof(dtype_t)>
struct Buffer {
    static_assert(kStrideBytes >= sizeof(dtype_t) and kStrideBytes % alignof(dtype_t) == 0);
    uint64_t offset;

    constexpr __aicore__ Buffer(uint64_t& next_offset, uint64_t num_elements, uint64_t alignment = kStrideBytes):
        offset(aligned(next_offset, alignment)) {
        next_offset = offset + num_elements * kStrideBytes;
    }

    template <typename view_t = dtype_t, typename base_t>
    constexpr __aicore__ __attribute__((always_inline)) __gm__ view_t* get_ptr(base_t base, uint64_t entry_idx = 0) const {
        static_assert(std::is_pointer_v<base_t> or std::is_same_v<base_t, uint64_t>,
                      "Buffer base must be a pointer or a uint64_t address");
        const auto address = __builtin_bit_cast(uintptr_t, base) + offset + entry_idx * kStrideBytes;
        return __builtin_bit_cast(__gm__ view_t*, address);
    }
};

struct LinearWeights {
    __gm__ const int8_t* data;         // Fractal-NZ INT8 weights [..., num_n_blocks, BLOCK_N, K]
    __gm__ const uint64_t* deq_scale;  // Fixpipe VDEQF16 fbuf scale table [..., BLOCK_N]
};

struct Weights {
    LinearWeights l1;
    LinearWeights l2;
    LinearWeights shared_l1;
    LinearWeights shared_l2;
};
static_assert(sizeof(Weights) == 8 * sizeof(uint64_t));

// GM workspace layout; all offsets are relative to the allocation base
struct Workspace {
private:
    // Host and device use the same storage layout
#ifdef __CCE__
    using bf16_t = bfloat16_t;
    using fp16_t = half;
#else
    using bf16_t = uint16_t;
    using fp16_t = uint16_t;
#endif

    // Keep capacity calculations independent of include order
    template <typename lhs_t, typename rhs_t>
    static constexpr __aicore__ auto ceil_div(lhs_t value, rhs_t divisor) -> decltype(value + divisor) {
        return (value + divisor - 1) / divisor;
    }

public:
    Config config;

    // Reserve one packed index/weight entry per source route
    const uint32_t num_src_slots_per_expert = config.num_max_tokens_per_rank * config.num_topk;
    const uint64_t num_src_indices = static_cast<uint64_t>(config.num_experts) * num_src_slots_per_expert;
    const uint32_t num_padded_input_rows = aligned(config.num_max_tokens_per_rank, BLOCK_M);
    const uint32_t num_padded_shared_rows = config.num_shared_experts > 0 ? num_padded_input_rows : 0;

    const uint32_t num_max_shared_m_blocks =
        config.num_shared_experts > 0 ? ceil_div(config.num_max_tokens_per_rank, BLOCK_M) : 0;
    const uint32_t num_progress_counters_per_stage = num_max_shared_m_blocks + static_cast<uint32_t>(get_num_max_m_blocks());
    const uint64_t num_full_pool_rows = get_num_max_m_blocks() * BLOCK_M;
    const uint64_t num_ring_rows = static_cast<uint64_t>(get_num_ring_blocks()) * BLOCK_M;

    // Field order fixes the symmetric GM placement
    uint64_t next_offset = 0;

    struct {
        Buffer<uint64_t, kDCacheLineBytes> barrier_epochs;
        Buffer<uint64_t, kDCacheLineBytes> barrier_signals;
    } sync{
        .barrier_epochs = {next_offset, 2ull * config.num_ranks, kNumBufferAlignmentBytes},
        .barrier_signals = {next_offset, 2ull * config.num_ranks, kNumBufferAlignmentBytes},
    };

    struct {
        Buffer<uint32_t> worker_expert_count;
        Buffer<uint32_t> total_expert_count;
        Buffer<uint32_t> expert_recv_count;
        Buffer<uint32_t> expert_recv_count_sum;
        Buffer<uint32_t> num_routed_m_blocks;
        Buffer<uint64_t> src_token_metadata;
        Buffer<uint32_t> staged_token_topk_idx;
    } metadata{
        .worker_expert_count = {next_offset, static_cast<uint64_t>(kNumAIVs) * aligned(config.num_experts, 8u),
                                kNumBufferAlignmentBytes},
        .total_expert_count = {next_offset, config.num_experts, kNumBufferAlignmentBytes},
        .expert_recv_count = {next_offset, config.num_experts, kNumBufferAlignmentBytes},
        .expert_recv_count_sum = {next_offset, config.num_experts / config.num_ranks, kNumBufferAlignmentBytes},
        .num_routed_m_blocks = {next_offset, 1, kL2SectorBytes},
        .src_token_metadata = {next_offset, num_src_indices, kNumBufferAlignmentBytes},
        .staged_token_topk_idx = {next_offset, num_src_indices, kNumBufferAlignmentBytes},
    };

    struct {
        Buffer<int8_t> x;
        Buffer<float> x_sf;
        Buffer<int64_t> topk_idx;
        Buffer<float> topk_weights;
    } input{
        .x = {next_offset, static_cast<uint64_t>(num_padded_input_rows) * config.hidden, kNumBufferAlignmentBytes},
        .x_sf = {next_offset, num_padded_input_rows, kNumBufferAlignmentBytes},
        .topk_idx = {next_offset, static_cast<uint64_t>(config.num_max_tokens_per_rank) * config.num_topk,
                     kNumBufferAlignmentBytes},
        .topk_weights = {next_offset, static_cast<uint64_t>(config.num_max_tokens_per_rank) * config.num_topk,
                         kNumBufferAlignmentBytes},
    };

    // Cleared in-kernel by AIVs at epilogue exit over only the active slots used in this step
    // Transposed [slot][stage] layout keeps active slots contiguous for fast prefix zeroing
    struct {
        Buffer<uint32_t, kL2SectorBytes> num_issued_gemms;
        Buffer<uint32_t, kL2SectorBytes> metadata_ready;
        Buffer<uint32_t, kL2SectorBytes> blocks;
        Buffer<float> row_max;
    } progress{
        .num_issued_gemms = {next_offset, kNumAICores},
        .metadata_ready = {next_offset, 1},
        .blocks = {next_offset, static_cast<uint64_t>(num_progress_counters_per_stage) * kNumProgressStages},
        .row_max = {next_offset, static_cast<uint64_t>(num_progress_counters_per_stage) * BLOCK_M, kL2SectorBytes},
    };
    const uint64_t num_progress_bytes = next_offset - progress.num_issued_gemms.offset;

    // L2-resident Linear1 FP16 Fixpipe staging (9 MiB across 24 AICs x 6 stages)
    struct {
        Buffer<fp16_t> fixpipe_staging;
    } scratch{
        .fixpipe_staging = {next_offset, static_cast<uint64_t>(kNumAICores) * kNumFixStages * BLOCK_M * BLOCK_N,
                            kNumBufferAlignmentBytes},
    };

    struct {
        Buffer<int8_t> l1_acts;
        Buffer<float> l1_acts_sf;
        Buffer<bf16_t> swiglu_staging;
        Buffer<int8_t> l2_acts;
        Buffer<float> l2_acts_sf;
        Buffer<float> topk_weights;
        Buffer<uint32_t> src_metadata;
        Buffer<fp16_t> output;
    } routed{
        .l1_acts = {next_offset, num_ring_rows * config.hidden, kNumBufferAlignmentBytes},
        .l1_acts_sf = {next_offset, num_ring_rows, kNumBufferAlignmentBytes},
        .swiglu_staging = {next_offset, num_ring_rows * config.intermediate_hidden, kNumBufferAlignmentBytes},
        .l2_acts = {next_offset, num_ring_rows * config.intermediate_hidden, kNumBufferAlignmentBytes},
        .l2_acts_sf = {next_offset, num_full_pool_rows, kNumBufferAlignmentBytes},
        .topk_weights = {next_offset, num_full_pool_rows, kNumBufferAlignmentBytes},
        .src_metadata = {next_offset, num_full_pool_rows, kNumBufferAlignmentBytes},
        .output = {next_offset, num_ring_rows * config.hidden, kNumBufferAlignmentBytes},
    };

    struct {
        Buffer<bf16_t> swiglu_staging;
        Buffer<int8_t> l2_acts;
        Buffer<float> l2_acts_sf;
        Buffer<fp16_t> l2_out;
    } shared{
        .swiglu_staging = {next_offset, static_cast<uint64_t>(num_padded_shared_rows) * config.shared_intermediate_hidden,
                           kNumBufferAlignmentBytes},
        .l2_acts = {next_offset, static_cast<uint64_t>(num_padded_shared_rows) * config.shared_intermediate_hidden,
                    kNumBufferAlignmentBytes},
        .l2_acts_sf = {next_offset, num_padded_shared_rows, kNumBufferAlignmentBytes},
        .l2_out = {next_offset, static_cast<uint64_t>(num_padded_shared_rows) * config.hidden, kNumBufferAlignmentBytes},
    };

    // Symmetric destination buffer for routed combine sends: [num_max_tokens_per_rank, num_topk, hidden]
    Buffer<bf16_t> combine_input{next_offset,
                                 static_cast<uint64_t>(config.num_max_tokens_per_rank) * config.num_topk * config.hidden,
                                 kNumBufferAlignmentBytes};

    constexpr __aicore__ uint64_t get_num_max_m_blocks() const {
        return ceil_div(static_cast<uint64_t>(config.num_ranks) * config.num_max_tokens_per_rank * config.num_topk, BLOCK_M) +
               config.num_experts / config.num_ranks;
    }

    constexpr __aicore__ uint32_t get_num_ring_blocks() const {
        constexpr uint32_t kTargetWindowBlocks = 32;  // 32 * 128 = 4096 ring rows
        return get_num_max_m_blocks() < kTargetWindowBlocks ? static_cast<uint32_t>(get_num_max_m_blocks())
                                                            : kTargetWindowBlocks;
    }

    // Coordinates within the registered GM layout
    constexpr __aicore__ __attribute__((always_inline)) uint32_t get_barrier_signal_idx(uint32_t barrier_idx,
                                                                                        uint32_t peer_rank_idx) const {
        return barrier_idx * config.num_ranks + peer_rank_idx;
    }

    constexpr __aicore__ __attribute__((always_inline)) uint32_t get_progress_idx(ProgressStage stage,
                                                                                  uint32_t progress_slot_idx) const {
        return progress_slot_idx * kNumProgressStages + static_cast<uint32_t>(stage);
    }

    constexpr __aicore__ __attribute__((always_inline)) uint64_t get_src_metadata_idx(uint32_t local_expert_idx,
                                                                                      uint32_t src_rank_idx,
                                                                                      uint32_t src_slot_idx) const {
        return (static_cast<uint64_t>(local_expert_idx) * config.num_ranks + src_rank_idx) * num_src_slots_per_expert +
               src_slot_idx;
    }

    constexpr __aicore__ __attribute__((always_inline)) uint64_t get_expert_recv_idx(uint32_t src_rank_idx,
                                                                                     uint32_t local_expert_idx) const {
        return static_cast<uint64_t>(src_rank_idx) * (config.num_experts / config.num_ranks) + local_expert_idx;
    }

    constexpr __aicore__ __attribute__((always_inline)) uint64_t get_combine_m_idx(uint64_t slot_idx,
                                                                                   uint64_t token_idx) const {
        return token_idx * config.num_topk + slot_idx;
    }

    constexpr __aicore__ uint64_t get_num_bytes() const {
        // IPC registration uses 2 MiB alignment
        return aligned(next_offset, 2 * 1024 * 1024);
    }
};

template <uint32_t kNumRanks, uint32_t kNumExperts, uint32_t kNumSharedExperts, uint32_t kNumMaxTokensPerRank,
          uint32_t kNumTopk, uint32_t kHidden, uint32_t kIntermediateHidden>
inline constexpr Workspace kWorkspace{
    {kNumRanks, kNumExperts, kNumSharedExperts, kNumMaxTokensPerRank, kNumTopk, kHidden, kIntermediateHidden}};

template <const auto& workspace>
constexpr __aicore__ uint32_t get_ring_block_idx(uint32_t pool_block_idx) {
    constexpr uint32_t kNumRingBlocks = workspace.get_num_ring_blocks();
    return kNumRingBlocks == workspace.get_num_max_m_blocks() ? pool_block_idx : (pool_block_idx % kNumRingBlocks);
}

template <const auto& workspace>
constexpr __aicore__ uint64_t get_ring_m_idx(uint32_t pool_block_idx, uint32_t m_idx_in_block = 0) {
    return static_cast<uint64_t>(get_ring_block_idx<workspace>(pool_block_idx)) * BLOCK_M + m_idx_in_block;
}

} // namespace mega_moe::layout
