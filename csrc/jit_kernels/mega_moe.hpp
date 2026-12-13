#pragma once

#include <vector>

#include <mega_moe/layout/mega_moe.hpp>

#include "../fmt_compat.hpp"
#include "../jit/jit.hpp"

namespace mega_moe {

struct MegaMoEArgs {
    const layout::Workspace& workspace;

    void* buffer;
    const std::vector<int64_t>& sym_buffer_ptrs;
    void* y;
    int32_t* cumulative_local_expert_recv_stats;
    layout::Weights weights;
    uint32_t rank_idx;
    uint32_t num_tokens;
    float activation_clamp;
    float routed_scaling_factor;
};

static void launch_mega_moe(const MegaMoEArgs& args) {
    const auto& workspace = args.workspace;
    const auto& config = workspace.config;
    const auto code = format(R"(
#include <mega_moe/mega_moe.hpp>

static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&mega_moe::mega_moe_impl<{}, {}, {}, {}, {}, {}, {}>);
}}

)",
        config.num_ranks, config.num_experts, config.num_shared_experts, config.num_max_tokens_per_rank,
        config.num_topk, config.hidden, config.intermediate_hidden);
    if (runtime->get_dry_run()) {
        jit->compile_without_load("mega_moe", code);
        return;
    }
    const auto kernel = jit->compile("mega_moe", code);

    const auto stream = get_current_npu_stream();
    jit->launch(kernel, {.stream = stream, .num_blocks = kNumAICores},
                args.y, args.cumulative_local_expert_recv_stats, args.weights, args.num_tokens,
                args.activation_clamp, args.routed_scaling_factor,
                layout::SymBuffer<>(args.sym_buffer_ptrs, args.rank_idx));
}

} // namespace mega_moe
