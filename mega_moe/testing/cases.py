"""Shared inputs, reference computation, and distributed test setup."""

import argparse
import math
from itertools import product

import torch
import torch.distributed as dist

import mega_moe

from .envs import dist_print, init_dist


def make_w8_weights(
        shape: tuple[int, ...],
        seed: int,
        fast_npu: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate INT8 weights and per-channel FP32 scales for shared or routed experts."""
    if fast_npu:
        torch.npu.manual_seed(seed)
        if len(shape) == 3:
            w_q = torch.empty(shape, dtype=torch.int8, device='npu')
            for e0 in range(0, shape[0], 4):
                e1 = min(e0 + 4, shape[0])
                w_q[e0:e1].copy_(
                    torch.randint(
                        -127,
                        128,
                        (e1 - e0, shape[1], shape[2]),
                        dtype=torch.int8,
                        device='npu',
                    )
                )
        else:
            w_q = torch.randint(-127, 128, shape, dtype=torch.int8, device='npu')
        w_s = (torch.rand(shape[:-1], dtype=torch.float32, device='npu') * 0.001 + 0.0002).contiguous()
        return w_q, w_s

    gen = torch.Generator(device='cpu').manual_seed(seed)
    w_fp = torch.randn(shape, dtype=torch.float32, device='cpu', generator=gen) * (1.0 / math.sqrt(shape[-1]))
    scale = (w_fp.abs().amax(dim=-1).clamp_min(1e-6) / 127.0).to(torch.float32)
    w_q = torch.round(w_fp / scale.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
    return w_q.to('npu'), scale.to('npu')


def make_topk(
        num_tokens: int,
        num_topk: int,
        num_experts: int,
        seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if num_tokens == 0:
        return (
            torch.empty((0, num_topk), dtype=torch.int64, device='npu'),
            torch.empty((0, num_topk), dtype=torch.float32, device='npu'),
        )
    generator = torch.Generator(device='npu').manual_seed(seed)
    scores = torch.randn(
        (num_tokens, num_experts),
        dtype=torch.float32,
        device='npu',
        generator=generator,
    )
    topk_scores, topk_idx = torch.topk(scores, num_topk, dim=-1, sorted=False)
    return topk_idx.to(torch.int64).contiguous(), torch.softmax(topk_scores, dim=-1).contiguous()


def _clamped_swiglu_fp32(
        gate: torch.Tensor,
        up: torch.Tensor,
        limit: float | None,
) -> torch.Tensor:
    if limit is not None and math.isfinite(limit):
        gate = gate.clamp(max=limit)
        up = up.clamp(min=-limit, max=limit)
    return (gate * torch.sigmoid(gate)) * up


def _fp19_rne_cpu(s: torch.Tensor) -> torch.Tensor:
    bits = s.float().contiguous().view(torch.int32)
    abs_b = bits & 0x7FFFFFFF
    sign_b = bits & -0x80000000
    rne = (abs_b + 0x0FFF + ((abs_b >> 13) & 1)) & ~0x1FFF
    return torch.where(abs_b == 0, bits, sign_b | rne).view(torch.float32)


def _gather_experts(local_t: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
    if group.size() == 1:
        return local_t
    chunks = [torch.empty_like(local_t) for _ in range(group.size())]
    dist.all_gather(chunks, local_t.contiguous(), group=group)
    return torch.cat(chunks, dim=0)


def reference_w8a8_moe(
        x_bf16: torch.Tensor,
        x_q: torch.Tensor,
        x_s: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        all_l1_w: torch.Tensor,
        all_l1_s: torch.Tensor,
        all_l2_w: torch.Tensor,
        all_l2_s: torch.Tensor,
        shared_l1: tuple[torch.Tensor, torch.Tensor] | None,
        shared_l2: tuple[torch.Tensor, torch.Tensor] | None,
        activation_clamp: float | None,
        routed_scaling_factor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute 910C Fixpipe-VDEQF16 quantized reference and IEEE-754 FP32 reference."""
    out_device = x_bf16.device
    num_tokens, hidden = x_bf16.shape
    if num_tokens == 0:
        empty = torch.empty_like(x_bf16)
        return empty, empty

    vdeq_post = 16.0
    x_bf16_c, x_q_c, x_s_c = x_bf16.cpu(), x_q.cpu(), x_s.cpu()
    topk_idx_c, topk_weights_c = topk_idx.cpu(), topk_weights.cpu()
    all_l1_w_c, all_l1_s_c = all_l1_w.cpu(), all_l1_s.cpu()
    all_l2_w_c, all_l2_s_c = all_l2_w.cpu(), all_l2_s.cpu()

    num_experts, two_i, _ = all_l1_w_c.shape
    inter = two_i // 2
    x_fp = x_bf16_c.float()

    acc_quant = torch.zeros((num_tokens, hidden), dtype=torch.float32, device='cpu')
    acc_bf16 = torch.zeros((num_tokens, hidden), dtype=torch.float32, device='cpu')

    for e in range(num_experts):
        mask = topk_idx_c == e
        if not mask.any():
            continue
        tok_ids, slot_ids = torch.nonzero(mask, as_tuple=True)
        rw = topk_weights_c[tok_ids, slot_ids].unsqueeze(-1) * routed_scaling_factor
        w1_q_f, w2_q_f = all_l1_w_c[e].float(), all_l2_w_c[e].float()
        w1_fp = w1_q_f * all_l1_s_c[e].unsqueeze(-1)
        w2_fp = w2_q_f * all_l2_s_c[e].unsqueeze(-1)
        s1_vdeq = _fp19_rne_cpu(all_l1_s_c[e] / vdeq_post)
        s2_vdeq = _fp19_rne_cpu(all_l2_s_c[e] / vdeq_post)

        l1_q = ((x_q_c[tok_ids].float() @ w1_q_f.t()) * s1_vdeq).to(torch.float16).float() * (
                x_s_c[tok_ids] * vdeq_post
        ).unsqueeze(-1)
        sw_q_bf16 = _clamped_swiglu_fp32(l1_q[:, :inter], l1_q[:, inter:], activation_clamp).to(torch.bfloat16)
        a2_q, s_a2 = mega_moe.quantize_per_token_int8(sw_q_bf16)
        l2_q = ((a2_q.float() @ w2_q_f.t()) * s2_vdeq).to(torch.float16).float() * (s_a2 * vdeq_post).unsqueeze(-1)
        acc_quant.index_add_(0, tok_ids, (l2_q * rw).to(torch.bfloat16).float())

        l1_f = x_fp[tok_ids] @ w1_fp.t()
        sw_f = _clamped_swiglu_fp32(l1_f[:, :inter], l1_f[:, inter:], activation_clamp)
        acc_bf16.index_add_(0, tok_ids, (sw_f @ w2_fp.t()) * rw)

    if shared_l1 is not None and shared_l2 is not None:
        sw1_q, sw1_s = shared_l1[0].cpu(), shared_l1[1].cpu()
        sw2_q, sw2_s = shared_l2[0].cpu(), shared_l2[1].cpu()
        s_inter = sw1_q.size(0) // 2
        sw1_q_f, sw2_q_f = sw1_q.float(), sw2_q.float()
        sw1_fp = sw1_q_f * sw1_s.unsqueeze(-1)
        sw2_fp = sw2_q_f * sw2_s.unsqueeze(-1)
        ss1_vdeq = _fp19_rne_cpu(sw1_s / vdeq_post)
        ss2_vdeq = _fp19_rne_cpu(sw2_s / vdeq_post)

        sl1_q = ((x_q_c.float() @ sw1_q_f.t()) * ss1_vdeq).to(torch.float16).float() * (x_s_c * vdeq_post).unsqueeze(-1)
        ssw_q_bf16 = _clamped_swiglu_fp32(sl1_q[:, :s_inter], sl1_q[:, s_inter:], activation_clamp).to(torch.bfloat16)
        sa2_q, ss_a2 = mega_moe.quantize_per_token_int8(ssw_q_bf16)
        acc_quant += ((sa2_q.float() @ sw2_q_f.t()) * ss2_vdeq).to(torch.float16).float() * (
                ss_a2 * vdeq_post
        ).unsqueeze(-1)

        sl1_f = x_fp @ sw1_fp.t()
        ssw_f = _clamped_swiglu_fp32(sl1_f[:, :s_inter], sl1_f[:, s_inter:], activation_clamp)
        acc_bf16 += ssw_f @ sw2_fp.t()

    return acc_quant.to(torch.bfloat16).to(out_device), acc_bf16.to(torch.bfloat16).to(out_device)


def query_910c_hw_specs() -> tuple[str, int, float, float]:
    props = torch.npu.get_device_properties(torch.npu.current_device())
    soc_name = getattr(props, 'name', 'Ascend910C')
    num_aic = int(getattr(props, 'cube_core_num', 24) or 24)
    prop_freq = getattr(props, 'clock_rate', 0)
    aic_mhz = (float(prop_freq) / 1000.0 if prop_freq > 10000 else float(prop_freq)) if prop_freq > 0 else 1800.0
    peak_int8_tflops = num_aic * 16384.0 * (aic_mhz / 1e6)
    return soc_name, num_aic, aic_mhz, peak_int8_tflops


class MegaMoECase:
    """Own one model configuration's SymmBuffer, weights, inputs, and fused/reference runners."""

    def __init__(
            self,
            group: dist.ProcessGroup,
            hidden: int,
            intermediate_hidden: int,
            num_experts: int,
            num_topk: int,
            num_max_tokens_per_rank: int,
            num_shared_experts: int = 0,
            activation_clamp: float | None = 7.0,
            routed_scaling_factor: float = 1.0,
            with_reference: bool = True,
            base: mega_moe.SymmBuffer | None = None,
            weight_cache: dict | None = None,
    ):
        rank_idx, num_ranks = group.rank(), group.size()
        assert num_experts % num_ranks == 0
        num_experts_per_rank = num_experts // num_ranks
        self.buffer = mega_moe.SymmBuffer(
            group,
            num_experts,
            num_max_tokens_per_rank,
            num_topk,
            hidden,
            intermediate_hidden,
            num_shared_experts=num_shared_experts,
            base=base,
        )
        self.activation_clamp = activation_clamp
        self.routed_scaling_factor = routed_scaling_factor

        cache_key = (
            num_experts,
            hidden,
            intermediate_hidden,
            num_shared_experts,
            with_reference,
        )
        if weight_cache is not None and weight_cache.get('key') == cache_key:
            (
                self.transformed_l1_weights,
                self.transformed_l2_weights,
                self.transformed_shared_l1_weights,
                self.transformed_shared_l2_weights,
                self.all_l1,
                self.all_l2,
                self.shared_l1_raw,
                self.shared_l2_raw,
            ) = weight_cache['val']
            return

        if weight_cache is not None:
            weight_cache.clear()
            torch.npu.empty_cache()

        fast_npu = not with_reference
        l1_raw = make_w8_weights(
            (num_experts_per_rank, 2 * intermediate_hidden, hidden),
            20000 + rank_idx,
            fast_npu=fast_npu,
        )
        l2_raw = make_w8_weights(
            (num_experts_per_rank, hidden, intermediate_hidden),
            21000 + rank_idx,
            fast_npu=fast_npu,
        )
        self.transformed_l1_weights, self.transformed_l2_weights = mega_moe.transform_weights_for_mega_moe(
            l1_raw, l2_raw
        )

        self.shared_l1_raw = self.shared_l2_raw = None
        self.transformed_shared_l1_weights = self.transformed_shared_l2_weights = None
        if num_shared_experts:
            shared_inter = num_shared_experts * intermediate_hidden
            self.shared_l1_raw = make_w8_weights((2 * shared_inter, hidden), 24000, fast_npu=fast_npu)
            self.shared_l2_raw = make_w8_weights((hidden, shared_inter), 25000, fast_npu=fast_npu)
            self.transformed_shared_l1_weights, self.transformed_shared_l2_weights = (
                mega_moe.transform_weights_for_mega_moe(self.shared_l1_raw, self.shared_l2_raw)
            )

        if with_reference:
            self.all_l1 = (
                _gather_experts(l1_raw[0], group),
                _gather_experts(l1_raw[1], group),
            )
            self.all_l2 = (
                _gather_experts(l2_raw[0], group),
                _gather_experts(l2_raw[1], group),
            )
        else:
            self.all_l1 = self.all_l2 = None
            self.shared_l1_raw = self.shared_l2_raw = None
        del l1_raw, l2_raw

        if weight_cache is not None:
            weight_cache['key'] = cache_key
            weight_cache['val'] = (
                self.transformed_l1_weights,
                self.transformed_l2_weights,
                self.transformed_shared_l1_weights,
                self.transformed_shared_l2_weights,
                self.all_l1,
                self.all_l2,
                self.shared_l1_raw,
                self.shared_l2_raw,
            )

    def create_inputs(
            self,
            num_tokens: int,
            seed_offset: int = 0,
            invalid_routes: bool = False,
    ):
        buffer = self.buffer
        rank_idx = buffer.group.rank()
        torch.npu.manual_seed(22000 + seed_offset + rank_idx * 97 + num_tokens)
        self.x_bf16 = torch.randn((num_tokens, buffer.hidden), dtype=torch.bfloat16, device='npu') * 0.5
        self.x_q, self.x_s = buffer.quantize_and_fill_x(self.x_bf16)

        self.topk_idx, self.topk_weights = make_topk(
            num_tokens,
            buffer.num_topk,
            buffer.num_experts,
            23000 + seed_offset + rank_idx * 97 + num_tokens,
        )
        if invalid_routes and num_tokens > 0:
            self.topk_idx[::7, -1] = self.topk_idx[::7, 0]
            self.topk_idx[::5, 0] = -1
            self.topk_weights[::5, 0] = 0.0
        if num_tokens > 0:
            buffer.topk_idx[:num_tokens].copy_(self.topk_idx)
            buffer.topk_weights[:num_tokens].copy_(self.topk_weights)
        self.y = torch.empty((num_tokens, buffer.hidden), dtype=torch.bfloat16, device='npu')

    def run_fused(
            self,
            cumulative_local_expert_recv_stats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        mega_moe.w8a8_mega_moe(
            self.y,
            self.transformed_l1_weights,
            self.transformed_l2_weights,
            self.buffer,
            shared_l1_weights=self.transformed_shared_l1_weights,
            shared_l2_weights=self.transformed_shared_l2_weights,
            cumulative_local_expert_recv_stats=cumulative_local_expert_recv_stats,
            activation_clamp=self.activation_clamp,
            routed_scaling_factor=self.routed_scaling_factor,
        )
        return self.y

    def run_reference(self) -> tuple[torch.Tensor, torch.Tensor]:
        return reference_w8a8_moe(
            self.x_bf16,
            self.x_q,
            self.x_s,
            self.topk_idx,
            self.topk_weights,
            self.all_l1[0],
            self.all_l1[1],
            self.all_l2[0],
            self.all_l2[1],
            self.shared_l1_raw,
            self.shared_l2_raw,
            activation_clamp=self.activation_clamp,
            routed_scaling_factor=self.routed_scaling_factor,
        )

    def destroy(self):
        self.buffer.destroy()


def make_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--num-processes', type=int, default=8)
    parser.add_argument('--hidden', type=int, nargs='+', required=True)
    parser.add_argument('--intermediate-hidden', type=int, nargs='+', required=True)
    parser.add_argument('--num-experts', type=int, nargs='+', default=[64])
    parser.add_argument('--num-topk', type=int, nargs='+', default=[8])
    parser.add_argument('--num-tokens', type=int, nargs='+', required=True)
    parser.add_argument('--num-shared-experts', type=int, nargs='+', default=[1])
    parser.add_argument('--num-max-tokens-per-rank', type=int, nargs='+', default=[None])
    parser.add_argument('--activation-clamp', type=float, nargs='+', default=[7.0])
    parser.add_argument('--routed-scaling-factor', type=float, nargs='+', default=[1.0])
    parser.add_argument('--master-port', type=int, default=18461)
    return parser


def build_configs(args) -> list[tuple]:
    """Pair H/I sizes and expand the remaining command-line dimensions."""
    hidden, intermediate_hidden = args.hidden, args.intermediate_hidden
    lengths = (len(hidden), len(intermediate_hidden))
    num_shapes = max(lengths)
    if any(length not in (1, num_shapes) for length in lengths):
        raise ValueError('H/I lists must have equal lengths, or one value for broadcasting')
    shapes = list(
        zip(
            hidden * num_shapes if len(hidden) == 1 else hidden,
            intermediate_hidden * num_shapes if len(intermediate_hidden) == 1 else intermediate_hidden,
        )
    )
    return [
        (shape, experts, topk, tokens, shared, capacity, clamp, r_scale)
        for shared, shape, experts, topk, tokens, capacity, clamp, r_scale in product(
            args.num_shared_experts,
            shapes,
            args.num_experts,
            args.num_topk,
            args.num_tokens,
            args.num_max_tokens_per_rank,
            args.activation_clamp,
            args.routed_scaling_factor,
        )
    ]


def run_cases(local_rank: int, args, run_case, with_reference: bool):
    """Run the requested cases with shared distributed setup and buffer allocation."""
    torch.set_num_threads(4)
    rank, num_ranks, group = init_dist(local_rank, args.num_processes)
    soc_name, num_aic, aic_mhz, peak_tflops = query_910c_hw_specs()

    def buffer_size(cfg):
        (hidden, inter), experts, topk, tokens, shared, capacity, *_ = cfg
        cap = max(tokens, 1) if capacity is None else capacity
        return mega_moe._C.get_symm_buffer_size_for_mega_moe(
            num_ranks, experts, cap, topk, hidden, inter, 'w8a8', 'swiglu', shared
        )[0]

    (hidden, inter), experts, topk, tokens, shared, capacity, *_ = max(args.configs, key=buffer_size)
    base_cap = max(tokens, 1) if capacity is None else capacity
    base = mega_moe.SymmBuffer(
        group, experts, base_cap, topk, hidden, inter, num_shared_experts=shared
    )

    if rank == 0:
        print(
            f'[910C W8A8 MegaMoE | {soc_name}] {num_ranks} rank(s), '
            f'SymmBuffer={base.num_bytes / (1024 ** 2):.1f} MiB, {num_aic} AIC @ {aic_mhz:.0f} MHz '
            f'({peak_tflops:.1f} TFLOPS/die), {len(args.configs)} cases',
            flush=True,
        )

    weight_cache: dict = {}
    try:
        case_width = len(str(len(args.configs)))
        for idx, config in enumerate(args.configs, 1):
            (
                (hidden, inter),
                num_experts,
                num_topk,
                tokens,
                shared,
                capacity,
                clamp,
                r_scale,
            ) = config
            cap = max(tokens, 1) if capacity is None else capacity
            header = (
                f'[{idx:>{case_width}}/{len(args.configs)}] H/I={hidden:4d}/{inter:4d} | E={num_experts:3d} | '
                f'topk={num_topk:2d} | shared={shared} | tokens={tokens:5d}'
            )
            if rank == 0:
                print(f'{header} | ', end='', flush=True)

            case = MegaMoECase(
                group,
                hidden,
                inter,
                num_experts,
                num_topk,
                cap,
                shared,
                activation_clamp=clamp,
                routed_scaling_factor=r_scale,
                with_reference=with_reference,
                base=base,
                weight_cache=weight_cache,
            )
            try:
                dist_print(run_case(case, args, tokens), once_in_node=True)
            finally:
                case.destroy()
                del case
                torch.npu.empty_cache()

    finally:
        weight_cache.clear()
        base.destroy()
        dist.destroy_process_group()
