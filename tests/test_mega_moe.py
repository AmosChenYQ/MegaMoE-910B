import os
from functools import partial

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from mega_moe.testing.cases import MegaMoECase, build_configs, make_parser, run_cases

QUANT_DIFF_THRESHOLD = 5.0e-3
BF16_DIFF_THRESHOLD = 3.5e-2


def rel_l2_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    if actual.numel() == 0:
        return 0.0
    a, b = actual.float(), expected.float()
    denom = b.norm().item()
    return (a - b).abs().max().item() if denom < 1e-30 else (a - b).norm().item() / denom


def check_correctness(
    case: MegaMoECase,
    num_runs: int,
    num_tokens: int,
    invalid_routes: bool = False,
) -> tuple[float, float]:
    buffer = case.buffer
    group = buffer.group
    stats = torch.arange(buffer.num_experts // group.size(), device='npu', dtype=torch.int32) + 17
    expected_stats = stats.clone()
    references: dict[int, tuple[torch.Tensor, torch.Tensor, float, float]] = {}
    max_q_diff = max_bf16_diff = 0.0

    for run_idx in range(num_runs + 1):
        seed_offset = run_idx % 2 if run_idx < num_runs else 0
        case.create_inputs(num_tokens, seed_offset=seed_offset, invalid_routes=invalid_routes)
        case.y.fill_(float('nan'))
        output = case.run_fused(stats)
        torch.npu.synchronize()
        assert torch.isfinite(output).all().item(), 'nonfinite MegaMoE output'

        if seed_offset not in references:
            quant_ref, bf16_ref = case.run_reference()
            torch.npu.synchronize()
            q_diff = rel_l2_error(output, quant_ref)
            f_diff = rel_l2_error(output, bf16_ref)
            assert q_diff < QUANT_DIFF_THRESHOLD, f'quant_ref rel_L2={q_diff:.2e} >= {QUANT_DIFF_THRESHOLD:.2e}'
            assert f_diff < BF16_DIFF_THRESHOLD, f'bf16_ref rel_L2={f_diff:.2e} >= {BF16_DIFF_THRESHOLD:.2e}'

            valid_topk = case.topk_idx.cpu().flatten()
            valid_topk = valid_topk[(valid_topk >= 0) & (valid_topk < buffer.num_experts)]
            recv_counts = torch.bincount(valid_topk, minlength=buffer.num_experts).to(
                device='npu', dtype=torch.int32
            )
            if group.size() > 1:
                dist.all_reduce(recv_counts, group=group)
            recv_counts = recv_counts.reshape(group.size(), -1)[group.rank()]
            references[seed_offset] = (
                output.view(torch.int16).clone(),
                recv_counts,
                q_diff,
                f_diff,
            )

        expected_bits, recv_counts, q_diff, f_diff = references[seed_offset]
        expected_stats += recv_counts
        max_q_diff = max(max_q_diff, q_diff)
        max_bf16_diff = max(max_bf16_diff, f_diff)
        assert torch.equal(output.view(torch.int16), expected_bits), f'non-deterministic output in run {run_idx + 1}'
        assert torch.equal(stats, expected_stats), 'cumulative_local_expert_recv_stats mismatch'

    err_t = torch.tensor([max_q_diff, max_bf16_diff], dtype=torch.float32, device='npu')
    if group.size() > 1:
        dist.all_reduce(err_t, op=dist.ReduceOp.MAX, group=group)
    return tuple(err_t.cpu().tolist())


def check_case(case, args, num_tokens):
    q_diff, f_diff = check_correctness(case, args.num_correctness_tests, num_tokens, args.invalid_routes)
    return f'PASS (q_err={q_diff:.5f}, bf16_err={f_diff:.5f})'


def main():
    parser = make_parser('W8A8 MegaMoE correctness')
    parser.add_argument('--num-correctness-tests', type=int, default=2)
    parser.add_argument(
        '--invalid-routes',
        action='store_true',
        help='include duplicate and invalid expert IDs',
    )
    args = parser.parse_args()
    if args.num_processes < 1 or args.num_correctness_tests < 1:
        parser.error('process and correctness test counts must be positive')
    args.configs = build_configs(args)
    os.environ['MASTER_PORT'] = str(args.master_port)
    worker = partial(run_cases, run_case=check_case, with_reference=True)
    mp.spawn(worker, args=(args,), nprocs=args.num_processes)


if __name__ == '__main__':
    main()
