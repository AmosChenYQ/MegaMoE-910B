import os
from functools import partial

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from mega_moe.testing import bench_msprof
from mega_moe.testing.bench import rank_median_us
from mega_moe.testing.cases import (
    MegaMoECase,
    build_configs,
    make_parser,
    query_910c_hw_specs,
    run_cases,
)


def benchmark(case: MegaMoECase, args, num_tokens: int) -> str:
    buffer = case.buffer
    group = buffer.group
    case.create_inputs(num_tokens)
    _, num_aic, default_mhz, _ = query_910c_hw_specs()
    num_warmups = args.warmups if args.warmups is not None else (2 if num_tokens >= 4096 else 4)
    num_tests = args.iters if args.iters is not None else (3 if num_tokens >= 4096 else 5)

    dummy = torch.ones(1, dtype=torch.float32, device='npu')
    barrier_fn = partial(dist.all_reduce, dummy, group=group) if group.size() > 1 else None

    prof = bench_msprof(
        case.run_fused,
        kernel_names='mega_moe_impl',
        num_warmups=num_warmups,
        num_tests=num_tests,
        barrier_comm_profiling=group.size() > 1,
        barrier=barrier_fn,
        queue_guard_ms=args.queue_guard_ms,
    )
    fused_us = rank_median_us(prof, group, num_tests)

    hidden = buffer.hidden
    intermediate = buffer.intermediate_hidden
    shared = buffer.num_shared_experts
    recv_counts = buffer.expert_recv_count.cpu()
    num_recv_tokens = int(recv_counts.sum())
    num_touched_experts = int((recv_counts.sum(dim=0) > 0).sum())
    flops = 6.0 * hidden * intermediate * (num_recv_tokens + num_tokens * shared)

    # Logical HBM model: INT8 weights once per active expert + INT8/BF16 activation traffic
    num_hbm_bytes = 3.0 * hidden * intermediate * num_touched_experts
    num_hbm_bytes += num_recv_tokens * (3.0 * hidden + 2.0 * intermediate)
    if shared and num_tokens:
        num_hbm_bytes += 3.0 * hidden * intermediate * shared
        num_hbm_bytes += num_tokens * (3.0 * hidden + 2.0 * intermediate * shared)

    # Remote INT8 pulls + BF16 pushes
    num_remote_tokens = num_recv_tokens - int(recv_counts[group.rank()].sum())
    num_comm_bytes = num_remote_tokens * hidden * 3.0

    pmu_mhz = (
        (prof.aic_total_cycles / (num_aic * prof.dur_us))
        if (prof.aic_total_cycles > 0 and prof.dur_us > 0)
        else default_mhz
    )
    local_stats = torch.tensor(
        [
            prof.dur_us,
            flops,
            num_hbm_bytes,
            num_comm_bytes,
            prof.aic_whole_mad,
            prof.aic_mte1,
            prof.aic_mte2,
            prof.aic_fixpipe,
            prof.aiv_vec,
            prof.aiv_mte2,
            prof.aiv_mte3,
            prof.aiv_scalar,
            pmu_mhz,
        ],
        dtype=torch.float32,
        device='npu',
    )
    rank_stats = [torch.empty_like(local_stats) for _ in range(group.size())]
    if group.size() > 1:
        dist.all_gather(rank_stats, local_stats, group=group)
    else:
        rank_stats[0].copy_(local_stats)
    mat = torch.stack(rank_stats).cpu().double()

    averages = mat.mean(dim=0).tolist()
    eff_mhz = averages[12] if averages[12] > 500 else default_mhz
    eff_peak_tflops = num_aic * 16384.0 * (eff_mhz / 1e6)
    tflops = averages[1] / fused_us / 1e6
    comp_util = 100.0 * tflops / eff_peak_tflops

    result = (
        f'{fused_us:8.2f} us | {tflops:5.1f} TFLOPS ({comp_util:4.1f}%@{eff_mhz:4.0f}M) | '
        f'HBM {averages[2] / fused_us / 1e3:6.1f} GB/s | '
        f'Comm {averages[3] / fused_us / 1e3:5.1f} GB/s | '
        f'AIC {averages[4] * 100:4.1f}/{averages[5] * 100:4.1f}/'
        f'{averages[6] * 100:4.1f}/{averages[7] * 100:4.1f} | '
        f'AIV {averages[8] * 100:4.1f}/{averages[9] * 100:4.1f}/'
        f'{averages[10] * 100:4.1f}/{averages[11] * 100:4.1f}'
    )
    return result


def main():
    parser = make_parser('W8A8 MegaMoE performance')
    parser.add_argument('--warmups', type=int, default=None)
    parser.add_argument('--iters', type=int, default=None)
    parser.add_argument('--queue-guard-ms', type=int, default=500)
    args = parser.parse_args()
    if (
        args.num_processes < 1
        or (args.warmups is not None and args.warmups < 0)
        or (args.iters is not None and args.iters < 1)
        or args.queue_guard_ms < 0
    ):
        parser.error('process/iteration counts must be positive and warmups nonnegative')
    args.configs = build_configs(args)
    os.environ['MASTER_PORT'] = str(args.master_port)
    worker = partial(
        run_cases,
        run_case=benchmark,
        with_reference=False,
    )
    mp.spawn(worker, args=(args,), nprocs=args.num_processes)


if __name__ == '__main__':
    main()
