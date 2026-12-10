import csv
import ctypes
import os
import sys
import tempfile
from collections import defaultdict
from collections.abc import Callable
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from statistics import median

__all__ = [
    'KernelProfile',
    'bench_msprof',
]


@dataclass
class KernelProfile:
    """Per-kernel profiling result with AIC and AIV pipe utilization in [0, 1]."""

    dur_ns: float
    aic_total_cycles: int = 0
    aic_mad: float = 0.0
    aic_scalar: float = 0.0
    aic_mte1: float = 0.0
    aic_mte2: float = 0.0
    aic_mte3: float = 0.0
    aic_fixpipe: float = 0.0
    aiv_total_cycles: int = 0
    aiv_vec: float = 0.0
    aiv_scalar: float = 0.0
    aiv_mte2: float = 0.0
    aiv_mte3: float = 0.0
    durations_us: tuple[float, ...] = ()
    aic_whole_mad: float = 0.0

    @property
    def dur_us(self) -> float:
        return self.dur_ns / 1000.0

    def tflops(self, flops: float) -> float:
        return flops / self.dur_ns / 1000.0

    def gbps(self, bytes_moved: float) -> float:
        return bytes_moved / self.dur_ns

    def __repr__(self) -> str:
        def _fmt(label: str, val: float):
            return f'{label}={val * 100:.1f}%' if val > 0.001 else None

        parts = [f'{self.dur_us:.1f}us']
        for item in (
                _fmt('mad', self.aic_mad),
                _fmt('aic_mte2', self.aic_mte2),
                _fmt('aic_mte1', self.aic_mte1),
                _fmt('aic_fix', self.aic_fixpipe),
                _fmt('aiv_vec', self.aiv_vec),
                _fmt('aiv_mte2', self.aiv_mte2),
                _fmt('aiv_mte3', self.aiv_mte3),
        ):
            if item:
                parts.append(item)
        return f'KernelProfile({", ".join(parts)})'


@contextmanager
def suppress_stdout_stderr(suppress: bool):
    if not suppress:
        yield
        return

    libc = ctypes.CDLL(None)
    libc.fflush.argtypes = [ctypes.c_void_p]
    libc.fflush.restype = ctypes.c_int
    sys.stdout.flush()
    sys.stderr.flush()
    libc.fflush(None)
    with open(os.devnull, 'w') as devnull:
        saved_stdout = os.dup(1)
        saved_stderr = os.dup(2)
        try:
            os.dup2(devnull.fileno(), 1)
            os.dup2(devnull.fileno(), 2)
            with redirect_stderr(devnull), redirect_stdout(devnull):
                yield
        finally:
            libc.fflush(None)
            os.dup2(saved_stdout, 1)
            os.dup2(saved_stderr, 2)
            os.close(saved_stdout)
            os.close(saved_stderr)


def _make_l2_flush_buffer():
    import torch

    properties = torch.npu.get_device_properties(torch.npu.current_device())
    num_bytes = 2 * properties.L2_cache_size
    return torch.empty(num_bytes // 4, dtype=torch.int32, device='npu')


def _parse_kernel_details_csv(prof_path: Path) -> dict[str, KernelProfile]:
    csv_files = list(prof_path.rglob('kernel_details.csv'))
    if not csv_files:
        raise FileNotFoundError(f'kernel_details.csv not found under {prof_path}')

    records: dict[str, list[dict[str, str]]] = defaultdict(list)
    with open(csv_files[0], newline='') as f:
        for row in csv.DictReader(f):
            name = row.get('Name', '').strip()
            if name:
                records[name].append(row)

    def number(row, column, convert=float):
        try:
            return convert(row.get(column) or 0)
        except (TypeError, ValueError):
            return 0

    def mean_column(rows, column, convert=float):
        return sum(number(row, column, convert) for row in rows) / len(rows)

    pipe_columns = {
        'aic_mad': 'aic_mac_ratio',
        'aic_scalar': 'aic_scalar_ratio',
        'aic_mte1': 'aic_mte1_ratio',
        'aic_mte2': 'aic_mte2_ratio',
        'aic_mte3': 'aic_mte3_ratio',
        'aic_fixpipe': 'aic_fixpipe_ratio',
        'aiv_vec': 'aiv_vec_ratio',
        'aiv_scalar': 'aiv_scalar_ratio',
        'aiv_mte2': 'aiv_mte2_ratio',
        'aiv_mte3': 'aiv_mte3_ratio',
    }
    for rows in records.values():
        rows.sort(key=lambda row: float(row['Start Time(us)']))

    return {
        name: KernelProfile(
            dur_ns=1000.0 * mean_column(rows, 'Duration(us)'),
            durations_us=tuple(float(row['Duration(us)']) for row in rows),
            aic_whole_mad=sum(
                number(row, 'aic_mac_ratio') * number(row, 'aicore_time(us)') / duration
                for row in rows
                if (duration := float(row['Duration(us)'])) > 0
            )
                          / len(rows),
            aic_total_cycles=int(mean_column(rows, 'aic_total_cycles', int)),
            aiv_total_cycles=int(mean_column(rows, 'aiv_total_cycles', int)),
            **{field: mean_column(rows, column) for field, column in pipe_columns.items()},
        )
        for name, rows in records.items()
    }


def rank_median_us(profile: KernelProfile, group, num_tests: int) -> float:
    """Take the median rank for each launch, then the median across launches."""
    import torch
    import torch.distributed as dist

    if len(profile.durations_us) != num_tests:
        raise RuntimeError(f'Expected {num_tests} kernel launches, got {len(profile.durations_us)}')
    if group.size() == 1:
        return median(profile.durations_us)
    durations = torch.tensor(profile.durations_us, dtype=torch.float64, device='npu')
    ranks = [torch.empty_like(durations) for _ in range(group.size())]
    dist.all_gather(ranks, durations, group=group)
    return median(median(launch) for launch in zip(*torch.stack(ranks).cpu().tolist()))


def _select_profiles(profiles: dict[str, KernelProfile], kernel_names, return_all_kernels: bool):
    if return_all_kernels:
        return profiles
    if isinstance(kernel_names, str):
        matched = {name: profile for name, profile in profiles.items() if kernel_names in name}
        if len(matched) != 1:
            summary = '\n'.join(f'  - {name}' for name in profiles) or '  (none)'
            raise RuntimeError(f"No unique kernel matching '{kernel_names}':\n{summary}")
        return next(iter(matched.values()))
    return [next((profile for name, profile in profiles.items() if query in name), None) for query in kernel_names]


def bench_msprof(
        fn,
        kernel_names: str | list[str] | None = None,
        num_warmups: int = 5,
        num_tests: int = 10,
        flush_l2: bool = True,
        barrier_comm_profiling: bool = False,
        barrier: Callable[[], None] | None = None,
        return_all_kernels: bool = False,
        suppress_verbose_output: bool = True,
        queue_guard_ms: int = 20,
) -> KernelProfile | list[KernelProfile | None] | dict[str, KernelProfile]:
    """Profile NPU kernel(s) with cold-L2 flush, cross-rank barrier alignment, and PMU pipe utilization."""
    if kernel_names is None and not return_all_kernels:
        raise ValueError('kernel_names is required unless return_all_kernels=True')
    if num_warmups < 0 or num_tests <= 0:
        raise ValueError('num_warmups must be non-negative and num_tests must be positive')

    import torch
    import torch_npu.profiler

    from mega_moe._C import npu_sleep

    npu_sleep(0)
    for _ in range(num_warmups):
        fn()
    torch.npu.synchronize()

    flush_buffer = _make_l2_flush_buffer() if flush_l2 else None
    profile_barrier = barrier if barrier_comm_profiling else None
    if barrier_comm_profiling and profile_barrier is None:
        import torch.distributed as dist

        dummy = torch.ones(1, dtype=torch.float32, device='npu')
        profile_barrier = partial(dist.all_reduce, dummy)

    def profile_fn():
        for _ in range(num_tests):
            if flush_buffer is not None:
                flush_buffer.zero_()
            if profile_barrier is not None:
                npu_sleep(queue_guard_ms * 50_000)  # Ascend 910C system counter runs at 50 MHz.
                profile_barrier()
            fn()

    old_work_path = os.environ.get('ASCEND_WORK_PATH')
    with tempfile.TemporaryDirectory(prefix=f'mm_bench_p{os.getpid()}_') as prof_dir:
        os.environ['ASCEND_WORK_PATH'] = prof_dir
        try:
            on_trace_ready = torch_npu.profiler.tensorboard_trace_handler(str(prof_dir))
            with suppress_stdout_stderr(suppress_verbose_output):
                with torch_npu.profiler.profile(
                        activities=[torch_npu.profiler.ProfilerActivity.NPU],
                        schedule=torch_npu.profiler.schedule(wait=0, warmup=0, active=1, repeat=1, skip_first=0),
                        on_trace_ready=on_trace_ready,
                        experimental_config=torch_npu.profiler._ExperimentalConfig(
                            profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
                            aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
                            l2_cache=False,
                            data_simplification=False,
                        ),
                ) as prof:
                    profile_fn()
                    torch.npu.synchronize()
                    prof.step()

                profiles = _parse_kernel_details_csv(Path(prof.prof_if.prof_path))
        finally:
            if old_work_path is None:
                os.environ.pop('ASCEND_WORK_PATH', None)
            else:
                os.environ['ASCEND_WORK_PATH'] = old_work_path

    return _select_profiles(profiles, kernel_names, return_all_kernels)
