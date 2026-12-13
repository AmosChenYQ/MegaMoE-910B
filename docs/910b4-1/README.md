# MegaMoE on Ascend 910B4-1

Validation of the W8A8 fused MegaMoE kernel on a single 910B4-1 host, 2026-12-13. Five
correctness cases pass across one and two cards, and one EP2 configuration was benchmarked.
All of it is synthetic input; no model was served.

The result is bounded by the die and the software versions below. It is not a 910C
measurement, and the numbers are not comparable to the 910C EP16 tables in the top-level
README.

## Why the kernel needed changes

The kernel is compiled twice: a host extension at `pip install` time, and the device kernel
at first use through the DeepJIT/bisheng path. Three properties of the 910B4-1 environment
required source changes rather than configuration.

| Difference | Consequence |
|---|---|
| 20 AI cores instead of 24 | `kNumAICores` sizes the scheduler stride, the workspace layout and the launch block count, all baked into the generated kernel. `set_num_sms` cannot change them, so the count became a compile-time parameter (`MEGA_MOE_NUM_AIC`). |
| CANN 9.1.0 instead of 9.2 | MMAD unit flags are a plain `uint8_t`, Fixpipe shares `QuantMode_t`, the atomic intrinsics are named `asc_set_atomic_add_int()/asc_set_atomic_none()`, and there is no single-line UB DCCI. Mapped in `mega_moe/ascend/cann_compat.hpp` behind `MEGA_MOE_CANN_91=1`. |
| GCC 11.4, torch 2.10, no libdw | Host formatting uses the Torch-bundled `fmt`; `ProcessGroup::hasBackendForDeviceType()` and `all_gather_single()` were replaced in torch 2.10; DeepJIT's elfutils-based unwinding is removed in `patches/910b/deep-jit-cann91.patch`. |

The build switches are documented in the top-level README's "Building for Ascend 910B4-1"
section. Defaults reproduce the 910C build exactly.

## Environment

| Item | Value |
|---|---|
| Host | aarch64, driver 25.5.1, physical cards 6 and 7, 64 GB HBM per card |
| Device | Ascend910B4-1, 20 Cube / 40 Vector, JIT arch `dav-2201` |
| Image | `quay.io/ascend/vllm-ascend:v0.30.0rc1` |
| Image ID | `sha256:b1f5d0374736026b9c56c6b9edcec3b6016b5c9c368d91b3126185f7df006cba` |
| Container | Ubuntu 22.04.5, CANN 9.1.0, GCC 11.4, Python 3.12.13 |
| Framework | torch 2.10.0+cpu, torch_npu 2.10.0.post4 |
| Kernel source | this repository, `30e069c` plus the 910B4-1 changes |

## Running it

`bash run.sh <npu-id-1> <npu-id-2>` builds from the checkout in this container and runs the
three stages below. The container has no external network and builds the HCCL process group
over loopback, so no proxy or download is needed. The image must already be present and the
two cards idle; confirm with `npu-smi info` first.

The script checks the die name and core counts before building, applies the 910B4-1 build
settings, compiles the extension, then runs EP1, EP2 and an EP2 benchmark. Any failing stage
exits non-zero.

## Correctness

Fixed hidden=4096, intermediate=2048, SwiGLU. `E` is the global routed expert count; the
shared column is the number of shared experts. Both error columns are the relative L2 error
printed by `tests/test_mega_moe.py`. Each case runs two random inputs and then replays the
first, checking finite values, bit-identical replay and the accumulated per-expert receive
counters. Multi-rank rows take the worst error across ranks.

| EP | E | Top-K | Shared | Tokens/card | vs quantized ref | vs BF16 ref | Result |
|---:|---:|---:|---:|---:|---:|---:|:---|
| 1 | 8 | 2 | 0 | 32 | 0.00058 | 0.02564 | PASS |
| 2 | 16 | 8 | 0 | 32 | 0.00113 | 0.02551 | PASS |
| 2 | 16 | 8 | 0 | 128 | 0.00092 | 0.02493 | PASS |
| 2 | 16 | 8 | 1 | 32 | 0.00090 | 0.02491 | PASS |
| 2 | 16 | 8 | 1 | 128 | 0.00076 | 0.02503 | PASS |

The original thresholds are unchanged: relative L2 below 0.005 against the quantized
reference and below 0.035 against BF16. EP2 capacity is fixed at 128 tokens per card. Device
reports of a 910C name and a default 1800 MHz clock are the kernel's own print fallbacks; the
die is identified from device attributes.

## Performance

The last configuration above, measured by `tests/bench_mega_moe.py`: cold L2, 3 warmups,
7 samples, taking the median of the two ranks per launch and then the median across launches.
**570.00 µs**, which the script converts to **101.7 TFLOPS/card** from the per-card average
logical work. Weights and inputs for this run are generated separately from the correctness
cases. Compilation, model serving and network requests are not included.

A repeat in a fresh container gave 568.57 µs and 102.0 TFLOPS/card. This is a single EP2
point at 128 tokens per card; it does not extrapolate to EP16 and was not compared against
the vLLM-Ascend path on the same die.

## Adaptation notes and known issues

- **Core count.** `kNumAICores` went from 24 to 20, so `kNumAIVs` follows to 40. The
  assertion in `csrc/apis/mega_moe.hpp` that `get_num_sms() == kNumAICores` is deliberately
  kept: it catches a host built for one count running on a die with another. Calling
  `set_num_sms` alone cannot substitute, because workspace and scheduler layout are sized
  from the constant.
- **UB DCCI.** The first single-card run failed with 507015, an AIV scalar access beyond the
  on-chip buffer. Rebuilding with DWARF 4 and comparing `.text` hashes put the fault address
  `0x1be8` next to `atomic_add_gm`. Switching to batched accumulation moved the same fault
  next to `store_gm`; moving the UB slot did not help either. Both experiments were backed
  out. Replacing the single-line UB DCCI with `asc_dcci_entire_ub()` fixed it. **This
  establishes that the whole-UB flush works for these cases, not why the per-line form
  failed** — compiler, runtime or hardware differences are all still open, and the extra
  cost of flushing the whole UB is not measured.
- **Formatting.** Host code goes through `csrc/fmt_compat.hpp`; `-O1` applies to the host
  extension only, while bisheng still compiles the device side at `-O2`.
- **Stub generation.** `scripts.generate_pyi` is imported inside `build_py` rather than at
  module scope, so `build_ext --inplace` works without tree-sitter installed. Only
  `build_ext --inplace` was exercised this way.
- **Expected log noise.** Hostname resolution warnings under the isolated network, NPU
  allocator 32-byte padding notes and compiler warnings. Acceptance checks each case's PASS
  line, the benchmark output and the exit code rather than a clean log.

## Not covered

Multi-host EP8/EP16, real-model integration, long-run stability and speedup against the
existing vLLM-Ascend implementation were not tested here. The `experiments/` scripts exercise
EP8 and EP16 on this die, but they are measurement harnesses for the prototype, not part of
the kernel's test suite.
