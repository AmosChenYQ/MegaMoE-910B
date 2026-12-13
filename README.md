# MegaMoE-910C

MegaMoE-910C is a lightweight, high-performance fused W8A8 MegaMoE kernel for the HUAWEI Ascend 910C (`dav-2201`)
platform. It fuses EP dispatch, W8A8 Linear1, SwiGLU, W8A8 Linear2, optional shared experts, and EP combine into a
single kernel, with APIs, layout conventions, and development workflow aligned
with [DeepGEMM-Ascend](https://github.com/deepseek-ai/DeepGEMM-Ascend).

## Quick Start

### Requirements

- HUAWEI Ascend 910C (`dav-2201`), or a 910B4-1 die with the settings described below
- CANN 9.2.0 toolkit providing `bin/bisheng`, `bin/ld.lld` (CANN 9.1.0 is also supported)
- Torch NPU package `torch_npu`
- Python 3.10 or higher
- Compilers and standard libraries with C++20 `<format>` support
- `tree-sitter` and `tree-sitter-cpp`, used to generate Python type stubs when building from source

### Development

```bash
# Submodule must be cloned
git clone --recursive https://github.com/deepseek-ai/MegaMoE-910C.git
cd MegaMoE-910C

# Build the C++ extension and link into mega_moe/
./develop.sh
```

### Installation

```bash
git submodule update --init --recursive
pip install . --no-build-isolation
```

### Building for Ascend 910B4-1

The kernel also builds for the 20-core Ascend 910B4-1 die. The supported combination is the one
that was validated, and only that one: CANN 9.1.0, GCC 11.4, torch 2.10.0+cpu and torch_npu
2.10.0.post4. No other toolkit or framework version has been tested.

```bash
export MEGA_MOE_NUM_AIC=20          # die topology; 24 is the 910C default
export MEGA_MOE_HOST_OPT='-O1'      # GCC 11 host build
export MEGA_MOE_FMT_HEADER_ONLY=1   # use the fmt shipped with Torch instead of <format>
export MEGA_MOE_JIT_FLAGS='-DMEGA_MOE_CANN_91=1'
export MEGA_MOE_DEEP_JIT_PATCH=910b # stage the DeepJIT header patches for this toolkit
python3 setup.py build_ext --inplace
```

Each variable has a default that reproduces the 910C build, so omitting all of them changes
nothing. What each one does:

| Variable | Default | Effect |
|---|---|---|
| `MEGA_MOE_NUM_AIC` | `24` | AI cores per die. Sizes the scheduler stride, workspace layout and launch block count. The host value is forwarded to the device JIT compiler automatically. |
| `MEGA_MOE_HOST_OPT` | `-O3` | Host optimization level. Only the host extension is affected; device kernels are always compiled by bisheng at `-O2`. |
| `MEGA_MOE_FMT_HEADER_ONLY` | `0` | Uses the header-only `fmt` bundled with Torch for host-side formatting, for toolchains without a usable `<format>`. |
| `MEGA_MOE_JIT_FLAGS` | unset | Extra space-separated bisheng flags. `-DMEGA_MOE_CANN_91=1` enables the CANN 9.1 device API names in `mega_moe/ascend/cann_compat.hpp`. |
| `MEGA_MOE_DEEP_JIT_PATCH` | `910c` | Which DeepJIT header patches to stage: `910c` applies `patches/deep-jit-910c.patch`, `910b` applies `patches/910b/*.patch`, `all` applies both. |

`MEGA_MOE_NUM_AIC` must match the die that actually runs the kernel. It is a compile-time
constant, not a runtime setting: `set_num_sms` cannot substitute for it, because the workspace
layout and the scheduler stride are sized from it.

Two limits are worth stating explicitly. The whole-UB DCCI used on the CANN 9.1 path is a
functional substitute for the per-line flush, arrived at empirically; its extra cost is not
measured, and the underlying difference between the two toolkits is not identified. Validation
covered single-host EP1/EP2 correctness and one EP2 performance point; multi-host EP8/EP16, real
model integration and long-run stability were exercised only by the separate experiment scripts
and are not covered by the kernel's own test suite.

## Interfaces

### Kernel Interface

```python
mega_moe.w8a8_mega_moe(
    y: torch.Tensor,
    l1_weights: tuple[torch.Tensor, torch.Tensor],
    l2_weights: tuple[torch.Tensor, torch.Tensor],
    sym_buffer: SymmBuffer,
    shared_l1_weights: tuple[torch.Tensor, torch.Tensor] | None = None,
    shared_l2_weights: tuple[torch.Tensor, torch.Tensor] | None = None,
    cumulative_local_expert_recv_stats: torch.Tensor | None = None,
    activation: str = 'swiglu',
    activation_clamp: float | None = None,
    routed_scaling_factor: float = 1.0,
) -> None
```

Fuses EP dispatch, W8A8 Linear1, SwiGLU (with optional `activation_clamp`), W8A8 Linear2, optional shared experts, and
EP combine into a single kernel, writing BF16 output to `y` (`bfloat16[T, H]`, `0 <= T <= num_max_tokens_per_rank`).

- `cumulative_local_expert_recv_stats`: optional `int32[num_experts // num_ranks]` tensor accumulating received token
  counts per local expert
- `activation_clamp`: optional clamp bound applied to SwiGLU gate/up inputs
- `routed_scaling_factor`: scalar multiplier applied to routed expert outputs before adding shared experts
- Shape constraints: `1 <= num_ranks <= 256`, `num_experts % num_ranks == 0`, `1 <= num_topk <= 32`,
  `0 <= num_shared_experts <= 2`, `256 <= hidden <= 8192`, `intermediate_hidden >= 256`, and both `hidden` and
  `intermediate_hidden` divisible by `256` (`mega_moe.BLOCK_N`)

### Symmetric Buffer

```python
mega_moe.SymmBuffer(
    group: torch.distributed.ProcessGroup,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    num_shared_experts: int = 0,
    mma_type: str = 'w8a8',
    activation: str = 'swiglu',
    base: SymmBuffer | None = None,
)
```

Allocates an IPC-registered symmetric buffer across `group` (`base` reuses a larger existing allocation from the same
`group`). Exposes device views:

- `x`: `int8[T_max, H]` and `x_sf`: `float32[T_max]` (or call `sym_buffer.quantize_and_fill_x(x_bf16)`)
- `topk_idx`: `int64[T_max, num_topk]` (`-1` for dropped routes)
- `topk_weights`: `float32[T_max, num_topk]`
- `expert_recv_count`: `int32[num_ranks, num_experts // num_ranks]`

### Weight & Input Utilities

```python
mega_moe.transform_weights_for_mega_moe(
    l1_weights: tuple[torch.Tensor, torch.Tensor],
    l2_weights: tuple[torch.Tensor, torch.Tensor],
    activation: str = 'swiglu',
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]
```

Transforms `(weight, scale)` pairs into the N-blocked NZ layout (`int8`) and encoded dequantization scale format (
`int64`) consumed by `w8a8_mega_moe`:

- Routed experts (3D, `E_local = num_experts // num_ranks`):
    - `l1_weights = (w1, s1)`: `w1` is `int8[E_local, 2 * I, H]` (first `I` rows gate, second `I` rows up); `s1` is
      per-channel `float32[E_local, 2 * I]` (or `[E_local, 2 * I, 1]`)
    - `l2_weights = (w2, s2)`: `w2` is `int8[E_local, H, I]`; `s2` is per-channel `float32[E_local, H]` (or
      `[E_local, H, 1]`)
- Shared experts (2D, when `num_shared_experts > 0`, `I_shared = num_shared_experts * I`):
    - `shared_l1_weights = (sw1, ss1)`: `sw1` is `int8[2 * I_shared, H]`, `ss1` is `float32[2 * I_shared]`
    - `shared_l2_weights = (sw2, ss2)`: `sw2` is `int8[H, I_shared]`, `ss2` is `float32[H]`

```python
mega_moe.quantize_per_token_int8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]
```

Per-token symmetric INT8 quantization for 2D activations `[T, H]`, returning `(x_int8, x_sf_fp32)`.

### Utilities

- `mega_moe.set_num_sms` / `get_num_sms`: set/get the number of AI cores the kernels may use
- `mega_moe.set_npu_arch` / `get_npu_arch`: override/query the `dav-*` NPU architecture used for JIT compilation, `0`
  queries the device

## Performance

Measured on Ascend 910C (CANN 9.2.0) using `bench_msprof` with cold L2. Shapes follow the DeepSeek-V4-Flash,
DeepSeek-V4-Pro, and DeepSeek-V4.1-Flash MoE configurations under EP16.

| #Experts (EP16) | Hidden | Intermediate | Tokens | Latency (us) | Computation (TFLOPS) | Memory bandwidth (GB/s) | Communication bandwidth (GB/s) |
|:---------------:|:------:|:------------:|:------:|:------------:|:--------------------:|:-----------------------:|:------------------------------:|
|       256       |  4096  |     2048     |   64   |    374.3     |         60.2         |         1162.6          |              9.5               |
|       256       |  4096  |     2048     |  256   |    481.5     |        187.3         |          949.5          |              29.3              |
|       256       |  4096  |     2048     |  1024  |    946.4     |        381.2         |          576.1          |              60.0              |
|       256       |  4096  |     2048     |  4096  |    2747.0    |        525.3         |          326.8          |              82.3              |
|       256       |  4096  |     2048     | 16384  |   10824.5    |        533.3         |          213.1          |              83.7              |
|       384       |  7168  |     3072     |   64   |    1218.9    |         48.6         |         1365.1          |              5.1               |
|       384       |  7168  |     3072     |  256   |    1409.5    |        168.0         |         1206.9          |              17.5              |
|       384       |  7168  |     3072     |  1024  |    2347.1    |        403.5         |          788.1          |              42.1              |
|       384       |  7168  |     3072     |  4096  |    6744.2    |        561.7         |          362.4          |              58.8              |
|       384       |  7168  |     3072     | 16384  |   25839.4    |        586.4         |          186.6          |              61.4              |
|       384       |  5120  |     2304     |   64   |    689.7     |         46.0         |         1295.7          |              6.5               |
|       384       |  5120  |     2304     |  256   |    818.5     |        155.0         |         1124.6          |              21.5              |
|       384       |  5120  |     2304     |  1024  |    1387.6    |        365.6         |          740.7          |              50.9              |
|       384       |  5120  |     2304     |  4096  |    3815.3    |        531.9         |          381.9          |              74.3              |
|       384       |  5120  |     2304     | 16384  |   13983.8    |        580.5         |          227.0          |              81.0              |

## Example

Save as `example.py` and run with `torchrun --nproc_per_node=8 example.py`:

```python
import os
import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
import mega_moe


def main():
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.npu.set_device(local_rank)
    dist.init_process_group(backend='hccl')

    ep_group = dist.new_group(ranks=list(range(dist.get_world_size())))
    num_ranks = ep_group.size()

    num_experts_per_rank = 8
    num_experts = num_ranks * num_experts_per_rank
    num_tokens = 32
    num_topk = 8
    hidden = 4096
    intermediate = 2048

    # 1. Allocate symmetric buffer
    sym_buffer = mega_moe.SymmBuffer(
        ep_group,
        num_experts=num_experts,
        num_max_tokens_per_rank=num_tokens,
        num_topk=num_topk,
        hidden=hidden,
        intermediate_hidden=intermediate,
    )

    # 2. Prepare and transform W8A8 weights once
    w1 = torch.randint(-127, 128, (num_experts_per_rank, 2 * intermediate, hidden), dtype=torch.int8, device='npu')
    s1 = torch.full((num_experts_per_rank, 2 * intermediate), 1e-3, dtype=torch.float32, device='npu')
    w2 = torch.randint(-127, 128, (num_experts_per_rank, hidden, intermediate), dtype=torch.int8, device='npu')
    s2 = torch.full((num_experts_per_rank, hidden), 1e-3, dtype=torch.float32, device='npu')
    l1_w, l2_w = mega_moe.transform_weights_for_mega_moe((w1, s1), (w2, s2))

    # 3. Fill per-step inputs
    x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device='npu')
    scores = torch.randn((num_tokens, num_experts), dtype=torch.float32, device='npu')
    topk_scores, topk_idx = torch.topk(scores, num_topk, dim=-1, sorted=False)
    topk_weights = torch.softmax(topk_scores, dim=-1)

    sym_buffer.quantize_and_fill_x(x)
    sym_buffer.topk_idx[:num_tokens].copy_(topk_idx)
    sym_buffer.topk_weights[:num_tokens].copy_(topk_weights)

    # 4. Run fused W8A8 MegaMoE
    y = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device='npu')
    mega_moe.w8a8_mega_moe(y, l1_w, l2_w, sym_buffer)

    torch.npu.synchronize()
    sym_buffer.destroy()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
```

## Acknowledgements

MegaMoE-910C follows the design of [DeepGEMM-Ascend](https://github.com/deepseek-ai/DeepGEMM-Ascend) and
upstream [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM), with JIT compilation powered
by [DeepJIT](https://github.com/deepseek-ai/DeepJIT) and references
from [ops-transformer](https://gitcode.com/cann/ops-transformer). We sincerely thank the authors and contributors of
these projects.

## License

This code repository is released under the [MIT License](LICENSE).
