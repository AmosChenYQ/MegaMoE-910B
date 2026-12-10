__version__ = '0.1.0'

import os
import torch
import torch.distributed as dist
import torch_npu

# Set default environment variables captured when the package was built.
try:
    from .envs import persistent_envs
    for key, value in persistent_envs.items():
        if key not in os.environ:
            os.environ[key] = value
except ImportError:
    pass

# Ascend toolkit path discovery
ASCEND_HOME = os.environ.get('ASCEND_HOME_PATH', os.environ.get('ASCEND_TOOLKIT_HOME', '/usr/local/Ascend/ascend-toolkit/latest'))


def get_library_root_path():
    """Get the root path of the mega_moe package (where include/ lives)."""
    return os.path.dirname(os.path.realpath(__file__))


from . import _C
from ._C import (
    set_num_sms,
    get_num_sms,
    set_npu_arch,
    get_npu_arch,
)

BLOCK_N = _C._mega_moe_block_n


def quantize_per_token_int8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token symmetric INT8 quantization for 2D activations [T, H]."""
    assert x.dim() == 2
    if x.size(0) == 0:
        return (
            torch.empty(x.shape, dtype=torch.int8, device=x.device),
            torch.empty((0,), dtype=torch.float32, device=x.device),
        )
    xf = x.float()
    rmax = xf.abs().amax(dim=-1)
    scale = rmax / 127.0
    inv_scale = torch.where(rmax > 1e-30, 127.0 / rmax, torch.zeros_like(rmax))
    xq = torch.round(xf * inv_scale.unsqueeze(-1)).clamp(-128.0, 127.0).to(torch.int8)
    return xq.contiguous(), scale.contiguous()


class SymmBuffer:
    """IPC-registered symmetric buffer for the fused MegaMoE pipeline.

    Shape and capacity attributes describe the C++ layout and must not be modified.
    Allocation order and buffer/handle owner lifetimes must match across ranks.
    Use base to share one allocation across sequential configurations.
    Data views borrow memory: keep a SymmBuffer owner alive until all accesses complete.
    Views become invalid when the last owner releases the allocation, even if retained.
    """

    def __init__(self, group: dist.ProcessGroup,
                 num_experts: int,
                 num_max_tokens_per_rank: int, num_topk: int,
                 hidden: int, intermediate_hidden: int,
                 num_shared_experts: int = 0,
                 mma_type: str = 'w8a8',
                 activation: str = 'swiglu',
                 base: 'SymmBuffer | None' = None):
        assert mma_type == 'w8a8', 'Ascend 910C MegaMoE currently supports only w8a8'
        assert activation == 'swiglu', 'Ascend 910C MegaMoE currently supports only swiglu'
        self.group = group
        self.num_experts = num_experts
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.num_topk = num_topk
        self.hidden = hidden
        self.intermediate_hidden = intermediate_hidden
        self.num_shared_experts = num_shared_experts
        self.mma_type = mma_type
        self.activation = activation

        num_bytes, slice_input_buffers = _C.get_symm_buffer_size_for_mega_moe(
            group.size(), num_experts, num_max_tokens_per_rank, num_topk,
            hidden, intermediate_hidden, mma_type, activation, num_shared_experts)
        if base is None:
            self.handle = _C.SymmBuffer(group, num_bytes)
            self.buffer = self.handle.buffer
            torch.npu.synchronize()
            dist.barrier(group)
        else:
            assert base.buffer is not None and base.handle is not None and base.group is group, \
                'Cannot reuse an invalid symmetric buffer'
            assert num_bytes <= base.buffer.nbytes, \
                f'Requires {num_bytes} bytes, but the base buffer has {base.buffer.nbytes}'
            # Shared scratch must be used in order, with inputs refilled for each layout
            self.buffer = base.buffer
            self.handle = base.handle

        (self.x, self.x_sf, self.topk_idx, self.topk_weights,
         self.shared_l1_acts, self.shared_l1_acts_sf, self.shared_l2_acts, self.shared_l2_acts_sf,
         self.l1_acts, self.l1_acts_sf, self.l2_acts, self.l2_acts_sf,
         self._expert_recv_count) = slice_input_buffers(self.buffer)

    def quantize_and_fill_x(self, x_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        num_tokens = x_bf16.size(0)
        assert num_tokens <= self.num_max_tokens_per_rank and x_bf16.size(1) == self.hidden
        if num_tokens > 0:
            xq, xs = quantize_per_token_int8(x_bf16)
            self.x[:num_tokens].copy_(xq)
            self.x_sf[:num_tokens].copy_(xs)
        return self.x[:num_tokens], self.x_sf[:num_tokens]

    def destroy(self) -> None:
        """Drop this owner's references; views require another live owner of the allocation."""
        self.handle = None
        self.buffer = None
        self.group = None
        self.x = self.x_sf = None
        self.topk_idx = self.topk_weights = None
        self.shared_l1_acts = self.shared_l1_acts_sf = None
        self.shared_l2_acts = self.shared_l2_acts_sf = None
        self.l1_acts = self.l1_acts_sf = None
        self.l2_acts = self.l2_acts_sf = None
        self._expert_recv_count = None

    @property
    def expert_recv_count(self) -> torch.Tensor:
        return self._expert_recv_count

    @property
    def num_bytes(self) -> int:
        return self.buffer.nbytes


def _transform_nz_32b(t: torch.Tensor) -> torch.Tensor:
    shape = t.shape
    assert shape[-1] % 32 == 0
    blocks = t.contiguous().view(torch.int32).reshape(*shape[:-2], shape[-2], shape[-1] // 32, 8)
    return blocks.transpose(-3, -2).contiguous().view(torch.uint8).view(shape).view(t.dtype)


def _interleave_n(t: torch.Tensor) -> torch.Tensor:
    # Gate/up pairs occupy one BLOCK_N block in both weight data and scale factors.
    *batch, n, k = t.shape
    assert n % BLOCK_N == 0
    gate = t[..., : n // 2, :].reshape(*batch, n // BLOCK_N, BLOCK_N // 2, k)
    up = t[..., n // 2 :, :].reshape(*batch, n // BLOCK_N, BLOCK_N // 2, k)
    return torch.stack((gate, up), dim=-3).reshape(*batch, n // BLOCK_N, BLOCK_N, k).contiguous()


def _reshape_n(t: torch.Tensor) -> torch.Tensor:
    *batch, n, k = t.shape
    assert n % BLOCK_N == 0
    return t.reshape(*batch, n // BLOCK_N, BLOCK_N, k).contiguous()


def _encode_deq_scale(scale: torch.Tensor) -> torch.Tensor:
    s_cpu = (scale.detach().to(device='cpu', dtype=torch.float32) * (1.0 / 16.0)).contiguous()
    bits = s_cpu.view(torch.int32)
    abs_bits = bits & 0x7FFFFFFF
    rne_abs = (abs_bits + 0x0FFF + ((abs_bits >> 13) & 1)) & ~0x1FFF
    s_npu = torch.where(abs_bits == 0, bits, (bits & -0x80000000) | rne_abs).view(torch.float32).to(scale.device)
    return torch_npu.npu_trans_quant_param(s_npu.reshape(-1)).to(torch.int64).reshape(scale.shape).contiguous()


def _transform_layer(weights: tuple[torch.Tensor, ...], interleave: bool) -> tuple[torch.Tensor, torch.Tensor]:
    w, s = weights[0], weights[1].float().contiguous()
    assert w.dim() in (2, 3) and w.dtype == torch.int8
    if s.dim() == w.dim():
        assert s.size(-1) == 1
        s = s.squeeze(-1)
    assert s.shape == w.shape[:-1]

    reorder = _interleave_n if interleave else _reshape_n
    if w.dim() == 2:
        return _transform_nz_32b(reorder(w)), _encode_deq_scale(reorder(s.unsqueeze(-1)).squeeze(-1))

    num_experts, n, k = w.shape
    out_w = torch.empty((num_experts, n // BLOCK_N, BLOCK_N, k), dtype=torch.int8, device=w.device)
    out_s = torch.empty((num_experts, n // BLOCK_N, BLOCK_N), dtype=torch.int64, device=w.device)
    for e0 in range(0, num_experts, 8):
        e1 = min(e0 + 8, num_experts)
        out_w[e0:e1].copy_(_transform_nz_32b(reorder(w[e0:e1])))
        out_s[e0:e1].copy_(_encode_deq_scale(reorder(s[e0:e1].unsqueeze(-1)).squeeze(-1)))
    return out_w, out_s


def transform_weights_for_mega_moe(
    l1_weights: tuple[torch.Tensor, torch.Tensor],
    l2_weights: tuple[torch.Tensor, torch.Tensor],
    activation: str = 'swiglu'
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """Transform routed or shared INT8 (weight, scale) pairs."""
    assert activation == 'swiglu', f'Only `swiglu` activation is supported, got `{activation}`'
    assert isinstance(l1_weights, tuple) and isinstance(l2_weights, tuple), 'Ascend 910C MegaMoE requires INT8 weight-scale pairs'
    assert len(l1_weights) == len(l2_weights) == 2
    return _transform_layer(l1_weights, interleave=True), _transform_layer(l2_weights, interleave=False)


def w8a8_mega_moe(y: torch.Tensor,
                  l1_weights: tuple[torch.Tensor, torch.Tensor],
                  l2_weights: tuple[torch.Tensor, torch.Tensor],
                  sym_buffer: SymmBuffer,
                  shared_l1_weights: tuple[torch.Tensor, torch.Tensor] | None = None,
                  shared_l2_weights: tuple[torch.Tensor, torch.Tensor] | None = None,
                  cumulative_local_expert_recv_stats: torch.Tensor | None = None,
                  activation: str = 'swiglu',
                  activation_clamp: float | None = None,
                  routed_scaling_factor: float = 1.0) -> None:
    assert sym_buffer.buffer is not None and sym_buffer.handle is not None
    _C.w8a8_mega_moe(
        y,
        l1_weights, l2_weights,
        shared_l1_weights, shared_l2_weights,
        cumulative_local_expert_recv_stats,
        sym_buffer.buffer,
        sym_buffer.handle.buffer_ptrs, sym_buffer.group.rank(),
        sym_buffer.num_max_tokens_per_rank,
        sym_buffer.num_experts, sym_buffer.num_topk,
        sym_buffer.hidden, sym_buffer.intermediate_hidden, sym_buffer.num_shared_experts,
        activation, activation_clamp,
        float(routed_scaling_factor),
    )


_C.init(__version__, get_library_root_path())
