import os
import torch
import torch.nn.functional as F
from torch import nn

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _pixel_norm_cl3d_kernel(
        x_ptr,
        y_ptr,
        scale_ptr,
        shift_ptr,
        eps,
        N_ROWS,
        C: tl.constexpr,
        BLOCK_C: tl.constexpr,
        ROWS_PER_BLOCK: tl.constexpr,
        HAS_MOD: tl.constexpr,
        APPLY_SILU: tl.constexpr,
    ):
        pid = tl.program_id(0)
        r_offs = pid.to(tl.int64) * ROWS_PER_BLOCK + tl.arange(0, ROWS_PER_BLOCK)[:, None]
        c_offs = tl.arange(0, BLOCK_C)[None, :]
        r_mask = r_offs < N_ROWS
        c_mask = c_offs < C
        mask = r_mask & c_mask
        ptrs = x_ptr + r_offs * C + c_offs
        x = tl.load(ptrs, mask=mask, other=0.0).to(tl.float32)
        sum_sq = tl.sum(x * x, axis=1)[:, None]
        inv_rms = tl.rsqrt(sum_sq / C + eps)
        y = x * inv_rms
        if HAS_MOD:
            sc = tl.load(scale_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            sh = tl.load(shift_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            y = y * (1.0 + sc) + sh
        if APPLY_SILU:
            y = y * tl.sigmoid(y)
        tl.store(y_ptr + r_offs * C + c_offs, y.to(x_ptr.dtype.element_ty), mask=mask)

    _TRITON_OK = True
except Exception:
    _TRITON_OK = False


def triton_pixel_norm_enabled() -> bool:
    v = os.environ.get("LTX_TRITON_PIXELNORM", "").strip()
    if not v and os.path.exists("/tmp/ltx_triton_pixelnorm.txt"):
        try:
            with open("/tmp/ltx_triton_pixelnorm.txt", "r", encoding="utf-8") as f:
                v = f.read().strip()
        except OSError:
            v = ""
    if not v:
        return True
    return v.lower() not in ("0", "off", "false", "none")


def triton_pixel_norm_opt(
    x: torch.Tensor,
    eps: float = 1e-8,
    apply_silu: bool = False,
    scale: torch.Tensor = None,
    shift: torch.Tensor = None,
    out: torch.Tensor = None,
):
    if (
        not _TRITON_OK
        or not x.is_cuda
        or x.ndim != 5
        or not x.is_contiguous(memory_format=torch.channels_last_3d)
    ):
        y = x / torch.sqrt(torch.mean(x ** 2, dim=1, keepdim=True) + eps)
        if scale is not None and shift is not None:
            y = y * (1 + scale) + shift
        return F.silu(y) if apply_silu else y

    B, C, T, H, W = x.shape
    n_rows = B * T * H * W
    BLOCK_C = triton.next_power_of_2(C)
    rows_per_block = 4 if BLOCK_C <= 128 else (2 if BLOCK_C <= 256 else 1)
    num_warps = 4 if BLOCK_C * rows_per_block <= 512 else 8
    grid = (triton.cdiv(n_rows, rows_per_block),)
    if out is None:
        out = torch.empty_like(x)
    has_mod = scale is not None and shift is not None
    s_ptr = scale if has_mod else x
    h_ptr = shift if has_mod else x
    _pixel_norm_cl3d_kernel[grid](
        x,
        out,
        s_ptr,
        h_ptr,
        eps,
        n_rows,
        C=C,
        BLOCK_C=BLOCK_C,
        ROWS_PER_BLOCK=rows_per_block,
        HAS_MOD=has_mod,
        APPLY_SILU=apply_silu,
        num_warps=num_warps,
    )
    return out


class PixelNorm(nn.Module):
    def __init__(self, dim=1, eps=1e-8):
        super(PixelNorm, self).__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x):
        if triton_pixel_norm_enabled() and self.dim == 1:
            return triton_pixel_norm_opt(x, eps=self.eps, apply_silu=False)
        return x / torch.sqrt(torch.mean(x**2, dim=self.dim, keepdim=True) + self.eps)
