from __future__ import annotations

from typing import Tuple

import torch

from .base import BaseOP


def _rms_norm_handwritten(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Handwritten RMSNorm, works on any ndim (normalizes the last dim)."""
    x_float = x.float()
    rms = torch.rsqrt(x_float.pow(2).mean(-1, keepdim=True) + eps)
    return (x_float * rms).to(x.dtype) * weight


class RMSNorm(BaseOP):
    """RMSNorm over the last dimension.

    Uses flashinfer ``rmsnorm`` when the input is 2D/3D (which it supports),
    falling back to a handwritten implementation for other shapes (e.g. the
    4D ``(B, heads, S, head_dim)`` Q/K tensors in the single-request path).
    """

    def __init__(self, size: int, eps: float = 1e-6):
        self.weight = torch.empty(size)
        self.eps = eps  # 普通 float，以 "eps" 命名不以 _ 开头...

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim in (2, 3):
            from flashinfer import rmsnorm

            return rmsnorm(x, self.weight, self.eps)
        return _rms_norm_handwritten(x, self.weight, self.eps)

    def forward_inplace(self, x: torch.Tensor) -> None:
        y = self.forward(x)
        x.copy_(y)


class RMSNormFused(BaseOP):
    """RMSNorm fused with residual add (flashinfer ``fused_add_rmsnorm``).

    The fused kernel requires 2D ``(batch, hidden)`` tensors; for other shapes
    (single-request path, 3D hidden) it falls back to a handwritten equivalent
    ``rmsnorm(x + residual)``.
    """

    def __init__(self, size: int, eps: float = 1e-6):
        self.weight = torch.empty(size)
        self.eps = eps

    def forward(
        self, x: torch.Tensor, residual: torch.Tensor | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            # First layer: normalize x, keep x as the residual stream.
            if x.ndim == 2:
                from flashinfer import rmsnorm

                return rmsnorm(x, self.weight, self.eps), x
            return _rms_norm_handwritten(x, self.weight, self.eps), x

        if x.ndim == 2 and residual.ndim == 2:
            from flashinfer import fused_add_rmsnorm

            fused_add_rmsnorm(x, residual, self.weight, self.eps)
            return x, residual

        # Fallback: residual += x; x = rmsnorm(residual)
        residual = residual + x
        x = _rms_norm_handwritten(residual, self.weight, self.eps)
        return x, residual
