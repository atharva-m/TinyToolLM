"""
custom_kernels.py
Fused RMSNorm implementation using Triton with PyTorch autograd integration.
"""

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_fwd_kernel(
    x_ptr, y_ptr, w_ptr, inv_rms_ptr,
    stride_x_row, stride_y_row,
    N, eps, BLOCK_SIZE: tl.constexpr
):
    # Row index handled by this kernel instance
    row_idx = tl.program_id(0)

    # Compute row pointers
    x_row_ptr = x_ptr + row_idx * stride_x_row
    y_row_ptr = y_ptr + row_idx * stride_y_row

    # Column offsets within the row
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < N

    # Load input activations and weights in fp32 for stable math
    x = tl.load(x_row_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

    # Compute RMS(x) = sqrt(mean(x^2) + eps)
    rms = tl.sqrt(tl.sum(x * x, axis=0) / N + eps)
    inv_rms = 1.0 / rms

    # Normalize activations and apply learned scale
    y = (x * inv_rms) * w

    # Store normalized output
    tl.store(y_row_ptr + offsets, y.to(x_ptr.dtype.element_ty), mask=mask)

    # Save inverse RMS for backward pass
    tl.store(inv_rms_ptr + row_idx, inv_rms)


@triton.jit
def _rmsnorm_bwd_kernel(
    dx_ptr, dy_ptr, x_ptr, w_ptr, dw_ptr, inv_rms_ptr,
    stride_dx_row, stride_dy_row, stride_x_row,
    N, BLOCK_SIZE: tl.constexpr
):
    # Row index handled by this kernel instance
    row_idx = tl.program_id(0)

    # Compute row pointers
    x_row_ptr = x_ptr + row_idx * stride_x_row
    dy_row_ptr = dy_ptr + row_idx * stride_dy_row
    dx_row_ptr = dx_ptr + row_idx * stride_dx_row

    # Column offsets within the row
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < N

    # Load forward values and upstream gradients
    x = tl.load(x_row_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_row_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    inv_rms = tl.load(inv_rms_ptr + row_idx)

    # Recompute normalized activations
    x_hat = x * inv_rms

    # Accumulate weight gradients across rows
    dw = dy * x_hat
    tl.atomic_add(dw_ptr + offsets, dw, mask=mask)

    # Compute input gradient using RMSNorm derivative
    c1 = tl.sum(dy * x_hat * w, axis=0)
    dx = inv_rms * (dy * w - (x_hat / N) * c1)

    # Store input gradient
    tl.store(dx_row_ptr + offsets, dx.to(dx_ptr.dtype.element_ty), mask=mask)


class FastRMSNorm(torch.autograd.Function):
    """Autograd wrapper that dispatches Triton RMSNorm kernels."""

    @staticmethod
    def forward(ctx, x, weight, eps=1e-5):
        # Flatten leading dims so kernel runs row-wise
        M, N = x.shape[0] * x.shape[1] if x.dim() == 3 else x.shape[0], x.shape[-1]
        x_flat = x.reshape(-1, N)

        # Allocate outputs
        y = torch.empty_like(x_flat)
        inv_rms = torch.empty(M, device=x.device, dtype=torch.float32)

        # Triton prefers power-of-two block sizes
        block_size = triton.next_power_of_2(N)

        # Launch forward kernel
        _rmsnorm_fwd_kernel[(M,)](
            x_flat, y, weight, inv_rms,
            x_flat.stride(0), y.stride(0),
            N, eps, BLOCK_SIZE=block_size
        )

        # Save tensors required for backward
        ctx.save_for_backward(x_flat, weight, inv_rms)
        ctx.eps = eps
        ctx.block_size = block_size
        ctx.N = N
        ctx.original_shape = x.shape

        return y.reshape(x.shape)

    @staticmethod
    def backward(ctx, dy):
        # Retrieve saved tensors
        x_flat, weight, inv_rms = ctx.saved_tensors
        dy_flat = dy.reshape(-1, ctx.N)

        M = x_flat.shape[0]

        # Allocate gradients
        dx = torch.empty_like(x_flat)
        dw = torch.zeros_like(weight, dtype=torch.float32)

        # Launch backward kernel
        _rmsnorm_bwd_kernel[(M,)](
            dx, dy_flat, x_flat, weight, dw, inv_rms,
            dx.stride(0), dy_flat.stride(0), x_flat.stride(0),
            ctx.N, BLOCK_SIZE=ctx.block_size
        )

        return dx.reshape(ctx.original_shape), dw.to(weight.dtype), None


class CustomRMSNorm(nn.Module):
    """Drop-in RMSNorm module backed by the Triton fused kernel."""

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()

        # Numerical stability constant
        self.eps = eps

        # Learnable scale parameter
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Dispatch to custom autograd function
        return FastRMSNorm.apply(x, self.weight, self.eps)