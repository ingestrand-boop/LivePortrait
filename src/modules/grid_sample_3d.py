# coding: utf-8

"""
3D grid_sample written with plain tensor ops (gather + arithmetic).

PyTorch's MPS backend (Apple Silicon) has long lacked `aten::grid_sampler_3d`. With
PYTORCH_ENABLE_MPS_FALLBACK=1 that op silently runs on the CPU, which copies the
feature volume between GPU and CPU twice per frame. This implementation runs natively
on MPS. It matches F.grid_sample(mode='bilinear', padding_mode='zeros',
align_corners=False) for 5D inputs.
"""

import os

import torch
import torch.nn.functional as F


def grid_sample_3d(inp: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """inp: (N, C, D, H, W), grid: (N, Do, Ho, Wo, 3) with (x, y, z) in [-1, 1].
    Returns (N, C, Do, Ho, Wo)."""
    n, c, d, h, w = inp.shape
    _, do, ho, wo, _ = grid.shape
    # Positions and weights in float32 even for float16 input: float16 has too few digits to
    # place samples accurately in a 64-wide volume. Only the gathered values stay in inp.dtype.
    grid = grid.float()

    # unnormalise (align_corners=False)
    x = ((grid[..., 0] + 1) * w - 1) * 0.5
    y = ((grid[..., 1] + 1) * h - 1) * 0.5
    z = ((grid[..., 2] + 1) * d - 1) * 0.5

    x0 = torch.floor(x)
    y0 = torch.floor(y)
    z0 = torch.floor(z)
    fx = x - x0
    fy = y - y0
    fz = z - z0
    x0 = x0.long()
    y0 = y0.long()
    z0 = z0.long()

    inp_flat = inp.reshape(n, c, d * h * w)
    out = None
    for dz in (0, 1):
        zi = z0 + dz
        wz = fz if dz else 1 - fz
        vz = (zi >= 0) & (zi < d)
        for dy in (0, 1):
            yi = y0 + dy
            wy = fy if dy else 1 - fy
            vy = (yi >= 0) & (yi < h)
            for dx in (0, 1):
                xi = x0 + dx
                wx = fx if dx else 1 - fx
                valid = vz & vy & (xi >= 0) & (xi < w)
                idx = (zi.clamp(0, d - 1) * h + yi.clamp(0, h - 1)) * w + xi.clamp(0, w - 1)
                idx = idx.reshape(n, 1, -1).expand(n, c, -1)
                val = torch.gather(inp_flat, 2, idx)
                weight = (wx * wy * wz * valid.to(wx.dtype)).to(inp.dtype).reshape(n, 1, -1)
                term = val * weight
                out = term if out is None else out + term
    return out.reshape(n, c, do, ho, wo)


def _use_native_mps_impl(inp: torch.Tensor) -> bool:
    mode = os.environ.get("LP_GRID_SAMPLE_3D", "auto").lower()
    if mode == "torch":
        return False
    if mode == "custom":
        return True
    return inp.device.type == "mps"


def grid_sample(inp: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """Drop-in for F.grid_sample(inp, grid, align_corners=False).

    5D inputs on MPS use grid_sample_3d. Set LP_GRID_SAMPLE_3D=torch to always use
    PyTorch's own op, or =custom to always use the gather-based one.
    """
    if inp.dim() == 5 and _use_native_mps_impl(inp):
        return grid_sample_3d(inp, grid)
    if inp.dim() == 5 and inp.device.type == "mps" and inp.dtype == torch.float16:
        # PyTorch's grid_sampler_3d falls back to the CPU here, which has no float16 version.
        return F.grid_sample(inp.float(), grid.float(), align_corners=False).half()
    return F.grid_sample(inp, grid, align_corners=False)
