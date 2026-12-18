"""Lazy PyTorch 2.6 autograd wrapper for the BEVPoolv2 CUDA extension."""

from __future__ import annotations

import importlib
from typing import Sequence

import torch
from torch import Tensor


def _extension():
    try:
        return importlib.import_module(
            'projects.bevdet_mmengine.ops.bev_pool_v2_ext')
    except ImportError as error:
        raise RuntimeError(
            'BEVPoolv2 CUDA extension is not built for this Python/PyTorch. '
            'Run: python tools/build_bev_pool_v2_ext.py build_ext --inplace'
        ) from error


def cuda_extension_available() -> bool:
    try:
        _extension()
        return True
    except RuntimeError:
        return False


class _BEVPoolV2(torch.autograd.Function):

    @staticmethod
    def forward(ctx, depth: Tensor, feat: Tensor, ranks_depth: Tensor,
                ranks_feat: Tensor, ranks_bev: Tensor,
                output_shape: Sequence[int], interval_starts: Tensor,
                interval_lengths: Tensor) -> Tensor:
        if not depth.is_cuda or not feat.is_cuda:
            raise RuntimeError('BEVPoolv2 native backend requires CUDA tensors')
        depth = depth.contiguous().float()
        feat = feat.contiguous().float()
        ranks_depth = ranks_depth.contiguous().int()
        ranks_feat = ranks_feat.contiguous().int()
        ranks_bev = ranks_bev.contiguous().int()
        interval_starts = interval_starts.contiguous().int()
        interval_lengths = interval_lengths.contiguous().int()
        output = feat.new_zeros(tuple(output_shape))
        _extension().bev_pool_v2_forward(
            depth, feat, output, ranks_depth, ranks_feat, ranks_bev,
            interval_lengths, interval_starts)
        ctx.save_for_backward(ranks_bev, depth, feat, ranks_feat, ranks_depth)
        return output

    @staticmethod
    def backward(ctx, output_grad: Tensor):
        ranks_bev, depth, feat, ranks_feat, ranks_depth = ctx.saved_tensors
        order = ranks_feat.argsort()
        ranks_feat = ranks_feat[order].contiguous()
        ranks_depth = ranks_depth[order].contiguous()
        ranks_bev = ranks_bev[order].contiguous()
        kept = torch.ones_like(ranks_feat, dtype=torch.bool)
        kept[1:] = ranks_feat[1:] != ranks_feat[:-1]
        starts = torch.where(kept)[0].int()
        lengths = torch.empty_like(starts)
        lengths[:-1] = starts[1:] - starts[:-1]
        lengths[-1] = len(ranks_feat) - starts[-1]
        depth_grad = torch.zeros_like(depth)
        feat_grad = torch.zeros_like(feat)
        _extension().bev_pool_v2_backward(
            output_grad.contiguous(), depth_grad, feat_grad, depth, feat,
            ranks_depth, ranks_feat, ranks_bev, lengths.contiguous(),
            starts.contiguous())
        return depth_grad, feat_grad, None, None, None, None, None, None


def bev_pool_v2_cuda(depth: Tensor, feat: Tensor, ranks_depth: Tensor,
                     ranks_feat: Tensor, ranks_bev: Tensor,
                     output_shape: Sequence[int], interval_starts: Tensor,
                     interval_lengths: Tensor) -> Tensor:
    """Return native output in ``[B, Z, Y, X, C]`` layout."""
    return _BEVPoolV2.apply(depth, feat, ranks_depth, ranks_feat, ranks_bev,
                            output_shape, interval_starts, interval_lengths)
