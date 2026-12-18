#!/usr/bin/env python3
"""Compare BEVPoolv2 CUDA forward/backward with a PyTorch reference."""

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from projects.bevdet_mmengine.ops import (
    bev_pool_v2_cuda, cuda_extension_available)


def reference(depth, feat, ranks_depth, ranks_feat, ranks_bev, output_shape):
    values = depth.reshape(-1)[ranks_depth.long()].unsqueeze(1)
    values = values * feat.reshape(-1, feat.shape[-1])[ranks_feat.long()]
    output = feat.new_zeros((output_shape[0] * output_shape[1] *
                            output_shape[2] * output_shape[3], feat.shape[-1]))
    output.index_add_(0, ranks_bev.long(), values)
    return output.view(*output_shape)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('A CUDA GPU is required for this comparison')
    if not cuda_extension_available():
        raise RuntimeError(
            'Extension unavailable; run tools/build_bev_pool_v2_ext.py '
            'build_ext --inplace first')
    device = torch.device('cuda')
    depth = torch.tensor([.3, .4, .2, .1, .7, .6, .8, .9], device=device)
    depth = depth.view(1, 1, 2, 2, 2).requires_grad_()
    feat = torch.ones(1, 1, 2, 2, 2, device=device, requires_grad=True)
    ranks_depth = torch.tensor([0, 4, 1, 6], dtype=torch.int32, device=device)
    ranks_feat = torch.tensor([0, 0, 1, 2], dtype=torch.int32, device=device)
    ranks_bev = torch.tensor([0, 0, 1, 1], dtype=torch.int32, device=device)
    starts = torch.tensor([0, 2], dtype=torch.int32, device=device)
    lengths = torch.tensor([2, 2], dtype=torch.int32, device=device)
    shape = (1, 1, 2, 2, 2)

    native = bev_pool_v2_cuda(
        depth, feat, ranks_depth, ranks_feat, ranks_bev, shape, starts, lengths)
    expected = reference(
        depth, feat, ranks_depth, ranks_feat, ranks_bev, shape)
    torch.testing.assert_close(native, expected, rtol=1e-5, atol=1e-6)
    native.sum().backward()
    native_depth_grad, native_feat_grad = depth.grad.clone(), feat.grad.clone()
    depth.grad = feat.grad = None
    expected.sum().backward()
    torch.testing.assert_close(depth.grad, native_depth_grad,
                               rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(feat.grad, native_feat_grad,
                               rtol=1e-5, atol=1e-6)
    print('BEVPoolv2 CUDA forward/backward comparison: PASS')


if __name__ == '__main__':
    main()
