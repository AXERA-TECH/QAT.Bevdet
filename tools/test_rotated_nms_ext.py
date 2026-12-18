#!/usr/bin/env python3
"""Smoke-test the standalone rotated NMS extension."""

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from projects.bevdet_mmengine.ops.rotated_nms import (  # noqa: E402
    extension_available, nms_rotated)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('A CUDA GPU is required for this test')
    if not extension_available():
        raise RuntimeError(
            'Extension unavailable; run tools/build_rotated_nms_ext.py '
            'build_ext --inplace first')

    device = torch.device('cuda')
    boxes = torch.tensor([
        [0., 0., 2., 4., 0.],
        [.1, .1, 2., 4., 0.],
        [10., 10., 2., 4., .5],
    ], device=device)
    scores = torch.tensor([.9, .8, .7], device=device)
    detections, keep = nms_rotated(boxes, scores, .2)
    torch.testing.assert_close(keep, torch.tensor([0, 2], device=device))
    torch.testing.assert_close(detections[:, :5], boxes[keep])
    torch.testing.assert_close(detections[:, 5], scores[keep])
    print('Standalone rotated NMS CUDA smoke test: PASS')


if __name__ == '__main__':
    main()
