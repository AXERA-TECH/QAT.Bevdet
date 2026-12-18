"""Standalone CUDA rotated NMS with an explicit lazy import."""

from __future__ import annotations

import importlib

import torch


def _extension():
    try:
        return importlib.import_module(
            'projects.bevdet_mmengine.ops.rotated_nms_ext')
    except ImportError as error:
        raise RuntimeError(
            'rotated NMS extension is not built. Run '
            'python tools/build_rotated_nms_ext.py build_ext --inplace') from error


def nms_rotated(boxes: torch.Tensor, scores: torch.Tensor,
                threshold: float) -> torch.Tensor:
    """Return MMCV-compatible keep indices for [cx, cy, w, h, yaw]."""
    if boxes.numel() == 0:
        return boxes.new_empty((0,), dtype=torch.long)
    boxes = boxes.contiguous()
    scores = scores.contiguous()
    order = scores.argsort(descending=True)
    sorted_boxes = boxes.index_select(0, order)
    return _extension().nms_rotated(
        boxes, scores, order, sorted_boxes, float(threshold), 0)


def available() -> bool:
    try:
        _extension()
        return True
    except RuntimeError:
        return False


__all__ = ['available', 'nms_rotated']

