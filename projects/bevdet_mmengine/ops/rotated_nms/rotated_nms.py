"""Lazy wrapper around the standalone rotated NMS CUDA extension."""

from __future__ import annotations

import importlib

import torch
from torch import Tensor


def _extension():
    try:
        return importlib.import_module(
            'projects.bevdet_mmengine.ops.rotated_nms_ext')
    except ImportError as error:
        raise RuntimeError(
            'Rotated NMS CUDA extension is not built for this PyTorch. Run: '
            'python tools/build_rotated_nms_ext.py build_ext --inplace'
        ) from error


def extension_available() -> bool:
    try:
        _extension()
        return True
    except RuntimeError:
        return False


def nms_rotated(boxes: Tensor, scores: Tensor, iou_threshold: float,
                clockwise: bool = True) -> tuple[Tensor, Tensor]:
    """Match ``mmcv.ops.nms_rotated`` for single-label CUDA boxes."""
    if boxes.ndim != 2 or boxes.shape[1] != 5:
        raise ValueError(f'boxes must have shape [N, 5], got {boxes.shape}')
    if scores.ndim != 1 or scores.shape[0] != boxes.shape[0]:
        raise ValueError('scores must have shape [N] matching boxes')
    if not boxes.is_cuda or not scores.is_cuda:
        raise RuntimeError('Standalone rotated NMS requires CUDA tensors')
    if boxes.numel() == 0:
        keep = torch.empty(0, dtype=torch.long, device=boxes.device)
        return torch.cat((boxes, scores[:, None]), dim=1), keep

    boxes_for_nms = boxes.contiguous()
    if not clockwise:
        boxes_for_nms = boxes_for_nms.clone()
        boxes_for_nms[:, 4].neg_()
    order = scores.argsort(descending=True).contiguous()
    sorted_boxes = boxes_for_nms.index_select(0, order).contiguous()
    keep = _extension().nms_rotated(
        sorted_boxes, order, float(iou_threshold))
    detections = torch.cat((boxes.index_select(0, keep),
                            scores.index_select(0, keep)[:, None]), dim=1)
    return detections, keep
