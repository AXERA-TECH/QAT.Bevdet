from unittest.mock import patch

import pytest
import torch

from projects.bevdet_mmengine.model import (
    CustomFPN, MultiTaskCenterHead, SeparateTaskHead, TASK_CLASSES)


def _empty_predictions(height=2, width=2):
    predictions = []
    for classes in TASK_CLASSES:
        predictions.append({
            'reg': torch.zeros(1, 2, height, width),
            'height': torch.zeros(1, 1, height, width),
            'dim': torch.zeros(1, 3, height, width),
            'rot': torch.cat((
                torch.zeros(1, 1, height, width),
                torch.ones(1, 1, height, width)), dim=1),
            'vel': torch.zeros(1, 2, height, width),
            'heatmap': torch.full(
                (1, len(classes), height, width), -20.),
        })
    return predictions


def test_bevdet_head_uses_original_barrier_nms_scale():
    head = MultiTaskCenterHead()

    assert head.nms_factors[3] == 1.1


def test_bevdet_head_validates_rotated_nms_backend():
    assert MultiTaskCenterHead(rotated_nms_backend='python').\
        rotated_nms_backend == 'python'
    with pytest.raises(ValueError, match='rotated_nms_backend must be'):
        MultiTaskCenterHead(rotated_nms_backend='invalid')


def test_python_rotated_nms_suppresses_overlapping_boxes():
    head = MultiTaskCenterHead(rotated_nms_backend='python')
    boxes = torch.tensor([
        [0., 0., 2., 4., 0.],
        [0., 1.7, 2., 4., 0.],
        [10., 10., 2., 4., 0.],
    ])
    scores = torch.tensor([.9, .8, .7])

    keep = head._rotated_nms(boxes, scores, .2, 1000, 83)

    torch.testing.assert_close(keep, torch.tensor([0, 2]))


def test_custom_fpn_uses_legacy_xavier_uniform_initialization():
    with patch('torch.nn.init.xavier_uniform_', wraps=torch.nn.init.xavier_uniform_) \
            as xavier_uniform:
        neck = CustomFPN()

    assert xavier_uniform.call_count == 3
    for module in neck.modules():
        if isinstance(module, torch.nn.Conv2d) and module.bias is not None:
            assert torch.count_nonzero(module.bias) == 0


def test_separate_task_head_uses_legacy_kaiming_initialization():
    with patch('torch.nn.init.kaiming_normal_', wraps=torch.nn.init.kaiming_normal_) \
            as kaiming_normal:
        head = SeparateTaskHead(64, 2)

    assert kaiming_normal.call_count == 12
    for call in kaiming_normal.call_args_list:
        assert call.kwargs == {
            'a': 0, 'mode': 'fan_out', 'nonlinearity': 'relu'}
    for name, branch in head._modules.items():
        if not isinstance(branch, torch.nn.Sequential):
            continue
        expected = -2.19 if name == 'heatmap' else 0
        assert torch.allclose(
            branch[-1].bias, torch.full_like(branch[-1].bias, expected))


def test_bevdet_head_filters_boxes_outside_post_center_range():
    head = MultiTaskCenterHead()
    predictions = _empty_predictions()
    predictions[0]['heatmap'][0, 0, 0, 0] = 20.
    predictions[0]['height'][0, 0, 0, 0] = 11.

    result = head.predict(
        predictions, (-51.2, -51.2, -5., 51.2, 51.2, 3.))[0]

    assert result['boxes_3d'].shape == (0, 9)
    assert result['scores_3d'].numel() == 0
    assert result['labels_3d'].numel() == 0


def test_bevdet_head_topk_keeps_each_class_before_global_selection():
    heatmap = torch.full((1, 2, 1, 3), -20.)
    heatmap[0, 0, 0, 0] = 10.
    heatmap[0, 0, 0, 1] = 9.
    heatmap[0, 1, 0, 2] = 8.

    scores, labels, spatial = MultiTaskCenterHead._topk(heatmap, max_num=3)

    assert scores.shape == (1, 3)
    assert labels.tolist() == [[0, 0, 1]]
    assert spatial.tolist() == [[0, 1, 2]]
