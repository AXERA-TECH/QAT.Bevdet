"""A dependency-light BEVDet-R50 model for MMEngine migration smoke tests.

This module deliberately depends on MMEngine, PyTorch and torchvision only.
The voxel pooling implementation is a differentiable PyTorch reference used
to validate the model/data/loss contract before enabling the CUDA kernel.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F
from mmengine.model import BaseModel
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from .ops.rotated_nms import nms_rotated as native_nms_rotated
from torchvision.models import ResNet50_Weights, resnet50


class ResNet50Encoder(nn.Module):
    """ResNet-50 image encoder returning a 512-channel stride-16 feature."""

    def __init__(self, out_channels: int = 512,
                 pretrained: bool = False, with_cp: bool = False) -> None:
        super().__init__()
        weights = ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        net = resnet50(weights=weights)
        self.conv1 = net.conv1
        self.bn1 = net.bn1
        self.relu = net.relu
        self.maxpool = net.maxpool
        self.layer1 = net.layer1
        self.layer2 = net.layer2
        self.layer3 = net.layer3
        self.layer4 = net.layer4
        self.with_cp = with_cp

    def forward(self, images: Tensor) -> Tuple[Tensor, Tensor]:
        x = self.maxpool(self.relu(self.bn1(self.conv1(images))))
        run = (lambda layer, value: checkpoint(
            layer, value, use_reentrant=False)) if self.with_cp and \
            self.training else (lambda layer, value: layer(value))
        x = run(self.layer1, x)
        x = run(self.layer2, x)
        c3 = run(self.layer3, x)
        c4 = run(self.layer4, c3)
        return c3, c4


class ConvOnly(nn.Module):
    """Conv wrapper whose state_dict matches MMCV ConvModule without norm."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int,
                 padding: int = 0):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size,
                              padding=padding)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(x)


class CustomFPN(nn.Module):
    """The one-output CustomFPN used by the original BEVDet-R50 config."""

    def __init__(self):
        super().__init__()
        self.lateral_convs = nn.ModuleList(
            [ConvOnly(1024, 512, 1), ConvOnly(2048, 512, 1)])
        self.fpn_convs = nn.ModuleList([ConvOnly(512, 512, 3, padding=1)])
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(self, features: Tuple[Tensor, Tensor]) -> Tensor:
        laterals = [layer(value) for layer, value in
                    zip(self.lateral_convs, features)]
        laterals[0] = laterals[0] + F.interpolate(
            laterals[1], size=laterals[0].shape[-2:], mode='nearest')
        return self.fpn_convs[0](laterals[0])


class TorchLSSViewTransformer(nn.Module):
    """Lift-Splat-Shoot view transformer with reference voxel pooling."""

    def __init__(self,
                 input_size: Tuple[int, int],
                 grid_config: Dict[str, Sequence[float]],
                 in_channels: int = 512,
                 out_channels: int = 80,
                 downsample: int = 16,
                 pool_backend: str = 'reference') -> None:
        super().__init__()
        self.out_channels = out_channels
        self.downsample = downsample
        if pool_backend not in ('reference', 'cuda'):
            raise ValueError(f'Unsupported pool backend: {pool_backend}')
        self.pool_backend = pool_backend
        lower = [grid_config[k][0] for k in ('x', 'y', 'z')]
        interval = [grid_config[k][2] for k in ('x', 'y', 'z')]
        size = [(grid_config[k][1] - grid_config[k][0]) /
                grid_config[k][2] for k in ('x', 'y', 'z')]
        self.register_buffer('grid_lower_bound', torch.tensor(lower), False)
        self.register_buffer('grid_interval', torch.tensor(interval), False)
        self.register_buffer('grid_size', torch.tensor(size).long(), False)

        height, width = input_size
        feat_h, feat_w = height // downsample, width // downsample
        depth_cfg = grid_config['depth']
        depth = torch.arange(*depth_cfg, dtype=torch.float32)
        self.depth_bins = len(depth)
        d = depth.view(-1, 1, 1).expand(-1, feat_h, feat_w)
        x = torch.linspace(0, width - 1, feat_w).view(1, 1, feat_w)
        x = x.expand(self.depth_bins, feat_h, feat_w)
        y = torch.linspace(0, height - 1, feat_h).view(1, feat_h, 1)
        y = y.expand(self.depth_bins, feat_h, feat_w)
        self.register_buffer('frustum', torch.stack((x, y, d), dim=-1), False)
        self.depth_net = nn.Conv2d(
            in_channels, self.depth_bins + out_channels, kernel_size=1)

    def get_geometry(self, rots: Tensor, trans: Tensor, intrinsics: Tensor,
                     post_rots: Tensor, post_trans: Tensor,
                     bda: Tensor) -> Tensor:
        batch, cameras = trans.shape[:2]
        points = self.frustum.to(rots)
        points = points.view(1, 1, *points.shape).expand(
            batch, cameras, *points.shape)
        points = points - post_trans[:, :, None, None, None, :]
        inv_post = torch.linalg.inv(post_rots)
        points = torch.matmul(
            inv_post[:, :, None, None, None], points.unsqueeze(-1))
        xy = points[..., :2, :] * points[..., 2:3, :]
        points = torch.cat((xy, points[..., 2:3, :]), dim=-2)
        cam_to_ego = torch.matmul(rots, torch.linalg.inv(intrinsics))
        points = torch.matmul(
            cam_to_ego[:, :, None, None, None], points).squeeze(-1)
        points = points + trans[:, :, None, None, None, :]
        return torch.matmul(
            bda[:, None, None, None, None], points.unsqueeze(-1)).squeeze(-1)

    def voxel_pool(self, geometry: Tensor, depth: Tensor,
                   features: Tensor) -> Tensor:
        """Splat camera features into BEV using differentiable index_add_."""
        batch, cameras, depth_count, feat_h, feat_w, _ = geometry.shape
        channels = features.shape[2]
        weighted = (depth.unsqueeze(-1) *
                    features.permute(0, 1, 3, 4, 2).unsqueeze(2))
        coords = ((geometry - self.grid_lower_bound) /
                  self.grid_interval).long()
        size_x, size_y, size_z = [int(v) for v in self.grid_size]
        outputs = []
        for batch_idx in range(batch):
            coord = coords[batch_idx].reshape(-1, 3)
            value = weighted[batch_idx].reshape(-1, channels)
            keep = ((coord[:, 0] >= 0) & (coord[:, 0] < size_x) &
                    (coord[:, 1] >= 0) & (coord[:, 1] < size_y) &
                    (coord[:, 2] >= 0) & (coord[:, 2] < size_z))
            coord, value = coord[keep], value[keep]
            linear = coord[:, 2] * (size_y * size_x)
            linear = linear + coord[:, 1] * size_x + coord[:, 0]
            pooled = value.new_zeros((size_z * size_y * size_x, channels))
            pooled.index_add_(0, linear, value)
            pooled = pooled.view(size_z, size_y, size_x, channels)
            pooled = pooled.permute(0, 3, 1, 2).reshape(
                size_z * channels, size_y, size_x)
            outputs.append(pooled)
        return torch.stack(outputs)

    def voxel_pool_cuda(self, geometry: Tensor, depth: Tensor,
                        features: Tensor) -> Tensor:
        from .ops import bev_pool_v2_cuda

        batch, cameras, depth_count, feat_h, feat_w, _ = geometry.shape
        channels = features.shape[2]
        size_x, size_y, size_z = [int(v) for v in self.grid_size]
        point_count = batch * cameras * depth_count * feat_h * feat_w
        ranks_depth = torch.arange(point_count, device=geometry.device)
        ranks_feat = torch.arange(
            batch * cameras * feat_h * feat_w, device=geometry.device)
        ranks_feat = ranks_feat.view(batch, cameras, 1, feat_h, feat_w)
        ranks_feat = ranks_feat.expand(
            batch, cameras, depth_count, feat_h, feat_w).reshape(-1)
        coords = ((geometry - self.grid_lower_bound) /
                  self.grid_interval).long().reshape(-1, 3)
        batch_index = torch.arange(batch, device=geometry.device)
        batch_index = batch_index.view(batch, 1).expand(
            batch, point_count // batch).reshape(-1)
        keep = ((coords[:, 0] >= 0) & (coords[:, 0] < size_x) &
                (coords[:, 1] >= 0) & (coords[:, 1] < size_y) &
                (coords[:, 2] >= 0) & (coords[:, 2] < size_z))
        coords = coords[keep]
        ranks_depth, ranks_feat = ranks_depth[keep], ranks_feat[keep]
        ranks_bev = (batch_index[keep] * size_z * size_y * size_x +
                     coords[:, 2] * size_y * size_x +
                     coords[:, 1] * size_x + coords[:, 0])
        if ranks_bev.numel() == 0:
            return features.new_zeros(
                batch, size_z * channels, size_y, size_x)
        order = ranks_bev.argsort()
        ranks_bev = ranks_bev[order]
        ranks_depth, ranks_feat = ranks_depth[order], ranks_feat[order]
        starts_mask = torch.ones_like(ranks_bev, dtype=torch.bool)
        starts_mask[1:] = ranks_bev[1:] != ranks_bev[:-1]
        starts = torch.where(starts_mask)[0].int()
        lengths = torch.empty_like(starts)
        lengths[:-1] = starts[1:] - starts[:-1]
        lengths[-1] = len(ranks_bev) - starts[-1]
        feature_layout = features.permute(0, 1, 3, 4, 2).contiguous()
        output = bev_pool_v2_cuda(
            depth, feature_layout, ranks_depth, ranks_feat, ranks_bev,
            (batch, size_z, size_y, size_x, channels), starts, lengths)
        return output.permute(0, 1, 4, 2, 3).reshape(
            batch, size_z * channels, size_y, size_x)

    def forward(self, image_features: Tensor, camera: Dict[str, Tensor]
                ) -> Tuple[Tensor, Tensor]:
        batch, cameras, channels, height, width = image_features.shape
        raw = self.depth_net(image_features.reshape(
            batch * cameras, channels, height, width))
        raw = raw.view(batch, cameras, -1, height, width)
        depth = raw[:, :, :self.depth_bins].softmax(dim=2)
        features = raw[:, :, self.depth_bins:]
        geometry = self.get_geometry(
            camera['rots'], camera['trans'], camera['intrinsics'],
            camera['post_rots'], camera['post_trans'], camera['bda'])
        pool = (self.voxel_pool_cuda if self.pool_backend == 'cuda'
                else self.voxel_pool)
        return pool(geometry, depth, features), depth


class LegacyBasicBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1,
                               bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1,
                               bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = (None if in_channels == out_channels and stride == 1
                           else nn.Conv2d(in_channels, out_channels, 3, stride,
                                          1))

    def forward(self, x: Tensor) -> Tensor:
        residual = x if self.downsample is None else self.downsample(x)
        x = F.relu(self.bn1(self.conv1(x)), inplace=True)
        return F.relu(self.bn2(self.conv2(x)) + residual, inplace=True)


class CustomBEVResNet(nn.Module):
    """CustomResNet topology and state_dict hierarchy from BEVDet."""

    def __init__(self, in_channels: int = 80):
        super().__init__()
        channels = (160, 320, 640)
        layers = []
        current = in_channels
        for output in channels:
            layers.append(nn.Sequential(
                LegacyBasicBlock(current, output, 2),
                LegacyBasicBlock(output, output)))
            current = output
        self.layers = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> List[Tensor]:
        outputs = []
        for layer in self.layers:
            x = layer(x)
            outputs.append(x)
        return outputs


class FPNLSS(nn.Module):
    """Original FPN_LSS topology combining first and last BEV stages."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(800, 512, 3, padding=1, bias=False),
            nn.BatchNorm2d(512), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1, bias=False),
            nn.BatchNorm2d(512), nn.ReLU(inplace=True))
        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(512, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 1))

    def forward(self, features: List[Tensor]) -> Tensor:
        low, high = features[0], features[2]
        high = F.interpolate(high, size=low.shape[-2:], mode='bilinear',
                             align_corners=True)
        return self.up2(self.conv(torch.cat((low, high), dim=1)))


TASK_CLASSES = ((0,), (1, 2), (3, 4), (5,), (6, 7), (8, 9))
REGRESSION_HEADS = {'reg': 2, 'height': 1, 'dim': 3, 'rot': 2, 'vel': 2}


def gaussian_radius(height: Tensor, width: Tensor,
                    min_overlap: float = 0.1) -> Tensor:
    a1, b1 = 1.0, height + width
    c1 = width * height * (1 - min_overlap) / (1 + min_overlap)
    r1 = (b1 + torch.sqrt(b1.square() - 4 * a1 * c1)) / 2
    a2, b2 = 4.0, 2 * (height + width)
    c2 = (1 - min_overlap) * width * height
    r2 = (b2 + torch.sqrt(b2.square() - 4 * a2 * c2)) / 2
    a3, b3 = 4 * min_overlap, -2 * min_overlap * (height + width)
    c3 = (min_overlap - 1) * width * height
    r3 = (b3 + torch.sqrt(b3.square() - 4 * a3 * c3)) / 2
    return torch.minimum(torch.minimum(r1, r2), r3)


def draw_gaussian(heatmap: Tensor, center: Tensor, radius: int) -> None:
    diameter = 2 * radius + 1
    coordinate = torch.arange(
        diameter, dtype=heatmap.dtype, device=heatmap.device) - radius
    yy, xx = torch.meshgrid(coordinate, coordinate, indexing='ij')
    gaussian = torch.exp(-(xx.square() + yy.square()) /
                         (2 * (diameter / 6)**2))
    x, y = int(center[0]), int(center[1])
    height, width = heatmap.shape
    left, right = min(x, radius), min(width - x, radius + 1)
    top, bottom = min(y, radius), min(height - y, radius + 1)
    if min(left + right, top + bottom) <= 0:
        return
    target = heatmap[y - top:y + bottom, x - left:x + right]
    kernel = gaussian[radius - top:radius + bottom,
                      radius - left:radius + right]
    target.copy_(torch.maximum(target, kernel))


def distributed_mean(value: Tensor) -> Tensor:
    """Match MMCV ``reduce_mean`` for detached loss normalizers."""
    value = value.detach().clone()
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(value, op=dist.ReduceOp.SUM)
        value /= dist.get_world_size()
    return value


def gaussian_focal_loss(prediction: Tensor, target: Tensor,
                        normalizer: Tensor | None = None) -> Tensor:
    prediction = prediction.sigmoid().clamp(1e-4, 1 - 1e-4)
    positive = target.eq(1)
    negative_weight = (1 - target).pow(4)
    positive_loss = -(prediction.log()) * (1 - prediction).pow(2) * positive
    negative_loss = -(1 - prediction).log() * prediction.pow(2) * \
        negative_weight * (~positive)
    if normalizer is None:
        normalizer = positive.sum()
    normalizer = normalizer.clamp_min(1)
    return (positive_loss.sum() + negative_loss.sum()) / normalizer


class ConvBNReLU(nn.Module):
    """ConvModule-compatible naming for checkpoint key parity."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, padding=1,
                              bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.activate = nn.ReLU(inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.activate(self.bn(self.conv(x)))


class SeparateTaskHead(nn.Module):
    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()
        branch_channels = dict(REGRESSION_HEADS, heatmap=num_classes)
        for name, out_channels in branch_channels.items():
            branch = nn.Sequential(
                ConvBNReLU(in_channels, 64),
                nn.Conv2d(64, out_channels, 3, padding=1))
            setattr(self, name, branch)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, a=0, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        nn.init.constant_(self.heatmap[-1].bias, -2.19)

    def forward(self, x: Tensor) -> Dict[str, Tensor]:
        return {name: getattr(self, name)(x)
                for name in (*REGRESSION_HEADS, 'heatmap')}


class MultiTaskCenterHead(nn.Module):
    """The six-task CenterHead target and loss contract used by BEVDet-R50."""

    def __init__(self, in_channels: int = 256,
                 rotated_nms_backend: str = 'auto'):
        super().__init__()
        if rotated_nms_backend not in ('auto', 'cuda', 'python'):
            raise ValueError(
                'rotated_nms_backend must be auto, cuda, or python; got '
                f'{rotated_nms_backend!r}')
        self.rotated_nms_backend = rotated_nms_backend
        self.shared_conv = ConvBNReLU(in_channels, 64)
        self.task_heads = nn.ModuleList([
            SeparateTaskHead(64, len(classes)) for classes in TASK_CLASSES
        ])
        self.code_weights = (1., 1., 1., 1., 1., 1., 1., 1., .2, .2)
        self.score_threshold = 0.1
        self.pre_max_size = 1000
        self.post_max_size = 83
        self.nms_types = ('rotate', 'rotate', 'rotate', 'circle', 'rotate',
                          'rotate')
        self.nms_thresholds = (0.2, 0.2, 0.2, 0.2, 0.2, 0.5)
        self.min_radii = (4., 12., 10., 1., .85, .175)
        self.nms_factors = (1., (.7, .7), (.4, .55), 1.1, (1., 1.),
                            (4.5, 9.))
        self.post_center_range = (-61.2, -61.2, -10., 61.2, 61.2, 10.)

    def forward(self, x: Tensor) -> List[Dict[str, Tensor]]:
        x = self.shared_conv(x)
        return [head(x) for head in self.task_heads]

    def _targets_for_task(self, task_id: int, boxes: List[Tensor],
                          labels: List[Tensor], feature_size: Tuple[int, int],
                          pc_range: Sequence[float]):
        batch_size = len(boxes)
        height, width = feature_size
        device, dtype = boxes[0].device, boxes[0].dtype
        classes = TASK_CLASSES[task_id]
        heatmap = torch.zeros(
            batch_size, len(classes), height, width, device=device, dtype=dtype)
        targets, indices, masks = [], [], []
        x_min, y_min, _, x_max, y_max, _ = pc_range
        cell_x = (x_max - x_min) / width
        cell_y = (y_max - y_min) / height
        for batch_boxes, batch_labels in zip(boxes, labels):
            sample_targets, sample_indices = [], []
            for box, global_label in zip(batch_boxes, batch_labels):
                label = int(global_label)
                if label not in classes:
                    continue
                center_x = (box[0] - x_min) / cell_x
                center_y = (box[1] - y_min) / cell_y
                center_int = torch.stack((center_x, center_y)).long()
                if not (0 <= center_int[0] < width and
                        0 <= center_int[1] < height):
                    continue
                box_width = box[3] / cell_x
                box_length = box[4] / cell_y
                radius = max(2, int(gaussian_radius(
                    box_length, box_width, 0.1)))
                draw_gaussian(heatmap[len(targets), classes.index(label)],
                              center_int, radius)
                yaw = box[6]
                velocity = (box[7:9] if box.numel() >= 9 else
                            box.new_zeros(2))
                encoded = torch.cat((
                    torch.stack((center_x - center_int[0],
                                 center_y - center_int[1])),
                    box[2:3], box[3:6].clamp_min(1e-5).log(),
                    torch.sin(yaw).view(1), torch.cos(yaw).view(1), velocity))
                sample_targets.append(encoded)
                sample_indices.append(center_int[1] * width + center_int[0])
            if sample_targets:
                targets.append(torch.stack(sample_targets))
                indices.append(torch.stack(sample_indices).long())
                masks.append(torch.ones(len(sample_targets), dtype=torch.bool,
                                        device=device))
            else:
                targets.append(torch.zeros(0, 10, device=device, dtype=dtype))
                indices.append(torch.zeros(0, dtype=torch.long, device=device))
                masks.append(torch.zeros(0, dtype=torch.bool, device=device))
        return heatmap, targets, indices, masks

    def loss(self, predictions: List[Dict[str, Tensor]], boxes: List[Tensor],
             labels: List[Tensor], pc_range: Sequence[float]) -> Dict[str, Tensor]:
        losses = {}
        slices = (('xy', 0, 2), ('z', 2, 3), ('whl', 3, 6),
                  ('yaw', 6, 8), ('vel', 8, 10))
        for task_id, prediction in enumerate(predictions):
            height, width = prediction['heatmap'].shape[-2:]
            heatmap, targets, indices, _ = self._targets_for_task(
                task_id, boxes, labels, (height, width), pc_range)
            heatmap_normalizer = distributed_mean(
                heatmap.eq(1).sum().to(dtype=heatmap.dtype))
            losses[f'task{task_id}.loss_heatmap'] = gaussian_focal_loss(
                prediction['heatmap'], heatmap, heatmap_normalizer)
            regression = torch.cat(tuple(
                prediction[name] for name in REGRESSION_HEADS), dim=1)
            gathered_predictions, gathered_targets = [], []
            for batch_id, (target, index) in enumerate(zip(targets, indices)):
                if index.numel() == 0:
                    continue
                flattened = regression[batch_id].permute(1, 2, 0).reshape(-1, 10)
                gathered_predictions.append(flattened[index])
                gathered_targets.append(target)
            bbox_normalizer = distributed_mean(regression.new_tensor(
                sum(target.shape[0] for target in targets))).clamp_min(1e-4)
            if gathered_predictions:
                pred = torch.cat(gathered_predictions)
                target = torch.cat(gathered_targets)
                valid = torch.isfinite(target)
                weights = pred.new_tensor(self.code_weights).expand_as(pred)
                for name, begin, end in slices:
                    difference = (pred[:, begin:end] -
                                  target[:, begin:end].nan_to_num()).abs()
                    weight = weights[:, begin:end] * valid[:, begin:end]
                    losses[f'task{task_id}.loss_{name}'] = (
                        difference * weight).sum() / bbox_normalizer * 0.25
            else:
                zero = regression.sum() * 0
                for name, _, _ in slices:
                    losses[f'task{task_id}.loss_{name}'] = zero
        return losses

    @staticmethod
    def _gather(feature: Tensor, indices: Tensor) -> Tensor:
        feature = feature.permute(0, 2, 3, 1).reshape(
            feature.shape[0], -1, feature.shape[1])
        return feature.gather(
            1, indices.unsqueeze(-1).expand(-1, -1, feature.shape[-1]))

    @staticmethod
    def _topk(heatmap: Tensor, max_num: int = 500):
        """Match CenterPointBBoxCoder's per-class then global top-k."""
        batch, classes, height, width = heatmap.shape
        spatial_size = height * width
        per_class_k = min(max_num, spatial_size)
        class_scores, class_indices = heatmap.reshape(
            batch, classes, spatial_size).topk(per_class_k, dim=2)
        class_indices = class_indices % spatial_size
        global_count = min(max_num, classes * per_class_k)
        scores, global_indices = class_scores.reshape(batch, -1).topk(
            global_count, dim=1)
        labels = global_indices // per_class_k
        spatial = class_indices.reshape(batch, -1).gather(1, global_indices)
        return scores, labels, spatial

    @staticmethod
    def _circle_nms(boxes: Tensor, radius: float, max_count: int) -> Tensor:
        order = boxes[:, 2].argsort(descending=True)
        keep = []
        while len(order) and len(keep) < max_count:
            current = order[0]
            keep.append(current)
            if len(order) == 1:
                break
            delta = boxes[order[1:], :2] - boxes[current, :2]
            order = order[1:][delta.square().sum(1) > radius * radius]
        return torch.stack(keep) if keep else order.new_zeros(0)

    def _rotated_nms(self, boxes: Tensor, scores: Tensor, threshold: float,
                     pre_max: int, post_max: int) -> Tensor:
        order = scores.argsort(descending=True)[:pre_max]
        if order.numel() == 0:
            return order

        # Keep the official MMCV CUDA implementation as the primary path.
        # The dependency-free polygon implementation below remains useful on
        # CPU-only or extension-free environments.
        if self.rotated_nms_backend in ('auto', 'cuda') and boxes.is_cuda:
            try:
                keep = native_nms_rotated(
                    boxes[order].contiguous(), scores[order].contiguous(),
                    threshold)
                return order[keep[:post_max].to(order.device)]
            except RuntimeError:
                if self.rotated_nms_backend == 'cuda':
                    raise
        elif self.rotated_nms_backend == 'cuda':
            raise RuntimeError(
                'rotated_nms_backend="cuda" requires CUDA input tensors')

        # Sutherland-Hodgman clipping keeps this path dependency-free.  The
        # boxes are convex rectangles, so polygon clipping is exact enough for
        # CenterHead NMS and works on CPU regardless of optional torchvision
        # C++ operators.
        def corners(box):
            x, y, width, length, yaw = [float(v) for v in box]
            c, s = __import__('math').cos(yaw), __import__('math').sin(yaw)
            local = ((-width / 2, -length / 2), (-width / 2, length / 2),
                     (width / 2, length / 2), (width / 2, -length / 2))
            return [(x + px * c - py * s, y + px * s + py * c)
                    for px, py in local]

        def area(poly):
            if len(poly) < 3:
                return 0.0
            return abs(sum(poly[i][0] * poly[(i + 1) % len(poly)][1] -
                           poly[(i + 1) % len(poly)][0] * poly[i][1]
                           for i in range(len(poly))) * .5)

        def inside(point, edge_start, edge_end):
            return ((edge_end[0] - edge_start[0]) * (point[1] - edge_start[1]) -
                    (edge_end[1] - edge_start[1]) * (point[0] - edge_start[0])) <= 1e-8

        def intersection(a, b, c, d):
            den = (a[0] - b[0]) * (c[1] - d[1]) - (a[1] - b[1]) * (c[0] - d[0])
            if abs(den) < 1e-12:
                return b
            t = ((a[0] - c[0]) * (c[1] - d[1]) -
                 (a[1] - c[1]) * (c[0] - d[0])) / den
            return (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))

        def iou(first, second):
            clipped = corners(first)
            clip = corners(second)
            for i, start in enumerate(clip):
                end = clip[(i + 1) % len(clip)]
                if not clipped:
                    break
                output = []
                previous = clipped[-1]
                for current in clipped:
                    current_in, previous_in = inside(current, start, end), inside(previous, start, end)
                    if current_in != previous_in:
                        output.append(intersection(previous, current, start, end))
                    if current_in:
                        output.append(current)
                    previous = current
                clipped = output
            inter = area(clipped)
            first_area, second_area = area(corners(first)), area(corners(second))
            return inter / max(first_area + second_area - inter, 1e-12)

        boxes_cpu = boxes[order].detach().cpu().tolist()
        keep_local = []
        suppressed = [False] * len(order)
        for i, first in enumerate(boxes_cpu):
            if suppressed[i]:
                continue
            keep_local.append(i)
            if len(keep_local) >= post_max:
                break
            for j in range(i + 1, len(boxes_cpu)):
                if suppressed[j]:
                    continue
                if iou(first, boxes_cpu[j]) > threshold:
                    suppressed[j] = True
        return order[torch.tensor(keep_local, device=order.device)]

    def predict(self, predictions: List[Dict[str, Tensor]],
                pc_range: Sequence[float]) -> List[Dict[str, Tensor]]:
        batch_size = predictions[0]['heatmap'].shape[0]
        per_sample = [dict(boxes=[], scores=[], labels=[])
                      for _ in range(batch_size)]
        label_offset = 0
        x_min, y_min, _, x_max, y_max, _ = pc_range
        for task_id, prediction in enumerate(predictions):
            heatmap = prediction['heatmap'].sigmoid()
            batch, classes, height, width = heatmap.shape
            scores, labels, spatial = self._topk(heatmap, self.pre_max_size)
            ys, xs = spatial // width, spatial % width
            reg = self._gather(prediction['reg'], spatial)
            z = self._gather(prediction['height'], spatial)
            dims = self._gather(prediction['dim'], spatial).exp()
            rot = self._gather(prediction['rot'], spatial)
            velocity = self._gather(prediction['vel'], spatial)
            center_x = (xs.unsqueeze(-1) + reg[..., :1]) * \
                ((x_max - x_min) / width) + x_min
            center_y = (ys.unsqueeze(-1) + reg[..., 1:2]) * \
                ((y_max - y_min) / height) + y_min
            yaw = torch.atan2(rot[..., :1], rot[..., 1:2])
            decoded = torch.cat((center_x, center_y, z, dims, yaw, velocity),
                                dim=-1)
            for sample_id in range(batch_size):
                # CenterPointBBoxCoder filters score and center range before
                # task-specific NMS; get_task_detections applies the same
                # range check again after NMS.
                keep = scores[sample_id] > self.score_threshold
                boxes = decoded[sample_id][keep]
                sample_scores = scores[sample_id][keep]
                sample_labels = labels[sample_id][keep]
                post_center_range = boxes.new_tensor(self.post_center_range)
                center_keep = (
                    (boxes[:, :3] >= post_center_range[:3]).all(1) &
                    (boxes[:, :3] <= post_center_range[3:]).all(1))
                boxes = boxes[center_keep]
                sample_scores = sample_scores[center_keep]
                sample_labels = sample_labels[center_keep]
                factor = self.nms_factors[task_id]
                if isinstance(factor, tuple):
                    scaled = boxes.clone()
                    for class_id, value in enumerate(factor):
                        scaled[sample_labels == class_id, 3:6] *= value
                else:
                    scaled = boxes.clone()
                    scaled[:, 3:6] *= factor
                if self.nms_types[task_id] == 'circle':
                    nms_input = torch.cat((scaled[:, :2],
                                           sample_scores[:, None]), dim=1)
                    selected = self._circle_nms(
                        nms_input, self.min_radii[task_id], self.post_max_size)
                else:
                    nms_boxes = scaled[:, [0, 1, 3, 4, 6]]
                    selected = self._rotated_nms(
                        nms_boxes, sample_scores,
                        self.nms_thresholds[task_id], self.pre_max_size,
                        self.post_max_size)
                selected_boxes = boxes[selected]
                center_keep = (
                    (selected_boxes[:, :3] >= post_center_range[:3]).all(1) &
                    (selected_boxes[:, :3] <= post_center_range[3:]).all(1))
                selected = selected[center_keep]
                per_sample[sample_id]['boxes'].append(boxes[selected])
                per_sample[sample_id]['scores'].append(sample_scores[selected])
                per_sample[sample_id]['labels'].append(
                    sample_labels[selected] + label_offset)
            label_offset += len(TASK_CLASSES[task_id])
        results = []
        for sample in per_sample:
            results.append(dict(
                boxes_3d=torch.cat(sample['boxes']),
                scores_3d=torch.cat(sample['scores']),
                labels_3d=torch.cat(sample['labels']).long()))
        return results


class BEVDetR50Smoke(BaseModel):
    """Minimal BEVDet-R50 implementing the MMEngine ``mode='loss'`` API."""

    def __init__(self,
                 input_size: Tuple[int, int] = (64, 176),
                 grid_config: Dict[str, Sequence[float]] | None = None,
                 num_cameras: int = 6,
                 pool_backend: str = 'reference',
                 rotated_nms_backend: str = 'auto',
                 backbone_pretrained: bool = False,
                 with_cp: bool = False,
                 data_preprocessor=None,
                 init_cfg=None) -> None:
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        if grid_config is None:
            grid_config = dict(
                x=(-16.0, 16.0, 1.0), y=(-16.0, 16.0, 1.0),
                z=(-5.0, 3.0, 8.0), depth=(1.0, 17.0, 2.0))
        self.input_size = tuple(input_size)
        self.num_cameras = num_cameras
        self.grid_config = grid_config
        self.pc_range = (
            grid_config['x'][0], grid_config['y'][0], grid_config['z'][0],
            grid_config['x'][1], grid_config['y'][1], grid_config['z'][1])
        self.img_backbone = ResNet50Encoder(
            512, backbone_pretrained, with_cp)
        self.img_neck = CustomFPN()
        self.img_view_transformer = TorchLSSViewTransformer(
            self.input_size, grid_config, 512, 80, 16, pool_backend)
        z_size = int((grid_config['z'][1] - grid_config['z'][0]) /
                     grid_config['z'][2])
        if z_size != 1:
            raise ValueError('The checkpoint-compatible BEV encoder requires '
                             'a single collapsed Z voxel')
        self.img_bev_encoder_backbone = CustomBEVResNet(80)
        self.img_bev_encoder_neck = FPNLSS()
        self.pts_bbox_head = MultiTaskCenterHead(
            256, rotated_nms_backend=rotated_nms_backend)

    def extract_feat(self, inputs: Dict[str, Tensor]) -> Tuple[Tensor, Tensor]:
        images = inputs['images']
        batch, cameras, channels, height, width = images.shape
        assert cameras == self.num_cameras
        features = self.img_neck(self.img_backbone(images.reshape(
            batch * cameras, channels, height, width)))
        features = features.view(batch, cameras, *features.shape[1:])
        bev, depth = self.img_view_transformer(features, inputs['camera'])
        bev = self.img_bev_encoder_backbone(bev)
        return self.img_bev_encoder_neck(bev), depth

    def forward(self, inputs: Dict[str, Tensor], data_samples=None,
                mode: str = 'tensor'):
        """Dispatch using the standard MMEngine model forward contract."""
        if mode == 'loss':
            return self.loss(inputs, data_samples)
        if mode == 'predict':
            return self.predict(inputs, data_samples)
        if mode == 'tensor':
            return self._forward(inputs, data_samples)
        raise RuntimeError(f'Unsupported forward mode: {mode!r}')

    def loss(self, inputs: Dict[str, Tensor], data_samples: List[Dict]
             ) -> Dict[str, Tensor]:
        bev, _ = self.extract_feat(inputs)
        predictions = self.pts_bbox_head(bev)
        boxes = [sample['gt_bboxes_3d'] for sample in data_samples]
        labels = [sample['gt_labels_3d'] for sample in data_samples]
        return self.pts_bbox_head.loss(
            predictions, boxes, labels, self.pc_range)

    def predict(self, inputs: Dict[str, Tensor], data_samples=None):
        bev, _ = self.extract_feat(inputs)
        return self.pts_bbox_head.predict(self.pts_bbox_head(bev), self.pc_range)

    def _forward(self, inputs: Dict[str, Tensor], data_samples=None):
        return self.predict(inputs, data_samples)
