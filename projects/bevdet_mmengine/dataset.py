"""Standalone nuScenes info reader for the MMEngine BEVDet smoke test."""

from __future__ import annotations

import pickle
import random
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset


NUSCENES_CLASSES = (
    'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
    'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone')


def _transform_matrix(rotation, translation) -> Tensor:
    matrix = torch.eye(4, dtype=torch.float32)
    quaternion = torch.as_tensor(rotation, dtype=torch.float32)
    quaternion = quaternion / quaternion.norm().clamp_min(1e-12)
    w, x, y, z = quaternion.unbind()
    matrix[:3, :3] = torch.stack((
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w),
        2 * (x * z + y * w), 2 * (x * y + z * w),
        1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w),
        1 - 2 * (x * x + y * y))).reshape(3, 3)
    matrix[:3, 3] = torch.as_tensor(translation, dtype=torch.float32)
    return matrix


def _sensor_to_key_ego(info: Dict, camera_name: str,
                       ego_camera: str = 'CAM_FRONT') -> Tensor:
    """Match legacy PrepareImageInputs.get_sensor2ego_transformation."""
    camera = info['cams'][camera_name]
    ego = info['cams'][ego_camera]
    sensor_to_sweep_ego = _transform_matrix(
        camera['sensor2ego_rotation'], camera['sensor2ego_translation'])
    sweep_ego_to_global = _transform_matrix(
        camera['ego2global_rotation'], camera['ego2global_translation'])
    key_ego_to_global = _transform_matrix(
        ego['ego2global_rotation'], ego['ego2global_translation'])
    return torch.linalg.inv(key_ego_to_global) @ sweep_ego_to_global @ \
        sensor_to_sweep_ego


def _load_and_transform_image(path: Path, input_size: Tuple[int, int],
                              decode: bool = True
                              ) -> Tuple[Tensor | None, Tensor, Tensor]:
    """Apply the deterministic legacy BEVDet validation resize/crop.

    ``decode=False`` skips the pixel work and returns ``(None, post_rotation,
    post_translation)``; the calibration exporter only needs that geometry, so
    image decoding can be avoided without duplicating the math.
    """
    with Image.open(path) as handle:
        width, height = handle.size
        image = handle.convert('RGB') if decode else None
    target_h, target_w = input_size
    resize = target_w / width
    resized_w, resized_h = int(width * resize), int(height * resize)
    crop_h = resized_h - target_h
    crop_w = max(0, resized_w - target_w) // 2
    if decode:
        image = image.resize((resized_w, resized_h),
                             Image.Resampling.BILINEAR)
        image = image.crop((crop_w, crop_h, crop_w + target_w,
                            crop_h + target_h))

        # Preserve the legacy mmlabNormalize behavior used by this repository.
        array = np.asarray(image, dtype=np.float32)[..., ::-1].copy()
        mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
        std = np.array([58.395, 57.12, 57.375], dtype=np.float32)
        tensor = torch.from_numpy((array - mean) / std).permute(2, 0, 1)
    else:
        tensor = None
    post_rotation = torch.eye(3, dtype=torch.float32)
    post_rotation[0, 0] = resize
    post_rotation[1, 1] = resize
    post_translation = torch.tensor(
        [-float(crop_w), -float(crop_h), 0.0], dtype=torch.float32)
    return (tensor.contiguous() if tensor is not None else None), \
        post_rotation, post_translation


def _image_augmentation(path: Path, data_config: Dict, is_train: bool,
                        decode: bool = True
                        ) -> Tuple[Tensor | None, Tensor, Tensor]:
    if not decode and is_train:
        raise ValueError('decode=False is only supported for validation data')
    with Image.open(path) as handle:
        width, height = handle.size
        image = handle.convert('RGB') if decode else None
    target_h, target_w = data_config['input_size']
    resize = target_w / width
    if is_train:
        resize += random.uniform(*data_config['resize'])
    else:
        resize += data_config.get('resize_test', 0.0)
    resized_w, resized_h = int(width * resize), int(height * resize)
    if is_train:
        crop_h = int((1 - random.uniform(*data_config['crop_h'])) *
                     resized_h) - target_h
        crop_w = int(random.uniform(0, max(0, resized_w - target_w)))
        flip = bool(data_config['flip'] and random.randint(0, 1))
        rotate = random.uniform(*data_config['rot'])
    else:
        crop_h = int((1 - sum(data_config['crop_h']) / 2) *
                     resized_h) - target_h
        crop_w = max(0, resized_w - target_w) // 2
        flip, rotate = False, 0.0

    if decode:
        image = image.resize((resized_w, resized_h),
                             Image.Resampling.BILINEAR)
        image = image.crop((crop_w, crop_h, crop_w + target_w,
                            crop_h + target_h))
    post_rot = torch.eye(2) * resize
    post_tran = torch.tensor([-float(crop_w), -float(crop_h)])
    if flip:
        if decode:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        flip_matrix = torch.tensor([[-1., 0.], [0., 1.]])
        post_rot = flip_matrix @ post_rot
        post_tran = flip_matrix @ post_tran + torch.tensor([target_w, 0.])
    if rotate:
        if decode:
            image = image.rotate(rotate)
        angle = torch.tensor(rotate / 180 * torch.pi)
        rotation = torch.stack((torch.cos(angle), torch.sin(angle),
                                -torch.sin(angle), torch.cos(angle))
                               ).view(2, 2)
        center = torch.tensor([target_w, target_h], dtype=torch.float32) / 2
        post_tran = rotation @ post_tran + rotation @ (-center) + center
        post_rot = rotation @ post_rot

    if decode:
        array = np.asarray(image, dtype=np.float32)[..., ::-1].copy()
        mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
        std = np.array([58.395, 57.12, 57.375], dtype=np.float32)
        tensor = torch.from_numpy((array - mean) / std).permute(2, 0, 1)
    else:
        tensor = None
    post_rotation = torch.eye(3)
    post_rotation[:2, :2] = post_rot
    post_translation = torch.zeros(3)
    post_translation[:2] = post_tran
    return (tensor.contiguous() if tensor is not None else None), \
        post_rotation, post_translation


def _bev_augmentation(boxes: Tensor, config: Dict, is_train: bool):
    if is_train:
        rotate = random.uniform(*config['rot_lim'])
        scale = random.uniform(*config['scale_lim'])
        flip_x = random.random() < config['flip_dx_ratio']
        flip_y = random.random() < config['flip_dy_ratio']
    else:
        rotate, scale, flip_x, flip_y = 0.0, 1.0, False, False
    angle = torch.tensor(rotate / 180 * torch.pi)
    rotation = torch.tensor([[torch.cos(angle), -torch.sin(angle), 0.],
                             [torch.sin(angle), torch.cos(angle), 0.],
                             [0., 0., 1.]])
    scale_matrix = torch.diag(torch.tensor([scale, scale, scale]))
    flip_matrix = torch.eye(3)
    if flip_x:
        flip_matrix = flip_matrix @ torch.diag(torch.tensor([-1., 1., 1.]))
    if flip_y:
        flip_matrix = flip_matrix @ torch.diag(torch.tensor([1., -1., 1.]))
    transform = flip_matrix @ scale_matrix @ rotation
    boxes = boxes.clone()
    if len(boxes):
        boxes[:, :3] = (transform @ boxes[:, :3].unsqueeze(-1)).squeeze(-1)
        boxes[:, 3:6] *= scale
        boxes[:, 6] += angle
        if flip_x:
            boxes[:, 6] = torch.pi - boxes[:, 6]
        if flip_y:
            boxes[:, 6] = -boxes[:, 6]
        if boxes.shape[1] >= 9:
            boxes[:, 7:9] = (transform[:2, :2] @
                             boxes[:, 7:9].unsqueeze(-1)).squeeze(-1)
    return boxes, transform


class NuScenesBEVDetSingleBatchDataset(Dataset):
    """Read legacy BEVDet info PKLs without importing OpenMMLab datasets."""

    def __init__(self,
                 ann_file: str,
                 data_root: str,
                 input_size: Tuple[int, int],
                 camera_names: Sequence[str],
                 use_valid_flag: bool = True,
                 is_train: bool = False,
                 data_config: Dict | None = None,
                 bda_aug_conf: Dict | None = None,
                 point_cloud_range: Sequence[float] | None = None) -> None:
        self.ann_file = Path(ann_file)
        self.data_root = Path(data_root)
        self.input_size = tuple(input_size)
        self.camera_names = tuple(camera_names)
        self.use_valid_flag = use_valid_flag
        self.is_train = is_train
        self.data_config = data_config
        self.bda_aug_conf = bda_aug_conf
        self.point_cloud_range = point_cloud_range
        with self.ann_file.open('rb') as stream:
            payload = pickle.load(stream)
        self.metadata = payload.get('metadata', {}) \
            if isinstance(payload, dict) else {}
        self.infos = payload['infos'] if isinstance(payload, dict) else payload
        if not self.infos:
            raise RuntimeError(f'No samples found in {self.ann_file}')

    def __len__(self) -> int:
        return len(self.infos)

    def get_cat_ids(self, index: int):
        """Return the unique training categories present in one scene."""
        info = self.infos[index]
        if 'ann_infos' in info:
            labels = np.asarray(info['ann_infos'][1], dtype=np.int64)
        else:
            valid = (info['valid_flag'] if self.use_valid_flag else
                     info['num_lidar_pts'] > 0)
            labels = np.asarray([
                NUSCENES_CLASSES.index(name)
                if name in NUSCENES_CLASSES else -1
                for name in np.asarray(info['gt_names'])[valid]
            ], dtype=np.int64)
        return np.unique(labels[(labels >= 0) &
                                (labels < len(NUSCENES_CLASSES))]).tolist()

    def _resolve_image(self, raw_path: str) -> Path:
        path = Path(raw_path)
        candidates = [path, self.data_root / path.name]
        parts = path.parts
        if 'samples' in parts:
            candidates.append(self.data_root / Path(*parts[parts.index(
                'samples'):]))
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(
            f'Cannot resolve camera image {raw_path!r} under {self.data_root}')

    def __getitem__(self, index: int) -> Dict:
        info = self.infos[index]
        images, rots, trans, intrinsics = [], [], [], []
        post_rots, post_trans = [], []
        for camera_name in self.camera_names:
            camera = info['cams'][camera_name]
            image_path = self._resolve_image(camera['data_path'])
            if self.data_config is not None:
                image, post_rot, post_tran = _image_augmentation(
                    image_path, self.data_config, self.is_train)
            else:
                image, post_rot, post_tran = _load_and_transform_image(
                    image_path, self.input_size)
            sensor_to_ego = _sensor_to_key_ego(info, camera_name)
            images.append(image)
            rots.append(sensor_to_ego[:3, :3])
            trans.append(sensor_to_ego[:3, 3])
            intrinsics.append(torch.as_tensor(
                camera['cam_intrinsic'], dtype=torch.float32))
            post_rots.append(post_rot)
            post_trans.append(post_tran)

        if 'ann_infos' in info:
            raw_boxes, raw_labels = info['ann_infos']
            raw_boxes = np.asarray(raw_boxes, dtype=np.float32)
            if raw_boxes.size == 0:
                raw_boxes = raw_boxes.reshape(0, 9)
            boxes = torch.as_tensor(raw_boxes, dtype=torch.float32)
            labels = torch.as_tensor(raw_labels, dtype=torch.long)
        else:
            valid = (info['valid_flag'] if self.use_valid_flag else
                     info['num_lidar_pts'] > 0)
            boxes = torch.as_tensor(info['gt_boxes'][valid],
                                    dtype=torch.float32)
            velocity = torch.as_tensor(info['gt_velocity'][valid],
                                       dtype=torch.float32).nan_to_num_()
            boxes = torch.cat((boxes, velocity), dim=-1)
            labels = torch.tensor([
                NUSCENES_CLASSES.index(name)
                if name in NUSCENES_CLASSES else -1
                for name in info['gt_names'][valid]
            ], dtype=torch.long)
        keep = (labels >= 0) & (labels < len(NUSCENES_CLASSES))
        boxes, labels = boxes[keep], labels[keep]
        if self.bda_aug_conf is not None:
            boxes, bda = _bev_augmentation(
                boxes, self.bda_aug_conf, self.is_train)
        else:
            bda = torch.eye(3, dtype=torch.float32)
        if self.point_cloud_range is not None and len(boxes):
            x_min, y_min, _, x_max, y_max, _ = self.point_cloud_range
            keep = ((boxes[:, 0] >= x_min) & (boxes[:, 0] <= x_max) &
                    (boxes[:, 1] >= y_min) & (boxes[:, 1] <= y_max))
            boxes, labels = boxes[keep], labels[keep]
        return dict(
            inputs=dict(
                images=torch.stack(images),
                camera=dict(
                    rots=torch.stack(rots),
                    trans=torch.stack(trans),
                    intrinsics=torch.stack(intrinsics),
                    post_rots=torch.stack(post_rots),
                    post_trans=torch.stack(post_trans),
                    bda=bda,
                )),
            data_samples=dict(
                gt_bboxes_3d=boxes,
                gt_labels_3d=labels,
                token=info.get('token', str(index)),
            ))


class CBGSDataset(Dataset):
    """Class-balanced scene sampling matching the legacy BEVDet wrapper."""

    def __init__(self, dataset: Dataset) -> None:
        self.dataset = dataset
        class_sample_indices = {
            class_id: [] for class_id in range(len(NUSCENES_CLASSES))}
        for index in range(len(dataset)):
            for class_id in dataset.get_cat_ids(index):
                class_sample_indices[class_id].append(index)

        duplicated_samples = sum(map(len, class_sample_indices.values()))
        if duplicated_samples == 0:
            raise RuntimeError('CBGS requires at least one labeled sample')
        target_fraction = 1.0 / len(NUSCENES_CLASSES)
        self.sample_indices = []
        for class_id, indices in class_sample_indices.items():
            if not indices:
                raise RuntimeError(
                    f'CBGS found no samples for {NUSCENES_CLASSES[class_id]}')
            class_fraction = len(indices) / duplicated_samples
            sample_count = int(len(indices) * target_fraction / class_fraction)
            self.sample_indices.extend(
                np.random.choice(indices, sample_count).tolist())

    def __len__(self) -> int:
        return len(self.sample_indices)

    def __getitem__(self, index: int) -> Dict:
        return self.dataset[self.sample_indices[index]]


def single_batch_collate(samples: Sequence[Dict]) -> Dict:
    inputs = dict(
        images=torch.stack([sample['inputs']['images'] for sample in samples]),
        camera={
            key: torch.stack([
                sample['inputs']['camera'][key] for sample in samples
            ])
            for key in ('rots', 'trans', 'intrinsics', 'post_rots',
                        'post_trans', 'bda')
        })
    return dict(inputs=inputs,
                data_samples=[sample['data_samples'] for sample in samples])
