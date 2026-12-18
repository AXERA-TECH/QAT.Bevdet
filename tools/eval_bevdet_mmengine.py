#!/usr/bin/env python3
"""Run BEVDet prediction and official nuScenes NDS/mAP evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from mmengine.config import Config
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from projects.bevdet_mmengine import (  # noqa: E402
    BEVDetR50Smoke, NuScenesBEVDetSingleBatchDataset, load_float_checkpoint,
    single_batch_collate)
from projects.bevdet_mmengine.dataset import NUSCENES_CLASSES  # noqa: E402

DEFAULT_ATTRIBUTES = {
    'car': 'vehicle.parked', 'pedestrian': 'pedestrian.moving',
    'trailer': 'vehicle.parked', 'truck': 'vehicle.parked',
    'bus': 'vehicle.moving', 'motorcycle': 'cycle.without_rider',
    'construction_vehicle': 'vehicle.parked',
    'bicycle': 'cycle.without_rider', 'barrier': '', 'traffic_cone': ''}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(
        ROOT / 'projects/bevdet_mmengine/bevdet_r50_repro.py'))
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--pool-backend', choices=['reference', 'cuda'],
                        default=None)
    parser.add_argument('--output-dir', default=str(
        ROOT / 'work_dirs/bevdet-r50-mmengine-eval'))
    parser.add_argument('--max-samples', type=int, default=None)
    parser.add_argument('--format-only', action='store_true')
    parser.add_argument(
        '--version', choices=['v1.0-mini', 'v1.0-trainval'], default=None,
        help='nuScenes dataset version. By default it is read from the '
             'annotation PKL metadata or detected under data-root.')
    return parser.parse_args()


def move_to_device(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=True)
    if isinstance(value, dict):
        return {key: move_to_device(item, device)
                for key, item in value.items()}
    if isinstance(value, list):
        return [move_to_device(item, device) for item in value]
    return value


def attribute_for(name, velocity):
    speed = float(torch.linalg.vector_norm(velocity[:2]))
    if speed > .2:
        if name in ('car', 'construction_vehicle', 'bus', 'truck', 'trailer'):
            return 'vehicle.moving'
        if name in ('bicycle', 'motorcycle'):
            return 'cycle.with_rider'
    else:
        if name == 'pedestrian':
            return 'pedestrian.standing'
        if name == 'bus':
            return 'vehicle.stopped'
    return DEFAULT_ATTRIBUTES[name]


def _quat_rotate(quaternion, vector):
    """Rotate a 3-vector by [w, x, y, z] without pyquaternion."""
    q = torch.as_tensor(quaternion, dtype=torch.float64)
    q = q / q.norm().clamp_min(1e-12)
    w, x, y, z = q
    v = torch.as_tensor(vector, dtype=torch.float64)
    t = 2 * torch.linalg.cross(q[1:], v)
    return v + w * t + torch.linalg.cross(q[1:], t)


def _quat_mul(first, second):
    w1, x1, y1, z1 = first
    w2, x2, y2, z2 = second
    return [w1*w2 - x1*x2 - y1*y2 - z1*z2,
            w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2,
            w1*z2 + x1*y2 - y1*x2 + z1*w2]


def resolve_nuscenes_version(requested, metadata, data_root):
    if requested:
        version = requested
    else:
        version = metadata.get('version') if metadata else None
        if not version:
            available = [candidate for candidate in
                         ('v1.0-mini', 'v1.0-trainval')
                         if (Path(data_root) / candidate).is_dir()]
            if len(available) != 1:
                raise RuntimeError(
                    'Cannot determine the nuScenes version. Pass '
                    '--version v1.0-mini or --version v1.0-trainval.')
            version = available[0]
    table_root = Path(data_root) / version
    if not table_root.is_dir():
        raise FileNotFoundError(
            f'nuScenes metadata directory not found: {table_root}. '
            f'Check --version and val_dataset.data_root.')
    return version


def format_sample(result, info):
    ego = info['cams']['CAM_FRONT']
    global_rotation = ego['ego2global_rotation']
    global_translation = torch.tensor(ego['ego2global_translation'])
    annotations = []
    for box, score, label in zip(result['boxes_3d'].cpu(),
                                 result['scores_3d'].cpu(),
                                 result['labels_3d'].cpu()):
        # Match the legacy CenterHead merge: convert gravity-center z to the
        # LiDAR box origin before formatting.
        box = box.clone()
        box[2] -= box[5] * .5
        center = _quat_rotate(global_rotation, box[:3].numpy()).to(torch.float32)
        center += global_translation
        half = float(box[6]) * .5
        yaw = [torch.cos(torch.tensor(half)), torch.tensor(0.), torch.tensor(0.),
               torch.sin(torch.tensor(half))]
        orientation = _quat_mul(global_rotation, yaw)
        velocity = _quat_rotate(global_rotation, [float(box[7]), float(box[8]), 0.]).to(torch.float32)
        name = NUSCENES_CLASSES[int(label)]
        annotations.append(dict(
            sample_token=info['token'],
            translation=center.tolist(),
            size=box[[4, 3, 5]].tolist(),
            rotation=[float(value) for value in orientation],
            velocity=velocity[:2].tolist(),
            detection_name=name,
            detection_score=float(score),
            attribute_name=attribute_for(name, velocity)))
    return annotations


def evaluate_model(model, cfg, device, output_dir, max_samples=None,
                   format_only=False, version=None):
    """Evaluate an already-loaded model and return official metrics."""
    dataset_cfg = dict(cfg.val_dataset)
    ann_file, data_root = dataset_cfg.pop('ann_file'), dataset_cfg.pop('data_root')
    dataset = NuScenesBEVDetSingleBatchDataset(
        ann_file=ann_file, data_root=data_root, **dataset_cfg)
    sample_count = min(max_samples or len(dataset), len(dataset))
    loader = DataLoader(
        Subset(dataset, range(sample_count)), batch_size=1, shuffle=False,
        num_workers=cfg.val_dataloader.num_workers,
        collate_fn=single_batch_collate)
    results = {}
    with torch.no_grad():
        for index, batch in enumerate(loader):
            output = model(**move_to_device(batch, device), mode='predict')[0]
            info = dataset.infos[index]
            results[info['token']] = format_sample(output, info)
            if (index + 1) % 10 == 0 or index + 1 == sample_count:
                print(f'predicted {index + 1}/{sample_count}')
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / 'results_nusc.json'
    submission = dict(
        meta=dict(use_camera=True, use_lidar=False, use_radar=False,
                  use_map=False, use_external=False), results=results)
    result_path.write_text(json.dumps(submission), encoding='utf-8')
    print(f'Wrote {result_path}')
    if format_only or sample_count != len(dataset):
        print('Skipping official metrics because evaluation is partial/format-only.')
        return None
    try:
        from nuscenes import NuScenes
        from nuscenes.eval.common.config import config_factory
        from nuscenes.eval.detection.evaluate import NuScenesEval
    except ImportError as error:
        raise RuntimeError(
            'Official evaluation requires: pip install nuscenes-devkit') \
            from error
    version = resolve_nuscenes_version(
        version, dataset.metadata, data_root)
    print(f'Using nuScenes version={version}')
    nusc = NuScenes(version=version, dataroot=data_root, verbose=False)
    evaluator = NuScenesEval(
        nusc, config=config_factory('detection_cvpr_2019'),
        result_path=str(result_path),
        eval_set='mini_val' if version == 'v1.0-mini' else 'val',
        output_dir=str(output_dir), verbose=True)
    evaluator.main(render_curves=False)
    metrics = json.loads((output_dir / 'metrics_summary.json').read_text())
    print(f'NDS: {metrics["nd_score"]:.6f}')
    print(f'mAP: {metrics["mean_ap"]:.6f}')
    return metrics


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    device = torch.device(args.device)
    model_cfg = dict(cfg.model)
    model_cfg.pop('type')
    if args.pool_backend:
        model_cfg['pool_backend'] = args.pool_backend
    model = BEVDetR50Smoke(**model_cfg).to(device).eval()
    load_float_checkpoint(model, args.checkpoint)
    evaluate_model(model, cfg, device, args.output_dir, args.max_samples,
                   args.format_only, args.version)


if __name__ == '__main__':
    main()
