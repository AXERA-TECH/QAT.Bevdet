#!/usr/bin/env python3
"""Run one BEVDet-R50 float training batch with MMEngine and PyTorch 2.6."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
from mmengine.config import Config
from mmengine.optim import build_optim_wrapper
from mmengine.runner import set_random_seed
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from projects.bevdet_mmengine import (  # noqa: E402
    BEVDetR50Smoke, NuScenesBEVDetSingleBatchDataset, load_float_checkpoint,
    single_batch_collate)

CAMERA_NAMES = ('CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT',
                'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT')


def parse_args():
    parser = argparse.ArgumentParser(
        description='MMEngine BEVDet-R50 one-batch float smoke test')
    parser.add_argument(
        '--config',
        default=str(ROOT / 'projects/bevdet_mmengine/smoke_config.py'))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--num-cameras', type=int, default=None)
    parser.add_argument('--ann-file', default=None,
                        help='Legacy BEVDet nuScenes info PKL. If omitted, '
                             'a synthetic batch is used.')
    parser.add_argument('--data-root', default=str(ROOT / 'data/nuscenes'))
    parser.add_argument('--sample-index', type=int, default=0)
    parser.add_argument('--load-from', default=None,
                        help='Strictly load a float BEVDet-R50 checkpoint.')
    parser.add_argument('--pool-backend', choices=['reference', 'cuda'],
                        default=None)
    return parser.parse_args()


def make_batch(model: BEVDetR50Smoke, batch_size: int, device: torch.device):
    cameras = model.num_cameras
    height, width = model.input_size
    images = torch.randn(batch_size, cameras, 3, height, width, device=device)
    identity = torch.eye(3, device=device)
    rots = identity.view(1, 1, 3, 3).repeat(batch_size, cameras, 1, 1)
    post_rots = rots.clone()
    bda = identity.view(1, 3, 3).repeat(batch_size, 1, 1)
    trans = torch.zeros(batch_size, cameras, 3, device=device)
    # Spread cameras slightly so geometry exercises multiple BEV voxels.
    trans[:, :, 0] = torch.linspace(-1.5, 1.5, cameras, device=device)
    intrinsics = identity.view(1, 1, 3, 3).repeat(
        batch_size, cameras, 1, 1)
    intrinsics[:, :, 0, 0] = width * 0.8
    intrinsics[:, :, 1, 1] = height * 0.8
    intrinsics[:, :, 0, 2] = width / 2
    intrinsics[:, :, 1, 2] = height / 2
    post_trans = torch.zeros(batch_size, cameras, 3, device=device)
    inputs = dict(
        images=images,
        camera=dict(
            rots=rots,
            trans=trans,
            intrinsics=intrinsics,
            post_rots=post_rots,
            post_trans=post_trans,
            bda=bda,
        ),
    )
    data_samples = []
    for batch_idx in range(batch_size):
        boxes = torch.tensor(
            [[float(batch_idx), 0.0, 0.0, 1.8, 4.0, 1.6, 0.0, 0.0, 0.0]],
            device=device)
        labels = torch.tensor([0], dtype=torch.long, device=device)
        data_samples.append(
            dict(gt_bboxes_3d=boxes, gt_labels_3d=labels))
    return dict(inputs=inputs, data_samples=data_samples)


def move_to_device(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: move_to_device(item, device)
                for key, item in value.items()}
    if isinstance(value, list):
        return [move_to_device(item, device) for item in value]
    return value


def make_real_batch(model, args, device):
    camera_names = CAMERA_NAMES[:model.num_cameras]
    dataset = NuScenesBEVDetSingleBatchDataset(
        ann_file=args.ann_file,
        data_root=args.data_root,
        input_size=model.input_size,
        camera_names=camera_names)
    if not 0 <= args.sample_index < len(dataset):
        raise IndexError(
            f'--sample-index must be in [0, {len(dataset) - 1}]')
    loader = DataLoader(
        torch.utils.data.Subset(dataset, [args.sample_index]),
        batch_size=1,
        num_workers=0,
        collate_fn=single_batch_collate)
    return move_to_device(next(iter(loader)), device)


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    set_random_seed(cfg.randomness.seed,
                    deterministic=cfg.randomness.deterministic)
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        print('[warning] CUDA is unavailable; falling back to CPU.')
        args.device = 'cpu'
    device = torch.device(args.device)
    model_cfg = dict(cfg.model)
    model_cfg.pop('type')
    if args.num_cameras is not None:
        model_cfg['num_cameras'] = args.num_cameras
    if args.pool_backend is not None:
        model_cfg['pool_backend'] = args.pool_backend
    model = BEVDetR50Smoke(**model_cfg).to(device).train()
    checkpoint_report = None
    if args.load_from:
        checkpoint_report = load_float_checkpoint(model, args.load_from)
    optim_wrapper = build_optim_wrapper(model, cfg.optim_wrapper)
    batch = (make_real_batch(model, args, device) if args.ann_file else
             make_batch(model, args.batch_size, device))

    optim_wrapper.zero_grad()
    losses = model(**batch, mode='loss')
    total_loss = sum(losses.values())
    if not torch.isfinite(total_loss):
        raise RuntimeError(f'Non-finite total loss: {total_loss.item()}')
    optim_wrapper.backward(total_loss)
    optim_wrapper.step()

    first_grad = model.img_backbone.conv1.weight.grad
    if first_grad is None or not torch.isfinite(first_grad).all():
        raise RuntimeError('Image backbone did not receive finite gradients')
    print('MMEngine BEVDet-R50 float single-batch smoke test: PASS')
    print(f'device: {device}')
    print(f'images: {tuple(batch["inputs"]["images"].shape)}')
    if checkpoint_report:
        print(f'checkpoint: {args.load_from}')
        print(f'checkpoint_keys: {checkpoint_report["keys"]}')
    if args.ann_file:
        print(f'sample_token: {batch["data_samples"][0]["token"]}')
        print('gt_boxes: '
              f'{len(batch["data_samples"][0]["gt_bboxes_3d"])}')
    for name, value in losses.items():
        print(f'{name}: {value.detach().item():.6f}')
    print(f'total_loss: {total_loss.detach().item():.6f}')
    print(f'backbone_grad_norm: {first_grad.norm().item():.6f}')


if __name__ == '__main__':
    # Avoid accidental interference from launchers using LOCAL_RANK.
    os.environ.setdefault('LOCAL_RANK', '0')
    main()
