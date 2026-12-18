#!/usr/bin/env python3
"""Evaluate exported MMEngine BEVDet QAT ONNX models with ONNXRuntime.

Two stage layouts are supported:

* ``three`` -- image encoder, BEV encoder and FP32 head as separate graphs
  (``{prefix}_image_encoder_qat_slim.onnx`` plus
  ``{prefix}_bev_encoder_qat_slim.onnx`` plus
  ``{prefix}_head_fp32_slim.onnx``).
* ``two`` -- the BEV encoder and head already fused into
  ``{prefix}_bev_head_qat_slim.onnx`` (``--onnx-mode two_stage``).

BEV pooling is executed between them with each nuScenes sample's real camera
calibration, so the result is suitable for official NDS/mAP evaluation. The
full ONNX's exported dummy rank tensors are intentionally not used for
dataset accuracy.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from mmengine.config import Config
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from projects.bevdet_mmengine import BEVDetR50Smoke  # noqa: E402
from tools.eval_bevdet_mmengine import evaluate_model  # noqa: E402
from tools.test_bevdet_mmengine_onnx import (  # noqa: E402
    make_session_options, with_cuda_options)


HEAD_NAMES = ('reg', 'height', 'dim', 'rot', 'vel', 'heatmap')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--config', default=str(
            ROOT / 'projects/bevdet_mmengine/bevdet_r50_repro.py'))
    parser.add_argument('--onnx-dir', default='onnx_output_mmengine_qat')
    parser.add_argument('--prefix', default='bevdet_mmengine_qat')
    parser.add_argument(
        '--stage-layout', choices=('three', 'two'), default='three',
        help='three: image + bev_encoder + head slim graphs; '
             'two: image + fused bev_head slim graph')
    parser.add_argument('--output-dir', default=
                        'work_dirs/bevdet-r50-mmengine-qat-onnx-eval')
    parser.add_argument('--device', default='cuda:0',
                        help='Device used for camera geometry, pooling and NMS')
    parser.add_argument('--provider', default=None,
                        help='ORT provider; auto-selects CUDA then CPU')
    parser.add_argument('--pool-backend', choices=('cuda', 'reference'),
                        default='cuda')
    parser.add_argument('--max-samples', type=int, default=None)
    parser.add_argument('--format-only', action='store_true')
    parser.add_argument('--version', default=None,
                        help='nuScenes version, e.g. v1.0-mini')
    parser.add_argument('--intra-op-threads', type=int, default=0)
    parser.add_argument('--gpu-mem-limit-mb', type=int, default=0,
                        help='Cap the CUDA arena in MiB (0 means no explicit '
                             'cap)')
    return parser.parse_args()


def select_providers(ort, requested: str | None):
    available = ort.get_available_providers()
    if requested:
        if requested not in available:
            raise RuntimeError(
                f'ORT provider {requested!r} is unavailable; available: '
                f'{available}')
        return [requested]
    providers = [name for name in
                 ('CUDAExecutionProvider', 'CPUExecutionProvider')
                 if name in available]
    if not providers:
        raise RuntimeError(f'No usable ONNXRuntime provider: {available}')
    return providers


class ORTQATBEVDet(nn.Module):
    """ONNXRuntime inference plus native calibrated BEV pooling/decoding."""

    def __init__(self, model: BEVDetR50Smoke, image_session, bev_session,
                 head_session, device: torch.device,
                 stage_layout: str = 'three') -> None:
        super().__init__()
        if stage_layout not in ('three', 'two'):
            raise ValueError(f'Unsupported stage_layout: {stage_layout}')
        self.model = model
        self.image_session = image_session
        self.bev_session = bev_session
        self.head_session = head_session
        self.stage_layout = stage_layout
        self.device = device
        self.image_input = image_session.get_inputs()[0].name
        self.bev_input = bev_session.get_inputs()[0].name
        # In the fused layout the CenterHead outputs live on the bev/head graph.
        head_source = bev_session if stage_layout == 'two' else head_session
        self.head_input = head_source.get_inputs()[0].name
        self.image_outputs = [item.name for item in image_session.get_outputs()]
        self.bev_outputs = [item.name for item in bev_session.get_outputs()]
        self.head_outputs = [item.name for item in head_source.get_outputs()]
        expected = len(model.pts_bbox_head.task_heads) * len(HEAD_NAMES)
        if len(self.head_outputs) != expected:
            raise RuntimeError(
                f'Expected {expected} CenterHead outputs, got '
                f'{len(self.head_outputs)}: {self.head_outputs}')
        self.samples = 0
        self.total_seconds = 0.0

    def _head_predictions(self, arrays: List[np.ndarray]
                          ) -> List[Dict[str, Tensor]]:
        named = dict(zip(self.head_outputs, arrays))
        predictions = []
        for task in range(len(self.model.pts_bbox_head.task_heads)):
            task_values = {}
            for name in HEAD_NAMES:
                canonical = f'task_{task}_{name}'
                # Composed/slim graphs can preserve a harmless head/ prefix.
                key = next((key for key in named
                            if key == canonical or key.endswith('/' + canonical)),
                           None)
                if key is None:
                    # Fall back to stable exporter output order.
                    index = task * len(HEAD_NAMES) + HEAD_NAMES.index(name)
                    value = arrays[index]
                else:
                    value = named[key]
                task_values[name] = torch.from_numpy(value).to(self.device)
            predictions.append(task_values)
        return predictions

    @torch.no_grad()
    def predict(self, inputs: Dict[str, Tensor]):
        images = inputs['images']
        if images.shape[0] != 1:
            raise ValueError('ONNX accuracy evaluation requires batch_size=1')
        started = time.perf_counter()
        image_np = images[0].detach().cpu().numpy().astype(
            np.float32, copy=False)
        raw = self.image_session.run(
            self.image_outputs, {self.image_input: image_np})[0]
        raw_tensor = torch.from_numpy(raw).to(self.device)
        vt = self.model.img_view_transformer
        raw_tensor = raw_tensor.view(
            1, self.model.num_cameras, *raw_tensor.shape[1:])
        depth = raw_tensor[:, :, :vt.depth_bins].softmax(dim=2)
        features = raw_tensor[:, :, vt.depth_bins:]
        camera = inputs['camera']
        geometry = vt.get_geometry(
            camera['rots'], camera['trans'], camera['intrinsics'],
            camera['post_rots'], camera['post_trans'], camera['bda'])
        pool = vt.voxel_pool_cuda if vt.pool_backend == 'cuda' else vt.voxel_pool
        bev = pool(geometry, depth, features)
        bev_np = bev.detach().cpu().numpy().astype(np.float32, copy=False)
        if self.stage_layout == 'two':
            # Fused graph: bev [1,80,128,128] -> 36 task_X_* outputs.
            head_arrays = self.bev_session.run(
                self.head_outputs, {self.bev_input: bev_np})
        else:
            bev_features = self.bev_session.run(
                self.bev_outputs, {self.bev_input: bev_np})[0]
            head_arrays = self.head_session.run(
                self.head_outputs,
                {self.head_input: bev_features.astype(np.float32, copy=False)})
        predictions = self._head_predictions(head_arrays)
        result = self.model.pts_bbox_head.predict(
            predictions, self.model.pc_range)
        self.samples += 1
        self.total_seconds += time.perf_counter() - started
        return result

    def forward(self, inputs, data_samples=None, mode='predict'):
        if mode != 'predict':
            raise RuntimeError(f'ORT evaluator only supports predict, got {mode}')
        return self.predict(inputs)


def main() -> None:
    args = parse_args()
    try:
        import onnxruntime as ort
    except ImportError as error:
        raise RuntimeError(
            'Install onnxruntime-gpu (or onnxruntime for CPU)') from error
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but torch reports it unavailable')
    device = torch.device(args.device)
    onnx_dir = Path(args.onnx_dir)
    if args.stage_layout == 'two':
        paths = dict(
            image=onnx_dir / f'{args.prefix}_image_encoder_qat_slim.onnx',
            bev_head=onnx_dir / f'{args.prefix}_bev_head_qat_slim.onnx')
    else:
        paths = dict(
            image=onnx_dir / f'{args.prefix}_image_encoder_qat_slim.onnx',
            bev=onnx_dir / f'{args.prefix}_bev_encoder_qat_slim.onnx',
            head=onnx_dir / f'{args.prefix}_head_fp32_slim.onnx')
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f'Missing QAT ONNX files for --stage-layout {args.stage_layout}:\n' +
            '\n'.join(missing))

    providers = with_cuda_options(
        select_providers(ort, args.provider), args.gpu_mem_limit_mb)
    options = make_session_options(ort, args.intra_op_threads)
    print(f'ONNXRuntime providers: {providers}')
    sessions = {
        name: ort.InferenceSession(
            str(path), sess_options=options, providers=providers)
        for name, path in paths.items()}
    for name, session in sessions.items():
        print(f'{name}: inputs={[x.name for x in session.get_inputs()]} '
              f'outputs={[x.name for x in session.get_outputs()]}')

    cfg = Config.fromfile(args.config)
    model_cfg = dict(cfg.model)
    model_type = model_cfg.pop('type')
    if model_type != 'BEVDetR50Smoke':
        raise ValueError(f'Unsupported model.type: {model_type}')
    model_cfg['pool_backend'] = args.pool_backend
    model_cfg['backbone_pretrained'] = False
    model_cfg['with_cp'] = False
    model = BEVDetR50Smoke(**model_cfg)
    # Only geometry and CenterHead decode/NMS are used; network weights come
    # exclusively from the ONNX files.
    model.img_backbone = nn.Identity()
    model.img_neck = nn.Identity()
    model.img_view_transformer.depth_net = nn.Identity()
    model.img_bev_encoder_backbone = nn.Identity()
    model.img_bev_encoder_neck = nn.Identity()
    evaluator = ORTQATBEVDet(
        model.to(device).eval(), sessions['image'],
        sessions.get('bev') or sessions['bev_head'], sessions.get('head'),
        device, args.stage_layout).eval()
    metrics = evaluate_model(
        evaluator, cfg, device, args.output_dir, args.max_samples,
        args.format_only, args.version)
    if evaluator.samples:
        print(f'ORT pipeline average: '
              f'{1000 * evaluator.total_seconds / evaluator.samples:.2f} ms/sample')
    if metrics is not None:
        print(f'QAT ONNX NDS={metrics["nd_score"]:.6f}, '
              f'mAP={metrics["mean_ap"]:.6f}')


if __name__ == '__main__':
    main()
