#!/usr/bin/env python3
"""Evaluate PyTorch and ONNXRuntime BEVDet on nuScenes and compare metrics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from mmengine.config import Config, DictAction
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from projects.bevdet_mmengine import (  # noqa: E402
    NuScenesBEVDetSingleBatchDataset, single_batch_collate)
from tools.eval_bevdet_mmengine import (  # noqa: E402
    format_sample, resolve_nuscenes_version)
from tools.export_bevdet_mmengine_onnx import (  # noqa: E402
    BEVPool, HEAD_NAMES, build_model, pooling_indices)
from tools.test_bevdet_mmengine_onnx import (  # noqa: E402
    make_session_options, numpy_inputs, require_onnxruntime, resolve_mode,
    select_providers, with_cuda_options)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', help='MMEngine evaluation config')
    parser.add_argument('checkpoint', help='Checkpoint used for ONNX export')
    parser.add_argument('--onnx-dir', default='onnx_output_mmengine')
    parser.add_argument('--prefix', default='bevdet_mmengine')
    parser.add_argument('--mode', choices=('auto', 'split', 'full'),
                        default='auto')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--provider', choices=('auto', 'cpu', 'cuda'),
                        default='auto')
    parser.add_argument('--output-dir',
                        default='work_dirs/bevdet-mmengine-onnx-eval')
    parser.add_argument('--num-workers', type=int, default=None)
    parser.add_argument('--max-samples', type=int, default=None)
    parser.add_argument('--intra-op-threads', type=int, default=0,
                        help='ORT intra-op thread count (0 keeps the default)')
    parser.add_argument('--gpu-mem-limit-mb', type=int, default=0,
                        help='Cap the CUDA arena in MiB (0 means no explicit '
                             'cap). Useful when the full graph has dynamic '
                             'pool points and other jobs share the GPU.')
    parser.add_argument('--format-only', action='store_true')
    parser.add_argument('--version',
                        choices=('v1.0-mini', 'v1.0-trainval'), default=None)
    parser.add_argument('--cfg-options', nargs='+', action=DictAction)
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


class ONNXBEVDet:
    def __init__(self, ort, providers, onnx_dir, prefix, mode, model,
                 session_options=None):
        self.mode = mode
        self.model = model
        self.pool = BEVPool(model).cpu().eval()
        if mode == 'split':
            encoder_path = onnx_dir / f'{prefix}_image_encoder.onnx'
            decoder_path = onnx_dir / f'{prefix}_bev_decoder.onnx'
            self.encoder = ort.InferenceSession(
                str(encoder_path), sess_options=session_options,
                providers=providers)
            self.decoder = ort.InferenceSession(
                str(decoder_path), sess_options=session_options,
                providers=providers)
            self.session = None
            self.output_names = [value.name
                                 for value in self.decoder.get_outputs()]
        else:
            model_path = onnx_dir / f'{prefix}.onnx'
            self.session = ort.InferenceSession(
                str(model_path), sess_options=session_options,
                providers=providers)
            self.encoder = self.decoder = None
            self.output_names = [value.name
                                 for value in self.session.get_outputs()]

    def raw_outputs(self, images, ranks_depth, ranks_feat, ranks_bev):
        if self.mode == 'full':
            try:
                return self.session.run(None, numpy_inputs(
                    images=images, ranks_depth=ranks_depth,
                    ranks_feat=ranks_feat, ranks_bev=ranks_bev))
            except Exception as error:
                ranks_shape = self.session.get_inputs()[1].shape
                raise RuntimeError(
                    'Full ONNX inference failed. If a ranks input has a fixed '
                    f'shape ({ranks_shape}), re-export with the updated '
                    'export_bevdet_mmengine_onnx.py so num_pool_points is '
                    'dynamic.') from error
        depth, features = self.encoder.run(
            None, numpy_inputs(images=images))
        with torch.inference_mode():
            bev = self.pool(
                torch.from_numpy(depth), torch.from_numpy(features),
                ranks_depth.cpu(), ranks_feat.cpu(), ranks_bev.cpu())
        return self.decoder.run(None, {'bev': bev.numpy()})

    def predict(self, images, camera, device):
        ranks = pooling_indices(self.model, camera)
        outputs = self.raw_outputs(images, *ranks)
        predictions = []
        for task_index in range(len(outputs) // len(HEAD_NAMES)):
            predictions.append({
                name: torch.from_numpy(
                    outputs[task_index * len(HEAD_NAMES) + head_index]).to(device)
                for head_index, name in enumerate(HEAD_NAMES)
            })
        with torch.inference_mode():
            return self.model.pts_bbox_head.predict(
                predictions, self.model.pc_range)


def make_submission(results):
    return dict(
        meta=dict(use_camera=True, use_lidar=False, use_radar=False,
                  use_map=False, use_external=False),
        results=results)


def write_submission(output_dir, name, results):
    path = output_dir / name / 'results_nusc.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(make_submission(results)), encoding='utf-8')
    print(f'Wrote {path}')
    return path


def official_evaluate(result_path, output_dir, version, data_root):
    try:
        from nuscenes import NuScenes
        from nuscenes.eval.common.config import config_factory
        from nuscenes.eval.detection.evaluate import NuScenesEval
    except ImportError as error:
        raise RuntimeError(
            'Official evaluation requires nuscenes-devkit') from error
    nusc = NuScenes(version=version, dataroot=data_root, verbose=False)
    evaluator = NuScenesEval(
        nusc, config=config_factory('detection_cvpr_2019'),
        result_path=str(result_path),
        eval_set='mini_val' if version == 'v1.0-mini' else 'val',
        output_dir=str(output_dir), verbose=True)
    evaluator.main(render_curves=False)
    return json.loads((output_dir / 'metrics_summary.json').read_text())


def print_comparison(pytorch_metrics, onnx_metrics):
    pt_nds, ort_nds = pytorch_metrics['nd_score'], onnx_metrics['nd_score']
    pt_map, ort_map = pytorch_metrics['mean_ap'], onnx_metrics['mean_ap']
    print('\nMetric comparison:')
    print(f'{"metric":10s} {"PyTorch":>12s} {"ONNXRuntime":>12s} '
          f'{"ONNX-PT":>12s}')
    print(f'{"NDS":10s} {pt_nds:12.6f} {ort_nds:12.6f} '
          f'{ort_nds - pt_nds:12.6f}')
    print(f'{"mAP":10s} {pt_map:12.6f} {ort_map:12.6f} '
          f'{ort_map - pt_map:12.6f}')


def main():
    args = parse_args()
    ort = require_onnxruntime()
    providers = with_cuda_options(
        select_providers(ort, args.provider), args.gpu_mem_limit_mb)
    session_options = make_session_options(ort, args.intra_op_threads)
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; pass --device cpu')
    device = torch.device(args.device)
    cfg = Config.fromfile(args.config)
    if args.cfg_options:
        cfg.merge_from_dict(args.cfg_options)
    model = build_model(cfg, args.checkpoint, device)
    onnx_dir = Path(args.onnx_dir)
    mode, _ = resolve_mode(
        args.mode, onnx_dir / f'{args.prefix}_metadata.json')
    onnx_model = ONNXBEVDet(
        ort, providers, onnx_dir, args.prefix, mode, model,
        session_options=session_options)

    dataset_cfg = dict(cfg.val_dataset)
    ann_file = dataset_cfg.pop('ann_file')
    data_root = dataset_cfg.pop('data_root')
    dataset = NuScenesBEVDetSingleBatchDataset(
        ann_file=ann_file, data_root=data_root, **dataset_cfg)
    sample_count = min(args.max_samples or len(dataset), len(dataset))
    num_workers = (args.num_workers if args.num_workers is not None else
                   cfg.val_dataloader.get('num_workers', 0))
    loader = DataLoader(
        Subset(dataset, range(sample_count)), batch_size=1, shuffle=False,
        num_workers=num_workers, collate_fn=single_batch_collate)
    pytorch_results, onnx_results = {}, {}
    with torch.inference_mode():
        for index, cpu_batch in enumerate(loader):
            batch = move_to_device(cpu_batch, device)
            inputs = batch['inputs']
            pytorch_prediction = model(
                inputs, batch.get('data_samples'), mode='predict')[0]
            onnx_prediction = onnx_model.predict(
                inputs['images'], inputs['camera'], device)[0]
            info = dataset.infos[index]
            token = info['token']
            pytorch_results[token] = format_sample(pytorch_prediction, info)
            onnx_results[token] = format_sample(onnx_prediction, info)
            if (index + 1) % 10 == 0 or index + 1 == sample_count:
                print(f'Evaluated {index + 1}/{sample_count}')

    output_dir = Path(args.output_dir)
    pytorch_path = write_submission(
        output_dir, 'pytorch', pytorch_results)
    onnx_path = write_submission(output_dir, 'onnxruntime', onnx_results)
    if args.format_only or sample_count != len(dataset):
        print('Skipping NDS/mAP: evaluation is partial or --format-only was set.')
        return
    version = resolve_nuscenes_version(
        args.version, dataset.metadata, data_root)
    pytorch_metrics = official_evaluate(
        pytorch_path, output_dir / 'pytorch', version, data_root)
    onnx_metrics = official_evaluate(
        onnx_path, output_dir / 'onnxruntime', version, data_root)
    print_comparison(pytorch_metrics, onnx_metrics)


if __name__ == '__main__':
    main()
