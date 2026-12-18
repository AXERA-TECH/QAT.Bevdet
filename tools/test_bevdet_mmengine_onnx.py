#!/usr/bin/env python3
"""Compare MMEngine BEVDet ONNX outputs against the PyTorch model."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from mmengine.config import Config, DictAction

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.export_bevdet_mmengine_onnx import (  # noqa: E402
    BEVDecoder, BEVPool, FullModel, ImageEncoder, build_model, load_camera,
    pooling_indices)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', help='MMEngine config used for export')
    parser.add_argument('checkpoint', help='Checkpoint used for export')
    parser.add_argument('--onnx-dir', default='onnx_output_mmengine')
    parser.add_argument('--prefix', default='bevdet_mmengine')
    parser.add_argument('--mode', choices=('auto', 'split', 'full'),
                        default='auto')
    parser.add_argument('--device', default='cuda:0',
                        help='Device for the PyTorch reference model')
    parser.add_argument('--provider', choices=('auto', 'cpu', 'cuda'),
                        default='auto')
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--camera-params', default=None)
    parser.add_argument(
        '--input-data', default=None,
        help='Optional .pt input containing images, inputs.images, or a tensor')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--atol', type=float, default=1e-4)
    parser.add_argument('--rtol', type=float, default=1e-3)
    parser.add_argument('--cfg-options', nargs='+', action=DictAction)
    return parser.parse_args()


def require_onnxruntime():
    try:
        import onnxruntime as ort
    except ImportError as error:
        raise RuntimeError(
            'onnxruntime is required. Install onnxruntime or '
            'onnxruntime-gpu in the current environment.') from error
    return ort


def select_providers(ort, requested: str):
    available = ort.get_available_providers()
    if requested == 'cpu':
        return ['CPUExecutionProvider']
    if requested == 'cuda':
        if 'CUDAExecutionProvider' not in available:
            raise RuntimeError(
                'CUDAExecutionProvider was requested but is unavailable. '
                f'Available providers: {available}')
        return ['CUDAExecutionProvider', 'CPUExecutionProvider']
    if 'CUDAExecutionProvider' in available:
        return ['CUDAExecutionProvider', 'CPUExecutionProvider']
    return ['CPUExecutionProvider']


def make_session_options(ort, intra_op_threads: int = 0,
                         disable_mem_pattern: bool = True):
    """Build ORT SessionOptions that stay bounded on dynamic shapes.

    The full BEVDet graph exposes ``num_pool_points`` as a dynamic axis, so
    every nuScenes frame asks for slightly different buffer sizes.  ORT
    caches one execution plan per shape in its memory pattern; over a full
    val split that cache grows without bound and eventually fails to
    allocate.  Disabling the pattern cache keeps memory flat.
    """
    options = ort.SessionOptions()
    if intra_op_threads > 0:
        options.intra_op_num_threads = intra_op_threads
    if disable_mem_pattern:
        options.enable_mem_pattern = False
    options.enable_cpu_mem_arena = False
    return options


def with_cuda_options(providers, gpu_mem_limit_mb: int = 0):
    """Attach CUDAExecutionProvider options that bound the BFC arena.

    ``kNextPowerOfTwo`` (ORT default) rounds every new dynamic buffer size up
    to the next power of two and the default EXHAUSTIVE cuDNN search keeps a
    large workspace per algorithm, which together blow the arena up to tens
    of GB during a 6k-frame evaluation.  ``kSameAsRequested`` plus the
    heuristic search keeps it near the largest single frame.
    """
    cuda_options = {
        'arena_extend_strategy': 'kSameAsRequested',
        'cudnn_conv_algo_search': 'HEURISTIC',
        'do_copy_in_default_stream': '1',
    }
    if gpu_mem_limit_mb > 0:
        cuda_options['gpu_mem_limit'] = str(int(gpu_mem_limit_mb) * 1024 * 1024)
    tuned = []
    for provider in providers:
        name = provider if isinstance(provider, str) else provider[0]
        if name == 'CUDAExecutionProvider':
            tuned.append(('CUDAExecutionProvider', cuda_options))
        else:
            tuned.append(provider)
    return tuned


def unwrap_images(value):
    if isinstance(value, torch.Tensor):
        return value
    if not isinstance(value, dict):
        raise TypeError('--input-data must contain a tensor or dictionary')
    if 'inputs' in value:
        value = value['inputs']
    if 'images' not in value:
        raise KeyError('--input-data dictionary does not contain images')
    return value['images']


def load_images(path, model, batch_size, device, seed):
    if path:
        value = torch.load(path, map_location='cpu', weights_only=False)
        images = torch.as_tensor(unwrap_images(value)).float()
    else:
        generator = torch.Generator(device='cpu').manual_seed(seed)
        height, width = model.input_size
        images = torch.randn(
            batch_size, model.num_cameras, 3, height, width,
            generator=generator)
    expected = (batch_size, model.num_cameras, 3, *model.input_size)
    if tuple(images.shape) != expected:
        raise ValueError(
            f'Expected images with shape {expected}, got {tuple(images.shape)}')
    return images.to(device)


def numpy_inputs(**values):
    return {name: value.detach().cpu().numpy() for name, value in values.items()}


def load_pooling_inputs(args, model, device, onnx_dir):
    saved_path = onnx_dir / f'{args.prefix}_bev_pool_inputs.pt'
    if args.camera_params is None and saved_path.is_file():
        saved = torch.load(saved_path, map_location='cpu', weights_only=False)
        required = ('ranks_depth', 'ranks_feat', 'ranks_bev')
        missing = [name for name in required if name not in saved]
        if missing:
            raise KeyError(f'{saved_path} is missing keys: {missing}')
        print(f'Using exported pooling inputs: {saved_path}')
        return tuple(torch.as_tensor(saved[name], device=device).long()
                     for name in required)
    camera = load_camera(
        args.camera_params, model, args.batch_size, device)
    return pooling_indices(model, camera)


def run_split(ort, providers, onnx_dir, prefix, model, images,
              ranks_depth, ranks_feat, ranks_bev):
    encoder_path = onnx_dir / f'{prefix}_image_encoder.onnx'
    decoder_path = onnx_dir / f'{prefix}_bev_decoder.onnx'
    for path in (encoder_path, decoder_path):
        if not path.is_file():
            raise FileNotFoundError(f'ONNX model not found: {path}')
    encoder = ort.InferenceSession(str(encoder_path), providers=providers)
    decoder = ort.InferenceSession(str(decoder_path), providers=providers)
    depth_np, features_np = encoder.run(
        None, numpy_inputs(images=images))
    pool = BEVPool(model).cpu().eval()
    with torch.inference_mode():
        bev = pool(
            torch.from_numpy(depth_np), torch.from_numpy(features_np),
            ranks_depth.cpu(), ranks_feat.cpu(), ranks_bev.cpu())
    return decoder.run(None, {'bev': bev.numpy()})


def run_full(ort, providers, onnx_dir, prefix, images,
             ranks_depth, ranks_feat, ranks_bev):
    model_path = onnx_dir / f'{prefix}.onnx'
    if not model_path.is_file():
        raise FileNotFoundError(f'ONNX model not found: {model_path}')
    session = ort.InferenceSession(str(model_path), providers=providers)
    return session.run(None, numpy_inputs(
        images=images, ranks_depth=ranks_depth,
        ranks_feat=ranks_feat, ranks_bev=ranks_bev))


def pytorch_outputs(model, images, ranks_depth, ranks_feat, ranks_bev):
    wrapper = FullModel(model).to(images.device).eval()
    with torch.inference_mode():
        outputs = wrapper(images, ranks_depth, ranks_feat, ranks_bev)
    return [output.detach().cpu().numpy() for output in outputs]


def compare(reference, actual, names, atol, rtol):
    if len(reference) != len(actual):
        raise RuntimeError(
            f'Output count differs: PyTorch={len(reference)}, ONNX={len(actual)}')
    passed = True
    print('\nOutput accuracy:')
    print(f'{"name":24s} {"shape":18s} {"max_abs":>12s} '
          f'{"mean_abs":>12s} {"max_rel":>12s} {"status":>8s}')
    for index, (expected, result) in enumerate(zip(reference, actual)):
        name = names[index] if index < len(names) else f'output_{index}'
        if expected.shape != result.shape:
            print(f'{name:24s} shape mismatch: {expected.shape} != {result.shape}')
            passed = False
            continue
        difference = np.abs(expected.astype(np.float64) -
                            result.astype(np.float64))
        denominator = np.maximum(np.abs(expected.astype(np.float64)), 1e-8)
        max_abs = float(difference.max(initial=0.0))
        mean_abs = float(difference.mean())
        max_rel = float((difference / denominator).max(initial=0.0))
        close = bool(np.allclose(expected, result, atol=atol, rtol=rtol,
                                 equal_nan=True))
        passed &= close
        shape = 'x'.join(str(value) for value in expected.shape)
        print(f'{name:24s} {shape:18s} {max_abs:12.5e} '
              f'{mean_abs:12.5e} {max_rel:12.5e} '
              f'{"PASS" if close else "FAIL":>8s}')
    return passed


def resolve_mode(requested, metadata_path):
    if requested != 'auto':
        return requested, None
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f'Cannot auto-detect export mode because metadata is missing: '
            f'{metadata_path}. Pass --mode split or --mode full.')
    metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
    return metadata['mode'], metadata


def main():
    args = parse_args()
    ort = require_onnxruntime()
    providers = select_providers(ort, args.provider)
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; pass --device cpu')
    device = torch.device(args.device)
    cfg = Config.fromfile(args.config)
    if args.cfg_options:
        cfg.merge_from_dict(args.cfg_options)
    model = build_model(cfg, args.checkpoint, device)
    images = load_images(
        args.input_data, model, args.batch_size, device, args.seed)
    onnx_dir = Path(args.onnx_dir)
    ranks_depth, ranks_feat, ranks_bev = load_pooling_inputs(
        args, model, device, onnx_dir)
    metadata_path = onnx_dir / f'{args.prefix}_metadata.json'
    mode, metadata = resolve_mode(args.mode, metadata_path)
    if metadata:
        exported_batch = int(metadata.get('batch_size', args.batch_size))
        if exported_batch != args.batch_size:
            raise ValueError(
                f'ONNX was exported with batch_size={exported_batch}, but '
                f'the test requested batch_size={args.batch_size}')

    reference = pytorch_outputs(
        model, images, ranks_depth, ranks_feat, ranks_bev)
    if mode == 'split':
        actual = run_split(
            ort, providers, onnx_dir, args.prefix, model, images,
            ranks_depth, ranks_feat, ranks_bev)
    else:
        actual = run_full(
            ort, providers, onnx_dir, args.prefix, images,
            ranks_depth, ranks_feat, ranks_bev)
    names = ([output.name for output in ort.InferenceSession(
        str(onnx_dir / (f'{args.prefix}_bev_decoder.onnx' if mode == 'split'
                        else f'{args.prefix}.onnx')),
        providers=providers).get_outputs()])
    print(f'Mode: {mode}')
    print(f'ONNXRuntime providers: {providers}')
    print(f'Tolerances: atol={args.atol:g}, rtol={args.rtol:g}')
    passed = compare(reference, actual, names, args.atol, args.rtol)
    if not passed:
        raise SystemExit('Accuracy test FAILED')
    print('\nAccuracy test PASSED')


if __name__ == '__main__':
    main()
