#!/usr/bin/env python3
"""Evaluate pulsar2 compiled BEVDet QAT axmodels with the nuScenes pipeline.

``imageencoder.axmodel`` / ``bevencoder.axmodel`` can only be executed by an
Axera NPU runtime (``axengine`` on a board or the AXCL RT provider on an M.2
compute card), while BEV pooling, CenterHead decoding and the official
nuScenes metrics need torch + mmengine + nuscenes-devkit.  Those two
environments usually live on different machines, so the pipeline is split into
stages that exchange ``.npy`` tensors through ``--cache-dir``::

    prepare-image   torch env : dataset camera images      -> stage1_in/
    image-encoder   NPU   env : imageencoder.axmodel       -> stage1_out/
    export-calib    torch env : per-frame LSS calibration  -> calib/
    prepare-bev     torch env : real calibrated LSS pooling -> stage2_in/
    bev-encoder     NPU   env : bevencoder.axmodel         -> stage2_out/
    evaluate        torch env : fp32 head + decode + NDS/mAP

``export-calib`` writes the small per-frame pooling geometry (about 1 KB/frame)
so ``prepare-bev`` can also be reproduced on a board by
``tools/board_bevdet_axmodel_eval.py``; without it that script needs the
training box to pool.

``--mode all`` chains every stage in one process (both runtimes installed) and
``--mode compare`` reports the cosine similarity between an axmodel stage and
the equivalent slim ONNX graph, which is the fastest way to tell whether a
compiled model lost accuracy before running the full nuScenes evaluation.

Cached tensors keep the ``*_qat_slim.onnx`` convention (NCHW, no batch dim
except the six-camera image batch)::

    stage1_in   [6, 3, 256, 704]   image encoder input  (CAM_FRONT .. CAM_BACK)
    stage1_out  [6, 139, 16, 44]   depth softmax bins(59) + features(80)
    stage2_in   [80, 128, 128]     pooled BEV feature (bev encoder input)
    stage2_out  [256, 128, 128]    bev encoder output (fp32 head input)

The NPU stages adapt layout and dtype to whatever the compiled model reports
via ``get_inputs()``/``get_outputs()``, so NHWC / batched / quantized models
work without editing the script; pass ``--image-preprocess rgb-uint8`` when
the pulsar2 config normalizes RGB uint8 inside the model.

Typical usage::

    # training box
    python tools/eval_bevdet_mmengine_qat_axmodel.py --mode prepare-image \
        --config projects/bevdet_mmengine/bevdet_r50_repro_mini.py \
        --cache-dir work_dirs/bevdet-axmodel-cache --version v1.0-mini
    # NPU box (numpy + axengine only)
    python tools/eval_bevdet_mmengine_qat_axmodel.py --mode image-encoder \
        --cache-dir work_dirs/bevdet-axmodel-cache
    # training box
    python tools/eval_bevdet_mmengine_qat_axmodel.py --mode prepare-bev \
        --config projects/bevdet_mmengine/bevdet_r50_repro_mini.py \
        --cache-dir work_dirs/bevdet-axmodel-cache
    # NPU box
    python tools/eval_bevdet_mmengine_qat_axmodel.py --mode bev-encoder \
        --cache-dir work_dirs/bevdet-axmodel-cache
    # training box
    python tools/eval_bevdet_mmengine_qat_axmodel.py --mode evaluate \
        --config projects/bevdet_mmengine/bevdet_r50_repro_mini.py \
        --cache-dir work_dirs/bevdet-axmodel-cache --version v1.0-mini \
        --output-dir work_dirs/bevdet-r50-axmodel-eval-mini

``evaluate`` uses the fp32 CenterHead graph exported next to the QAT encoders
(``{prefix}_head_fp32_slim.onnx``); ``--head-runtime torch`` together with
``--checkpoint work_dirs/bevdet-r50-mmengine-qat/epoch_5_ema.pth`` (the QAT
checkpoint, not the pre-QAT float model) runs the head from PyTorch instead.

Without any NPU hardware the whole data path can be validated with the slim
ONNX graphs, which must reproduce ``eval_bevdet_mmengine_qat_onnx.py``::

    python tools/eval_bevdet_mmengine_qat_axmodel.py --mode all \
        --runtime onnx --provider CPUExecutionProvider --intra-op-threads 16 \
        --config projects/bevdet_mmengine/bevdet_r50_repro_mini.py \
        --version v1.0-mini --max-samples 3

``--runtime pulsar2`` closes the remaining gap: ``pulsar2 run`` simulates a
compiled axmodel on the x86 CPU, so the real quantized graphs - not the ONNX
stand-ins - can be scored on the training box.  Inputs/outputs become
headerless ``.bin`` files named after the tensors, which is why the dtype,
layout and output shape have to be stated explicitly::

    python tools/eval_bevdet_mmengine_qat_axmodel.py --mode image-encoder \
        --runtime pulsar2 --pulsar2-input-dtype uint8 \
        --image-preprocess rgb-uint8 --output-quant-scale 0.0123

Everything else (``pulsar2 run`` invocation, the per-sample bin directories
and ``list.txt``, reading back and dequantizing the outputs) is handled here;
all samples share one ``pulsar2 run`` process because every launch rebuilds
the native simulation.
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

AXENGINE_PROVIDERS = ('AxEngineExecutionProvider', 'AXCLRTExecutionProvider')
# Dataset normalization used by projects/bevdet_mmengine/dataset.py.
IMAGE_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
IMAGE_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)
MODES = ('prepare-image', 'image-encoder', 'export-calib', 'prepare-bev',
         'bev-encoder', 'evaluate', 'all', 'compare')
STAGE_SOURCES = {
    'stage1_in': 'prepare-image', 'stage1_out': 'image-encoder',
    'stage2_in': 'prepare-bev', 'stage2_out': 'bev-encoder'}
# Compiled model io names (verified in the axmodel proto) and the tensor each
# stage is expected to produce, used by ``--runtime pulsar2``.
PULSAR2_IO_NAMES = {
    'image': ('images', 'depth_and_features'),
    'bev': ('bev', 'bev_features')}
PULSAR2_OUT_SHAPES = {
    'image': (6, 139, 16, 44),
    'bev': (256, 128, 128)}
PULSAR2_DTYPES = {
    'float32': np.float32, 'float16': np.float16, 'uint16': np.uint16,
    'uint8': np.uint8, 'int8': np.int8}
PULSAR2_INT_DTYPES = ('uint8', 'int8', 'uint16')
# pulsar2 io files are headerless buffers named after the tensor.
PULSAR2_UNSAFE = re.compile(r'[^a-zA-Z0-9_-]')



def _torch():
    """Import torch lazily so the NPU-only stages never need it."""
    import torch
    return torch


def resolve_runtime(path, runtime: str) -> str:
    """Pick axengine for ``.axmodel`` files and onnxruntime for ``.onnx``."""
    if runtime != 'auto':
        return runtime
    return 'axengine' if Path(path).suffix == '.axmodel' else 'onnx'


def _open_session(path, runtime, provider, intra_op_threads, device_id):
    """Create an axengine or onnxruntime session for one compiled graph."""
    runtime = resolve_runtime(path, runtime)
    if runtime == 'pulsar2':
        raise RuntimeError(
            '--runtime pulsar2 drives the compiled model through '
            '"pulsar2 run" in a subprocess; it cannot open an in-process '
            'session, so pass it only to the encoder/compare stages')
    if runtime == 'axengine':
        try:
            import axengine
        except ImportError as error:
            raise RuntimeError(
                'axengine (pyaxengine) is required to run axmodel files; '
                'install the Axera runtime wheel on the NPU host, or pass '
                '--runtime onnx to execute the slim ONNX graphs instead.'
            ) from error
        name = provider or 'AxEngineExecutionProvider'
        if name not in AXENGINE_PROVIDERS:
            raise ValueError(
                f'{name!r} is not an axengine provider; use one of '
                f'{AXENGINE_PROVIDERS}')
        providers = ([(name, {'device_id': int(device_id)})]
                     if name == 'AXCLRTExecutionProvider' else [name])
        return 'axengine', axengine.InferenceSession(
            str(path), providers=providers)
    try:
        import onnxruntime as ort
    except ImportError as error:
        raise RuntimeError(
            'onnxruntime is required for --runtime onnx; install '
            'onnxruntime-gpu (or onnxruntime for CPU)') from error
    available = ort.get_available_providers()
    if provider:
        if provider not in available:
            raise RuntimeError(
                f'ORT provider {provider!r} is unavailable; available: '
                f'{available}')
        providers = [provider]
    else:
        providers = [name for name in
                     ('CUDAExecutionProvider', 'CPUExecutionProvider')
                     if name in available] or ['CPUExecutionProvider']
    options = ort.SessionOptions()
    if intra_op_threads > 0:
        options.intra_op_num_threads = intra_op_threads
    return 'onnxruntime', ort.InferenceSession(
        str(path), sess_options=options, providers=providers)


def _dtype_text(info) -> str:
    raw = getattr(info, 'dtype', None) or getattr(info, 'type', '')
    return str(raw)


def normalize_dtype(raw) -> str:
    """Map ORT ('tensor(uint8)') and axengine ('uint8') dtypes to a token."""
    text = str(raw).lower()
    # Longer names first: 'bfloat16' has 'float16', 'uint8' has 'int8'.
    for token in ('bfloat16', 'float32', 'float16', 'uint8', 'uint16',
                  'int8', 'int16', 'int32'):
        if token in text:
            return token
    return 'float32'


def _shape_matches(shape: Sequence, target: Sequence) -> bool:
    if len(shape) != len(target):
        return False
    for got, want in zip(shape, target):
        if want is None or isinstance(want, str) or int(want) < 0:
            continue
        if int(got) != int(want):
            return False
    return True


def fit_layout(array: np.ndarray, target_shape: Sequence, name: str):
    """Reshape/transpose canonical NCHW data onto the compiled model shape."""
    data = np.ascontiguousarray(array)
    target = tuple(int(dim) if isinstance(dim, (int, np.integer)) else dim
                   for dim in target_shape)
    while data.ndim > len(target) and data.shape[0] == 1:
        data = data[0]
    while data.ndim < len(target):
        data = data[None]
    if _shape_matches(data.shape, target):
        return data
    for perm in itertools.permutations(range(1, data.ndim)):
        candidate = np.transpose(data, (0,) + perm)
        if _shape_matches(candidate.shape, target):
            return np.ascontiguousarray(candidate)
    if data.size == int(np.prod(target)):
        return data.reshape(target)
    raise RuntimeError(
        f'Cannot map {name} {array.shape} onto the compiled shape {target}. '
        'Check the pulsar2 input_shapes / tensor_layout of that model.')


def cast_input(array: np.ndarray, dtype: str, name: str,
               scale=None, zero_point=0.0) -> np.ndarray:
    """Cast a float tensor to the dtype the compiled model expects."""
    if dtype == 'float32':
        return np.ascontiguousarray(array, dtype=np.float32)
    if dtype == 'float16':
        return np.ascontiguousarray(array, dtype=np.float16)
    if dtype == 'bfloat16':
        try:
            import ml_dtypes
        except ImportError as error:
            raise RuntimeError(
                f'{name}: the compiled model expects bfloat16 input; install '
                'ml-dtypes to feed it') from error
        return np.ascontiguousarray(array, dtype=ml_dtypes.bfloat16)
    if dtype in ('uint8', 'int8', 'uint16', 'int16'):
        if scale is None:
            integral = np.allclose(array, np.rint(array))
            if integral and dtype in ('uint8', 'int8'):
                return np.ascontiguousarray(np.rint(array), dtype=dtype)
            raise RuntimeError(
                f'{name}: the compiled model expects {dtype} input and no '
                'quantization parameters were given; pass '
                '--input-quant-scale (and --input-quant-zero-point) or '
                '--image-preprocess rgb-uint8 for raw 0-255 data.')
        quantized = np.rint(array / float(scale) + float(zero_point))
        limits = np.iinfo(dtype)
        return np.clip(quantized, limits.min, limits.max).astype(dtype)
    raise RuntimeError(f'{name}: unsupported model input dtype {dtype!r}')


def canonical_output(array: np.ndarray, channels: int, ndim: int,
                     name: str, channel_dim: int = 1) -> np.ndarray:
    """Move the channel axis of a compiled output back to ``channel_dim``."""
    data = np.ascontiguousarray(array)
    while data.ndim > ndim and data.shape[0] == 1:
        data = data[0]
    if data.ndim != ndim:
        raise RuntimeError(
            f'{name}: unexpected output rank {data.ndim} for shape '
            f'{array.shape}; expected {ndim} (channels={channels})')
    matches = [axis for axis, size in enumerate(data.shape)
               if int(size) == int(channels)]
    if not matches:
        raise RuntimeError(
            f'{name}: no axis of size {channels} in output shape '
            f'{data.shape}; adjust --image-out-channels/--bev-out-channels')
    axis = matches[0] if len(matches) == 1 else min(
        matches, key=lambda item: abs(item - channel_dim))
    if axis != channel_dim:
        data = np.moveaxis(data, axis, channel_dim)
    return np.ascontiguousarray(data)


class StageSession:
    """Thin wrapper around an axengine or onnxruntime inference session.

    pyaxengine mirrors the ONNXRuntime Python API, so both runtimes are driven
    through ``get_inputs()``/``get_outputs()``/``run()``.
    """

    def __init__(self, path, runtime: str = 'auto', provider=None,
                 intra_op_threads: int = 0, device_id: int = 0) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f'Model file not found: {self.path}')
        self.runtime, self.session = _open_session(
            self.path, runtime, provider, intra_op_threads, device_id)
        self.inputs = list(self.session.get_inputs())
        self.outputs = list(self.session.get_outputs())
        self.input_names = [item.name for item in self.inputs]
        self.output_names = [item.name for item in self.outputs]

    def describe(self) -> str:
        def render(item):
            return (f'{item.name} shape={list(item.shape)} '
                    f'dtype={normalize_dtype(_dtype_text(item))}')

        lines = [f'[{self.runtime}] {self.path.name}']
        lines += [f'  in  {render(item)}' for item in self.inputs]
        lines += [f'  out {render(item)}' for item in self.outputs]
        return '\n'.join(lines)

    def run(self, feed: Dict[str, np.ndarray]) -> List[np.ndarray]:
        missing = [name for name in self.input_names if name not in feed]
        if missing:
            raise KeyError(
                f'{self.path.name} needs feeds {missing}, got {list(feed)}')
        ordered = {name: feed[name] for name in self.input_names}
        return list(self.session.run(self.output_names, ordered))


def bin_name(tensor_name: str) -> str:
    """Name of the pulsar2 io file for one tensor (``images`` -> .bin)."""
    return PULSAR2_UNSAFE.sub('_', tensor_name) + '.bin'


def parse_shape(text: str):
    """Parse ``6,139,16,44`` (or ``6x139x16x44``) into a tuple of ints."""
    return tuple(int(item) for item in re.split(r'[x,]', text.strip())
                 if item)


def parse_sample_shard(text):
    """Parse ``3/8`` into ``(3, 8)`` so shards can run in parallel.

    ``pulsar2 run`` replays the NPU graph single-threaded, so a full
    mini_val sweep costs hours on a single core.  Every cached tensor is
    named after its global sample index, therefore several processes can
    share one ``--cache-dir`` as long as each one only touches the samples
    where ``index % count == shard``.
    """
    if not text:
        return 0, 1
    match = re.fullmatch(r'\s*(\d+)\s*/\s*(\d+)\s*', str(text))
    if match is None:
        raise SystemExit(f'--sample-shard must look like 3/8, got {text!r}')
    index, count = int(match.group(1)), int(match.group(2))
    if count < 1 or index >= count:
        raise SystemExit(f'--sample-shard {index}/{count} is out of range')
    return index, count


class TensorInfo:
    """Minimal stand-in for an ORT/axengine tensor description."""

    def __init__(self, name: str, shape=(), dtype: str = 'float32') -> None:
        self.name = name
        self.shape = list(shape)
        self.dtype = dtype


class Pulsar2Session:
    """Execute a compiled ``.axmodel`` on the x86 CPU via ``pulsar2 run``.

    ``pulsar2 run`` replays the compiled NPU graph in software, so the axmodel
    stages can be reproduced on the training box with nothing but the Pulsar2
    toolchain - no board, no ``axengine``, no M.2 card.  Inputs and outputs
    are headerless ``.bin`` files named after the tensors, therefore the
    dtype/layout of both sides has to be described by flags: the compiled
    graph cannot be queried without a device runtime.
    """

    def __init__(self, path, args, kind: str) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f'Model file not found: {self.path}')
        self.args = args
        self.kind = kind
        in_name, out_name = PULSAR2_IO_NAMES[kind]
        if args.pulsar2_input_name != 'auto':
            in_name = args.pulsar2_input_name
        if args.pulsar2_out_name != 'auto':
            out_name = args.pulsar2_out_name
        dtype = args.pulsar2_input_dtype
        if dtype == 'auto':
            quantized = args.input_quant_scale is not None
            dtype = 'uint8' if quantized else 'float32'
        self.inputs = [TensorInfo(in_name, (), dtype)]
        self.input_names = [in_name]
        self.outputs = [TensorInfo(out_name, (), 'auto')]
        self.output_names = [out_name]
        self.out_shape = tuple(args.pulsar2_out_shape or
                               PULSAR2_OUT_SHAPES[kind])
        self.work_dir = (Path(args.pulsar2_work_dir or
                              Path(args.cache_dir) / 'pulsar2') /
                         self.path.stem)
        shard_index, shard_count = parse_sample_shard(args.sample_shard)
        if shard_count > 1 and not args.pulsar2_work_dir:
            # run_batch() wipes in/ and out/ on every call, so parallel
            # shards must not share one scratch directory.
            self.work_dir = self.work_dir.with_name(
                f'{self.work_dir.name}.shard{shard_index}of{shard_count}')

    def describe(self) -> str:
        return '\n'.join([
            f'[pulsar2 run] {self.path}',
            f'  in  {self.input_names[0]} dtype={self.inputs[0].dtype} '
            f'layout={self.args.pulsar2_input_layout}',
            f'  out {self.output_names[0]} shape={list(self.out_shape)} '
            f'dtype={self.args.pulsar2_out_dtype}'])

    def set_input_shape(self, shape) -> None:
        """Use the cached tensor shape as the bin layout for this sample."""
        self.inputs[0].shape = [int(dim) for dim in shape]

    def to_bin_layout(self, feed: np.ndarray) -> np.ndarray:
        """Transpose to NHWC when the compiled model was built that way."""
        data = np.ascontiguousarray(feed)
        if self.args.pulsar2_input_layout == 'nhwc':
            axis = 1 if data.ndim == 4 else 0
            data = np.ascontiguousarray(np.moveaxis(data, axis, -1))
        return data

    def run_batch(self, feeds: Sequence[np.ndarray]) -> List[np.ndarray]:
        """Write every feed, call ``pulsar2 run`` once, read the outputs."""
        in_dir = self.work_dir / 'in'
        out_dir = self.work_dir / 'out'
        for directory in (in_dir, out_dir):
            shutil.rmtree(directory, ignore_errors=True)
            directory.mkdir(parents=True, exist_ok=True)
        name = bin_name(self.input_names[0])
        entries = []
        for index, feed in enumerate(feeds):
            entry = f'{index:05d}'
            sample_dir = in_dir / entry
            sample_dir.mkdir(parents=True, exist_ok=True)
            self.to_bin_layout(feed).tofile(sample_dir / name)
            entries.append(entry)
        list_path = self.work_dir / 'list.txt'
        list_path.write_text('\n'.join(entries) + '\n', encoding='utf-8')
        command = [self.args.pulsar2_exe, 'run', '--model', str(self.path),
                   '--input_dir', str(in_dir), '--output_dir', str(out_dir),
                   '--list', str(list_path)]
        command.extend(self.args.pulsar2_extra_arg or [])
        print('  ' + ' '.join(command), flush=True)
        subprocess.run(command, check=True)
        return [self._read_output(out_dir / entry) for entry in entries]

    def _read_output(self, sample_dir: Path) -> np.ndarray:
        path = sample_dir / bin_name(self.output_names[0])
        if not path.is_file():
            found = sorted(sample_dir.glob('*.bin'))
            if len(found) != 1:
                raise RuntimeError(
                    f'pulsar2 run produced no {path.name} in {sample_dir} '
                    f'(found {[item.name for item in found]}); rename with '
                    '--pulsar2-out-name')
            path = found[0]
        raw = np.fromfile(path, dtype=np.uint8)
        numel = int(np.prod(self.out_shape))
        if numel == 0 or raw.size % numel:
            raise RuntimeError(
                f'{path.name} holds {raw.size} bytes, not a whole number of '
                f'{list(self.out_shape)} tensors; pass --pulsar2-out-shape to '
                'match the compiled model')
        dtype = self.args.pulsar2_out_dtype
        if dtype == 'auto':
            itemsize = raw.size // numel
            dtype = {1: 'uint8', 2: 'float16', 4: 'float32'}.get(itemsize)
            if dtype is None:
                raise RuntimeError(
                    f'{path.name}: {itemsize} bytes per element is ambiguous; '
                    'pass --pulsar2-out-dtype')
        array = raw.view(PULSAR2_DTYPES[dtype]).reshape(self.out_shape)
        if dtype in PULSAR2_INT_DTYPES:
            scale = self.args.output_quant_scale
            if scale is None:
                print(f'  warning: {path.name} is {dtype} and no '
                      '--output-quant-scale was given; keeping raw codes')
                return array.astype(np.float32)
            return ((array.astype(np.float32) -
                     self.args.output_quant_zero_point) * scale)
        return array.astype(np.float32)


def stage_path(cache_dir, stage: str, index: int) -> Path:
    return Path(cache_dir) / stage / f'{index:05d}.npy'


def save_cached(cache_dir, stage: str, index: int, array: np.ndarray) -> None:
    path = stage_path(cache_dir, stage, index)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.ascontiguousarray(array))


def load_cached(cache_dir, stage: str, index: int) -> np.ndarray:
    path = stage_path(cache_dir, stage, index)
    if not path.is_file():
        raise FileNotFoundError(
            f'Missing cached tensor {path}; run --mode '
            f'{STAGE_SOURCES[stage]} first.')
    return np.load(path)


def cached_count(cache_dir, stage: str) -> int:
    stage_dir = Path(cache_dir) / stage
    if not stage_dir.is_dir():
        return 0
    return len(list(stage_dir.glob('*.npy')))


def write_cache_meta(cache_dir, args, count: int, tokens: List[str]) -> None:
    payload = dict(
        count=count, tokens=tokens, config=str(args.config),
        max_samples=args.max_samples, image_preprocess=args.image_preprocess,
        pool_backend=args.pool_backend)
    path = Path(cache_dir) / 'cache_meta.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding='utf-8')


def build_val_loader(cfg, max_samples):
    """Rebuild the loader used by ``evaluate_model`` (identical ordering)."""
    from projects.bevdet_mmengine import (
        NuScenesBEVDetSingleBatchDataset, single_batch_collate)
    from torch.utils.data import DataLoader, Subset
    dataset_cfg = dict(cfg.val_dataset)
    ann_file, data_root = dataset_cfg.pop('ann_file'), dataset_cfg.pop(
        'data_root')
    dataset = NuScenesBEVDetSingleBatchDataset(
        ann_file=ann_file, data_root=data_root, **dataset_cfg)
    count = min(max_samples or len(dataset), len(dataset))
    loader = DataLoader(
        Subset(dataset, range(count)), batch_size=1, shuffle=False,
        num_workers=cfg.val_dataloader.num_workers,
        collate_fn=single_batch_collate)
    return dataset, loader, count


def prepare_image_feed(images: np.ndarray, session: StageSession, args):
    """Adapt the cached camera batch to the compiled layout and dtype."""
    info = session.inputs[0]
    dtype = normalize_dtype(_dtype_text(info))
    data = np.asarray(images, dtype=np.float32)
    raw_uint8 = args.image_preprocess == 'rgb-uint8'
    if raw_uint8:
        # Undo the dataset normalization: RGB in 0-255, still CHW.
        rgb = data * IMAGE_STD[:, None, None] + IMAGE_MEAN[:, None, None]
        data = np.clip(np.rint(rgb), 0.0, 255.0).astype(np.float32)
    fitted = fit_layout(data, tuple(info.shape), 'images')
    if raw_uint8 and dtype in ('uint8', 'int8'):
        return fitted.astype(dtype)
    return cast_input(fitted, dtype, 'images', args.input_quant_scale,
                      args.input_quant_zero_point)


def prepare_feature_feed(feature: np.ndarray, session: StageSession, args,
                         name: str):
    """Adapt a cached BEV/head tensor to the compiled layout and dtype."""
    info = session.inputs[0]
    fitted = fit_layout(np.asarray(feature, dtype=np.float32),
                        tuple(info.shape), name)
    return cast_input(fitted, normalize_dtype(_dtype_text(info)), name,
                      args.input_quant_scale, args.input_quant_zero_point)


def load_host_model(cfg, args, device, load_weights: bool = False):
    """Build the host-side model used for geometry, decoding and NMS."""
    from projects.bevdet_mmengine import BEVDetR50Smoke
    model_cfg = dict(cfg.model)
    model_type = model_cfg.pop('type')
    if model_type != 'BEVDetR50Smoke':
        raise ValueError(f'Unsupported model.type: {model_type}')
    model_cfg['pool_backend'] = args.pool_backend
    model_cfg['backbone_pretrained'] = False
    model_cfg['with_cp'] = False
    model = BEVDetR50Smoke(**model_cfg)
    if load_weights:
        if not args.checkpoint:
            raise RuntimeError(
                'Running the CenterHead in PyTorch requires --checkpoint')
        from projects.bevdet_mmengine import load_float_checkpoint
        load_float_checkpoint(model, args.checkpoint)
    return model.to(device).eval()


def head_predictions(output_names: Sequence[str], arrays: Sequence[np.ndarray],
                     num_tasks: int, device):
    """Group CenterHead outputs into the per-task dicts ``predict`` expects."""
    from tools.eval_bevdet_mmengine_qat_onnx import HEAD_NAMES
    torch = _torch()
    named = dict(zip(output_names, arrays))
    predictions = []
    for task in range(num_tasks):
        values = {}
        for name in HEAD_NAMES:
            canonical = f'task_{task}_{name}'
            # Composed/slim graphs can preserve a harmless head/ prefix.
            key = next((key for key in named
                        if key == canonical or key.endswith('/' + canonical)),
                       None)
            if key is None:
                # Fall back to the stable exporter output order.
                value = arrays[task * len(HEAD_NAMES) + HEAD_NAMES.index(name)]
            else:
                value = named[key]
            values[name] = torch.from_numpy(
                np.ascontiguousarray(value)).to(device)
        predictions.append(values)
    return predictions


class SessionHeadRunner:
    """Run the fp32 CenterHead graph (ONNX or compiled axmodel)."""

    def __init__(self, session: StageSession, num_tasks: int, device,
                 args) -> None:
        self.session = session
        self.num_tasks = num_tasks
        self.device = device
        self.args = args

    def __call__(self, bev_feature):
        feed = prepare_feature_feed(
            bev_feature.detach().cpu().numpy(), self.session, self.args,
            'bev_features')
        arrays = self.session.run({self.session.input_names[0]: feed})
        return head_predictions(self.session.output_names, arrays,
                                self.num_tasks, self.device)


class TorchHeadRunner:
    """Run the CenterHead directly with the checkpoint weights."""

    def __init__(self, model, device) -> None:
        self.head = model.pts_bbox_head
        self.device = device

    def __call__(self, bev_feature):
        torch = _torch()
        with torch.no_grad():
            return self.head(bev_feature.unsqueeze(0).to(self.device))


def choose_head_runtime(args) -> str:
    """Resolve ``--head-runtime auto`` into onnx/axmodel/torch."""
    if args.head_runtime != 'auto':
        return args.head_runtime
    if args.head_model and (
            Path(args.axmodel_dir) / args.head_model).is_file():
        return 'axmodel'
    if head_onnx_path(args).is_file():
        return 'onnx'
    return 'torch'


def head_onnx_path(args) -> Path:
    return Path(args.onnx_dir) / f'{args.prefix}_head_fp32_slim.onnx'


ONNX_STAGE_FILES = {
    'image': 'image_encoder_qat_slim.onnx',
    'bev': 'bev_encoder_qat_slim.onnx'}


def model_path_for(args, stage: str) -> Path:
    """Return the compiled axmodel or its slim ONNX equivalent."""
    if args.runtime == 'onnx':
        return Path(args.onnx_dir) / f'{args.prefix}_{ONNX_STAGE_FILES[stage]}'
    name = args.image_model if stage == 'image' else args.bev_model
    return Path(args.axmodel_dir) / name


def build_head_runner(runtime: str, args, model, device):
    num_tasks = len(model.pts_bbox_head.task_heads)
    if runtime == 'torch':
        return TorchHeadRunner(model, device)
    if runtime == 'axmodel':
        path = Path(args.axmodel_dir) / (args.head_model or 'head.axmodel')
    elif runtime == 'onnx':
        path = head_onnx_path(args)
    else:
        raise ValueError(f'Unsupported --head-runtime {runtime!r}')
    session = StageSession(path, args.runtime if runtime == 'axmodel' else
                           'onnx', args.provider, args.intra_op_threads,
                           args.device_id)
    print(session.describe())
    return SessionHeadRunner(session, num_tasks, device, args)


class CacheReplayBEVDet:
    """Replay cached bev encoder outputs through the head and decoding.

    ``evaluate_model`` only calls ``model(inputs=..., data_samples=...,
    mode='predict')`` and indexes the first element of the returned list, so a
    plain class is enough and the NPU stages never need to import torch models.
    """

    def __init__(self, model, head_runner, bev_cache_dir, device) -> None:
        self.model = model
        self.head_runner = head_runner
        self.bev_cache_dir = Path(bev_cache_dir)
        self.device = device
        self.index = 0
        self.samples = 0
        self.total_seconds = 0.0

    def predict(self):
        torch = _torch()
        path = self.bev_cache_dir / f'{self.index:05d}.npy'
        if not path.is_file():
            raise FileNotFoundError(
                f'Missing cached bev encoder output {path}; the bev-encoder '
                f'stage produced fewer than {self.index + 1} samples.')
        started = time.perf_counter()
        bev = torch.from_numpy(np.load(path)).to(self.device)
        predictions = self.head_runner(bev)
        results = self.model.pts_bbox_head.predict(
            predictions, self.model.pc_range)
        self.index += 1
        self.samples += 1
        self.total_seconds += time.perf_counter() - started
        return results

    def __call__(self, inputs=None, data_samples=None, mode: str = 'predict'):
        if mode != 'predict':
            raise RuntimeError(
                f'AXModel replay only supports predict, got {mode!r}')
        return self.predict()


def stage_prepare_image(args, cfg, cache_dir) -> None:
    """Dump the per-sample camera batches the image encoder consumes."""
    stage_dir = Path(cache_dir) / 'stage1_in'
    dataset, loader, count = build_val_loader(cfg, args.max_samples)
    tokens = [dataset.infos[index]['token'] for index in range(count)]
    cached = cached_count(cache_dir, 'stage1_in')
    if cached >= count:
        print(f'stage1_in already holds {cached} tensors; reusing them')
        write_cache_meta(cache_dir, args, count, tokens)
        return
    print(f'prepare-image: {count} samples -> {stage_dir}'
          + (f' (resuming after {cached} cached tensors)' if cached else ''))
    started = time.perf_counter()
    for index, batch in enumerate(loader):
        if index < cached:
            continue
        images = batch['inputs']['images'][0].numpy().astype(np.float32)
        save_cached(cache_dir, 'stage1_in', index, images)
        if (index + 1) % 20 == 0 or index + 1 == count:
            print(f'  prepared {index + 1}/{count} camera batches', flush=True)
    write_cache_meta(cache_dir, args, count, tokens)
    print(f'prepare-image done in {time.perf_counter() - started:.1f} s')


PULSAR2_STAGE_IO = {
    'image': ('stage1_in', 'stage1_out'),
    'bev': ('stage2_in', 'stage2_out')}


def encode_with_pulsar2(args, cache_dir, kind: str) -> None:
    """Run one encoder stage on the x86 CPU through ``pulsar2 run``."""
    source, target = PULSAR2_STAGE_IO[kind]
    count = cached_count(cache_dir, source)
    if count == 0:
        raise RuntimeError(
            f'No cached {stage_path(cache_dir, source, 0)}; run --mode '
            f'{STAGE_SOURCES[source]} first.')
    shard, shards = parse_sample_shard(args.sample_shard)
    indices = [index for index in range(count) if index % shards == shard]
    if not indices:
        print(f'{kind}-encoder: shard {shard}/{shards} owns no sample of '
              f'{count}; nothing to do')
        return
    session = Pulsar2Session(model_path_for(args, kind), args, kind)
    print(session.describe())
    if shards > 1:
        print(f'  shard {shard}/{shards}: {len(indices)} of {count} samples '
              f'-> {indices}')
    feeds = []
    for index in indices:
        sample = load_cached(cache_dir, source, index)
        if kind == 'bev' and sample.shape[0] != args.bev_in_channels:
            raise RuntimeError(
                f'{source}/{index:05d}.npy has {sample.shape[0]} channels, '
                f'expected {args.bev_in_channels}')
        session.set_input_shape(sample.shape)
        feeds.append(
            prepare_image_feed(sample, session, args) if kind == 'image' else
            prepare_feature_feed(sample, session, args, 'bev'))
    started = time.perf_counter()
    outputs = session.run_batch(feeds)
    elapsed = time.perf_counter() - started
    if kind == 'image':
        channels, ndim, channel_dim = args.image_out_channels, 4, 1
    else:
        channels, ndim, channel_dim = args.bev_out_channels, 3, 0
    for index, raw in zip(indices, outputs):
        save_cached(cache_dir, target, index, canonical_output(
            raw, channels, ndim, session.output_names[0],
            channel_dim=channel_dim))
    print(f'{kind}-encoder (pulsar2 run): {len(indices)} samples in '
          f'{elapsed:.1f} s ({1000.0 * elapsed / len(indices):.1f} ms/sample)')


def stage_image_encoder(args, cache_dir) -> None:
    """Run ``imageencoder.axmodel`` on every cached camera batch."""
    count = cached_count(cache_dir, 'stage1_in')
    if count == 0:
        raise RuntimeError(
            f'No cached {stage_path(cache_dir, "stage1_in", 0)}; run '
            '--mode prepare-image first.')
    if resolve_runtime(model_path_for(args, 'image'),
                       args.runtime) == 'pulsar2':
        encode_with_pulsar2(args, cache_dir, 'image')
        return
    session = StageSession(model_path_for(args, 'image'),
                           args.runtime, args.provider, args.intra_op_threads,
                           args.device_id)
    print(session.describe())
    elapsed = 0.0
    for index in range(count):
        images = load_cached(cache_dir, 'stage1_in', index)
        feed = prepare_image_feed(images, session, args)
        started = time.perf_counter()
        outputs = session.run({session.input_names[0]: feed})
        elapsed += time.perf_counter() - started
        raw = canonical_output(outputs[0], args.image_out_channels, 4,
                               'depth_and_features')
        save_cached(cache_dir, 'stage1_out', index, raw)
        if (index + 1) % 20 == 0 or index + 1 == count:
            print(f'  encoded {index + 1}/{count}', flush=True)
    print(f'image-encoder average: {1000 * elapsed / count:.2f} ms/sample')


def pool_layout(cfg) -> Dict:
    """Grid / io contract shared by the training box and the board pooling.

    ``BEVDetR50Smoke`` hard-codes ``out_channels=80`` and ``downsample=16``
    inside ``TorchLSSViewTransformer``, so those two fall back to the BEVDet
    R50 values when the config does not spell them out (an mmdet3d style
    ``img_view_transformer`` block wins when present).
    """
    model_cfg = cfg.model
    view_cfg = model_cfg.get('img_view_transformer', {}) or {}
    grid_config = view_cfg.get('grid_config', model_cfg.get('grid_config'))
    if grid_config is None:
        raise RuntimeError('config provides no grid_config for LSS pooling')
    grid_config = {key: [float(v) for v in value]
                   for key, value in dict(grid_config).items()}
    input_size = view_cfg.get('input_size', model_cfg.get('input_size'))
    return dict(
        grid_config=grid_config,
        input_size=[int(v) for v in input_size],
        out_channels=int(view_cfg.get('out_channels', 80)),
        downsample=int(view_cfg.get('downsample', 16)),
        depth_bins=int(len(np.arange(*grid_config['depth']))))


def stage_export_calib(args, cfg, cache_dir) -> None:
    """Dump the per-frame LSS calibration so pooling can run off the board.

    Voxel pooling needs ``rots / trans / intrinsics / post_rots / post_trans /
    bda`` for every frame; they come from the info PKL plus the resize/crop
    geometry of the camera images and are tiny (about 1 KB per frame).  The
    pixels are irrelevant, so exporting them lets
    ``tools/board_bevdet_axmodel_eval.py`` run ``prepare-bev`` on the board
    with numpy alone instead of shipping ``stage1_out`` back and ``stage2_in``
    out.
    """
    from projects.bevdet_mmengine.dataset import (
        _bev_augmentation, _image_augmentation, _load_and_transform_image,
        _sensor_to_key_ego)
    torch = _torch()
    dataset, _, count = build_val_loader(cfg, args.max_samples)
    layout = pool_layout(cfg)
    layout.update(
        count=int(count),
        num_cameras=len(dataset.camera_names),
        camera_names=list(dataset.camera_names))
    calib_dir = cache_dir / 'calib'
    calib_dir.mkdir(parents=True, exist_ok=True)
    (calib_dir / 'layout.json').write_text(json.dumps(layout, indent=2) + '\n')
    print(f'export-calib: {count} frames -> {calib_dir}')
    for index in range(count):
        info = dataset.infos[index]
        rots, trans, intrinsics, post_rots, post_trans = [], [], [], [], []
        for camera_name in dataset.camera_names:
            camera = info['cams'][camera_name]
            path = dataset._resolve_image(camera['data_path'])
            if dataset.data_config is not None:
                _, post_rot, post_tran = _image_augmentation(
                    path, dataset.data_config, is_train=False, decode=False)
            else:
                _, post_rot, post_tran = _load_and_transform_image(
                    path, dataset.input_size, decode=False)
            sensor_to_ego = _sensor_to_key_ego(info, camera_name)
            rots.append(sensor_to_ego[:3, :3].numpy())
            trans.append(sensor_to_ego[:3, 3].numpy())
            intrinsics.append(np.asarray(
                camera['cam_intrinsic'], dtype=np.float32))
            post_rots.append(post_rot.numpy())
            post_trans.append(post_tran.numpy())
        if dataset.bda_aug_conf is not None:
            _, bda = _bev_augmentation(
                torch.zeros(0, 9), dataset.bda_aug_conf, is_train=False)
        else:
            bda = torch.eye(3, dtype=torch.float32)
        np.savez(
            calib_dir / f'{index:05d}.npz',
            rots=np.stack(rots).astype(np.float32),
            trans=np.stack(trans).astype(np.float32),
            intrinsics=np.stack(intrinsics).astype(np.float32),
            post_rots=np.stack(post_rots).astype(np.float32),
            post_trans=np.stack(post_trans).astype(np.float32),
            bda=bda.numpy().astype(np.float32))
        if (index + 1) % 20 == 0 or index + 1 == count:
            print(f'  exported {index + 1}/{count}', flush=True)
    if count:
        size = (calib_dir / '00000.npz').stat().st_size / 1024.0
        print(f'export-calib done -> {calib_dir} ({size:.1f} KB/frame)')


def stage_prepare_bev(args, cfg, cache_dir, device) -> None:
    """Run the real calibrated LSS pooling on the cached encoder output."""
    from tools.eval_bevdet_mmengine import move_to_device
    torch = _torch()
    available = cached_count(cache_dir, 'stage1_out')
    if available == 0:
        raise RuntimeError(
            'No cached stage1_out tensors; run --mode image-encoder first.')
    dataset, loader, count = build_val_loader(cfg, args.max_samples)
    count = min(count, available)
    if available < min(args.max_samples or len(dataset), len(dataset)):
        print(f'prepare-bev: using {count} cached encoder outputs '
              f'(cache has fewer samples than the dataset slice)')
    model = load_host_model(cfg, args, device, load_weights=False)
    vt = model.img_view_transformer
    print(f'prepare-bev: {count} samples -> '
          f'{Path(cache_dir) / "stage2_in"} (pool backend={vt.pool_backend})')
    started = time.perf_counter()
    for index, batch in enumerate(loader):
        if index >= count:
            break
        raw = torch.from_numpy(
            load_cached(cache_dir, 'stage1_out', index)).to(device)
        if raw.shape[0] != model.num_cameras:
            raise RuntimeError(
                f'stage1_out/{index:05d}.npy has {raw.shape[0]} cameras, '
                f'expected {model.num_cameras}')
        raw = raw.view(1, model.num_cameras, *raw.shape[1:])
        depth = raw[:, :, :vt.depth_bins].softmax(dim=2)
        features = raw[:, :, vt.depth_bins:]
        camera = move_to_device(batch['inputs']['camera'], device)
        geometry = vt.get_geometry(
            camera['rots'], camera['trans'], camera['intrinsics'],
            camera['post_rots'], camera['post_trans'], camera['bda'])
        pool = (vt.voxel_pool_cuda if vt.pool_backend == 'cuda'
                else vt.voxel_pool)
        bev = pool(geometry, depth, features)
        save_cached(cache_dir, 'stage2_in', index,
                    bev[0].detach().cpu().numpy())
        if (index + 1) % 20 == 0 or index + 1 == count:
            print(f'  pooled {index + 1}/{count}', flush=True)
    print(f'prepare-bev done in {time.perf_counter() - started:.1f} s')


def stage_bev_encoder(args, cache_dir) -> None:
    """Run ``bevencoder.axmodel`` on every cached pooled BEV feature."""
    count = cached_count(cache_dir, 'stage2_in')
    if count == 0:
        raise RuntimeError(
            'No cached stage2_in tensors; run --mode prepare-bev first.')
    if resolve_runtime(model_path_for(args, 'bev'), args.runtime) == 'pulsar2':
        encode_with_pulsar2(args, cache_dir, 'bev')
        return
    session = StageSession(model_path_for(args, 'bev'),
                           args.runtime, args.provider, args.intra_op_threads,
                           args.device_id)
    print(session.describe())
    elapsed = 0.0
    for index in range(count):
        bev = load_cached(cache_dir, 'stage2_in', index)
        if bev.shape[0] != args.bev_in_channels:
            raise RuntimeError(
                f'stage2_in/{index:05d}.npy has {bev.shape[0]} channels, '
                f'expected {args.bev_in_channels}')
        feed = prepare_feature_feed(bev, session, args, 'bev')
        started = time.perf_counter()
        outputs = session.run({session.input_names[0]: feed})
        elapsed += time.perf_counter() - started
        features = canonical_output(outputs[0], args.bev_out_channels, 3,
                                    'bev_features', channel_dim=0)
        save_cached(cache_dir, 'stage2_out', index, features)
        if (index + 1) % 20 == 0 or index + 1 == count:
            print(f'  encoded {index + 1}/{count}', flush=True)
    print(f'bev-encoder average: {1000 * elapsed / count:.2f} ms/sample')


def stage_evaluate(args, cfg, cache_dir, device) -> None:
    """Score the nuScenes split from cached bev encoder features."""
    from tools.eval_bevdet_mmengine import evaluate_model
    if cached_count(cache_dir, 'stage2_out') == 0:
        raise RuntimeError(
            'No cached stage2_out tensors; run --mode bev-encoder first.')
    runtime = choose_head_runtime(args)
    print(f'head source: {runtime}')
    model = load_host_model(cfg, args, device, load_weights=runtime == 'torch')
    head_runner = build_head_runner(runtime, args, model, device)
    replay = CacheReplayBEVDet(model, head_runner,
                              Path(cache_dir) / 'stage2_out', device)
    metrics = evaluate_model(
        replay, cfg, device, args.output_dir, args.max_samples,
        args.format_only, args.version)
    if replay.samples:
        print(f'head+decode average: '
              f'{1000 * replay.total_seconds / replay.samples:.2f} ms/sample')
    if metrics is not None:
        print(f'AXModel NDS={metrics["nd_score"]:.6f}, '
              f'mAP={metrics["mean_ap"]:.6f}')


def similarity(reference: np.ndarray, candidate: np.ndarray):
    """Return (cosine similarity, max abs error, mean abs error)."""
    first = np.asarray(reference, dtype=np.float64).ravel()
    second = np.asarray(candidate, dtype=np.float64).ravel()
    if first.shape != second.shape:
        raise RuntimeError(
            f'Compare shapes differ: reference {first.shape} vs compiled '
            f'{second.shape}')
    cosine = float(first @ second) / (
        float(np.linalg.norm(first)) * float(np.linalg.norm(second)) + 1e-12)
    difference = np.abs(first - second)
    return cosine, float(difference.max()), float(difference.mean())


def stage_compare(args, cache_dir) -> None:
    """Compare one compiled axmodel stage against its slim ONNX graph."""
    if args.compare_stage == 'image':
        source, channels, ndim, channel_dim = (
            'stage1_in', args.image_out_channels, 4, 1)
        npu_path = Path(args.axmodel_dir) / args.image_model
        ref_path = (Path(args.onnx_dir) /
                    f'{args.prefix}_image_encoder_qat_slim.onnx')

        def feed_for(sample, session):
            return prepare_image_feed(sample, session, args)
    else:
        source, channels, ndim, channel_dim = (
            'stage2_in', args.bev_out_channels, 3, 0)
        npu_path = Path(args.axmodel_dir) / args.bev_model
        ref_path = (Path(args.onnx_dir) /
                    f'{args.prefix}_bev_encoder_qat_slim.onnx')

        def feed_for(sample, session):
            return prepare_feature_feed(sample, session, args, 'bev')
    count = cached_count(cache_dir, source)
    if count == 0:
        raise RuntimeError(
            f'No cached {source} tensors; run --mode '
            f'{STAGE_SOURCES[source]} first.')
    count = min(count, args.max_samples or count)
    if resolve_runtime(npu_path, args.runtime) == 'pulsar2':
        compiled = Pulsar2Session(npu_path, args, args.compare_stage)
    else:
        compiled = StageSession(npu_path, 'axengine', args.provider,
                                args.intra_op_threads, args.device_id)
    reference = StageSession(ref_path, 'onnx', None, args.intra_op_threads,
                             args.device_id)
    print(compiled.describe())
    print(reference.describe())
    samples = [load_cached(cache_dir, source, index)
               for index in range(count)]
    if isinstance(compiled, Pulsar2Session):
        feeds = []
        for sample in samples:
            compiled.set_input_shape(sample.shape)
            feeds.append(feed_for(sample, compiled))
        compiled_outs = compiled.run_batch(feeds)
    else:
        compiled_outs = [compiled.run(
            {compiled.input_names[0]: feed_for(sample, compiled)})[0]
            for sample in samples]
    cosines = []
    for index, sample in enumerate(samples):
        reference_out = reference.run(
            {reference.input_names[0]: feed_for(sample, reference)})[0]
        cosine, max_abs, mean_abs = similarity(
            canonical_output(reference_out, channels, ndim, 'slim onnx',
                             channel_dim=channel_dim),
            canonical_output(compiled_outs[index], channels, ndim, 'axmodel',
                             channel_dim=channel_dim))
        cosines.append(cosine)
        print(f'  sample {index}: cos={cosine:.6f} '
              f'max|d|={max_abs:.5f} mean|d|={mean_abs:.5f}', flush=True)
    print(f'{args.compare_stage} encoder: mean cos={np.mean(cosines):.6f}, '
          f'min cos={np.min(cosines):.6f} over {count} samples')


def clear_cache(cache_dir) -> None:
    for stage in STAGE_SOURCES:
        stage_dir = Path(cache_dir) / stage
        if not stage_dir.is_dir():
            continue
        for path in stage_dir.glob('*.npy'):
            path.unlink()
        stage_dir.rmdir()
    meta = Path(cache_dir) / 'cache_meta.json'
    if meta.is_file():
        meta.unlink()


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--mode', choices=MODES, default='all',
                        help='stage to run; "all" chains every stage')
    parser.add_argument('--config', default=str(
        ROOT / 'projects/bevdet_mmengine/bevdet_r50_repro.py'))
    parser.add_argument('--cache-dir',
                        default='work_dirs/bevdet-axmodel-cache',
                        help='stage1_in/stage1_out/stage2_in/stage2_out cache')
    parser.add_argument('--output-dir',
                        default='work_dirs/bevdet-r50-axmodel-eval')
    parser.add_argument('--axmodel-dir', default='onnx_output_mmengine_qat')
    parser.add_argument('--image-model', default='imageencoder.axmodel')
    parser.add_argument('--bev-model', default='bevencoder.axmodel')
    parser.add_argument('--head-model', default=None,
                        help='optional compiled CenterHead axmodel')
    parser.add_argument('--onnx-dir', default='onnx_output_mmengine_qat',
                        help='slim ONNX reference graphs for --runtime onnx')
    parser.add_argument('--prefix', default='bevdet_mmengine_qat')
    parser.add_argument('--runtime', choices=('auto', 'axengine', 'onnx',
                                             'pulsar2'),
                        default='auto',
                        help='auto: axengine for *.axmodel, onnxruntime for '
                             '*.onnx; onnx runs the slim graphs without NPU; '
                             'pulsar2 simulates the axmodel on the x86 CPU '
                             'through "pulsar2 run"')
    parser.add_argument('--provider', default=None,
                        help='AxEngineExecutionProvider or '
                             'AXCLRTExecutionProvider for axengine, or an '
                             'ONNXRuntime provider name')
    parser.add_argument('--device-id', type=int, default=0,
                        help='AXCL RT card index for an M.2 accelerator')
    parser.add_argument('--intra-op-threads', type=int, default=0,
                        help='onnxruntime intra-op threads (0 = default)')
    parser.add_argument('--pulsar2-exe', default='pulsar2',
                        help='pulsar2 CLI used by --runtime pulsar2; point it '
                             'at a wrapper script to enter the toolchain '
                             'docker')
    parser.add_argument('--pulsar2-work-dir', default=None,
                        help='scratch directory for the io bins and list.txt '
                             '(default: <cache-dir>/pulsar2)')
    parser.add_argument('--pulsar2-input-name', default='auto',
                        help='compiled input tensor name; auto uses '
                             'images / bev')
    parser.add_argument('--pulsar2-input-dtype',
                        choices=('auto',) + tuple(PULSAR2_DTYPES),
                        default='auto',
                        help='dtype written into the input bin; auto: uint8 '
                             'when --input-quant-scale is set, else float32')
    parser.add_argument('--pulsar2-input-layout', choices=('nchw', 'nhwc'),
                        default='nchw',
                        help='layout the compiled model expects')
    parser.add_argument('--pulsar2-out-name', default='auto',
                        help='compiled output tensor name; auto uses '
                             'depth_and_features / bev_features')
    parser.add_argument('--pulsar2-out-shape', type=parse_shape,
                        default=None,
                        help='shape of one output bin, e.g. 6,139,16,44')
    parser.add_argument('--pulsar2-out-dtype',
                        choices=('auto',) + tuple(PULSAR2_DTYPES),
                        default='auto',
                        help='dtype inside the output bin; auto derives it '
                             'from bytes/output shape')
    parser.add_argument('--output-quant-scale', type=float, default=None,
                        help='dequant scale for an integer output bin')
    parser.add_argument('--output-quant-zero-point', type=float, default=0.0)
    parser.add_argument('--pulsar2-extra-arg', action='append', default=None,
                        help='extra "pulsar2 run" arguments, repeatable')
    parser.add_argument('--device', default='cuda:0',
                        help='torch device for geometry, pooling and NMS')
    parser.add_argument('--pool-backend', choices=('cuda', 'reference'),
                        default='cuda')
    parser.add_argument('--head-runtime',
                        choices=('auto', 'onnx', 'axmodel', 'torch'),
                        default='auto',
                        help='CenterHead source; auto prefers a compiled '
                             'axmodel, then the fp32 ONNX graph, then torch')
    parser.add_argument('--checkpoint', default=None,
                        help='required when the CenterHead runs in PyTorch')
    parser.add_argument('--image-preprocess', choices=('none', 'rgb-uint8'),
                        default='none',
                        help='none: feed the normalized float camera batch; '
                             'rgb-uint8: undo normalization for models whose '
                             'pulsar2 input_processors normalize internally')
    parser.add_argument('--input-quant-scale', type=float, default=None,
                        help='dequant scale when the compiled model expects '
                             'integer input')
    parser.add_argument('--input-quant-zero-point', type=float, default=0.0)
    parser.add_argument('--image-out-channels', type=int, default=139,
                        help='depth bins(59) + feature channels(80)')
    parser.add_argument('--bev-in-channels', type=int, default=80)
    parser.add_argument('--bev-out-channels', type=int, default=256)
    parser.add_argument('--compare-stage', choices=('image', 'bev'),
                        default='image')
    parser.add_argument('--max-samples', type=int, default=None)
    parser.add_argument('--sample-shard', default=None,
                        help='only run cached samples with index %% N == I '
                             '(e.g. 3/8): several processes can then '
                             'simulate one encoder in parallel over one '
                             '--cache-dir')
    parser.add_argument('--format-only', action='store_true')
    parser.add_argument('--version', default=None,
                        help='nuScenes version, e.g. v1.0-mini')
    parser.add_argument('--force', action='store_true',
                        help='drop cached stage tensors before running')
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f'mode={args.mode}  runtime={args.runtime}  cache={cache_dir}')
    if args.force:
        clear_cache(cache_dir)
        print('cleared cached stage tensors')
    if args.mode == 'compare':
        stage_compare(args, cache_dir)
        return
    if args.mode == 'image-encoder':
        stage_image_encoder(args, cache_dir)
        return
    if args.mode == 'bev-encoder':
        stage_bev_encoder(args, cache_dir)
        return

    from mmengine.config import Config
    cfg = Config.fromfile(args.config)
    if args.mode == 'export-calib':
        stage_export_calib(args, cfg, cache_dir)
        return
    torch = _torch()
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError(
            'CUDA was requested but torch reports it unavailable')
    if args.pool_backend == 'cuda' and device.type != 'cuda':
        raise ValueError('--pool-backend cuda needs a CUDA --device')

    if args.mode in ('prepare-image', 'all'):
        stage_prepare_image(args, cfg, cache_dir)
    if args.mode in ('image-encoder', 'all'):
        stage_image_encoder(args, cache_dir)
    if args.mode in ('prepare-bev', 'all'):
        stage_prepare_bev(args, cfg, cache_dir, device)
    if args.mode in ('bev-encoder', 'all'):
        stage_bev_encoder(args, cache_dir)
    if args.mode in ('evaluate', 'all'):
        stage_evaluate(args, cfg, cache_dir, device)


if __name__ == '__main__':
    main()
