#!/usr/bin/env python3
"""Run the compiled BEVDet axmodels on an Axera board and check their accuracy.

Board half of ``tools/eval_bevdet_mmengine_qat_axmodel.py``: that script splits
the nuScenes evaluation into five stages because CenterHead decoding and the
official NDS/mAP need torch + mmengine + nuscenes-devkit, which a board does
not have.  This file re-implements the two NPU stages plus the LSS voxel
pooling in numpy, so only ``evaluate`` stays on the training box::

    pack           training box : tar axmodels + cached inputs (+ reference)
    inspect        both         : count / shape / dtype / bytes per cache stage
    image-encoder  board        : imageencoder.axmodel -> cache/stage1_out
    prepare-bev    board        : numpy LSS voxel pooling -> cache/stage2_in
    bev-encoder    board        : bevencoder.axmodel  -> cache/stage2_out
    all            board        : image-encoder + prepare-bev + bev-encoder
    run-nuscenes   board        : JPEG -> image-encoder -> pooling -> bev-encoder
    dump-bin       board        : ax_run_model compatible .bin tree + list.txt
    verify         both         : board output vs reference (cos / max|diff|)

If the board can mount the nuScenes tree over NFS, skip the whole packing
step and let ``--mode run-nuscenes`` decode the JPEGs itself (val resize/crop
+ BGR normalize reproduced in numpy, per-frame calibration recomputed from the
info pkl).  Only ``stage2_out`` is written; nothing has to be uploaded or sent
back when the output lands on the same shared filesystem::

    board        : run-nuscenes --ann-file .../bevdetv2-nuscenes_infos_val.pkl \\
                     --nuscenes-root .../nuScenes/trainval \\
                     --cache-dir <shared>/bev-eval-cache --sample-shard 3/8
    training box : evaluate --cache-dir <same shared path>

Nothing here imports torch or mmengine: the board needs python3 + numpy, plus
``pyaxengine`` (``import axengine``) to execute ``.axmodel`` files.  Packing
the per-frame calibration (``--mode export-calib`` on the training box) lets
the board cover the pooling as well, so no tensor has to travel back::

    training box : prepare-image  -> cache/stage1_in
    training box : export-calib   -> cache/calib      (~2 KB per frame)
    board        : image-encoder  -> cache/stage1_out
    board        : prepare-bev    -> cache/stage2_in   (numpy voxel pooling)
    board        : bev-encoder    -> cache/stage2_out
    training box : evaluate       -> NDS / mAP

Only the final ``cache/stage2_out`` (16.8 MB/frame) goes back to the training
box for the fp32 CenterHead + NDS/mAP.  Without ``cache/calib`` the pooling
stays on the training box, which is the byte-compatible split used before::

    training box : prepare-image  -> cache/stage1_in
    board        : image-encoder  -> cache/stage1_out
    training box : prepare-bev    -> cache/stage2_in
    board        : bev-encoder    -> cache/stage2_out
    training box : evaluate       -> NDS / mAP

Typical board session (paths relative to the unpacked bundle)::

    python3 tools/board_bevdet_axmodel_eval.py --mode inspect --cache-dir cache
    python3 tools/board_bevdet_axmodel_eval.py --mode image-encoder \\
        --cache-dir cache --axmodel-dir axmodels
    python3 tools/board_bevdet_axmodel_eval.py --mode verify --stage image \\
        --cache-dir cache --reference-dir reference --min-cos 0.999

See ``projects/bevdet_mmengine/BOARD_EVAL.md`` for what has to be packed.
"""

import argparse
import itertools
import json
import re
import tarfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE_STAGES = ('stage1_in', 'stage1_out', 'stage2_in', 'stage2_out')
MODES = ('pack', 'inspect', 'image-encoder', 'prepare-bev', 'bev-encoder',
         'all', 'run-nuscenes', 'dump-bin', 'verify')
# Per-stage contract of the two compiled encoders (NCHW, no batch dim).
# in_shape / out_shape / channels document the compiled graph; the runtime
# values are read from get_inputs()/get_outputs() and the output channel count
# can be overridden with --image-out-channels / --bev-out-channels.
STAGE_SPEC = {
    'image': {
        'in': 'stage1_in', 'out': 'stage1_out',
        'model': 'imageencoder.axmodel',
        'in_shape': (6, 3, 256, 704), 'out_shape': (6, 139, 16, 44),
        'channels': 139, 'ndim': 4, 'channel_dim': 1,
        'in_bin': 'images.bin', 'out_bin': 'depth_and_features.bin',
        'in_name': 'images', 'out_name': 'depth_and_features'},
    'bev': {
        'in': 'stage2_in', 'out': 'stage2_out',
        'model': 'bevencoder.axmodel',
        'in_shape': (80, 128, 128), 'out_shape': (256, 128, 128),
        'channels': 256, 'ndim': 3, 'channel_dim': 0,
        'in_bin': 'bev.bin', 'out_bin': 'bev_features.bin',
        'in_name': 'bev', 'out_name': 'bev_features'},
}
AXENGINE_PROVIDERS = ('AxEngineExecutionProvider', 'AXCLRTExecutionProvider')
# Which cache directory ``--mode verify`` compares for each --stage value.
VERIFY_STAGES = {'image': 'stage1_out', 'bev': 'stage2_out',
                 'pool': 'stage2_in'}
# ImageNet statistics used by the training dataloader; only needed when the
# compiled model wants raw 0-255 RGB (``--image-preprocess rgb-uint8``).
IMAGE_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
IMAGE_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


def _dtype_text(info) -> str:
    raw = getattr(info, 'dtype', None) or getattr(info, 'type', '')
    return str(raw)


def normalize_dtype(raw) -> str:
    """Map pyaxengine/ORT dtype spellings onto a plain token."""
    text = str(raw).lower()
    for token in ('bfloat16', 'float32', 'float16', 'uint8', 'uint16',
                  'int8', 'int16', 'int32'):
        if token in text:
            return token
    return 'float32'


def _shape_matches(shape, target) -> bool:
    if len(shape) != len(target):
        return False
    for got, want in zip(shape, target):
        if want is None or isinstance(want, str) or int(want) < 0:
            continue
        if int(got) != int(want):
            return False
    return True


def _static_dim(value):
    if value is None or isinstance(value, str):
        return None
    try:
        value = int(value)
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def fit_layout(array: np.ndarray, target_shape, name: str) -> np.ndarray:
    """Reshape/transpose cached NCHW data onto the compiled model shape."""
    data = np.ascontiguousarray(array)
    target = tuple(_static_dim(dim) for dim in target_shape)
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
    known = [dim for dim in target if dim is not None]
    if known and data.size == int(np.prod(known)):
        return data.reshape(tuple(dim if dim is not None else data.shape[axis]
                                  for axis, dim in enumerate(target)))
    raise RuntimeError(
        f'Cannot map {name} {array.shape} onto the compiled shape {target}.'
        ' Check the pulsar2 input_shapes / tensor_layout of that model.')

def cast_input(array: np.ndarray, dtype: str, name: str, scale=None,
               zero_point: float = 0.0) -> np.ndarray:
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
            if np.allclose(array, np.rint(array)) and dtype in ('uint8',
                                                                'int8'):
                return np.ascontiguousarray(np.rint(array), dtype=dtype)
            raise RuntimeError(
                f'{name}: the compiled model expects {dtype} input but no '
                'quantization parameters were given; pass '
                '--input-quant-scale (and --input-quant-zero-point) or '
                '--image-preprocess rgb-uint8')
        quantized = np.rint(array / float(scale) + float(zero_point))
        limits = np.iinfo(dtype)
        return np.clip(quantized, limits.min, limits.max).astype(dtype)
    raise RuntimeError(f'{name}: unsupported model input dtype {dtype!r}')


def canonical_output(array: np.ndarray, channels: int, ndim: int, name: str,
                     channel_dim: int = 1) -> np.ndarray:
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
            f'{name}: no axis of size {channels} in output shape {data.shape}'
            '; pass --image-out-channels / --bev-out-channels for this model')
    axis = matches[0] if len(matches) == 1 else min(
        matches, key=lambda item: abs(item - channel_dim))
    if axis != channel_dim:
        data = np.moveaxis(data, axis, channel_dim)
    return np.ascontiguousarray(data)


def open_session(path, provider=None, device_id: int = 0):
    """Create a pyaxengine session and return it with its io descriptions."""
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f'axmodel not found: {path}')
    try:
        import axengine
    except ImportError:
        raise SystemExit(
            'pyaxengine (import axengine) is required to execute .axmodel '
            'files; install the Axera runtime wheel for the board python, or '
            'use --mode dump-bin together with the stock ax_run_model binary')
    name = provider or 'AxEngineExecutionProvider'
    if name not in AXENGINE_PROVIDERS:
        raise SystemExit(
            f'{name!r} is not an axengine provider; use one of '
            f'{list(AXENGINE_PROVIDERS)}')
    providers = ([(name, {'device_id': int(device_id)})]
                 if name == 'AXCLRTExecutionProvider' else [name])
    session = axengine.InferenceSession(str(path), providers=providers)
    return session, list(session.get_inputs()), list(session.get_outputs())


def describe(session_path, inputs, outputs) -> str:
    def render(item):
        return (f'{item.name} shape={list(item.shape)} '
                f'dtype={normalize_dtype(_dtype_text(item))}')

    lines = [f'[axengine] {Path(session_path).name}']
    lines += [f'  in  {render(item)}' for item in inputs]
    lines += [f'  out {render(item)}' for item in outputs]
    return '\n'.join(lines)


def adapt_input(array, info, args, name: str) -> np.ndarray:
    """Adapt one cached tensor to the compiled model dtype/layout."""
    dtype = normalize_dtype(_dtype_text(info))
    data = np.asarray(array, dtype=np.float32)
    # ``--image-preprocess rgb-uint8`` only ever applies to the 3-channel
    # camera batch: the bev feature map is never an RGB image.
    raw_uint8 = args.image_preprocess == 'rgb-uint8' and data.shape[0] == 3
    if raw_uint8:
        # Undo the dataset normalization: RGB in 0-255, still CHW.
        rgb = data * IMAGE_STD[:, None, None] + IMAGE_MEAN[:, None, None]
        data = np.clip(np.rint(rgb), 0.0, 255.0).astype(np.float32)
    fitted = fit_layout(data, tuple(info.shape), name)
    if raw_uint8 and dtype in ('uint8', 'int8'):
        return fitted.astype(dtype)
    return cast_input(fitted, dtype, name, args.input_quant_scale,
                      args.input_quant_zero_point)


def parse_sample_shard(text):
    """Parse ``3/8`` into ``(3, 8)``: index modulo, to split boards."""
    if not text:
        return 0, 1
    match = re.fullmatch(r'\s*(\d+)\s*/\s*(\d+)\s*', str(text))
    if match is None:
        raise SystemExit(f'--sample-shard must look like 3/8, got {text!r}')
    index, count = int(match.group(1)), int(match.group(2))
    if count < 1 or index >= count:
        raise SystemExit(f'--sample-shard {index}/{count} is out of range')
    return index, count


def cached_indices(directory: Path, args):
    """Return the sorted sample indices to process in one cache stage."""
    if not directory.is_dir():
        raise SystemExit(
            f'{directory} does not exist; pack that stage from the training '
            'box first (see projects/bevdet_mmengine/BOARD_EVAL.md)')
    found = sorted(int(path.stem) for path in directory.glob('*.npy')
                   if path.stem.isdigit())
    if not found:
        raise SystemExit(f'{directory} holds no *.npy tensors')
    shard, shards = parse_sample_shard(args.sample_shard)
    selected = [index for index in found if index % shards == shard]
    if args.max_samples is not None:
        selected = selected[:args.max_samples]
    if not selected:
        raise SystemExit(
            f'shard {shard}/{shards} owns none of the {len(found)} samples in '
            f'{directory}')
    return selected



# ---------------------------------------------------------------------------
# LSS voxel pooling, numpy port of TorchLSSViewTransformer.get_geometry +
# voxel_pool (projects/bevdet_mmengine/model.py).  Reproducing it here is what
# keeps stage1_out on the board: the only extra inputs are the per-frame
# calibration written by ``--mode export-calib`` on the training box.
# ---------------------------------------------------------------------------
POOL_DEFAULTS = {
    'num_cameras': 6,
    'input_size': [256, 704],
    'downsample': 16,
    'out_channels': 80,
    'grid_config': {
        'x': [-51.2, 51.2, 0.8],
        'y': [-51.2, 51.2, 0.8],
        'z': [-5.0, 3.0, 8.0],
        'depth': [1.0, 60.0, 1.0]},
}
# Per-frame calibration tensors exported by the training box.
CALIB_KEYS = ('rots', 'trans', 'intrinsics', 'post_rots', 'post_trans', 'bda')


def load_pool_layout(calib_dir: Path) -> dict:
    """Read ``calib/layout.json``, falling back to the BEVDet-R50 defaults."""
    layout = json.loads(json.dumps(POOL_DEFAULTS))
    path = Path(calib_dir) / 'layout.json'
    if path.is_file():
        layout.update(json.loads(path.read_text(encoding='utf-8')))
    else:
        print(f'  {path} is missing; assuming the BEVDet-R50 grid')
    return layout


def pool_frustum(layout: dict) -> np.ndarray:
    """Return the ``[D, fH, fW, 3]`` pixel rays ``(x_pix, y_pix, depth)``."""
    height, width = (int(v) for v in layout['input_size'])
    stride = int(layout['downsample'])
    feat_h, feat_w = height // stride, width // stride
    depth = np.arange(*layout['grid_config']['depth'], dtype=np.float32)
    rays = np.empty((depth.size, feat_h, feat_w, 3), dtype=np.float32)
    rays[..., 0] = np.linspace(0.0, width - 1, feat_w, dtype=np.float32)
    rays[..., 1] = np.linspace(0.0, height - 1, feat_h,
                               dtype=np.float32)[:, None]
    rays[..., 2] = depth[:, None, None]
    return rays


def pool_geometry(calib: dict, frustum: np.ndarray) -> np.ndarray:
    """Lift the frustum into the BEV frame: ``[Ncams, D, fH, fW, 3]``."""
    def inverse(matrices):
        return np.linalg.inv(
            np.asarray(matrices, dtype=np.float64)).astype(np.float32)

    points = frustum[None] - np.asarray(
        calib['post_trans'], dtype=np.float32)[:, None, None, None, :]
    points = np.einsum('cij,cabkj->cabki', inverse(calib['post_rots']), points)
    xy = points[..., :2] * points[..., 2:3]
    points = np.concatenate((xy, points[..., 2:3]), axis=-1)
    cam_to_ego = (np.asarray(calib['rots'], dtype=np.float32) @
                  inverse(calib['intrinsics']))
    points = np.einsum('cij,cabkj->cabki', cam_to_ego, points)
    points = points + np.asarray(
        calib['trans'], dtype=np.float32)[:, None, None, None, :]
    bda = np.asarray(calib.get('bda', np.eye(3, dtype=np.float32)),
                     dtype=np.float32)
    return np.einsum('ij,cabkj->cabki', bda, points)


def voxel_pool(geometry: np.ndarray, depth: np.ndarray,
               features: np.ndarray, layout: dict) -> np.ndarray:
    """Splat ``depth * features`` into the BEV grid -> ``[Sz*C, Sy, Sx]``.

    The scatter-add is done per camera with a stable argsort plus
    ``np.add.reduceat``, which keeps the accumulation order of the reference
    ``index_add_`` implementation while staying inside one small temporary.
    """
    grid = layout['grid_config']
    lower = np.array([grid['x'][0], grid['y'][0], grid['z'][0]],
                     dtype=np.float32)
    interval = np.array([grid['x'][2], grid['y'][2], grid['z'][2]],
                        dtype=np.float32)
    size_x = int(round((grid['x'][1] - grid['x'][0]) / grid['x'][2]))
    size_y = int(round((grid['y'][1] - grid['y'][0]) / grid['y'][2]))
    size_z = int(round((grid['z'][1] - grid['z'][0]) / grid['z'][2]))
    channels = int(features.shape[1])
    pooled = np.zeros((size_z * size_y * size_x, channels), dtype=np.float32)
    for camera in range(depth.shape[0]):
        # torch's ``.long()`` truncates towards zero; float -> int in numpy
        # does the same, so voxels never shift by one.
        coords = ((geometry[camera] - lower) / interval).astype(np.int64)
        coords = coords.reshape(-1, 3)
        keep = ((coords[:, 0] >= 0) & (coords[:, 0] < size_x) &
                (coords[:, 1] >= 0) & (coords[:, 1] < size_y) &
                (coords[:, 2] >= 0) & (coords[:, 2] < size_z))
        if not keep.any():
            continue
        linear = (coords[keep, 2] * (size_y * size_x) +
                  coords[keep, 1] * size_x + coords[keep, 0])
        value = (depth[camera][..., None] *
                 features[camera].transpose(1, 2, 0)[None])
        value = value.reshape(-1, channels)[keep]
        order = np.argsort(linear, kind='stable')
        ordered = linear[order]
        starts = np.flatnonzero(
            np.concatenate(([True], ordered[1:] != ordered[:-1])))
        pooled[ordered[starts]] += np.add.reduceat(value[order], starts,
                                                   axis=0)
    pooled = pooled.reshape(size_z, size_y, size_x, channels)
    pooled = pooled.transpose(0, 3, 1, 2).reshape(size_z * channels,
                                                  size_y, size_x)
    return np.ascontiguousarray(pooled)


# ---------------------------------------------------------------------------
# End-to-end nuScenes mode: read the JPEGs off a mounted dataset and run
# image-encoder -> numpy pooling -> bev-encoder in one pass, so neither
# stage1_in (12.98 MB/frame) nor stage1_out ever has to be written to disk.
# ---------------------------------------------------------------------------
# Fixed validation branch of projects/bevdet_mmengine/dataset.py
# (``_image_augmentation(..., is_train=False)`` with the repro config:
# resize_test=0.0, crop_h=(0.0, 0.0), no flip, no rotation):
#   resize   = 704 / 1600 + 0.0 = 0.44
#   resized  = 704 x 396 -> crop((0, 140, 704, 396)) -> 704 x 256
VAL_PREPROCESS = {'resize_test': 0.0, 'crop_h': (0.0, 0.0)}
# Camera order of ``data_config['cams']`` in the repro config; the 6-channel
# stage1_in/stage1_out tensors follow this order, so the JPEGs must too.
NUSCENES_CAMS = ('CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT',
                 'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT')


def _rotation_matrix(rotation, translation) -> np.ndarray:
    """numpy port of ``dataset._transform_matrix`` (quaternion -> 4x4).

    Everything stays float32 to reproduce the torch version bit for bit: a
    float64 detour shifts ``trans`` by ~1e-4 m, which is enough to flip a few
    frustum points across a voxel border in the pooling step.
    """
    quaternion = np.asarray(rotation, dtype=np.float32)
    quaternion = quaternion / np.float32(
        max(float(np.linalg.norm(quaternion)), 1e-12))
    w, x, y, z = quaternion
    matrix = np.eye(4, dtype=np.float32)
    matrix[:3, :3] = np.array((
        (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
        (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
        (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y))),
        dtype=np.float32)
    matrix[:3, 3] = np.asarray(translation, dtype=np.float32)
    return matrix


def sensor_to_key_ego(info: dict, camera_name: str,
                      key_camera: str = 'CAM_FRONT') -> np.ndarray:
    """Match ``dataset._sensor_to_key_ego``: camera -> key-ego (BEV) frame."""
    camera = info['cams'][camera_name]
    ego = info['cams'][key_camera]
    sensor_to_sweep = _rotation_matrix(
        camera['sensor2ego_rotation'], camera['sensor2ego_translation'])
    sweep_to_global = _rotation_matrix(
        camera['ego2global_rotation'], camera['ego2global_translation'])
    key_to_global = _rotation_matrix(
        ego['ego2global_rotation'], ego['ego2global_translation'])
    return np.linalg.inv(key_to_global) @ sweep_to_global @ sensor_to_sweep


def resolve_nuscenes_image(root: Path, raw_path: str) -> Path:
    """Same candidate order as ``dataset._resolve_image``."""
    path = Path(raw_path)
    candidates = [path, Path(root) / path.name]
    parts = path.parts
    if 'samples' in parts:
        candidates.append(Path(root) / Path(*parts[parts.index('samples'):]))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise SystemExit(
        f'cannot resolve {raw_path!r} under {root}; --nuscenes-root must '
        'point at .../nuScenes/trainval (the directory holding samples/)')


def load_val_image(path: Path, layout: dict):
    """Reproduce the val resize/crop + BGR normalize of the training loader."""
    try:
        from PIL import Image      # only this mode needs Pillow on the board
    except ImportError as error:
        raise SystemExit(
            '--mode run-nuscenes decodes the nuScenes JPEGs on the board and '
            'therefore needs Pillow (pip3 install pillow). Without it, pack '
            'stage1_in on the training box and use --mode image-encoder '
            'instead (see projects/bevdet_mmengine/BOARD_EVAL.md)') from error
    resample = getattr(Image, 'Resampling', Image).BILINEAR
    target_h, target_w = (int(v) for v in layout['input_size'])
    with Image.open(path) as handle:
        width, height = handle.size
        image = handle.convert('RGB')
    resize = target_w / float(width) + layout['resize_test']
    resized_w, resized_h = int(width * resize), int(height * resize)
    crop_h = int((1 - sum(layout['crop_h']) / 2.0) * resized_h) - target_h
    crop_w = max(0, resized_w - target_w) // 2
    image = image.resize((resized_w, resized_h), resample)
    image = image.crop((crop_w, crop_h, crop_w + target_w, crop_h + target_h))
    if image.size != (target_w, target_h):
        raise SystemExit(
            f'{path}: val crop produced {image.size}, expected '
            f'{(target_w, target_h)}; check layout input_size')
    array = np.asarray(image, dtype=np.float32)[..., ::-1]   # RGB -> BGR
    tensor = (array - IMAGE_MEAN) / IMAGE_STD
    return np.ascontiguousarray(tensor.transpose(2, 0, 1)), resize, crop_w, crop_h


def nuscenes_sample(info: dict, layout: dict, root: Path):
    """Return ``([Ncams,3,H,W] float32 images, calib dict)`` for one frame."""
    images, rots, trans, intrinsics = [], [], [], []
    post_rots, post_trans = [], []
    # ``calib/layout.json`` carries the camera order pulsar2 compiled with;
    # fall back to the repro config order when it is absent.
    camera_names = layout.get('camera_names') or NUSCENES_CAMS
    for camera_name in camera_names:
        camera = info['cams'][camera_name]
        path = resolve_nuscenes_image(root, camera['data_path'])
        image, resize, crop_w, crop_h = load_val_image(path, layout)
        images.append(image)
        sensor_to_ego = sensor_to_key_ego(info, camera_name)
        rots.append(sensor_to_ego[:3, :3])
        trans.append(sensor_to_ego[:3, 3])
        intrinsics.append(np.asarray(camera['cam_intrinsic'], dtype=np.float32))
        post_rot = np.eye(3, dtype=np.float32)
        post_rot[0, 0] = resize
        post_rot[1, 1] = resize
        post_rots.append(post_rot)
        post_trans.append(np.array([-crop_w, -crop_h, 0.0], dtype=np.float32))
    calib = {
        'rots': np.stack(rots), 'trans': np.stack(trans),
        'intrinsics': np.stack(intrinsics),
        'post_rots': np.stack(post_rots), 'post_trans': np.stack(post_trans),
        'bda': np.eye(3, dtype=np.float32)}
    return np.stack(images), calib


def model_path(args, kind: str) -> Path:
    """Resolve the compiled model of one stage (``--axmodel-dir`` + name)."""
    name = args.image_model if kind == 'image' else args.bev_model
    return Path(args.axmodel_dir) / name


def mode_prepare_bev(args) -> None:
    """Run the calibrated LSS voxel pooling on the board with numpy only."""
    cache = Path(args.cache_dir)
    source = cache / STAGE_SPEC['image']['out']
    target = cache / STAGE_SPEC['bev']['in']
    target.mkdir(parents=True, exist_ok=True)
    calib_dir = Path(args.calib_dir) if args.calib_dir else cache / 'calib'
    indices = cached_indices(source, args)
    layout = load_pool_layout(calib_dir)
    frustum = pool_frustum(layout)
    channels = int(layout['out_channels'])
    grid = layout['grid_config']
    size_x = int(round((grid['x'][1] - grid['x'][0]) / grid['x'][2]))
    size_y = int(round((grid['y'][1] - grid['y'][0]) / grid['y'][2]))
    print(f'  calib: {calib_dir}')
    print(f'  layout: {layout["num_cameras"]} cameras, '
          f'{layout["input_size"][0]}x{layout["input_size"][1]} input, '
          f'{frustum.shape[0]} depth bins, {channels} channels, '
          f'grid {size_x}x{size_y} @ {grid["x"][2]} m')
    started = time.perf_counter()
    for done, index in enumerate(indices, 1):
        calib_path = calib_dir / f'{index:05d}.npz'
        if not calib_path.is_file():
            raise SystemExit(
                f'{calib_path} is missing; run --mode export-calib on the '
                'training box and repack the bundle')
        stamp = time.perf_counter()
        with np.load(calib_path) as payload:
            calib = {key: payload[key] for key in payload.files}
        raw = np.load(source / f'{index:05d}.npy').astype(np.float32)
        while raw.ndim > 4 and raw.shape[0] == 1:
            raw = raw[0]
        depth_bins = int(raw.shape[1]) - channels
        if depth_bins <= 0:
            raise SystemExit(
                f'{source / f"{index:05d}.npy"} has {raw.shape[1]} channels, '
                f'fewer than the {channels} layout features; check '
                'calib/layout.json out_channels')
        logits = raw[:, :depth_bins]
        shifted = logits - logits.max(axis=1, keepdims=True)
        exps = np.exp(shifted)
        depth = exps / exps.sum(axis=1, keepdims=True)
        geometry = pool_geometry(calib, frustum)
        bev = voxel_pool(geometry, depth, raw[:, depth_bins:], layout)
        np.save(target / f'{index:05d}.npy', bev)
        print(f'  pooled {index:05d} in '
              f'{1000.0 * (time.perf_counter() - stamp):.1f} ms '
              f'({done}/{len(indices)})', flush=True)
    elapsed = time.perf_counter() - started
    print(f'prepare-bev (numpy): {len(indices)} samples in {elapsed:.1f} s '
          f'({1000.0 * elapsed / len(indices):.1f} ms/sample) -> {target}')


def mode_run_nuscenes(args) -> None:
    """JPEG -> image encoder -> numpy pooling -> bev encoder, in one pass.

    Nothing but ``stage2_out`` is written, so the board never needs the 78 GB
    ``stage1_in`` bundle: it reads the nuScenes JPEGs straight from the NFS
    mount and keeps every intermediate tensor in memory.
    """
    if not args.ann_file or not args.nuscenes_root:
        raise SystemExit(
            '--mode run-nuscenes needs --ann-file (the val info pkl) and '
            '--nuscenes-root (the trainval directory holding samples/)')
    import pickle
    started = time.perf_counter()
    with open(args.ann_file, 'rb') as stream:
        infos = pickle.load(stream)['infos']
    print(f'  ann: {args.ann_file} ({len(infos)} frames, '
          f'{time.perf_counter() - started:.1f} s to load)')
    cache = Path(args.cache_dir)
    target = cache / STAGE_SPEC['bev']['out']
    target.mkdir(parents=True, exist_ok=True)
    calib_dir = Path(args.calib_dir) if args.calib_dir else cache / 'calib'
    layout = load_pool_layout(calib_dir)
    for key, value in VAL_PREPROCESS.items():
        layout.setdefault(key, value)
    print(f'  preprocess: {layout["input_size"][1]}x{layout["input_size"][0]} '
          f'input, resize_test={layout["resize_test"]}, '
          f'crop_h={tuple(layout["crop_h"])}')
    shard, shards = parse_sample_shard(args.sample_shard)
    indices = [index for index in range(len(infos)) if index % shards == shard]
    if args.max_samples is not None:
        indices = indices[:args.max_samples]
    pending = [index for index in indices
               if not (target / f'{index:05d}.npy').is_file()]
    if not pending:
        print(f'  all {len(indices)} shard samples already exist in {target}')
        return
    print(f'  {len(pending)} pending of {len(indices)} shard samples '
          f'(resuming) -> {target}')

    image_path = model_path(args, 'image')
    bev_path = model_path(args, 'bev')
    image_session, image_inputs, image_outputs = open_session(
        image_path, args.provider, args.device_id)
    print(describe(image_path, image_inputs, image_outputs))
    bev_session, bev_inputs, bev_outputs = open_session(
        bev_path, args.provider, args.device_id)
    print(describe(bev_path, bev_inputs, bev_outputs))
    if not image_outputs or not bev_outputs:
        raise SystemExit('both compiled models must expose one output tensor')

    frustum = pool_frustum(layout)
    channels = int(layout['out_channels'])
    root = Path(args.nuscenes_root)
    stored_calib = [index for index in pending
                    if (calib_dir / f'{index:05d}.npz').is_file()]
    print(f'  calibration: {len(stored_calib)}/{len(pending)} frames read from '
          f'{calib_dir}, the rest recomputed from the info pkl '
          '(recomputed trans differs from torch by ~1e-4 m)')
    started = time.perf_counter()
    for done, index in enumerate(pending, start=1):
        stamp = time.perf_counter()
        images, calib = nuscenes_sample(infos[index], layout, root)
        stored = calib_dir / f'{index:05d}.npz'
        if stored.is_file():
            # Same tensors the training box used for its own stage2_in: keeps
            # the pooling bit-identical apart from float32 summation order.
            with np.load(stored) as handle:
                calib = {key: np.asarray(handle[key]) for key in CALIB_KEYS}
        feed = adapt_input(images, image_inputs[0], args,
                           STAGE_SPEC['image']['in_name'])
        raw = canonical_output(
            np.asarray(image_session.run(
                [image_outputs[0].name],
                {image_inputs[0].name: feed})[0]),
            args.image_out_channels, STAGE_SPEC['image']['ndim'],
            image_outputs[0].name,
            channel_dim=STAGE_SPEC['image']['channel_dim'])
        depth_bins = int(raw.shape[1]) - channels
        if depth_bins <= 0:
            raise SystemExit(
                f'image encoder produced {raw.shape[1]} channels, fewer than '
                f'the {channels} pooling features; check calib/layout.json '
                'out_channels')
        logits = raw[:, :depth_bins]
        shifted = logits - logits.max(axis=1, keepdims=True)
        exps = np.exp(shifted)
        depth = exps / exps.sum(axis=1, keepdims=True)
        bev = voxel_pool(pool_geometry(calib, frustum), depth,
                         raw[:, depth_bins:], layout)
        bev_feed = adapt_input(bev, bev_inputs[0], args,
                               STAGE_SPEC['bev']['in_name'])
        features = canonical_output(
            np.asarray(bev_session.run(
                [bev_outputs[0].name],
                {bev_inputs[0].name: bev_feed})[0]),
            args.bev_out_channels, STAGE_SPEC['bev']['ndim'],
            bev_outputs[0].name,
            channel_dim=STAGE_SPEC['bev']['channel_dim'])
        out_path = target / f'{index:05d}.npy'
        # Write through a temp file and rename: an interrupted NFS write must
        # never leave a truncated .npy that the resume logic would trust.
        temp_path = target / f'{index:05d}.tmp'
        with open(temp_path, 'wb') as handle:
            np.save(handle, np.ascontiguousarray(features))
        temp_path.replace(out_path)
        if done % 10 == 0 or done == len(pending):
            elapsed = time.perf_counter() - started
            print(f'  {done}/{len(pending)} frame {index:05d} in '
                  f'{1000.0 * (time.perf_counter() - stamp):.0f} ms '
                  f'({1000.0 * elapsed / done:.1f} ms/frame average)',
                  flush=True)
    elapsed = time.perf_counter() - started
    print(f'run-nuscenes: {len(pending)} frames in {elapsed:.1f} s '
          f'({1000.0 * elapsed / len(pending):.1f} ms/frame) -> {target}')


def run_all(args) -> None:
    """image-encoder -> prepare-bev -> bev-encoder, entirely on the board."""
    run_encoder(args, 'image')
    mode_prepare_bev(args)
    run_encoder(args, 'bev')






def run_encoder(args, kind: str) -> None:
    """Execute one compiled encoder on the board, one sample at a time."""
    spec = STAGE_SPEC[kind]
    cache = Path(args.cache_dir)
    source = cache / spec['in']
    target = cache / spec['out']
    target.mkdir(parents=True, exist_ok=True)
    indices = cached_indices(source, args)
    session_path = model_path(args, kind)
    session, inputs, outputs = open_session(
        session_path, args.provider, args.device_id)
    print(describe(session_path, inputs, outputs))
    if len(inputs) != 1 or not outputs:
        raise SystemExit(
            f'{session_path.name}: expected one input and at least one '
            f'output, got {len(inputs)}/{len(outputs)}')
    in_info, out_info = inputs[0], outputs[0]
    channels = (args.image_out_channels if kind == 'image'
                else args.bev_out_channels)
    shard, shards = parse_sample_shard(args.sample_shard)
    if shards > 1:
        print(f'  shard {shard}/{shards}: {len(indices)} samples')
    started = time.perf_counter()
    for done, index in enumerate(indices, start=1):
        cached = source / f'{index:05d}.npy'
        feed = adapt_input(np.load(cached), in_info, args, spec['in_name'])
        result = session.run([out_info.name], {in_info.name: feed})
        array = canonical_output(np.asarray(result[0]), channels,
                                 spec['ndim'], out_info.name,
                                 channel_dim=spec['channel_dim'])
        np.save(target / f'{index:05d}.npy', np.ascontiguousarray(array))
        if done % 10 == 0 or done == len(indices):
            elapsed = time.perf_counter() - started
            print(f'  encoded {done}/{len(indices)} '
                  f'({1000.0 * elapsed / done:.1f} ms/sample)', flush=True)
    elapsed = time.perf_counter() - started
    print(f'{kind}-encoder (axengine): {len(indices)} samples in '
          f'{elapsed:.1f} s ({1000.0 * elapsed / len(indices):.1f} ms/sample)'
          f' -> {target}')


def dump_bins(args, kind: str) -> None:
    """Write ``ax_run_model`` compatible headerless bins for one stage."""
    spec = STAGE_SPEC[kind]
    source = Path(args.cache_dir) / spec['in']
    indices = cached_indices(source, args)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for index in indices:
        entry = f'{index:05d}'
        sample_dir = out_dir / entry
        sample_dir.mkdir(parents=True, exist_ok=True)
        # pulsar2/ax_run_model io files are headerless fp32 NCHW buffers.
        np.ascontiguousarray(
            np.load(source / f'{index:05d}.npy'), dtype=np.float32
        ).tofile(sample_dir / spec['in_bin'])
        entries.append(entry)
    (out_dir / 'list.txt').write_text('\n'.join(entries) + '\n',
                                      encoding='utf-8')
    print(f'wrote {len(entries)} samples to {out_dir} '
          f'({spec["in_bin"]}, fp32 NCHW) + list.txt')
    print('board verification:')
    print(f'  ax_run_model -m {model_path(args, kind)} -i {out_dir} '
          f'-o out_{kind} -l {out_dir / "list.txt"} --verify')


def compare_arrays(reference, candidate):
    """Return (cosine, max|diff|, mean|diff|, exact-match ratio)."""
    first = np.asarray(reference, dtype=np.float64).ravel()
    second = np.asarray(candidate, dtype=np.float64).ravel()
    if first.shape != second.shape:
        raise RuntimeError(
            f'shape mismatch: reference {first.shape} vs board {second.shape}')
    cosine = float(first @ second) / (
        float(np.linalg.norm(first)) * float(np.linalg.norm(second)) + 1e-12)
    diff = np.abs(first - second)
    return cosine, float(diff.max()), float(diff.mean()), float(
        np.mean(first == second))


def mode_verify(args) -> int:
    """Compare the board outputs against the training-box reference tensors."""
    directory = VERIFY_STAGES[args.stage]
    got_dir = Path(args.cache_dir) / directory
    ref_dir = Path(args.reference_dir) / directory
    got = {int(path.stem) for path in got_dir.glob('*.npy')
           if path.stem.isdigit()} if got_dir.is_dir() else set()
    ref = {int(path.stem) for path in ref_dir.glob('*.npy')
           if path.stem.isdigit()} if ref_dir.is_dir() else set()
    if not got:
        raise SystemExit(f'{got_dir} holds no board output tensors')
    if not ref:
        raise SystemExit(
            f'{ref_dir} holds no reference tensors; point --reference-dir at '
            'the training-box cache (or rerun it with --include-reference '
            'while packing)')
    common = sorted(got & ref)
    missing = sorted(ref - got)
    extra = sorted(got - ref)
    if not common:
        raise SystemExit('no overlapping sample indices to compare')
    print(f'{directory}: {len(common)} samples '
          f'(board {len(got)}, reference {len(ref)})')
    if missing:
        print(f'  not produced on the board: {missing}')
    if extra:
        print(f'  not in the reference: {extra}')
    print(f'{"index":>6} {"cosine":>12} {"max|diff|":>12} '
          f'{"mean|diff|":>12} {"exact":>8}')
    worst_cos, worst_diff, worst_index = None, 0.0, common[0]
    failures = []
    for index in common:
        cosine, max_diff, mean_diff, exact = compare_arrays(
            np.load(ref_dir / f'{index:05d}.npy'),
            np.load(got_dir / f'{index:05d}.npy'))
        print(f'{index:>6} {cosine:>12.7f} {max_diff:>12.3e} '
              f'{mean_diff:>12.3e} {100.0 * exact:>7.2f}%')
        if worst_cos is None or cosine < worst_cos:
            worst_cos, worst_diff, worst_index = cosine, max_diff, index
        if cosine < args.min_cos or (
                args.atol is not None and max_diff > args.atol):
            failures.append(index)
    print(f'worst cosine {worst_cos:.7f} at sample {worst_index:05d} '
          f'(max|diff| {worst_diff:.3e})')
    if failures:
        print(f'FAIL: {len(failures)}/{len(common)} samples below '
              f'--min-cos {args.min_cos}'
              + ('' if args.atol is None else f' / --atol {args.atol}')
              + f': {failures}')
        return 1
    print(f'PASS: all {len(common)} samples cosine >= {args.min_cos}'
          + ('' if args.atol is None else f' and max|diff| <= {args.atol}'))
    return 0


def mode_inspect(args) -> None:
    """Print what a cache directory holds, stage by stage."""
    cache = Path(args.cache_dir)
    if not cache.is_dir():
        raise SystemExit(f'{cache} does not exist')
    print(f'{"stage":>10} {"files":>6} {"shape":>20} {"dtype":>8} '
          f'{"per file":>10} {"total":>10}')
    grand = 0
    for stage in CACHE_STAGES:
        directory = cache / stage
        files = sorted(directory.glob('*.npy')) if directory.is_dir() else []
        if not files:
            print(f'{stage:>10} {0:>6} {"-":>20} {"-":>8} {"-":>10} {"-":>10}')
            continue
        sample = np.load(files[0], mmap_mode='r')
        total = sum(path.stat().st_size for path in files)
        grand += total
        print(f'{stage:>10} {len(files):>6} {str(sample.shape):>20} '
              f'{str(sample.dtype):>8} {total / len(files) / 1e6:>9.2f}M '
              f'{total / 1e6:>9.1f}M')
    print(f'{"":>10} {"":>6} {"":>20} {"":>8} {"sum":>10} '
          f'{grand / 1e6:>9.1f}M')
    meta = cache / 'cache_meta.json'
    if meta.is_file():
        payload = json.loads(meta.read_text(encoding='utf-8'))
        tokens = payload.pop('tokens', None)
        print(f'cache_meta.json: {payload}')
        if tokens:
            print(f'  first tokens: {tokens[:3]} ... ({len(tokens)} total)')
    else:
        print('cache_meta.json: missing (order/token check unavailable)')
    calib_dir = Path(args.calib_dir) if args.calib_dir else cache / 'calib'
    calib_files = sorted(calib_dir.glob('*.npz')) if calib_dir.is_dir() else []
    if calib_files:
        kb = sum(path.stat().st_size for path in calib_files) / 1024.0
        print(f'calib: {len(calib_files)} frames, {kb:.0f} KB (necessary and '
              'sufficient for --mode prepare-bev)')
    else:
        print(f'calib: missing ({calib_dir}); the pooling then has to run on '
              'the training box')


def _collect(directory: Path, max_samples, label: str, shard=(0, 1)):
    files = sorted(directory.glob('*.npy')) if directory.is_dir() else []
    if not files:
        print(f'  skip {label}: {directory} is empty')
        return []
    files.sort(key=lambda path: int(path.stem) if path.stem.isdigit() else 0)
    index, count = shard
    if count > 1:
        # ``--sample-shard`` keeps the original file names, so the shards can
        # be merged back into one cache directory after the board run.
        files = [path for path in files
                 if not path.stem.isdigit() or int(path.stem) % count == index]
    if max_samples is not None:
        files = files[:max_samples]
    print(f'  {label}: {len(files)} tensors, '
          f'{sum(path.stat().st_size for path in files) / 1e6:.1f} MB')
    return files


def mode_pack(args) -> None:
    """Bundle everything the board needs into one tar.gz (training box)."""
    cache = Path(args.cache_dir)
    root = args.root_name
    shard, shards = parse_sample_shard(args.sample_shard)
    shard_spec = (shard, shards)
    if shards > 1:
        print(f'  shard {shard}/{shards}: pack every {shards}th sample only '
              '(the board writes the original indices back)')
    members = []

    for kind in ('image', 'bev'):
        path = model_path(args, kind)
        if not path.is_file():
            raise SystemExit(f'axmodel not found: {path}')
        members.append((path, f'{root}/axmodels/{path.name}'))
        print(f'  {kind} model: {path} ({path.stat().st_size / 1e6:.1f} MB)')
    stages = ['stage1_in']
    if args.include_stage2_in:
        stages.append('stage2_in')
    packed_inputs = 0
    for stage in stages:
        files = _collect(cache / stage, args.max_samples, stage, shard_spec)
        packed_inputs += len(files)
        for path in files:
            members.append((path, f'{root}/cache/{stage}/{path.name}'))
    if not packed_inputs:
        raise SystemExit(
            f'no encoder inputs found under {cache}; run --mode prepare-image '
            '(--mode prepare-bev) on the training box before packing')
    if args.include_reference:
        # Keep the golden tensors outside cache/ so a board run cannot
        # overwrite them: verify reads them through --reference-dir.
        reference_stages = ['stage1_out', 'stage2_out']
        if args.include_stage2_in:
            # The stage2_in input doubles as the golden for the on-board
            # numpy pooling (``--mode verify --stage pool``).
            reference_stages.append('stage2_in')
        for stage in reference_stages:
            for path in _collect(cache / stage, args.max_samples,
                                 f'reference {stage}', shard_spec):
                members.append((path, f'{root}/reference/{stage}/{path.name}'))
    calib_dir = Path(args.calib_dir) if args.calib_dir else cache / 'calib'
    calib_files = sorted(calib_dir.glob('*.npz')) if calib_dir.is_dir() else []
    if shards > 1:
        calib_files = [path for path in calib_files
                       if not path.stem.isdigit()
                       or int(path.stem) % shards == shard]
    if args.max_samples is not None:
        calib_files = calib_files[:args.max_samples]
    if calib_files:
        for path in calib_files:
            members.append((path, f'{root}/cache/calib/{path.name}'))
        layout_path = calib_dir / 'layout.json'
        if layout_path.is_file():
            members.append((layout_path, f'{root}/cache/calib/layout.json'))
        kb = sum(path.stat().st_size for path in calib_files) / 1024.0
        print(f'  calib: {len(calib_files)} frames, {kb:.0f} KB '
              '(the board can pool by itself)')
    else:
        print(f'  {calib_dir} holds no calibration; run --mode export-calib '
              'on the training box to keep the pooling on the board')
    meta = cache / 'cache_meta.json'
    if meta.is_file():
        members.append((meta, f'{root}/cache/cache_meta.json'))
    else:
        print('  cache_meta.json is missing; the board loses the token order')
    script = Path(__file__).resolve()
    members.append((script, f'{root}/tools/{script.name}'))
    doc = ROOT / 'projects/bevdet_mmengine/BOARD_EVAL.md'
    if doc.is_file():
        members.append((doc, f'{root}/BOARD_EVAL.md'))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(output, 'w:gz',
                      compresslevel=args.compresslevel) as archive:
        for source, arcname in members:
            archive.add(str(source), arcname=arcname)
    print(f'wrote {output} ({output.stat().st_size / 1e6:.1f} MB, '
          f'{len(members)} files)')
    print('board commands after "tar xzf" + "cd ' + root + '":')
    print(f'  python3 tools/{script.name} --mode inspect --cache-dir cache')
    if args.include_reference:
        print(f'  python3 tools/{script.name} --mode verify --stage image '
              '--cache-dir cache --reference-dir reference')
        print(f'  python3 tools/{script.name} --mode verify --stage bev '
              '--cache-dir cache --reference-dir reference')
    print(f'  python3 tools/{script.name} --mode image-encoder '
          '--cache-dir cache --axmodel-dir axmodels')
    if calib_files:
        print(f'  python3 tools/{script.name} --mode prepare-bev '
              '--cache-dir cache')
    print(f'  python3 tools/{script.name} --mode bev-encoder '
          '--cache-dir cache --axmodel-dir axmodels')
    if calib_files and args.include_reference and args.include_stage2_in:
        print(f'  python3 tools/{script.name} --mode verify --stage pool '
              '--cache-dir cache --reference-dir reference')
    if calib_files:
        print('copy cache/stage2_out back to the training box and run '
              '--mode evaluate there; the pooling already happened here, so '
              'cache/stage1_out can be deleted')
    else:
        print('copy cache/stage1_out (and stage2_out) back to the training '
              'box, then run prepare-bev / evaluate there; use --mode verify '
              'first once a reference is available')


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--mode', choices=MODES, default='inspect',
                        help='stage to run on this machine')
    parser.add_argument('--cache-dir', default='cache',
                        help='stage1_in/stage1_out/stage2_in/stage2_out root '
                             '(same layout as tools/'
                             'eval_bevdet_mmengine_qat_axmodel.py)')
    parser.add_argument('--axmodel-dir', default='axmodels',
                        help='directory holding the compiled axmodels')
    parser.add_argument('--image-model',
                        default=STAGE_SPEC['image']['model'])
    parser.add_argument('--bev-model', default=STAGE_SPEC['bev']['model'])
    parser.add_argument('--output', default='board_eval.tar.gz',
                        help='tarball written by --mode pack')
    parser.add_argument('--compresslevel', type=int, default=9,
                        help='gzip level for --mode pack; the npy tensors are '
                             'fp32 and barely compress, so 1 is nearly as '
                             'small but several times faster')
    parser.add_argument('--root-name', default='board_eval',
                        help='top directory inside the tarball')
    parser.add_argument('--output-dir', default=None,
                        help='bin tree written by --mode dump-bin '
                             '(default: <cache-dir>/bins_<stage>)')
    parser.add_argument('--include-stage2-in', action='store_true',
                        help='also pack stage2_in, required to run '
                             '--mode bev-encoder on the board')
    parser.add_argument('--include-reference', action='store_true',
                        help='also pack stage1_out/stage2_out as the golden '
                             'reference for --mode verify')
    parser.add_argument('--reference-dir', default=None,
                        help='--mode verify: cache directory holding the '
                             'golden stage*_out tensors')
    parser.add_argument('--calib-dir', default=None,
                        help='per-frame LSS calibration root '
                             '(default: <cache-dir>/calib); needed by '
                             '--mode prepare-bev and --mode pack')
    parser.add_argument('--stage', choices=('image', 'bev', 'pool'),
                        default='image',
                        help='--mode verify / dump-bin: which stage; '
                             '"pool" compares the on-board numpy pooling '
                             'against the training-box stage2_in')
    parser.add_argument('--min-cos', type=float, default=0.999,
                        help='--mode verify: fail below this cosine')
    parser.add_argument('--atol', type=float, default=None,
                        help='--mode verify: optional max|diff| tolerance')
    parser.add_argument('--provider', default=None,
                        help='AxEngineExecutionProvider (default) or '
                             'AXCLRTExecutionProvider for an M.2 card')
    parser.add_argument('--device-id', type=int, default=0,
                        help='AXCL RT card index for AXCLRTExecutionProvider')
    parser.add_argument('--ann-file', default=None,
                        help='--mode run-nuscenes: val info pkl '
                             '(bevdetv2-nuscenes_infos_val.pkl)')
    parser.add_argument('--nuscenes-root', default=None,
                        help='--mode run-nuscenes: dataset root holding '
                             'samples/ (e.g. /data/nuscenes/trainval or the '
                             'NFS mount point)')
    parser.add_argument('--sample-shard', default=None,
                        help='only handle cached samples with index %% N == I '
                             '(e.g. 3/8), so several boards can split a sweep; '
                             'also slices --mode pack, so a full-val bundle '
                             'can be shipped in pieces')
    parser.add_argument('--max-samples', type=int, default=None,
                        help='limit how many samples are packed/executed')
    parser.add_argument('--image-preprocess', choices=('none', 'rgb-uint8'),
                        default='none',
                        help='none: feed the normalized float batch from the '
                             'cache; rgb-uint8: undo the normalization for a '
                             'model that normalizes inside pulsar2')
    parser.add_argument('--input-quant-scale', type=float, default=None,
                        help='dequant scale when the compiled model wants '
                             'integer input')
    parser.add_argument('--input-quant-zero-point', type=float, default=0.0)
    parser.add_argument('--image-out-channels', type=int, default=139,
                        help='depth bins(59) + feature channels(80)')
    parser.add_argument('--bev-out-channels', type=int, default=256)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    print(f'mode={args.mode}  cache={args.cache_dir}')
    if args.mode == 'pack':
        mode_pack(args)
        return 0
    if args.mode == 'inspect':
        mode_inspect(args)
        return 0
    if args.mode == 'verify':
        if not args.reference_dir:
            raise SystemExit('--mode verify needs --reference-dir')
        return mode_verify(args)
    if args.mode == 'dump-bin':
        if args.stage == 'pool':
            raise SystemExit(
                '--mode dump-bin only covers the two NPU encoders; the numpy '
                'pooling runs directly on the board CPU')
        if not args.output_dir:
            args.output_dir = str(Path(args.cache_dir) / f'bins_{args.stage}')
        dump_bins(args, args.stage)
        return 0
    if args.mode == 'run-nuscenes':
        mode_run_nuscenes(args)
        return 0
    if args.mode == 'prepare-bev':
        mode_prepare_bev(args)
        return 0
    if args.mode == 'all':
        run_all(args)
        return 0
    run_encoder(args, 'image' if args.mode == 'image-encoder' else 'bev')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

