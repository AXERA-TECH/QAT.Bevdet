#!/usr/bin/env python3
"""Fine-tune the MMEngine BEVDet-R50 port with Axera PT2E QAT.

Only the two deployment-friendly regions are quantized: the image encoder
(backbone + neck + depth_net) and the BEV backbone + neck. Camera geometry,
BEV pooling and CenterHead stay in FP32. This script uses no legacy MMCV,
MMDetection or MMDetection3D runner APIs.

``--qat-head`` adds the CenterHead as a third fake-quantized region.  With it
the fused ``bev_head`` graph is entirely QDQ, which is the only shape pulsar2
accepts for a single fused axmodel; without it the head stays FP32 and can
only be compiled as a separate stage.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import sys
import time
import types
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.distributed as dist
from mmengine.config import Config
from mmengine.optim import build_optim_wrapper
from mmengine.runner import set_random_seed
from torch import Tensor, nn
from torch.ao.quantization.quantize_pt2e import convert_pt2e, prepare_qat_pt2e
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

ROOT = Path(__file__).resolve().parents[1]
QAT_ROOT = ROOT / 'QAT.axera'
for path in (ROOT, QAT_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

# Register the Axera decomposed per-channel operator before export/prepare.
import utils.quantized_decomposed_dequantize_per_channel  # noqa: E402,F401
from utils.ax_quantizer import AXQuantizer  # noqa: E402
from utils.quant_utils import simplify_and_fix_4bit_dtype  # noqa: E402

from projects.bevdet_mmengine import (  # noqa: E402
    BEVDetR50Smoke, CBGSDataset, NuScenesBEVDetSingleBatchDataset,
    load_float_checkpoint, single_batch_collate)
from tools.train_bevdet_mmengine_float import (  # noqa: E402
    CAMERA_NAMES, ModelEMA, format_duration, move_to_device,
    save_checkpoint)


class QATModelEMA(ModelEMA):
    """EMA supporting PT2E observer buffers whose shapes initialize lazily."""

    @staticmethod
    def _replace_state_tensor(model: nn.Module, key: str, value: Tensor) -> None:
        module_name, _, tensor_name = key.rpartition('.')
        module = model.get_submodule(module_name) if module_name else model
        replacement = value.detach().clone()
        if tensor_name in module._buffers:
            module._buffers[tensor_name] = replacement
        elif tensor_name in module._parameters:
            parameter = module._parameters[tensor_name]
            module._parameters[tensor_name] = nn.Parameter(
                replacement, requires_grad=parameter.requires_grad)
        else:
            raise KeyError(f'Cannot replace EMA state tensor: {key}')

    def update(self, model: nn.Module) -> None:
        self.updates += 1
        decay = self.decay_rate * (1 - math.exp(-self.updates / 2000))
        source = model.state_dict()
        target = self.model.state_dict()
        with torch.no_grad():
            for key, source_value in source.items():
                target_value = target[key]
                if target_value.shape != source_value.shape:
                    # Per-channel observers start with scalar scale/zero_point
                    # and resize on their first real QAT forward.
                    self._replace_state_tensor(
                        self.model, key, source_value)
                elif target_value.dtype.is_floating_point:
                    target_value.mul_(decay).add_(
                        source_value.detach(), alpha=1 - decay)
                else:
                    target_value.copy_(source_value.detach())


def load_qat_state(model: nn.Module, state_dict) -> None:
    """Resize lazy observer buffers before a strict QAT state load."""
    current = model.state_dict()
    for key, value in state_dict.items():
        if key in current and current[key].shape != value.shape:
            QATModelEMA._replace_state_tensor(model, key, value)
    model.load_state_dict(state_dict, strict=True)


def resume_qat_checkpoint(path: str, model: nn.Module, optim_wrapper,
                          ema: QATModelEMA | None, device: torch.device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    load_qat_state(model, checkpoint['state_dict'])
    optim_wrapper.load_state_dict(checkpoint['optimizer'])
    if ema and checkpoint.get('ema_state_dict') is not None:
        load_qat_state(ema.model, checkpoint['ema_state_dict'])
        ema.updates = int(checkpoint.get('ema_updates', 0))
    meta = checkpoint.get('meta', {})
    return int(meta.get('epoch', 0)), int(meta.get('iteration', 0))


class ImageEncoderQATRegion(nn.Module):
    """Traceable image backbone, neck and depth projection."""

    def __init__(self, model: BEVDetR50Smoke) -> None:
        super().__init__()
        self.backbone = model.img_backbone
        self.neck = model.img_neck
        self.depth_net = model.img_view_transformer.depth_net

    def forward(self, images: Tensor) -> Tensor:
        return self.depth_net(self.neck(self.backbone(images)))


class BEVEncoderQATRegion(nn.Module):
    """Traceable BEV backbone and neck."""

    def __init__(self, model: BEVDetR50Smoke) -> None:
        super().__init__()
        self.backbone = model.img_bev_encoder_backbone
        self.neck = model.img_bev_encoder_neck

    def forward(self, bev: Tensor) -> Tensor:
        return self.neck(self.backbone(bev))


def example_inputs(model: BEVDetR50Smoke, device: torch.device
                   ) -> Tuple[Tuple[Tensor], Tuple[Tensor]]:
    height, width = model.input_size
    image = torch.randn(
        model.num_cameras, 3, height, width, device=device)
    vt = model.img_view_transformer
    bev = torch.randn(
        1, vt.out_channels * int(vt.grid_size[2]), int(vt.grid_size[1]),
        int(vt.grid_size[0]), device=device)
    return (image,), (bev,)


def prepare_region(module: nn.Module, inputs: Tuple[Tensor],
                   qat_config: Path) -> torch.fx.GraphModule:
    exported = torch.export.export_for_training(module, inputs).module()
    prepared = prepare_qat_pt2e(
        copy.deepcopy(exported), AXQuantizer(str(qat_config)))
    torch.ao.quantization.move_exported_model_to_train(prepared)
    return prepared


def inject_qat(model: BEVDetR50Smoke, image_qat: torch.fx.GraphModule,
               bev_qat: torch.fx.GraphModule,
               head_qat: torch.fx.GraphModule = None) -> None:
    """Install QAT regions and route BEVDet feature extraction through them."""
    model.add_module('_qat_image_encoder', image_qat)
    model.add_module('_qat_bev_encoder', bev_qat)
    if head_qat is not None:
        source = model.pts_bbox_head
        model.add_module('_qat_head', head_qat)
        model.pts_bbox_head = QATMultiTaskHead(
            head_qat, source, len(source.task_heads))

    # Float weights have already been copied into the prepared graphs. Drop
    # the now-unused originals to avoid doubling optimizer, EMA and checkpoint
    # memory. A float checkpoint must therefore always be loaded before this
    # function; QAT checkpoints are loaded after recreating this structure.
    model.img_backbone = nn.Identity()
    model.img_neck = nn.Identity()
    model.img_view_transformer.depth_net = nn.Identity()
    model.img_bev_encoder_backbone = nn.Identity()
    model.img_bev_encoder_neck = nn.Identity()

    def extract_feat_qat(self, inputs):
        images = inputs['images']
        batch, cameras, channels, height, width = images.shape
        if cameras != self.num_cameras:
            raise ValueError(
                f'Expected {self.num_cameras} cameras, got {cameras}')
        raw = self._qat_image_encoder(
            images.reshape(batch * cameras, channels, height, width))
        raw = raw.view(batch, cameras, *raw.shape[1:])
        vt = self.img_view_transformer
        depth = raw[:, :, :vt.depth_bins].softmax(dim=2)
        features = raw[:, :, vt.depth_bins:]
        camera = inputs['camera']
        geometry = vt.get_geometry(
            camera['rots'], camera['trans'], camera['intrinsics'],
            camera['post_rots'], camera['post_trans'], camera['bda'])
        pool = vt.voxel_pool_cuda if vt.pool_backend == 'cuda' else vt.voxel_pool
        bev = pool(geometry, depth, features)
        return self._qat_bev_encoder(bev), depth

    model.extract_feat = types.MethodType(extract_feat_qat, model)


def prepare_qat_model(model: BEVDetR50Smoke, qat_config: Path,
                      device: torch.device,
                      head_qat_config: Path = None) -> BEVDetR50Smoke:
    image_inputs, bev_inputs = example_inputs(model, device)
    print('[QAT] Exporting and preparing image encoder...')
    image_qat = prepare_region(
        ImageEncoderQATRegion(model).to(device), image_inputs, qat_config)
    print('[QAT] Exporting and preparing BEV encoder...')
    bev_qat = prepare_region(
        BEVEncoderQATRegion(model).to(device), bev_inputs, qat_config)
    head_qat = None
    if head_qat_config is not None:
        print('[QAT] Exporting and preparing detection head...')
        # ``shared_conv`` consumes the BEV-encoder features, so its first
        # weight gives the channel count without instantiating a dummy graph.
        shared = model.pts_bbox_head.shared_conv
        channels = next(shared.parameters()).shape[1]
        head_inputs = (torch.randn(
            1, channels, *bev_inputs[0].shape[2:], device=device),)
        head_qat = prepare_region(
            DetectionHeadQAT(model.pts_bbox_head).to(device), head_inputs,
            head_qat_config)
    inject_qat(model, image_qat, bev_qat, head_qat)
    print('[QAT] Axera fake-quantization regions installed.')
    return model


class DetectionHeadONNX(nn.Module):
    """Flatten the six CenterHead task dictionaries for ONNX export."""

    names = ('reg', 'height', 'dim', 'rot', 'vel', 'heatmap')

    def __init__(self, head: nn.Module) -> None:
        super().__init__()
        self.head = head

    def forward(self, features: Tensor) -> Tuple[Tensor, ...]:
        predictions = self.head(features)
        return tuple(task[name] for task in predictions for name in self.names)


class DetectionHeadQAT(nn.Module):
    """PT2E region for the CenterHead: ``bev_features`` in, 36 maps out."""

    def __init__(self, head: nn.Module) -> None:
        super().__init__()
        self.head = DetectionHeadONNX(head)

    def forward(self, features: Tensor) -> Tuple[Tensor, ...]:
        return self.head(features)


class QATMultiTaskHead(nn.Module):
    """Run the fake-quantized head graph behind the float head contract.

    ``BEVDetR50Smoke.loss`` and ``BEVDetR50Smoke.predict`` expect
    ``List[Dict[str, Tensor]]`` plus ``MultiTaskCenterHead.loss/predict``
    helpers, while the exported graph has to be a flat 36-tensor region.  The
    wrapper keeps both contracts: the forward pass walks the fake-quant graph
    and the untouched float head only supplies the loss/decode helpers.
    """

    names = DetectionHeadONNX.names

    def __init__(self, qat_head: nn.Module, source: nn.Module,
                 num_tasks: int) -> None:
        super().__init__()
        self.qat_head = qat_head
        self.source = source
        self.num_tasks = num_tasks
        # The float copy never runs in the forward pass, so its weights must
        # stay out of the optimizer and out of the fake-quant state dict.
        source.requires_grad_(False)

    def forward(self, features: Tensor) -> List[Dict[str, Tensor]]:
        flat = self.qat_head(features)
        width = len(self.names)
        return [{name: flat[task * width + offset]
                 for offset, name in enumerate(self.names)}
                for task in range(self.num_tasks)]

    def loss(self, *args, **kwargs):
        return self.source.loss(*args, **kwargs)

    def predict(self, *args, **kwargs):
        return self.source.predict(*args, **kwargs)

    def __getattr__(self, name: str):
        # ``task_heads``/``score_threshold``/... live on the float head and are
        # read by the ONNX export and evaluation helpers.
        if name != 'source':
            modules = self.__dict__.get('_modules')
            source = modules.get('source') if modules else None
            if source is not None and hasattr(source, name):
                return getattr(source, name)
        return super().__getattr__(name)


class BEVPoolONNX(nn.Module):
    """ONNX ScatterElements implementation of depth-weighted BEV pooling."""

    def __init__(self, model: BEVDetR50Smoke) -> None:
        super().__init__()
        vt = model.img_view_transformer
        self.size_x, self.size_y, self.size_z = map(int, vt.grid_size)

    def forward(self, depth: Tensor, features: Tensor, ranks_depth: Tensor,
                ranks_feat: Tensor, ranks_bev: Tensor) -> Tensor:
        batch = depth.shape[0]
        channels = features.shape[2]
        feature_flat = features.permute(0, 1, 3, 4, 2).reshape(-1, channels)
        weighted = feature_flat[ranks_feat] * \
            depth.reshape(-1)[ranks_depth].unsqueeze(1)
        bev = weighted.new_zeros(
            batch * self.size_z * self.size_y * self.size_x, channels)
        indices = ranks_bev.unsqueeze(1).expand(-1, channels)
        bev = bev.scatter_add(0, indices, weighted)
        bev = bev.view(batch, self.size_z, self.size_y, self.size_x, channels)
        return bev.permute(0, 1, 4, 2, 3).reshape(
            batch, self.size_z * channels, self.size_y, self.size_x)


class FullQATONNX(nn.Module):
    """Single deployment graph with QAT regions and ONNX-native BEV pooling."""

    def __init__(self, model: BEVDetR50Smoke, image_encoder: nn.Module,
                 bev_encoder: nn.Module) -> None:
        super().__init__()
        self.image_encoder = image_encoder
        self.pool = BEVPoolONNX(model)
        self.bev_encoder = bev_encoder
        self.head = DetectionHeadONNX(model.pts_bbox_head)
        self.depth_bins = model.img_view_transformer.depth_bins

    def forward(self, images: Tensor, ranks_depth: Tensor, ranks_feat: Tensor,
                ranks_bev: Tensor) -> Tuple[Tensor, ...]:
        batch, cameras, channels, height, width = images.shape
        raw = self.image_encoder(images.reshape(
            batch * cameras, channels, height, width))
        raw = raw.view(batch, cameras, *raw.shape[1:])
        depth = raw[:, :, :self.depth_bins].softmax(dim=2)
        features = raw[:, :, self.depth_bins:]
        bev = self.pool(depth, features, ranks_depth, ranks_feat, ranks_bev)
        return self.head(self.bev_encoder(bev))


class PoolBridgeONNX(nn.Module):
    """Bridge an image-encoder raw output to the BEV-encoder input."""

    def __init__(self, model: BEVDetR50Smoke) -> None:
        super().__init__()
        self.cameras = model.num_cameras
        self.depth_bins = model.img_view_transformer.depth_bins
        self.pool = BEVPoolONNX(model)

    def forward(self, raw: Tensor, ranks_depth: Tensor, ranks_feat: Tensor,
                ranks_bev: Tensor) -> Tensor:
        raw = raw.view(1, self.cameras, *raw.shape[1:])
        depth = raw[:, :, :self.depth_bins].softmax(dim=2)
        features = raw[:, :, self.depth_bins:]
        return self.pool(depth, features, ranks_depth, ranks_feat, ranks_bev)


def make_export_camera(model: BEVDetR50Smoke, device: torch.device):
    batch, cameras = 1, model.num_cameras
    height, width = model.input_size
    eye = torch.eye(3, device=device)
    intrinsics = eye.view(1, 1, 3, 3).repeat(batch, cameras, 1, 1)
    intrinsics[:, :, 0, 0] = width * .8
    intrinsics[:, :, 1, 1] = height * .8
    intrinsics[:, :, 0, 2] = width / 2
    intrinsics[:, :, 1, 2] = height / 2
    return dict(
        rots=eye.view(1, 1, 3, 3).repeat(batch, cameras, 1, 1),
        trans=torch.zeros(batch, cameras, 3, device=device),
        intrinsics=intrinsics,
        post_rots=eye.view(1, 1, 3, 3).repeat(batch, cameras, 1, 1),
        post_trans=torch.zeros(batch, cameras, 3, device=device),
        bda=eye.view(1, 3, 3))


def make_pooling_ranks(model: BEVDetR50Smoke, device: torch.device):
    vt = model.img_view_transformer
    camera = make_export_camera(model, device)
    geometry = vt.get_geometry(
        camera['rots'], camera['trans'], camera['intrinsics'],
        camera['post_rots'], camera['post_trans'], camera['bda'])
    batch, cameras, depth, feat_h, feat_w, _ = geometry.shape
    size_x, size_y, size_z = map(int, vt.grid_size)
    coords = ((geometry - vt.grid_lower_bound) /
              vt.grid_interval).long().reshape(-1, 3)
    ranks_depth = torch.arange(coords.shape[0], device=device)
    ranks_feat = torch.arange(
        batch * cameras * feat_h * feat_w, device=device)
    ranks_feat = ranks_feat.view(batch, cameras, 1, feat_h, feat_w)
    ranks_feat = ranks_feat.expand(
        batch, cameras, depth, feat_h, feat_w).reshape(-1)
    batch_ids = torch.arange(batch, device=device).view(batch, 1)
    batch_ids = batch_ids.expand(
        batch, cameras * depth * feat_h * feat_w).reshape(-1)
    keep = ((coords[:, 0] >= 0) & (coords[:, 0] < size_x) &
            (coords[:, 1] >= 0) & (coords[:, 1] < size_y) &
            (coords[:, 2] >= 0) & (coords[:, 2] < size_z))
    kept = coords[keep]
    ranks_bev = (batch_ids[keep] * size_z * size_y * size_x +
                 kept[:, 2] * size_y * size_x +
                 kept[:, 1] * size_x + kept[:, 0])
    return (ranks_depth[keep].long(), ranks_feat[keep].long(),
            ranks_bev.long()), camera


def slim_onnx(source: Path, destination: Path, four_bit: bool) -> None:
    if four_bit:
        simplify_and_fix_4bit_dtype(str(source), str(destination))
    else:
        import onnx
        from onnxslim import slim

        onnx.save(slim(onnx.load(str(source))), str(destination))
    print(f'Slimmed ONNX: {destination}')


def rename_onnx_values(model, mapping):
    """Rename graph values after compose has added collision-safe prefixes."""
    for node in model.graph.node:
        node.input[:] = [mapping.get(name, name) for name in node.input]
        node.output[:] = [mapping.get(name, name) for name in node.output]
    for values in (model.graph.input, model.graph.output,
                   model.graph.value_info, model.graph.initializer):
        for value in values:
            value.name = mapping.get(value.name, value.name)
    return model


def set_dynamic_pool_rank_inputs(model):
    """Mark full-graph pooling rank inputs as one shared dynamic dimension."""
    expected = {'ranks_depth', 'ranks_feat', 'ranks_bev'}
    inputs = {value.name: value for value in model.graph.input}
    missing = expected - set(inputs)
    if missing:
        raise RuntimeError(
            f'Full QAT ONNX is missing pooling inputs: {sorted(missing)}')
    for name in expected:
        dimensions = inputs[name].type.tensor_type.shape.dim
        if len(dimensions) != 1:
            raise RuntimeError(
                f'{name} must be a rank-1 tensor, got {len(dimensions)} dimensions')
        dimensions[0].ClearField('dim_value')
        dimensions[0].dim_param = 'num_pool_points'
    return model


def export_converted_region(prepared: torch.fx.GraphModule,
                            inputs: Tuple[Tensor], raw_path: Path,
                            slim_path: Path, input_name: str,
                            output_name, four_bit: bool) -> None:
    output_names = ([output_name] if isinstance(output_name, str)
                    else list(output_name))
    exported = copy.deepcopy(prepared)
    torch.ao.quantization.move_exported_model_to_eval(exported)
    converted = convert_pt2e(exported)
    with torch.no_grad():
        program = torch.onnx.export(
            converted, inputs, dynamo=True, opset_version=21,
            input_names=[input_name], output_names=output_names)
        program.optimize()
        program.save(str(raw_path))
    print(f'Exported QAT ONNX: {raw_path}')
    slim_onnx(raw_path, slim_path, four_bit)
    del program, converted, exported
    gc.collect()
    if inputs[0].is_cuda:
        torch.cuda.empty_cache()


def fuse_bev_head_onnx(output_dir: Path, prefix: str, bev_path: Path,
                       head_path: Path) -> Path:
    """Concatenate the head graph onto the slim BEV encoder graph.

    Both inputs are already simplified component graphs, so the result is a
    node-for-node copy of the pair sharing one ``bev_features`` edge. Never
    re-run onnxslim on the fused file: it would restructure the graph and
    reintroduce graph-level numeric drift against the split pair.

    ``head_path`` may be the FP32 head or the ``--qat-head`` QDQ head. Only the
    latter produces an all-QDQ graph, which is the form pulsar2 accepts for a
    single fused axmodel.
    """
    import onnx
    from onnx import compose

    bev_model = onnx.load(str(bev_path))
    head_model = onnx.load(str(head_path))
    # The legacy-exported head may carry an older IR version while sharing
    # opset 21. Composition needs one compatible IR version.
    ir_version = min(bev_model.ir_version, head_model.ir_version)
    for item in (bev_model, head_model):
        item.ir_version = ir_version
    merged = compose.merge_models(
        bev_model, head_model, [('bev_features', 'bev_features')],
        prefix1='bev/', prefix2='head/')
    rename = {'bev/bev': 'bev'}
    rename.update({output.name: output.name.removeprefix('head/')
                   for output in merged.graph.output})
    merged = rename_onnx_values(merged, rename)
    # merge_models keeps one opset entry per source model; collapse the
    # duplicates so deployment toolchains see a single opset 21 import.
    seen = set()
    unique = []
    for item in merged.opset_import:
        key = (item.domain, item.version)
        if key not in seen:
            seen.add(key)
            unique.append(item)
    del merged.opset_import[:]
    merged.opset_import.extend(unique)
    path = output_dir / f'{prefix}_bev_head_qat_slim.onnx'
    onnx.checker.check_model(merged)
    onnx.save(merged, str(path))
    print(f'Fused BEV encoder + head: {path}')
    del bev_model, head_model, merged
    gc.collect()
    return path


def export_full_qat_onnx(model: BEVDetR50Smoke, output_dir: Path, prefix: str,
                         device: torch.device, four_bit: bool,
                         image_path: Path, bev_path: Path,
                         head_path: Path) -> Path:
    """Compose slim component graphs with an ONNX-native pooling bridge."""
    import onnx
    from onnx import compose

    ranks, camera = make_pooling_ranks(model, device)
    vt = model.img_view_transformer
    raw = torch.randn(
        model.num_cameras, vt.depth_bins + vt.out_channels,
        vt.frustum.shape[1], vt.frustum.shape[2], device=device)
    bridge_path = output_dir / f'{prefix}_pool_bridge.onnx'
    bridge_program = torch.onnx.export(
        PoolBridgeONNX(model).to(device).eval(), (raw, *ranks),
        dynamo=True, opset_version=21,
        input_names=['depth_and_features', 'ranks_depth', 'ranks_feat',
                     'ranks_bev'], output_names=['pooled_bev'])
    bridge_program.optimize()
    bridge_program.save(str(bridge_path))

    image_model = onnx.load(str(image_path))
    bridge_model = onnx.load(str(bridge_path))
    bev_model = onnx.load(str(bev_path))
    head_model = onnx.load(str(head_path))
    # Legacy head/bridge exports may use an older IR version despite sharing
    # opset 21. Use the oldest compatible IR for composition.
    ir_version = min(m.ir_version for m in
                     (image_model, bridge_model, bev_model, head_model))
    for item in (image_model, bridge_model, bev_model, head_model):
        item.ir_version = ir_version
    merged = compose.merge_models(
        image_model, bridge_model,
        [('depth_and_features', 'depth_and_features')],
        prefix1='image/', prefix2='pool/')
    merged = compose.merge_models(
        merged, bev_model, [('pool/pooled_bev', 'bev')], prefix2='bev/')
    merged = compose.merge_models(
        merged, head_model,
        [('bev/bev_features', 'bev_features')], prefix2='head/')
    rename = {
        'image/images': 'images',
        'pool/ranks_depth': 'ranks_depth',
        'pool/ranks_feat': 'ranks_feat',
        'pool/ranks_bev': 'ranks_bev',
    }
    rename.update({output.name: output.name.removeprefix('head/')
                   for output in merged.graph.output})
    merged = rename_onnx_values(merged, rename)
    raw_path = output_dir / f'{prefix}_full_qat_raw.onnx'
    slim_path = output_dir / f'{prefix}_full_qat_slim.onnx'
    onnx.save(set_dynamic_pool_rank_inputs(merged), str(raw_path))
    print(f'Exported full QAT ONNX: {raw_path}')
    slim_onnx(raw_path, slim_path, four_bit)
    slimmed = onnx.load(str(slim_path))
    onnx.save(set_dynamic_pool_rank_inputs(slimmed), str(slim_path))
    ranks_path = output_dir / f'{prefix}_full_bev_pool_inputs.pt'
    torch.save(dict(
        ranks_depth=ranks[0].cpu(), ranks_feat=ranks[1].cpu(),
        ranks_bev=ranks[2].cpu(),
        camera={key: value.cpu() for key, value in camera.items()}), ranks_path)
    print(f'Saved full-model pooling inputs: {ranks_path}')
    del merged, image_model, bridge_model, bev_model, head_model
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return slim_path


def export_qat_onnx(model: BEVDetR50Smoke, output_dir: Path, prefix: str,
                    qat_config: Path, device: torch.device,
                    mode: str = 'split') -> None:
    """Convert trained fake-quant graphs, export ONNX and run onnxslim."""
    output_dir.mkdir(parents=True, exist_ok=True)
    image_inputs, bev_inputs = example_inputs(model, device)
    config_text = qat_config.read_text(encoding='utf-8')
    four_bit = any(token in config_text for token in ('"U4"', '"S4"'))

    final_paths = []
    # Full mode composes these slim component graphs instead of asking Dynamo
    # to expand both large PT2E graphs in one memory-intensive export pass.
    if mode in ('split', 'two_stage', 'full', 'both'):
        image_raw = output_dir / f'{prefix}_image_encoder_qat_raw.onnx'
        image_slim = output_dir / f'{prefix}_image_encoder_qat_slim.onnx'
        export_converted_region(
            model._qat_image_encoder, image_inputs, image_raw, image_slim,
            'images', 'depth_and_features', four_bit)
        gc.collect()

        bev_raw = output_dir / f'{prefix}_bev_encoder_qat_raw.onnx'
        bev_slim = output_dir / f'{prefix}_bev_encoder_qat_slim.onnx'
        export_converted_region(
            model._qat_bev_encoder, bev_inputs, bev_raw, bev_slim,
            'bev', 'bev_features', four_bit)

        with torch.no_grad():
            bev_output = model._qat_bev_encoder(*bev_inputs)
        head_names = [f'task_{task}_{name}'
                      for task in range(len(model.pts_bbox_head.task_heads))
                      for name in DetectionHeadONNX.names]
        qat_head = getattr(model, '_qat_head', None)
        if qat_head is not None:
            # Every region is QDQ here, so the fused BEV encoder + head graph
            # can be compiled as a single all-quantized axmodel.
            head_raw = output_dir / f'{prefix}_head_qat_raw.onnx'
            head_slim = output_dir / f'{prefix}_head_qat_slim.onnx'
            export_converted_region(
                qat_head, (torch.randn_like(bev_output),), head_raw,
                head_slim, 'bev_features', head_names, four_bit)
        else:
            head = DetectionHeadONNX(model.pts_bbox_head).to(device).eval()
            head_raw = output_dir / f'{prefix}_head_fp32_raw.onnx'
            head_slim = output_dir / f'{prefix}_head_fp32_slim.onnx'
            with torch.no_grad():
                # PyTorch 2.6 Dynamo exporter can fail on BatchNorm's tuple
                # return in some Python 3.9 builds. The legacy path is stable
                # for this FP32-only head; convert its opset to 21 before
                # graph composition.
                torch.onnx.export(
                    head, (torch.randn_like(bev_output),), str(head_raw),
                    dynamo=False, opset_version=20,
                    input_names=['bev_features'],
                    output_names=head_names, do_constant_folding=True)
            import onnx
            from onnx import version_converter
            head_model = version_converter.convert_version(
                onnx.load(str(head_raw)), 21)
            onnx.save(head_model, str(head_raw))
            print(f'Exported FP32 head ONNX: {head_raw}')
            slim_onnx(head_raw, head_slim, False)
        if mode in ('split', 'both'):
            final_paths.extend((image_slim, bev_slim, head_slim))
        if mode == 'two_stage':
            final_paths.extend((image_slim, fuse_bev_head_onnx(
                output_dir, prefix, bev_slim, head_slim)))
    if mode in ('full', 'both'):
        final_paths.append(export_full_qat_onnx(
            model, output_dir, prefix, device, four_bit,
            image_slim, bev_slim, head_slim))

    import onnx
    for path in final_paths:
        onnx.checker.check_model(onnx.load(str(path)))
        print(f'ONNX checker passed: {path}')
    quantized = ['image_encoder', 'bev_encoder']
    fp32 = ['bev_pool']
    if getattr(model, '_qat_head', None) is None:
        fp32.append('detection_head')
    else:
        quantized.append('detection_head')
    metadata = dict(
        qat_config=str(qat_config), four_bit=four_bit, mode=mode,
        input_size=list(model.input_size), num_cameras=model.num_cameras,
        models=[path.name for path in final_paths],
        stage_layout=('image+bev_head' if mode == 'two_stage'
                      else 'image+bev+head'),
        quantized_regions=quantized, fp32_regions=fp32)
    (output_dir / f'{prefix}_metadata.json').write_text(
        json.dumps(metadata, indent=2), encoding='utf-8')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--config', default=str(
            ROOT / 'projects/bevdet_mmengine/bevdet_r50_repro.py'))
    parser.add_argument('--qat-config', default=str(
        QAT_ROOT / 'resnet50/config.json'))
    parser.add_argument('--qat-head', action='store_true',
                        help='Also fake-quantize the CenterHead so the fused '
                             'BEV encoder + head graph exports as a single '
                             'all-QDQ ONNX (compilable as one axmodel)')
    parser.add_argument('--head-qat-config', default=str(
        QAT_ROOT / 'head/config.json'),
        help='AXQuantizer JSON used for the head region (--qat-head)')
    parser.add_argument('--ann-file', default=None)
    parser.add_argument('--data-root', default=None)
    parser.add_argument('--work-dir', default=None)
    parser.add_argument('--load-from', default=None,
                        help='Float checkpoint loaded before QAT preparation')
    parser.add_argument('--resume-from', default=None,
                        help='Checkpoint produced by this QAT script')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--launcher', choices=('none', 'pytorch'),
                        default='none')
    parser.add_argument('--local-rank', '--local_rank', type=int, default=0)
    parser.add_argument('--pool-backend', choices=('reference', 'cuda'),
                        default=None)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--max-iters', type=int, default=None)
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--num-workers', type=int, default=None)
    parser.add_argument('--log-interval', type=int, default=None)
    parser.add_argument('--save-interval', type=int, default=1)
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--onnx-dir', default=None,
                        help='Default: <work-dir>/onnx')
    parser.add_argument('--onnx-prefix', default='bevdet_mmengine_qat')
    parser.add_argument('--onnx-mode',
                        choices=('split', 'two_stage', 'full', 'both'),
                        default='split')
    parser.add_argument('--export-source', choices=('regular', 'ema'),
                        default='regular')
    parser.add_argument('--no-export-onnx', action='store_true',
                        help='Do not export and slim ONNX after training')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.load_from and args.resume_from:
        raise ValueError('--load-from and --resume-from are mutually exclusive')
    qat_config = Path(args.qat_config)
    if not qat_config.is_file():
        raise FileNotFoundError(f'Axera QAT config not found: {qat_config}')
    head_qat_config = None
    if args.qat_head:
        head_qat_config = Path(args.head_qat_config)
        if not head_qat_config.is_file():
            raise FileNotFoundError(
                f'Axera head QAT config not found: {head_qat_config}')
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is unavailable')

    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    distributed = args.launcher != 'none' or world_size > 1
    if distributed and not dist.is_initialized():
        args.local_rank = int(os.environ.get('LOCAL_RANK', args.local_rank))
        dist.init_process_group(
            backend='nccl' if torch.cuda.is_available() else 'gloo',
            init_method='env://')
        world_size = dist.get_world_size()
    rank = dist.get_rank() if distributed else 0
    set_random_seed(args.seed)
    if distributed and torch.cuda.is_available():
        torch.cuda.set_device(args.local_rank)
        device = torch.device('cuda', args.local_rank)
    else:
        device = torch.device(args.device)

    cfg = Config.fromfile(args.config)
    model_cfg = dict(cfg.model)
    model_type = model_cfg.pop('type')
    if model_type != 'BEVDetR50Smoke':
        raise ValueError(f'Unsupported model.type for this script: {model_type}')
    model_cfg['pool_backend'] = args.pool_backend or model_cfg.get(
        'pool_backend', 'reference')
    model_cfg['backbone_pretrained'] = False
    model_cfg['with_cp'] = False
    model = BEVDetR50Smoke(**model_cfg).to(device)
    if args.load_from:
        report = load_float_checkpoint(model, args.load_from)
        if rank == 0:
            print(f'Loaded float checkpoint: {report["keys"]} exact keys')
    model.train()
    prepare_qat_model(model, qat_config, device, head_qat_config)
    base_model = model

    optim_cfg = copy.deepcopy(cfg.optim_wrapper)
    optim_cfg['optimizer']['lr'] = args.lr
    ema_cfg = cfg.get('ema', None)
    ema = (QATModelEMA(base_model, decay=ema_cfg.get('decay', 0.999),
                       updates=ema_cfg.get('init_updates', 0))
           if ema_cfg else None)
    train_model = model
    if distributed:
        train_model = DistributedDataParallel(
            model, device_ids=[args.local_rank] if device.type == 'cuda'
            else None, find_unused_parameters=True)
    optim_wrapper = build_optim_wrapper(train_model, optim_cfg)

    start_epoch, iteration = 0, 0
    if args.resume_from:
        start_epoch, iteration = resume_qat_checkpoint(
            args.resume_from, base_model, optim_wrapper, ema, device)
        if rank == 0:
            print(f'Resumed QAT epoch={start_epoch}, iteration={iteration}')

    dataset_cfg = dict(cfg.get('train_dataset', {}))
    ann_file = args.ann_file or dataset_cfg.pop(
        'ann_file', 'data/nuscenes/bevdetv2-nuscenes_infos_train.pkl')
    data_root = args.data_root or dataset_cfg.pop(
        'data_root', str(ROOT / 'data/nuscenes'))
    dataset_cfg.setdefault('input_size', base_model.input_size)
    dataset_cfg.setdefault('camera_names', CAMERA_NAMES)
    use_cbgs = dataset_cfg.pop('cbgs', False)
    dataset = NuScenesBEVDetSingleBatchDataset(
        ann_file=ann_file, data_root=data_root, **dataset_cfg)
    if use_cbgs:
        dataset = CBGSDataset(dataset)
    sampler = (DistributedSampler(
        dataset, num_replicas=world_size, rank=rank, shuffle=True)
        if distributed else None)
    dataloader_cfg = cfg.get('train_dataloader', {})
    batch_size = args.batch_size or dataloader_cfg.get('batch_size', 1)
    num_workers = (args.num_workers if args.num_workers is not None else
                   dataloader_cfg.get('num_workers', 0))
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=sampler is None,
        sampler=sampler, num_workers=num_workers,
        pin_memory=device.type == 'cuda', persistent_workers=num_workers > 0,
        collate_fn=single_batch_collate)
    work_dir = Path(args.work_dir or
                    ROOT / 'work_dirs/bevdet-r50-mmengine-qat')
    log_interval = args.log_interval or cfg.get('log_config', {}).get(
        'interval', 10)
    total_iterations = args.epochs * len(loader)
    if args.max_iters is not None:
        total_iterations = min(total_iterations, args.max_iters)
    if rank == 0:
        work_dir.mkdir(parents=True, exist_ok=True)
        print(f'QAT samples={len(dataset)}, batches/epoch={len(loader)}, '
              f'device={device}, world_size={world_size}, lr={args.lr:g}')

    stop = False
    start_time = time.perf_counter()
    for epoch in range(start_epoch, args.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        for batch_index, batch in enumerate(loader):
            batch = move_to_device(batch, device)
            optim_wrapper.zero_grad()
            losses = train_model(**batch, mode='loss')
            total_loss = sum(losses.values())
            if not torch.isfinite(total_loss):
                raise RuntimeError(
                    f'Non-finite loss at iteration {iteration}: {total_loss}')
            optim_wrapper.backward(total_loss)
            optim_wrapper.step()
            if ema:
                ema.update(base_model)
            iteration += 1
            if iteration == 1 or iteration % log_interval == 0:
                logged = total_loss.detach().clone()
                if distributed:
                    dist.all_reduce(logged, op=dist.ReduceOp.SUM)
                    logged /= world_size
                if rank == 0:
                    elapsed = time.perf_counter() - start_time
                    remaining = elapsed / iteration * max(
                        0, total_iterations - iteration)
                    print(f'qat epoch={epoch + 1}/{args.epochs} '
                          f'iter={iteration} batch={batch_index + 1}/'
                          f'{len(loader)} loss={logged.item():.6f} '
                          f'lr={args.lr:.8g} eta={format_duration(remaining)}')
            if args.max_iters is not None and iteration >= args.max_iters:
                stop = True
                break

        completed_epoch = epoch + 1
        if (completed_epoch % args.save_interval == 0 or stop) and rank == 0:
            checkpoint = work_dir / f'epoch_{completed_epoch}.pth'
            save_checkpoint(
                checkpoint, base_model, optim_wrapper, ema,
                completed_epoch, iteration, cfg)
            print(f'Saved QAT checkpoint: {checkpoint}')
            if ema:
                ema_path = work_dir / f'epoch_{completed_epoch}_ema.pth'
                torch.save(dict(
                    epoch=completed_epoch, state_dict=ema.model.state_dict(),
                    updates=ema.updates, qat_config=str(qat_config)), ema_path)
                print(f'Saved QAT EMA checkpoint: {ema_path}')
        if distributed:
            dist.barrier()
        if stop:
            break

    if rank == 0:
        print(f'QAT training finished at iteration {iteration}.')
        if not args.no_export_onnx:
            if args.export_source == 'ema':
                if ema is None:
                    raise RuntimeError(
                        '--export-source ema requires ema in the config')
                export_model = ema.model
            else:
                export_model = base_model
            output_dir = Path(args.onnx_dir or work_dir / 'onnx')
            print(f'Exporting {args.export_source} QAT model to {output_dir}')
            export_qat_onnx(
                export_model, output_dir, args.onnx_prefix,
                qat_config, device, args.onnx_mode)
    if distributed:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
