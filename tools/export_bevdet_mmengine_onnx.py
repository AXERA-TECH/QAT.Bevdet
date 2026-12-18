#!/usr/bin/env python3
"""Export the MMEngine BEVDet port to ONNX without changing model code.

The default split export produces an image encoder, a BEV decoder, and a
``.pt`` file containing BEV-pooling indices for the supplied camera geometry.
The optional full export joins both graphs with ONNX-compatible scatter-add
pool and exposes the pooling indices as runtime inputs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Sequence, Tuple

import torch
from mmengine.config import Config, DictAction
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from projects.bevdet_mmengine import BEVDetR50Smoke, load_float_checkpoint  # noqa: E402

HEAD_NAMES = ('reg', 'height', 'dim', 'rot', 'vel', 'heatmap')


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', help='MMEngine config file')
    parser.add_argument('checkpoint', help='Float or EMA checkpoint')
    parser.add_argument('--output-dir', default='onnx_output_mmengine')
    parser.add_argument('--prefix', default='bevdet_mmengine')
    parser.add_argument('--mode', choices=('split', 'full'), default='split')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--opset', type=int, default=17)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument(
        '--camera-params', default=None,
        help='Optional .pt camera dict. It may directly contain rots/trans/'
             'intrinsics/post_rots/post_trans/bda, or contain them below '
             'inputs.camera or camera.')
    parser.add_argument(
        '--cfg-options', nargs='+', action=DictAction,
        help='Override config values, e.g. model.pool_backend=reference')
    parser.add_argument('--verify', action='store_true',
                        help='Run ONNX checker after export')
    return parser.parse_args()


def build_model(cfg: Config, checkpoint: str, device: torch.device):
    """Build through MMEngine config while retaining this project's model."""
    model_cfg = dict(cfg.model)
    model_type = model_cfg.pop('type')
    if model_type not in ('BEVDetR50Smoke', BEVDetR50Smoke):
        raise ValueError(
            'This exporter targets projects/bevdet_mmengine.BEVDetR50Smoke; '
            f'got model.type={model_type!r}')
    # Pooling is replaced by the export wrapper, so no compiled op is needed.
    model_cfg['pool_backend'] = 'reference'
    model = BEVDetR50Smoke(**model_cfg)
    report = load_float_checkpoint(model, checkpoint)
    model.to(device).eval()
    print(f'Loaded checkpoint: {report["keys"]} tensors')
    return model


def make_default_camera(model: BEVDetR50Smoke, batch_size: int,
                        device: torch.device) -> Dict[str, Tensor]:
    cameras = model.num_cameras
    height, width = model.input_size
    eye = torch.eye(3, device=device)
    rots = eye.view(1, 1, 3, 3).repeat(batch_size, cameras, 1, 1)
    intrinsics = rots.clone()
    intrinsics[:, :, 0, 0] = width * .8
    intrinsics[:, :, 1, 1] = height * .8
    intrinsics[:, :, 0, 2] = width / 2
    intrinsics[:, :, 1, 2] = height / 2
    trans = torch.zeros(batch_size, cameras, 3, device=device)
    trans[:, :, 0] = torch.linspace(-1.5, 1.5, cameras, device=device)
    return dict(
        rots=rots,
        trans=trans,
        intrinsics=intrinsics,
        post_rots=rots.clone(),
        post_trans=torch.zeros_like(trans),
        bda=eye.view(1, 3, 3).repeat(batch_size, 1, 1),
    )


def load_camera(path: str | None, model: BEVDetR50Smoke, batch_size: int,
                device: torch.device) -> Dict[str, Tensor]:
    if path is None:
        return make_default_camera(model, batch_size, device)
    value = torch.load(path, map_location='cpu', weights_only=False)
    if 'inputs' in value:
        value = value['inputs']
    if 'camera' in value:
        value = value['camera']
    required = {'rots', 'trans', 'intrinsics', 'post_rots', 'post_trans', 'bda'}
    missing = sorted(required - set(value))
    if missing:
        raise KeyError(f'Camera parameter file is missing keys: {missing}')
    camera = {key: torch.as_tensor(value[key], device=device).float()
              for key in required}
    if camera['rots'].shape[:2] != (batch_size, model.num_cameras):
        raise ValueError(
            'Camera batch/camera dimensions do not match --batch-size and '
            f'model.num_cameras: got {tuple(camera["rots"].shape[:2])}')
    return camera


def pooling_indices(model: BEVDetR50Smoke, camera: Dict[str, Tensor]):
    vt = model.img_view_transformer
    geometry = vt.get_geometry(
        camera['rots'], camera['trans'], camera['intrinsics'],
        camera['post_rots'], camera['post_trans'], camera['bda'])
    batch, cameras, depth, feat_h, feat_w, _ = geometry.shape
    size_x, size_y, size_z = [int(value) for value in vt.grid_size]
    coords = ((geometry - vt.grid_lower_bound) / vt.grid_interval).long()
    coords = coords.reshape(-1, 3)
    ranks_depth = torch.arange(coords.shape[0], device=coords.device)
    ranks_feat = torch.arange(
        batch * cameras * feat_h * feat_w, device=coords.device)
    ranks_feat = ranks_feat.view(batch, cameras, 1, feat_h, feat_w)
    ranks_feat = ranks_feat.expand(batch, cameras, depth, feat_h, feat_w)
    ranks_feat = ranks_feat.reshape(-1)
    batch_ids = torch.arange(batch, device=coords.device)
    batch_ids = batch_ids.view(batch, 1).expand(
        batch, cameras * depth * feat_h * feat_w).reshape(-1)
    keep = ((coords[:, 0] >= 0) & (coords[:, 0] < size_x) &
            (coords[:, 1] >= 0) & (coords[:, 1] < size_y) &
            (coords[:, 2] >= 0) & (coords[:, 2] < size_z))
    coords = coords[keep]
    ranks_bev = (batch_ids[keep] * size_z * size_y * size_x +
                 coords[:, 2] * size_y * size_x +
                 coords[:, 1] * size_x + coords[:, 0])
    return (ranks_depth[keep].long(), ranks_feat[keep].long(),
            ranks_bev.long())


class ImageEncoder(nn.Module):
    def __init__(self, model: BEVDetR50Smoke):
        super().__init__()
        self.backbone = model.img_backbone
        self.neck = model.img_neck
        self.depth_net = model.img_view_transformer.depth_net
        self.depth_bins = model.img_view_transformer.depth_bins

    def forward(self, images: Tensor) -> Tuple[Tensor, Tensor]:
        batch, cameras, channels, height, width = images.shape
        features = self.neck(self.backbone(images.reshape(
            batch * cameras, channels, height, width)))
        raw = self.depth_net(features)
        raw = raw.view(batch, cameras, *raw.shape[1:])
        return raw[:, :, :self.depth_bins].softmax(2), raw[:, :, self.depth_bins:]


class BEVPool(nn.Module):
    def __init__(self, model: BEVDetR50Smoke):
        super().__init__()
        vt = model.img_view_transformer
        self.size_x, self.size_y, self.size_z = [int(v) for v in vt.grid_size]

    def forward(self, depth: Tensor, features: Tensor, ranks_depth: Tensor,
                ranks_feat: Tensor, ranks_bev: Tensor) -> Tensor:
        batch, _, _, _, _ = depth.shape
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


class BEVDecoder(nn.Module):
    def __init__(self, model: BEVDetR50Smoke):
        super().__init__()
        self.backbone = model.img_bev_encoder_backbone
        self.neck = model.img_bev_encoder_neck
        self.head = model.pts_bbox_head

    def forward(self, bev: Tensor) -> Tuple[Tensor, ...]:
        predictions = self.head(self.neck(self.backbone(bev)))
        return tuple(task[name] for task in predictions for name in HEAD_NAMES)


class FullModel(nn.Module):
    def __init__(self, model: BEVDetR50Smoke):
        super().__init__()
        self.encoder = ImageEncoder(model)
        self.pool = BEVPool(model)
        self.decoder = BEVDecoder(model)

    def forward(self, images: Tensor, ranks_depth: Tensor, ranks_feat: Tensor,
                ranks_bev: Tensor) -> Tuple[Tensor, ...]:
        depth, features = self.encoder(images)
        return self.decoder(self.pool(
            depth, features, ranks_depth, ranks_feat, ranks_bev))


def output_names(model: BEVDetR50Smoke) -> Sequence[str]:
    return [f'task_{index}_{name}'
            for index in range(len(model.pts_bbox_head.task_heads))
            for name in HEAD_NAMES]


def export(module: nn.Module, inputs, path: Path, input_names,
           output_names_, opset: int, dynamic_axes=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        torch.onnx.export(
            module, inputs, str(path), export_params=True,
            opset_version=opset, do_constant_folding=True,
            input_names=input_names, output_names=output_names_,
            dynamic_axes=dynamic_axes)
    print(f'Exported: {path}')


def check_onnx(paths: Sequence[Path]):
    try:
        import onnx
    except ImportError as error:
        raise RuntimeError('--verify requires the onnx package') from error
    for path in paths:
        onnx.checker.check_model(onnx.load(str(path)))
        print(f'ONNX checker passed: {path}')


def main():
    args = parse_args()
    if args.mode == 'full' and args.opset < 16:
        raise ValueError('--mode full requires --opset >= 16 for ScatterElements '
                         'reduction="add" semantics')
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is unavailable; use --device cpu')
    device = torch.device(args.device)
    cfg = Config.fromfile(args.config)
    if args.cfg_options:
        cfg.merge_from_dict(args.cfg_options)
    model = build_model(cfg, args.checkpoint, device)
    camera = load_camera(
        args.camera_params, model, args.batch_size, device)
    ranks_depth, ranks_feat, ranks_bev = pooling_indices(model, camera)
    height, width = model.input_size
    images = torch.randn(
        args.batch_size, model.num_cameras, 3, height, width, device=device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    names = output_names(model)
    paths = []

    if args.mode == 'split':
        encoder_path = out_dir / f'{args.prefix}_image_encoder.onnx'
        decoder_path = out_dir / f'{args.prefix}_bev_decoder.onnx'
        export(ImageEncoder(model).eval(), (images,), encoder_path, ['images'],
               ['depth', 'camera_features'], args.opset,
               {'images': {0: 'batch'}, 'depth': {0: 'batch'},
                'camera_features': {0: 'batch'}})
        vt = model.img_view_transformer
        size_x, size_y, size_z = [int(v) for v in vt.grid_size]
        bev = torch.randn(args.batch_size, vt.out_channels * size_z,
                          size_y, size_x, device=device)
        export(BEVDecoder(model).eval(), (bev,), decoder_path, ['bev'], names,
               args.opset, {'bev': {0: 'batch'},
                            **{name: {0: 'batch'} for name in names}})
        paths.extend((encoder_path, decoder_path))
    else:
        full_path = out_dir / f'{args.prefix}.onnx'
        export(FullModel(model).eval(),
               (images, ranks_depth, ranks_feat, ranks_bev), full_path,
               ['images', 'ranks_depth', 'ranks_feat', 'ranks_bev'], names,
               args.opset, {
                   'ranks_depth': {0: 'num_pool_points'},
                   'ranks_feat': {0: 'num_pool_points'},
                   'ranks_bev': {0: 'num_pool_points'},
               })
        paths.append(full_path)

    ranks_path = out_dir / f'{args.prefix}_bev_pool_inputs.pt'
    torch.save(dict(
        ranks_depth=ranks_depth.cpu(), ranks_feat=ranks_feat.cpu(),
        ranks_bev=ranks_bev.cpu(), camera={key: value.cpu()
                                           for key, value in camera.items()}),
        ranks_path)
    metadata = dict(
        mode=args.mode, batch_size=args.batch_size,
        num_cameras=model.num_cameras, input_size=list(model.input_size),
        output_names=list(names), pooling_input=str(ranks_path.name))
    metadata_path = out_dir / f'{args.prefix}_metadata.json'
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(f'Saved pooling inputs: {ranks_path}')
    print(f'Saved metadata: {metadata_path}')
    if args.verify:
        check_onnx(paths)


if __name__ == '__main__':
    main()
