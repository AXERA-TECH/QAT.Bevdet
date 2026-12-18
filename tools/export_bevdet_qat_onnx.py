"""Export a QAT-trained BEVDet model to ONNX.

This script mirrors tools/export_bevdet_onnx.py but works on a checkpoint
produced by tools/train_bevdet_qat.py.  After loading the checkpoint the two
QAT sub-modules (ImgEncoder and BEV backbone+neck) are converted from
"fake-quantised" form to "true-quantised" ONNX via `convert_pt2e`.

Two output files are produced (split mode, matching the float export):

  <prefix>_img_encoder_qat.onnx   – quantised image encoder
  <prefix>_bev_decoder_qat.onnx   – quantised BEV backbone + neck + head

The bev_pool_v2 voxel-pooling step is NOT quantised (fp32 host bridge),
exactly as in the float split export.

Usage
-----
python tools/export_bevdet_qat_onnx.py \\
    configs/bevdet/bevdet-r50-qat.py  \\
    work_dirs/bevdet-r50-qat/epoch_5.pth \\
    --qat-config QAT.axera/resnet50/config.json \\
    --out-dir ./onnx_output_qat
"""
from __future__ import annotations

import argparse
import copy
import os
import sys
from typing import List, Optional

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

_QAT_ROOT = os.path.join(_PROJECT_ROOT, 'QAT.axera')
if _QAT_ROOT not in sys.path:
    sys.path.insert(0, _QAT_ROOT)

import torch
from mmcv import Config
from mmcv.runner import load_checkpoint

try:
    from mmdet.utils import compat_cfg
except ImportError:
    from mmdet3d.utils import compat_cfg

from mmdet3d.models import build_model

import utils.quantized_decomposed_dequantize_per_channel  # noqa: F401
from utils.ax_quantizer import AXQuantizer
from utils.quant_utils import onnx_simplify  # noqa: F401 (kept for reference)
from utils.quant_utils import simplify_and_fix_4bit_dtype
from torch.ao.quantization.quantize_pt2e import prepare_qat_pt2e, convert_pt2e

# Reuse the sub-module wrappers and helpers from the QAT training script
from tools.train_bevdet_qat import (
    _ImgEncoderModule,
    _BEVBackboneNeckModule,
    _make_img_example_input,
    _make_bev_example_input,
    inject_qat_into_bevdet,
)


# ---------------------------------------------------------------------------
# Detection-head wrapper (fp32, not quantised)
# ---------------------------------------------------------------------------

class _BEVHeadModule(torch.nn.Module):
    """pts_bbox_head only — kept in fp32."""

    def __init__(self, model):
        super().__init__()
        self.pts_bbox_head = model.pts_bbox_head

    def forward(self, bev_feat):
        outs = self.pts_bbox_head([bev_feat])
        flat = []
        for task_out in outs:
            for key in ['reg', 'height', 'dim', 'rot', 'vel', 'heatmap']:
                flat.append(task_out[0][key])
        return tuple(flat)


# ---------------------------------------------------------------------------
# ONNX helpers
# ---------------------------------------------------------------------------

def _check_onnx(path: str):
    try:
        import onnx
        m = onnx.load(path)
        onnx.checker.check_model(m)
        print(f'  [onnx.checker] OK  →  {os.path.basename(path)}')
    except ImportError:
        print('  [onnx.checker] onnx not installed — skipped')
    except Exception as exc:
        print(f'  [onnx.checker] FAILED: {exc}')


def _dynamo_export(model: torch.nn.Module,
                   example_inputs: tuple,
                   out_path: str,
                   input_names: Optional[List[str]] = None,
                   output_names: Optional[List[str]] = None):
    """Export a (converted) pt2e GraphModule to ONNX via torch.onnx.export dynamo."""
    kwargs = dict(dynamo=True, opset_version=21)
    if output_names:
        kwargs['output_names'] = output_names
    onnx_prog = torch.onnx.export(model, example_inputs, **kwargs)
    onnx_prog.optimize()
    onnx_prog.save(out_path)
    print(f'  Saved  →  {out_path}')


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description='Export QAT BEVDet checkpoint to ONNX',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument('config',     help='Model config file (.py)')
    parser.add_argument('checkpoint', help='QAT checkpoint (.pth)')
    parser.add_argument('--qat-config',
                        default=None,
                        help='AXQuantizer JSON config used during training '
                             '(default: QAT.axera/resnet50/config.json)')
    parser.add_argument('--out-dir',  default='./onnx_output_qat',
                        help='Output directory')
    parser.add_argument('--prefix',   default='bevdet_qat',
                        help='Output filename prefix')
    parser.add_argument('--device',   default='cuda:0')
    parser.add_argument('--simplify', action='store_true',
                        help='Run onnxslim simplification after export')
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device(
        args.device if torch.cuda.is_available() else 'cpu')

    # ------------------------------------------------------------------ cfg
    cfg = Config.fromfile(args.config)
    cfg.model.pretrained = None
    cfg.model.type = cfg.model.type.replace('TRT', '')
    cfg = compat_cfg(cfg)
    cfg.gpu_ids = [0]
    cfg.model.train_cfg = None

    # ---------------------------------------------------------------- model
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    model.init_weights()

    # Resolve QAT config
    qat_config = args.qat_config
    if qat_config is None:
        qat_config = os.path.join(_PROJECT_ROOT, 'QAT.axera',
                                  'resnet50', 'config.json')
    if not os.path.isfile(qat_config):
        raise FileNotFoundError(
            f'QAT config not found: {qat_config}\n'
            'Pass --qat-config <path>')

    # -------------------------------------------------------------- QAT prep
    # We must re-create the prepared (fake-quantised) GraphModules and then
    # load the fine-tuned state_dict into them.  The trained state_dict was
    # saved from the full BEVDet model which has _qat_img_enc and
    # _qat_bev_bb_neck as named sub-modules.

    model = model.to(device)
    model.eval()

    quantizer_img = AXQuantizer(qat_config)
    quantizer_bev = AXQuantizer(qat_config)

    # ---- ImgEncoder ----
    img_enc_module = _ImgEncoderModule(model).to(device)
    img_example = _make_img_example_input(model, device)
    exported_img = torch.export.export_for_training(
        img_enc_module, img_example).module()
    img_enc_qat = prepare_qat_pt2e(copy.deepcopy(exported_img), quantizer_img)

    # ---- BEV backbone+neck ----
    bev_bb_neck_module = _BEVBackboneNeckModule(model).to(device)
    bev_example = _make_bev_example_input(model, device)
    exported_bev = torch.export.export_for_training(
        bev_bb_neck_module, bev_example).module()
    bev_bb_neck_qat = prepare_qat_pt2e(
        copy.deepcopy(exported_bev), quantizer_bev)

    # Inject so that the state_dict keys match the checkpoint
    inject_qat_into_bevdet(model, img_enc_qat, bev_bb_neck_qat, device)

    # ----------------------------------------------------------------- load
    print(f'Loading QAT checkpoint: {args.checkpoint}')
    load_checkpoint(model, args.checkpoint, map_location='cpu')
    model = model.to(device).eval()

    # Retrieve the prepared sub-modules from the model after loading
    img_enc_loaded: torch.fx.GraphModule = model._qat_img_enc
    bev_bb_neck_loaded: torch.fx.GraphModule = model._qat_bev_bb_neck

    # Switch to eval mode (required before convert_pt2e)
    torch.ao.quantization.move_exported_model_to_eval(img_enc_loaded)
    torch.ao.quantization.move_exported_model_to_eval(bev_bb_neck_loaded)

    # ----------------------------------------------------------- convert
    print('Converting fake-quantise nodes → true-quantise …')
    img_enc_converted   = convert_pt2e(copy.deepcopy(img_enc_loaded))
    bev_bb_neck_converted = convert_pt2e(copy.deepcopy(bev_bb_neck_loaded))

    # -------------------------------------------------------- export encoder
    enc_path_raw = os.path.join(args.out_dir,
                                args.prefix + '_img_encoder_raw.onnx')
    enc_path     = os.path.join(args.out_dir,
                                args.prefix + '_img_encoder_qat.onnx')
    enc_path_sim = os.path.join(args.out_dir,
                                args.prefix + '_img_encoder_qat_sim.onnx')

    print(f'\nExporting QAT image encoder → {enc_path_raw}')
    with torch.no_grad():
        _dynamo_export(
            img_enc_converted,
            img_example,
            enc_path_raw,
            input_names=['img'],
            output_names=['depth_and_feat'],
        )
    # Rename raw → final (no 4-bit fix needed for 8-bit config)
    import shutil
    shutil.copy(enc_path_raw, enc_path)
    _check_onnx(enc_path)

    if args.simplify:
        print(f'  Simplifying → {enc_path_sim}')
        try:
            from onnxslim import slim
            import onnx
            sim = slim(onnx.load(enc_path))
            onnx.save(sim, enc_path_sim)
            _check_onnx(enc_path_sim)
        except Exception as exc:
            print(f'  [simplify] failed: {exc}')

    # ------------------------------------------------------ export bev bb+neck
    vt    = model.img_view_transformer
    H_bev = int(vt.grid_size[1])
    W_bev = int(vt.grid_size[0])
    Z_bev = int(vt.grid_size[2])
    C_bev = vt.out_channels * Z_bev
    bev_example_export = (torch.randn(1, C_bev, H_bev, W_bev, device=device),)

    bev_path_raw = os.path.join(args.out_dir,
                                args.prefix + '_bev_backbone_neck_raw.onnx')
    bev_path     = os.path.join(args.out_dir,
                                args.prefix + '_bev_backbone_neck_qat.onnx')
    bev_path_sim = os.path.join(args.out_dir,
                                args.prefix + '_bev_backbone_neck_qat_sim.onnx')

    print(f'Exporting QAT BEV backbone+neck → {bev_path_raw}')
    with torch.no_grad():
        _dynamo_export(
            bev_bb_neck_converted,
            bev_example_export,
            bev_path_raw,
            input_names=['bev_feat'],
            output_names=['bev_out'],
        )
    shutil.copy(bev_path_raw, bev_path)
    _check_onnx(bev_path)

    if args.simplify:
        print(f'  Simplifying → {bev_path_sim}')
        try:
            from onnxslim import slim
            import onnx
            sim = slim(onnx.load(bev_path))
            onnx.save(sim, bev_path_sim)
            _check_onnx(bev_path_sim)
        except Exception as exc:
            print(f'  [simplify] failed: {exc}')

    # --------------------------------------------- export fp32 detection head
    head_module = _BEVHeadModule(model).to(device).eval()
    num_tasks   = len(model.pts_bbox_head.task_heads)
    num_outputs = num_tasks * 6
    out_names   = [f'output_{j}' for j in range(num_outputs)]

    # BEV neck output channels
    bev_neck_out_ch = 256  # default for bevdet-r50; adjust if config differs
    bev_feat_for_head = torch.randn(1, bev_neck_out_ch, H_bev, W_bev,
                                    device=device)
    head_path = os.path.join(args.out_dir, args.prefix + '_head_fp32.onnx')

    print(f'Exporting fp32 detection head → {head_path}')
    with torch.no_grad():
        torch.onnx.export(
            head_module,
            (bev_feat_for_head,),
            head_path,
            opset_version=13,
            input_names=['bev_out'],
            output_names=out_names,
            do_constant_folding=True,
        )
    _check_onnx(head_path)

    # -------------------------------------------------------- save rank tensors
    img_inputs_dummy = _make_dummy_img_inputs(model, device)
    _save_ranks(args.out_dir, args.prefix, model, img_inputs_dummy)

    print('\nQAT export complete.')
    print(f'  ImgEncoder   : {enc_path}')
    print(f'  BEV bb+neck  : {bev_path}')
    print(f'  Head (fp32)  : {head_path}')
    print(f'  Output dir   : {os.path.abspath(args.out_dir)}')


# ---------------------------------------------------------------------------
# Helpers reused from the float export script
# ---------------------------------------------------------------------------

def _make_dummy_img_inputs(model, device):
    vt = model.img_view_transformer
    H_feat, W_feat = vt.frustum.shape[1], vt.frustum.shape[2]
    ds = vt.downsample
    H_in, W_in = H_feat * ds, W_feat * ds
    N, B = 6, 1
    img       = torch.randn(B, N, 3, H_in, W_in, device=device)
    rots      = torch.eye(3, device=device).view(1,1,3,3).expand(B,N,3,3).clone()
    trans     = torch.zeros(B, N, 3, device=device)
    intrins   = torch.zeros(B, N, 3, 3, device=device)
    intrins[:,:,0,0] = 1000.; intrins[:,:,1,1] = 1000.
    intrins[:,:,0,2] = W_in/2.; intrins[:,:,1,2] = H_in/2.
    intrins[:,:,2,2] = 1.
    post_rots  = torch.eye(3, device=device).view(1,1,3,3).expand(B,N,3,3).clone()
    post_trans = torch.zeros(B, N, 3, device=device)
    bda        = torch.eye(3, device=device).view(1,3,3).expand(B,3,3).clone()
    return [img, rots, trans, intrins, post_rots, post_trans, bda]


def _save_ranks(out_dir, prefix, model, img_inputs):
    vt = model.img_view_transformer
    coor  = vt.get_lidar_coor(*img_inputs[1:7])
    metas = vt.voxel_pooling_prepare_v2(coor)
    ranks_bev, ranks_depth, ranks_feat, interval_starts, interval_lengths = metas
    save_path = os.path.join(out_dir, prefix + '_bev_pool_ranks.pt')
    torch.save(dict(
        ranks_bev=ranks_bev.cpu(),
        ranks_depth=ranks_depth.cpu(),
        ranks_feat=ranks_feat.cpu(),
        interval_starts=interval_starts.cpu(),
        interval_lengths=interval_lengths.cpu(),
    ), save_path)
    print(f'  Ranks        : {save_path}')


if __name__ == '__main__':
    main()
