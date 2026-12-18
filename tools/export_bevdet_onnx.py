"""Export BEVDet (bevdet-r50 or any BEVDet variant) to ONNX.

Two export modes are supported:

1. **split mode** (default, --mode split)  ← RECOMMENDED
   Exports the model as TWO ONNX graphs with NO custom ops.
   The bev_pool_v2 voxel-pooling step runs in host code between the two
   graphs using pre-computed rank tensors (which are constant for a fixed
   camera rig / image size).

   Graph A  –  bevdet_img_encoder.onnx
     Inputs : img           float32 [N_cams, 3, H, W]
     Outputs: depth_softmax float32 [N_cams, D, H_feat, W_feat]
              tran_feat      float32 [N_cams, C_out, H_feat, W_feat]

   Graph B  –  bevdet_bev_decoder.onnx
     Inputs : bev_feat      float32 [1, C_bev, H_bev, W_bev]
     Outputs: output_0 … output_N  (reg/height/dim/rot/vel/heatmap per task)

   Host-side pooling (Python pseudo-code):
       depth_softmax, tran_feat = run_onnx(img_encoder, img)
       bev_feat = bev_pool_v2(depth_softmax, tran_feat, ranks_*)
       outputs  = run_onnx(bev_decoder, bev_feat)

2. **standard mode** (--mode standard)
   Exports the full pipeline as ONE ONNX using a scatter-based ONNX-native
   bev_pool replacement (no custom ops, no mmdeploy needed).

   Inputs : img           float32 [N_cams, 3, H, W]
            ranks_depth   int64   [N_points]
            ranks_feat    int64   [N_points]
            ranks_bev     int64   [N_points]
            interval_starts  int64 [N_intervals]   (unused, kept for compat)
            interval_lengths int64 [N_intervals]   (unused, kept for compat)
   Outputs: output_0 … output_N

Usage
-----
# Split (recommended – no custom ops):
python tools/export_bevdet_onnx.py \\
    configs/bevdet/bevdet-r50.py  checkpoint.pth  --out-dir ./onnx_out

# Standard (single graph, scatter-based pooling):
python tools/export_bevdet_onnx.py \\
    configs/bevdet/bevdet-r50.py  checkpoint.pth  --out-dir ./onnx_out \\
    --mode standard

# Extra flags:
#   --opset 13         ONNX opset (default 13, need ≥12 for scatter_nd)
#   --fuse-conv-bn     fuse Conv+BN before export
#   --prefix bevdet    output file prefix
#   --verify           validate with onnxruntime after export
"""

import argparse
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from mmcv import Config
from mmcv.runner import load_checkpoint

try:
    from mmdet.utils import compat_cfg
except ImportError:
    from mmdet3d.utils import compat_cfg

from mmdet3d.models import build_model

try:
    from tools.misc.fuse_conv_bn import fuse_module
    _FUSE_AVAILABLE = True
except ImportError:
    _FUSE_AVAILABLE = False


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description='Export BEVDet to ONNX.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument('config',     help='Model config file (.py)')
    parser.add_argument('checkpoint', help='Checkpoint file (.pth)')
    parser.add_argument('--out-dir',  default='./onnx_output',
                        help='Output directory (default: ./onnx_output)')
    parser.add_argument('--prefix',   default='bevdet',
                        help='Output filename prefix (default: bevdet)')
    parser.add_argument('--mode',     choices=['split', 'standard'],
                        default='split',
                        help='Export mode (default: split)')
    parser.add_argument('--opset',    type=int, default=13,
                        help='ONNX opset version (default: 13)')
    parser.add_argument('--fuse-conv-bn', action='store_true',
                        help='Fuse Conv+BN before export')
    parser.add_argument('--device',   default='cuda:0',
                        help='Device (default: cuda:0)')
    parser.add_argument('--verify',   action='store_true',
                        help='Validate with onnxruntime after export')
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Dummy input builder
# ---------------------------------------------------------------------------

def make_dummy_inputs(model, device):
    """Return img_inputs = [img, rots, trans, intrins, post_rots, post_trans, bda]."""
    vt = model.img_view_transformer
    # infer image size from frustum (D, H_feat, W_feat, 3)
    H_feat, W_feat = vt.frustum.shape[1], vt.frustum.shape[2]
    ds = vt.downsample
    H_in, W_in = H_feat * ds, W_feat * ds
    N, B = 6, 1   # 6 cameras, batch=1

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


# ---------------------------------------------------------------------------
# ONNX-native scatter bev_pool replacement
# ---------------------------------------------------------------------------

class OnnxBEVPool(nn.Module):
    """Pure-PyTorch / ONNX-traceable replacement for bev_pool_v2.

    Uses index_put_ (scatter) to accumulate depth-weighted features into the
    BEV grid.  Slightly slower than the CUDA kernel but fully traceable.

    Parameters
    ----------
    grid_size : (X, Y, Z)  ints
    out_channels : int
    """

    def __init__(self, grid_size, out_channels):
        super().__init__()
        self.X = int(grid_size[0])
        self.Y = int(grid_size[1])
        self.Z = int(grid_size[2])
        self.C = out_channels

    def forward(self, depth, tran_feat, ranks_depth, ranks_feat, ranks_bev):
        """
        depth      : [B*N, D, H, W]  (softmax already applied)
        tran_feat  : [B*N, C, H, W]
        ranks_*    : [N_points] int64 — from voxel_pooling_prepare_v2
        """
        BN, D, H, W = depth.shape
        C = tran_feat.shape[1]

        # Flatten spatial dims
        depth_flat    = depth.permute(0,2,3,1).reshape(-1, D)      # [BN*H*W, D]
        tran_flat     = tran_feat.permute(0,2,3,1).reshape(-1, C)  # [BN*H*W, C]

        # weighted feature per frustum point: [N_points, C]
        feat_pts  = tran_flat[ranks_feat]    # [N_pts, C]
        depth_pts = depth_flat.reshape(-1)[
            ranks_depth]                     # scalar weight per point
        # depth_flat is [BN*H*W, D]; ranks_depth indexes into flattened BN*D*H*W
        # so we need to reshape differently:
        depth_flat2 = depth.reshape(-1)      # [BN*D*H*W]
        depth_pts   = depth_flat2[ranks_depth]  # [N_pts]

        weighted = feat_pts * depth_pts.unsqueeze(-1)  # [N_pts, C]

        # Scatter into BEV grid [B, Z, Y, X, C]
        B = 1  # exported with batch=1
        bev_flat = weighted.new_zeros(B * self.Z * self.Y * self.X, C)
        bev_flat.index_add_(0, ranks_bev.long(), weighted)

        bev = bev_flat.view(B, self.Z, self.Y, self.X, C)
        # collapse Z, reorder to [B, C*Z, Y, X]
        bev = bev.permute(0, 4, 1, 2, 3)          # [B, C, Z, Y, X]
        bev = bev.reshape(B, C * self.Z, self.Y, self.X)
        return bev


# ---------------------------------------------------------------------------
# Full single-graph wrapper (standard mode)
# ---------------------------------------------------------------------------

class BEVDetONNX(nn.Module):
    """Full BEVDet forward pass as a single ONNX-traceable module.

    Inputs
    ------
    img          : [N_cams, 3, H, W]
    ranks_depth  : [N_pts] int64
    ranks_feat   : [N_pts] int64
    ranks_bev    : [N_pts] int64

    Outputs
    -------
    Flat list of head tensors (reg, height, dim, rot, vel, heatmap) × tasks.
    """

    def __init__(self, model):
        super().__init__()
        vt = model.img_view_transformer
        self.img_backbone            = model.img_backbone
        self.img_neck                = model.img_neck
        self.depth_net               = vt.depth_net
        self.D                       = vt.D
        self.out_channels            = vt.out_channels
        self.img_bev_encoder_backbone = model.img_bev_encoder_backbone
        self.img_bev_encoder_neck     = model.img_bev_encoder_neck
        self.pts_bbox_head            = model.pts_bbox_head
        self.bev_pool = OnnxBEVPool(vt.grid_size, vt.out_channels)

    def forward(self, img, ranks_depth, ranks_feat, ranks_bev):
        # ---- image encoder -------------------------------------------------
        x = self.img_backbone(img)
        x = self.img_neck(x)
        if isinstance(x, (list, tuple)):
            x = x[0]
        # depth_net: simple Conv2d for LSSViewTransformer
        x = self.depth_net(x)
        depth     = x[:, :self.D].softmax(dim=1)
        tran_feat = x[:, self.D:self.D + self.out_channels]

        # ---- bev pooling (scatter) -----------------------------------------
        bev_feat = self.bev_pool(depth, tran_feat, ranks_depth, ranks_feat, ranks_bev)

        # ---- bev encoder ---------------------------------------------------
        bev_feat = self.img_bev_encoder_backbone(bev_feat)
        bev_feat = self.img_bev_encoder_neck(bev_feat)
        if isinstance(bev_feat, (list, tuple)):
            bev_feat = bev_feat[0]

        # ---- detection head ------------------------------------------------
        outs = self.pts_bbox_head([bev_feat])
        flat = []
        for task_out in outs:
            for key in ['reg', 'height', 'dim', 'rot', 'vel', 'heatmap']:
                flat.append(task_out[0][key])
        return tuple(flat)


# ---------------------------------------------------------------------------
# Split-mode wrappers
# ---------------------------------------------------------------------------

class ImgEncoderONNX(nn.Module):
    """Image backbone + neck + depth_net → depth_softmax, tran_feat."""

    def __init__(self, model):
        super().__init__()
        vt = model.img_view_transformer
        self.img_backbone = model.img_backbone
        self.img_neck     = model.img_neck
        self.depth_net    = vt.depth_net
        self.D            = vt.D
        self.out_channels = vt.out_channels

    def forward(self, img):
        x = self.img_backbone(img)
        x = self.img_neck(x)
        if isinstance(x, (list, tuple)):
            x = x[0]
        x = self.depth_net(x)
        depth_softmax = x[:, :self.D].softmax(dim=1)
        tran_feat     = x[:, self.D:self.D + self.out_channels]
        return depth_softmax, tran_feat


class BEVDecoderONNX(nn.Module):
    """BEV backbone + neck + detection head."""

    def __init__(self, model):
        super().__init__()
        self.img_bev_encoder_backbone = model.img_bev_encoder_backbone
        self.img_bev_encoder_neck     = model.img_bev_encoder_neck
        self.pts_bbox_head            = model.pts_bbox_head

    def forward(self, bev_feat):
        x = self.img_bev_encoder_backbone(bev_feat)
        x = self.img_bev_encoder_neck(x)
        if isinstance(x, (list, tuple)):
            x = x[0]
        outs = self.pts_bbox_head([x])
        flat = []
        for task_out in outs:
            for key in ['reg', 'height', 'dim', 'rot', 'vel', 'heatmap']:
                flat.append(task_out[0][key])
        return tuple(flat)


# ---------------------------------------------------------------------------
# ONNX checker + onnxruntime verifier
# ---------------------------------------------------------------------------

def check_onnx(path):
    try:
        import onnx
        m = onnx.load(path)
        onnx.checker.check_model(m)
        print(f'  [onnx.checker] OK  →  {os.path.basename(path)}')
    except ImportError:
        print('  [onnx.checker] onnx not installed — skipped')
    except Exception as e:
        print(f'  [onnx.checker] FAILED: {e}')


def verify_onnx(path, feed_dict):
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(
            path, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
        feed = {k: v.detach().cpu().numpy() for k, v in feed_dict.items()}
        outs = sess.run(None, feed)
        for i, o in enumerate(outs):
            print(f'    output[{i}]: shape={o.shape} dtype={o.dtype}')
        print(f'  [onnxruntime] OK  →  {os.path.basename(path)}')
    except ImportError:
        print('  [onnxruntime] not installed — skipped')
    except Exception as e:
        print(f'  [onnxruntime] FAILED: {e}')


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
    # Always build the plain BEVDet (not BEVDetTRT) — we supply our own wrappers
    # Strip any trailing 'TRT' that might be in a TRT-specific config
    cfg.model.type = cfg.model.type.replace('TRT', '')
    cfg = compat_cfg(cfg)
    cfg.gpu_ids = [0]

    # ----------------------------------------------------------------- model
    cfg.model.train_cfg = None
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, args.checkpoint, map_location='cpu')

    if args.fuse_conv_bn:
        if _FUSE_AVAILABLE:
            model = fuse_module(model)
            print('[info] Conv+BN fused.')
        else:
            print('[warn] fuse_conv_bn: fuse_module not found — skipped.')

    model = model.to(device).eval()

    # --------------------------------------------------------------- inputs
    img_inputs = make_dummy_inputs(model, device)

    vt     = model.img_view_transformer
    # pre-compute BEV pool rank tensors (constant for fixed camera rig)
    coor   = vt.get_lidar_coor(*img_inputs[1:7])
    metas  = vt.voxel_pooling_prepare_v2(coor)
    ranks_bev, ranks_depth, ranks_feat, interval_starts, interval_lengths = metas

    # img for export: squeeze batch dim → [N_cams, 3, H, W]
    img_single = img_inputs[0].squeeze(0).float().contiguous()

    num_tasks   = len(model.pts_bbox_head.task_heads)
    num_outputs = num_tasks * 6
    out_names   = [f'output_{j}' for j in range(num_outputs)]

    # ================================================================ SPLIT
    if args.mode == 'split':
        # --- encoder -------------------------------------------------------
        enc_module = ImgEncoderONNX(model).to(device).eval()
        enc_path   = os.path.join(args.out_dir, args.prefix + '_img_encoder.onnx')
        print(f'\n[split] Exporting image encoder → {enc_path}')
        with torch.no_grad():
            torch.onnx.export(
                enc_module,
                (img_single,),
                enc_path,
                opset_version=args.opset,
                input_names=['img'],
                output_names=['depth_softmax', 'tran_feat'],
                dynamic_axes={'img': {0: 'N_cams'},
                              'depth_softmax': {0: 'N_cams'},
                              'tran_feat': {0: 'N_cams'}},
                do_constant_folding=True,
            )
        check_onnx(enc_path)
        if args.verify:
            verify_onnx(enc_path, {'img': img_single})

        # --- decoder -------------------------------------------------------
        dec_module = BEVDecoderONNX(model).to(device).eval()
        dec_path   = os.path.join(args.out_dir, args.prefix + '_bev_decoder.onnx')

        H_bev  = int(vt.grid_size[1])
        W_bev  = int(vt.grid_size[0])
        Z_bev  = int(vt.grid_size[2])
        C_bev  = vt.out_channels * Z_bev
        dummy_bev = torch.randn(1, C_bev, H_bev, W_bev, device=device)

        print(f'[split] Exporting BEV decoder   → {dec_path}')
        with torch.no_grad():
            torch.onnx.export(
                dec_module,
                (dummy_bev,),
                dec_path,
                opset_version=args.opset,
                input_names=['bev_feat'],
                output_names=out_names,
                do_constant_folding=True,
            )
        check_onnx(dec_path)
        if args.verify:
            verify_onnx(dec_path, {'bev_feat': dummy_bev})

        print(f'\nSplit export complete.')
        print(f'  Encoder : {enc_path}')
        print(f'  Decoder : {dec_path}')
        print(f'\nHOST-SIDE POOLING (constant rank tensors, save once):')
        print(f'  ranks_bev    shape={ranks_bev.shape}')
        print(f'  ranks_depth  shape={ranks_depth.shape}')
        print(f'  ranks_feat   shape={ranks_feat.shape}')
        _save_ranks(args.out_dir, args.prefix,
                    ranks_bev, ranks_depth, ranks_feat,
                    interval_starts, interval_lengths)

    # ============================================================== STANDARD
    else:
        full_module = BEVDetONNX(model).to(device).eval()
        full_path   = os.path.join(args.out_dir, args.prefix + '.onnx')
        print(f'\n[standard] Exporting full model → {full_path}')

        with torch.no_grad():
            torch.onnx.export(
                full_module,
                (img_single,
                 ranks_depth.long().contiguous(),
                 ranks_feat.long().contiguous(),
                 ranks_bev.long().contiguous()),
                full_path,
                opset_version=args.opset,
                input_names=['img', 'ranks_depth', 'ranks_feat', 'ranks_bev'],
                output_names=out_names,
                do_constant_folding=True,
            )
        check_onnx(full_path)
        if args.verify:
            verify_onnx(full_path, {
                'img':         img_single,
                'ranks_depth': ranks_depth.long(),
                'ranks_feat':  ranks_feat.long(),
                'ranks_bev':   ranks_bev.long(),
            })

        print(f'\nStandard export complete.')
        print(f'  Model : {full_path}')
        _save_ranks(args.out_dir, args.prefix,
                    ranks_bev, ranks_depth, ranks_feat,
                    interval_starts, interval_lengths)

    print(f'\nOutput directory: {os.path.abspath(args.out_dir)}')


def _save_ranks(out_dir, prefix,
                ranks_bev, ranks_depth, ranks_feat,
                interval_starts, interval_lengths):
    """Save the pre-computed BEV pool index tensors as .pt files."""
    torch.save({
        'ranks_bev':         ranks_bev.cpu(),
        'ranks_depth':       ranks_depth.cpu(),
        'ranks_feat':        ranks_feat.cpu(),
        'interval_starts':   interval_starts.cpu(),
        'interval_lengths':  interval_lengths.cpu(),
    }, os.path.join(out_dir, prefix + '_bev_pool_ranks.pt'))
    print(f'  Ranks   : {os.path.join(out_dir, prefix + "_bev_pool_ranks.pt")}')


if __name__ == '__main__':
    main()
