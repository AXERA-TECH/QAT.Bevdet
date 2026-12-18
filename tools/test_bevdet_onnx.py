"""Test BEVDet ONNX models (split or standard) with onnxruntime.

Supports both export modes produced by export_bevdet_onnx.py:

  --mode split    (default)
    Tests bevdet_img_encoder.onnx + bevdet_bev_decoder.onnx independently,
    with a host-side numpy BEV-pool between them.  Compares every stage
    against the PyTorch reference model.

  --mode standard
    Tests the single bevdet.onnx (scatter-based pooling baked in).
    Runs the ONNX with [img, ranks_depth, ranks_feat, ranks_bev] and
    compares final detection outputs against PyTorch.

Usage
-----
# Split mode (default):
python tools/test_bevdet_onnx.py \\
    configs/bevdet/bevdet-r50.py  checkpoint.pth

# Standard mode (single ONNX):
python tools/test_bevdet_onnx.py \\
    configs/bevdet/bevdet-r50.py  checkpoint.pth  --mode standard

# Real camera images (6 imgs, alphabetically sorted):
python tools/test_bevdet_onnx.py \\
    configs/bevdet/bevdet-r50.py  checkpoint.pth \\
    --img-dir /path/to/6/cam/images

# Save outputs to disk for offline inspection:
python tools/test_bevdet_onnx.py \\
    configs/bevdet/bevdet-r50.py  checkpoint.pth  --save-outputs
"""

import argparse
import os
import sys

import numpy as np
import torch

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


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description='Test BEVDet ONNX (split or standard) with onnxruntime.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument('config',     help='Model config file (.py)')
    parser.add_argument('checkpoint', help='Checkpoint file (.pth)')
    parser.add_argument(
        '--mode', choices=['split', 'standard'], default='split',
        help='Export mode to test. Must match what was used during export. '
             '(default: split)')
    parser.add_argument(
        '--onnx-dir', default='./onnx_output',
        help='Directory containing the exported ONNX files. '
             '(default: ./onnx_output)')
    parser.add_argument(
        '--prefix', default='bevdet',
        help='Filename prefix used during export. (default: bevdet)')
    parser.add_argument(
        '--img-dir', default=None,
        help='Optional: directory with exactly 6 camera images (JPG/PNG), '
             'sorted alphabetically → CAM order. '
             'Random dummy inputs are used if omitted.')
    parser.add_argument(
        '--device', default='cuda:0',
        help='PyTorch device for the reference model. (default: cuda:0)')
    parser.add_argument(
        '--provider', default=None,
        help='onnxruntime execution provider '
             '(e.g. CUDAExecutionProvider, CPUExecutionProvider). '
             'Auto-detected if not set.')
    parser.add_argument(
        '--atol', type=float, default=1e-3,
        help='Absolute tolerance for comparison. (default: 1e-3)')
    parser.add_argument(
        '--rtol', type=float, default=1e-3,
        help='Relative tolerance for comparison. (default: 1e-3)')
    parser.add_argument(
        '--save-outputs', action='store_true',
        help='Save PyTorch and ONNX output tensors as .npy files in --onnx-dir.')
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Host-side BEV pool  (matches OnnxBEVPool in export_bevdet_onnx.py)
# ---------------------------------------------------------------------------

def host_bev_pool(depth_np, tran_feat_np, ranks_depth, ranks_feat, ranks_bev,
                  grid_size, out_channels):
    """Pure-numpy scatter implementation of bev_pool_v2.

    Parameters
    ----------
    depth_np     : float32 ndarray [N_cams, D, H_feat, W_feat]
    tran_feat_np : float32 ndarray [N_cams, C_out, H_feat, W_feat]
    ranks_*      : int64 ndarray   [N_pts]
    grid_size    : Tensor or sequence (X, Y, Z)
    out_channels : int

    Returns
    -------
    bev_feat : float32 ndarray [1, C_out*Z, Y, X]
    """
    X, Y, Z = int(grid_size[0]), int(grid_size[1]), int(grid_size[2])
    C = out_channels

    depth_flat = depth_np.reshape(-1)                              # [N*D*H*W]
    feat_flat  = tran_feat_np.transpose(0, 2, 3, 1).reshape(-1, C)  # [N*H*W, C]

    depth_pts = depth_flat[ranks_depth]           # [N_pts]
    feat_pts  = feat_flat[ranks_feat]             # [N_pts, C]
    weighted  = feat_pts * depth_pts[:, None]     # [N_pts, C]

    bev_flat = np.zeros((Z * Y * X, C), dtype=np.float32)
    np.add.at(bev_flat, ranks_bev, weighted)

    bev = bev_flat.reshape(Z, Y, X, C).transpose(3, 0, 1, 2)  # [C, Z, Y, X]
    bev = bev.reshape(C * Z, Y, X)[None]                       # [1, C*Z, Y, X]
    return bev


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

HEAD_KEYS = ['reg', 'height', 'dim', 'rot', 'vel', 'heatmap']


def _load_image(path, H, W):
    from PIL import Image
    img = Image.open(path).convert('RGB').resize((W, H))
    arr = np.array(img, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr  = (arr - mean) / std
    return arr.transpose(2, 0, 1)   # [3, H, W]


def _make_dummy_img(N_cams, H, W):
    return np.random.randn(N_cams, 3, H, W).astype(np.float32)


def _cosine_sim(a, b):
    a_f = a.flatten().astype(np.float64)
    b_f = b.flatten().astype(np.float64)
    denom = np.linalg.norm(a_f) * np.linalg.norm(b_f)
    return float(np.dot(a_f, b_f) / denom) if denom != 0 else float('nan')


def _compare(name, pt, ort, atol, rtol, verbose=True):
    diff    = np.abs(pt.astype(np.float32) - ort.astype(np.float32))
    max_ae  = float(diff.max())
    mean_ae = float(diff.mean())
    cos_sim = _cosine_sim(pt, ort)
    close   = bool(np.allclose(pt, ort, atol=atol, rtol=rtol))
    mark    = '✅' if close else '⚠️ '
    if verbose:
        print(f'  {mark} {name:32s}  shape={str(pt.shape):22s}  '
              f'max_ae={max_ae:.2e}  mean_ae={mean_ae:.2e}  '
              f'cos={cos_sim:.6f}  {"PASS" if close else "FAIL"}')
    else:
        print(f'  {mark} {name:32s}  max_ae={max_ae:.2e}  '
              f'{"PASS" if close else "FAIL"}')
    return close


def _build_pt_img_inputs(model, img_tensor, device):
    """Identity calibration matrices — same as the export script dummy."""
    vt = model.img_view_transformer
    H_feat, W_feat = vt.frustum.shape[1], vt.frustum.shape[2]
    ds = vt.downsample
    H_in, W_in = H_feat * ds, W_feat * ds
    N, B = img_tensor.shape[0], 1

    img        = img_tensor.unsqueeze(0)
    rots       = torch.eye(3, device=device).view(1,1,3,3).expand(B,N,3,3).clone()
    trans      = torch.zeros(B, N, 3, device=device)
    intrins    = torch.zeros(B, N, 3, 3, device=device)
    intrins[:,:,0,0] = 1000.; intrins[:,:,1,1] = 1000.
    intrins[:,:,0,2] = W_in / 2.; intrins[:,:,1,2] = H_in / 2.
    intrins[:,:,2,2] = 1.
    post_rots  = torch.eye(3, device=device).view(1,1,3,3).expand(B,N,3,3).clone()
    post_trans = torch.zeros(B, N, 3, device=device)
    bda        = torch.eye(3, device=device).view(1,3,3).expand(B,3,3).clone()
    return [img, rots, trans, intrins, post_rots, post_trans, bda]


def _pt_bev_pool(model, pt_depth, pt_tran, img_tensor, device):
    """Run the CUDA bev_pool_v2 reference with identity calibration."""
    vt = model.img_view_transformer
    H_feat, W_feat = vt.frustum.shape[1], vt.frustum.shape[2]
    out_channels = vt.out_channels
    grid_size    = vt.grid_size
    N_cams = img_tensor.shape[0]
    B = 1

    img_inputs_pt = _build_pt_img_inputs(model, img_tensor, device)
    with torch.no_grad():
        coor  = vt.get_lidar_coor(*img_inputs_pt[1:7])
        metas = vt.voxel_pooling_prepare_v2(coor)
    rb, rd, rf, iv_s, iv_l = metas

    depth_v = pt_depth.view(B, N_cams, vt.D, H_feat, W_feat)
    feat_v  = pt_tran.view(B, N_cams, out_channels, H_feat, W_feat)

    from mmdet3d.ops.bev_pool_v2.bev_pool import bev_pool_v2
    bev_shape = (B, int(grid_size[2]), int(grid_size[1]),
                 int(grid_size[0]), out_channels)
    feat_perm = feat_v.permute(0, 1, 3, 4, 2)  # [B,N,H,W,C]
    with torch.no_grad():
        pt_bev = bev_pool_v2(depth_v, feat_perm, rd, rf, rb,
                             bev_shape, iv_s, iv_l)
    pt_bev = torch.cat(pt_bev.unbind(dim=2), dim=1)  # [B, C*Z, Y, X]
    return pt_bev


# ---------------------------------------------------------------------------
# PyTorch reference helpers
# ---------------------------------------------------------------------------

@torch.no_grad()
def pt_img_encoder(model, img_tensor):
    vt = model.img_view_transformer
    x  = model.img_backbone(img_tensor)
    x  = model.img_neck(x)
    if isinstance(x, (list, tuple)):
        x = x[0]
    x = vt.depth_net(x)
    return x[:, :vt.D].softmax(dim=1), x[:, vt.D:vt.D + vt.out_channels]


@torch.no_grad()
def pt_bev_decoder(model, bev_feat):
    x = model.img_bev_encoder_backbone(bev_feat)
    x = model.img_bev_encoder_neck(x)
    if isinstance(x, (list, tuple)):
        x = x[0]
    outs = model.pts_bbox_head([x])
    flat = []
    for task_out in outs:
        for key in HEAD_KEYS:
            flat.append(task_out[0][key])
    return flat


@torch.no_grad()
def pt_full_forward(model, img_tensor, ranks_depth, ranks_feat, ranks_bev, device):
    """Full forward pass mirroring BEVDetONNX (standard mode)."""
    from tools.export_bevdet_onnx import OnnxBEVPool
    vt = model.img_view_transformer

    x = model.img_backbone(img_tensor)
    x = model.img_neck(x)
    if isinstance(x, (list, tuple)):
        x = x[0]
    x = vt.depth_net(x)
    depth     = x[:, :vt.D].softmax(dim=1)
    tran_feat = x[:, vt.D:vt.D + vt.out_channels]

    bev_pool = OnnxBEVPool(vt.grid_size, vt.out_channels).to(device)
    bev_feat = bev_pool(depth, tran_feat,
                        ranks_depth.to(device).long(),
                        ranks_feat.to(device).long(),
                        ranks_bev.to(device).long())

    x = model.img_bev_encoder_backbone(bev_feat)
    x = model.img_bev_encoder_neck(x)
    if isinstance(x, (list, tuple)):
        x = x[0]
    outs = model.pts_bbox_head([x])
    flat = []
    for task_out in outs:
        for key in HEAD_KEYS:
            flat.append(task_out[0][key])
    return flat


def _save_outputs(save_dir, mode, pt_outs, ort_outs, num_tasks):
    os.makedirs(save_dir, exist_ok=True)
    for task_id in range(num_tasks):
        for kid, key in enumerate(HEAD_KEYS):
            idx = task_id * 6 + kid
            np.save(os.path.join(save_dir, f'pt_task{task_id}_{key}.npy'),
                    pt_outs[idx].cpu().numpy())
            np.save(os.path.join(save_dir, f'ort_task{task_id}_{key}.npy'),
                    ort_outs[idx])
    print(f'[save] Outputs written to {save_dir}')


# ---------------------------------------------------------------------------
# Test: split mode
# ---------------------------------------------------------------------------

def test_split(model, img_np, img_tensor, device,
               enc_sess, dec_sess, ranks_dict, vt,
               args, num_tasks):
    ranks_bev_np   = ranks_dict['ranks_bev'].numpy().astype(np.int64)
    ranks_depth_np = ranks_dict['ranks_depth'].numpy().astype(np.int64)
    ranks_feat_np  = ranks_dict['ranks_feat'].numpy().astype(np.int64)

    # ---- Stage 1: image encoder ----------------------------------------
    print('\n' + '='*60)
    print('STAGE 1 : Image Encoder')
    print('='*60)
    pt_depth, pt_tran = pt_img_encoder(model, img_tensor)
    ort_enc = enc_sess.run(['depth_softmax', 'tran_feat'], {'img': img_np})
    _compare('depth_softmax', pt_depth.cpu().numpy(), ort_enc[0], args.atol, args.rtol)
    _compare('tran_feat',     pt_tran.cpu().numpy(),  ort_enc[1], args.atol, args.rtol)

    # ---- Host BEV pool --------------------------------------------------
    print('\n' + '='*60)
    print('HOST BEV POOL (numpy scatter)')
    print('='*60)
    bev_np = host_bev_pool(ort_enc[0], ort_enc[1],
                           ranks_depth_np, ranks_feat_np, ranks_bev_np,
                           vt.grid_size, vt.out_channels)
    print(f'  bev_feat shape : {bev_np.shape}')
    pt_bev = _pt_bev_pool(model, pt_depth, pt_tran, img_tensor, device)
    _compare('bev_feat (pool)', pt_bev.cpu().numpy(), bev_np, atol=5e-3, rtol=1e-2)

    # ---- Stage 2: BEV decoder -------------------------------------------
    print('\n' + '='*60)
    print('STAGE 2 : BEV Decoder')
    print('='*60)
    out_names = [f'output_{j}' for j in range(num_tasks * 6)]
    pt_outs   = pt_bev_decoder(model, pt_bev.to(device))
    ort_outs  = dec_sess.run(out_names, {'bev_feat': bev_np})

    all_ok = True
    for task_id in range(num_tasks):
        for kid, key in enumerate(HEAD_KEYS):
            idx = task_id * 6 + kid
            ok  = _compare(f'task{task_id}/{key}',
                           pt_outs[idx].cpu().numpy(), ort_outs[idx],
                           args.atol, args.rtol, verbose=False)
            all_ok = all_ok and ok

    return pt_outs, ort_outs, all_ok


# ---------------------------------------------------------------------------
# Test: standard mode
# ---------------------------------------------------------------------------

def test_standard(model, img_np, img_tensor, device,
                  full_sess, ranks_dict, vt,
                  args, num_tasks):
    ranks_bev   = ranks_dict['ranks_bev']
    ranks_depth = ranks_dict['ranks_depth']
    ranks_feat  = ranks_dict['ranks_feat']

    # ---- PyTorch reference (same scatter pool as export) ----------------
    print('\n' + '='*60)
    print('FULL FORWARD (standard, scatter pool)')
    print('='*60)
    pt_outs = pt_full_forward(model, img_tensor,
                              ranks_depth, ranks_feat, ranks_bev, device)

    # ---- ONNX -----------------------------------------------------------
    out_names = [f'output_{j}' for j in range(num_tasks * 6)]
    ort_outs  = full_sess.run(out_names, {
        'img':         img_np,
        'ranks_depth': ranks_depth.numpy().astype(np.int64),
        'ranks_feat':  ranks_feat.numpy().astype(np.int64),
        'ranks_bev':   ranks_bev.numpy().astype(np.int64),
    })

    all_ok = True
    for task_id in range(num_tasks):
        for kid, key in enumerate(HEAD_KEYS):
            idx = task_id * 6 + kid
            ok  = _compare(f'task{task_id}/{key}',
                           pt_outs[idx].cpu().numpy(), ort_outs[idx],
                           args.atol, args.rtol, verbose=False)
            all_ok = all_ok and ok

    return pt_outs, ort_outs, all_ok


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    try:
        import onnxruntime as ort
    except ImportError:
        print('[ERROR] onnxruntime not installed.\n'
              '        pip install onnxruntime-gpu  (or onnxruntime)')
        sys.exit(1)

    # ---------------------------------------------------------------- paths
    ranks_path = os.path.join(args.onnx_dir, args.prefix + '_bev_pool_ranks.pt')

    if args.mode == 'split':
        enc_path = os.path.join(args.onnx_dir, args.prefix + '_img_encoder.onnx')
        dec_path = os.path.join(args.onnx_dir, args.prefix + '_bev_decoder.onnx')
        required = [enc_path, dec_path, ranks_path]
    else:  # standard
        full_path = os.path.join(args.onnx_dir, args.prefix + '.onnx')
        required  = [full_path, ranks_path]

    for p in required:
        if not os.path.exists(p):
            print(f'[ERROR] File not found: {p}')
            mode_flag = '' if args.mode == 'split' else ' --mode standard'
            print(f'        Run export_bevdet_onnx.py{mode_flag} first.')
            sys.exit(1)

    # ---------------------------------------------------------- ORT sessions
    providers = ([args.provider] if args.provider
                 else ['CUDAExecutionProvider', 'CPUExecutionProvider'])
    print(f'[ort] providers: {providers}')

    if args.mode == 'split':
        enc_sess  = ort.InferenceSession(enc_path,  providers=providers)
        dec_sess  = ort.InferenceSession(dec_path,  providers=providers)
        full_sess = None
    else:
        full_sess = ort.InferenceSession(full_path, providers=providers)
        enc_sess  = dec_sess = None

    # ------------------------------------------------------------- ranks
    ranks_dict = torch.load(ranks_path, map_location='cpu')

    # ------------------------------------------------------ PyTorch model
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    cfg = Config.fromfile(args.config)
    cfg.model.pretrained = None
    cfg.model.type       = cfg.model.type.replace('TRT', '')
    cfg = compat_cfg(cfg)
    cfg.gpu_ids = [0]
    cfg.model.train_cfg = None

    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, args.checkpoint, map_location='cpu')
    model = model.to(device).eval()

    vt  = model.img_view_transformer
    H_feat, W_feat = vt.frustum.shape[1], vt.frustum.shape[2]
    ds             = vt.downsample
    H_in, W_in     = H_feat * ds, W_feat * ds
    N_cams         = 6
    num_tasks       = len(model.pts_bbox_head.task_heads)

    # ---------------------------------------------------------- input image
    if args.img_dir:
        from pathlib import Path
        img_files = sorted(
            p for p in Path(args.img_dir).iterdir()
            if p.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp'))
        if len(img_files) == N_cams:
            print(f'[info] Loading {N_cams} images from {args.img_dir}')
            img_np = np.stack(
                [_load_image(str(p), H_in, W_in) for p in img_files], axis=0)
        else:
            print(f'[WARN] Found {len(img_files)} images, expected {N_cams}.'
                  ' Falling back to dummy inputs.')
            img_np = _make_dummy_img(N_cams, H_in, W_in)
    else:
        print('[info] No --img-dir → using random dummy inputs.')
        img_np = _make_dummy_img(N_cams, H_in, W_in)

    img_tensor = torch.from_numpy(img_np).to(device)

    # ----------------------------------------------------------------- run
    if args.mode == 'split':
        pt_outs, ort_outs, all_ok = test_split(
            model, img_np, img_tensor, device,
            enc_sess, dec_sess, ranks_dict, vt,
            args, num_tasks)
    else:
        pt_outs, ort_outs, all_ok = test_standard(
            model, img_np, img_tensor, device,
            full_sess, ranks_dict, vt,
            args, num_tasks)

    # -------------------------------------------------------- final verdict
    print()
    if all_ok:
        print(f'✅  All {num_tasks * 6} head outputs PASS '
              f'(atol={args.atol}, rtol={args.rtol}).')
    else:
        print(f'⚠️  Some outputs exceed tolerance '
              f'(atol={args.atol}, rtol={args.rtol}).')

    # ------------------------------------------------------------- save
    if args.save_outputs:
        save_dir = os.path.join(args.onnx_dir, f'test_outputs_{args.mode}')
        _save_outputs(save_dir, args.mode, pt_outs, ort_outs, num_tasks)

    # -------------------------------------------------------------- summary
    print('\n' + '='*60)
    print('SUMMARY')
    print('='*60)
    print(f'  Mode         : {args.mode}')
    if args.mode == 'split':
        print(f'  Encoder ONNX : {enc_path}')
        print(f'  Decoder ONNX : {dec_path}')
    else:
        print(f'  Full ONNX    : {full_path}')
    print(f'  Ranks file   : {ranks_path}')
    print(f'  Image size   : {H_in} × {W_in}  N_cams={N_cams}')
    print(f'  BEV grid     : X={int(vt.grid_size[0])} '
          f'Y={int(vt.grid_size[1])} Z={int(vt.grid_size[2])}  '
          f'C={vt.out_channels}')
    print(f'  Tasks        : {num_tasks}')


if __name__ == '__main__':
    main()
