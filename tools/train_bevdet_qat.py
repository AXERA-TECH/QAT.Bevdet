"""BEVDet QAT Training Script
=================================
Follows the same QAT methodology as QAT.axera/resnet50/train.py but adapted
for the BEVDet model trained with the mmdet3d framework.

Key design decisions
--------------------
* BEVDet contains a custom CUDA voxel-pooling kernel (bev_pool_v2) that cannot
  be captured by ``torch.export.export_for_training``.  We therefore apply QAT
  at the **sub-module** level on the two traceable parts of the pipeline:

    1. _ImgEncoderModule   – img_backbone + img_neck + depth_net
    2. _BEVBackboneNeckModule – img_bev_encoder_backbone + img_bev_encoder_neck

  The BEV-pool step and the detection head run in fp32 (non-quantised),
  exactly as in the split-mode ONNX export.

* QAT preparation is done ONCE before the mmdet3d training loop starts.  The
  two prepared GraphModules are registered as sub-modules on the BEVDet
  instance (``_qat_img_enc``, ``_qat_bev_bb_neck``) and the model's
  ``extract_img_feat`` / ``bev_encoder`` methods are monkey-patched to route
  through them.  The normal mmdet3d EpochBasedRunner drives training.

* The full BEVDet state_dict (including the QAT sub-module weights and
  fake-quantise scale/zero-point parameters) is saved by the runner's
  CheckpointHook and is directly loadable by ``export_bevdet_qat_onnx.py``.

Usage
-----
Single GPU::

    python tools/train_bevdet_qat.py configs/bevdet/bevdet-r50-qat.py \\
        --load-from <float_checkpoint.pth>

Multi-GPU (torchrun / dist)::

    torchrun --nproc_per_node=4 tools/train_bevdet_qat.py \\
        configs/bevdet/bevdet-r50-qat.py \\
        --load-from <float_checkpoint.pth> --launcher pytorch
"""
from __future__ import division

import argparse
import copy
import os
import sys
import time
import types
import warnings
from os import path as osp

# ---------------------------------------------------------------------------
# Ensure project root is on sys.path regardless of invocation directory
# ---------------------------------------------------------------------------
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

_QAT_ROOT = os.path.join(_PROJECT_ROOT, 'QAT.axera')
if _QAT_ROOT not in sys.path:
    sys.path.insert(0, _QAT_ROOT)
 
import mmcv
import torch
import torch.distributed as dist
from mmcv import Config, DictAction
from mmcv.runner import get_dist_info, init_dist

from mmdet import __version__ as mmdet_version
from mmdet3d import __version__ as mmdet3d_version
from mmdet3d.apis import init_random_seed, train_model
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model
from mmdet3d.utils import collect_env, get_root_logger
from mmdet.apis import set_random_seed
from mmseg import __version__ as mmseg_version

try:
    from mmdet.utils import setup_multi_processes
except ImportError:
    from mmdet3d.utils import setup_multi_processes

# QAT imports (from QAT.axera)
import utils.quantized_decomposed_dequantize_per_channel  # noqa: F401  register custom op
from utils.ax_quantizer import AXQuantizer
from torch.ao.quantization.quantize_pt2e import prepare_qat_pt2e


# ---------------------------------------------------------------------------
# Traceable sub-module wrappers
# (also imported by export_bevdet_qat_onnx.py — keep the public API stable)
# ---------------------------------------------------------------------------

class _ImgEncoderModule(torch.nn.Module):
    """img_backbone + img_neck + depth_net.

    Input : img  [B*N, 3, H, W]
    Output: raw  [B*N, D + C_out, H_feat, W_feat]
    """

    def __init__(self, model):
        super().__init__()
        vt = model.img_view_transformer
        self.img_backbone = model.img_backbone
        self.img_neck     = model.img_neck
        self.depth_net    = vt.depth_net

    def forward(self, img):
        x = self.img_backbone(img)
        x = self.img_neck(x)
        if isinstance(x, (list, tuple)):
            x = x[0]
        return self.depth_net(x)


class _BEVBackboneNeckModule(torch.nn.Module):
    """img_bev_encoder_backbone + img_bev_encoder_neck (no detection head).

    Input : bev_feat  [1, C_bev, H_bev, W_bev]
    Output: bev_out   [1, C_neck_out, H_bev, W_bev]
    """

    def __init__(self, model):
        super().__init__()
        self.img_bev_encoder_backbone = model.img_bev_encoder_backbone
        self.img_bev_encoder_neck     = model.img_bev_encoder_neck

    def forward(self, bev_feat):
        x = self.img_bev_encoder_backbone(bev_feat)
        x = self.img_bev_encoder_neck(x)
        if isinstance(x, (list, tuple)):
            x = x[0]
        return x


# ---------------------------------------------------------------------------
# Example-input builders (used by both train and export scripts)
# ---------------------------------------------------------------------------

def _make_img_example_input(model, device):
    """Single fake image tensor for torch.export tracing — [N_cams, 3, H, W]."""
    vt = model.img_view_transformer
    H_feat, W_feat = vt.frustum.shape[1], vt.frustum.shape[2]
    ds = vt.downsample
    H_in, W_in = H_feat * ds, W_feat * ds
    # batch=1, N_cams=6  →  B*N = 6
    img = torch.randn(6, 3, H_in, W_in, device=device)
    return (img,)


def _make_bev_example_input(model, device):
    """Fake BEV feature tensor for torch.export tracing."""
    vt = model.img_view_transformer
    H_bev = int(vt.grid_size[1])
    W_bev = int(vt.grid_size[0])
    Z_bev = int(vt.grid_size[2])
    C_bev = vt.out_channels * Z_bev
    bev = torch.randn(1, C_bev, H_bev, W_bev, device=device)
    return (bev,)


# ---------------------------------------------------------------------------
# QAT injection
# ---------------------------------------------------------------------------

def inject_qat_into_bevdet(model, img_enc_qat, bev_bb_neck_qat, device):
    """Register QAT GraphModules on *model* and patch its forward methods.

    After this call:

    * ``model._qat_img_enc``      – prepared ImgEncoder GraphModule
    * ``model._qat_bev_bb_neck``  – prepared BEV backbone+neck GraphModule
    * ``model.extract_img_feat``  – patched to call through the QAT modules
    * ``model.bev_encoder``       – patched to call through the QAT BEV module

    The detection head and the BEV-pool kernel remain in fp32.

    Parameters
    ----------
    model            : BEVDet instance
    img_enc_qat      : prepared GraphModule (ImgEncoder)
    bev_bb_neck_qat  : prepared GraphModule (BEVBackboneNeck)
    device           : torch.device
    """
    vt   = model.img_view_transformer
    D    = vt.D
    C_out = vt.out_channels

    # Register as proper nn.Module children so their parameters are visible
    # to the optimizer and are included in state_dict.
    model.add_module('_qat_img_enc',      img_enc_qat)
    model.add_module('_qat_bev_bb_neck',  bev_bb_neck_qat)

    # ---- patch extract_img_feat ----------------------------------------
    # Original signature: extract_img_feat(self, img, img_metas, **kwargs)
    # img[0]  : [B, N, 3, H, W]
    # img[1:7]: camera geometry tensors passed unchanged to view transformer
    def _extract_img_feat(self, img, img_metas, **kwargs):
        imgs = img[0]                              # [B, N, 3, H, W]
        B, N, C, imH, imW = imgs.shape
        imgs_flat = imgs.view(B * N, C, imH, imW)

        # QAT image encoder: [B*N, D+C_out, H_f, W_f]
        raw = self._qat_img_enc(imgs_flat)
        _, _, H_f, W_f = raw.shape
        tran_feat = raw[:, D: D + C_out]           # [B*N, C_out, H_f, W_f]
        tran_feat = tran_feat.view(B, N, C_out, H_f, W_f)

        # BEV pool (fp32, CUDA kernel unchanged)
        x, depth = self.img_view_transformer([tran_feat] + img[1:7])

        # QAT BEV backbone+neck
        x = self._qat_bev_bb_neck(x)

        return [x], depth

    # ---- patch bev_encoder ---------------------------------------------
    # bev_encoder is called by BEVDet4D and some other subclasses; keep
    # the patch so those paths also go through the QAT module.
    def _bev_encoder(self, x):
        out = self._qat_bev_bb_neck(x)
        if isinstance(out, (list, tuple)):
            out = out[0]
        return out

    # Bind as instance methods (does not affect other BEVDet instances)
    model.extract_img_feat = types.MethodType(_extract_img_feat, model)
    model.bev_encoder      = types.MethodType(_bev_encoder,      model)


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description='Train BEVDet with Axera QAT')
    parser.add_argument('config', help='Train config file path')
    parser.add_argument('--work-dir',  help='Dir to save logs and models')
    parser.add_argument('--load-from',
                        help='Float checkpoint to initialise weights from')
    parser.add_argument('--resume-from',
                        help='QAT checkpoint to resume training from')
    parser.add_argument('--auto-resume', action='store_true')
    parser.add_argument('--no-validate', action='store_true')
    parser.add_argument(
        '--qat-config', default=None,
        help='Path to AXQuantizer JSON config.  '
             'Defaults to QAT.axera/resnet50/config.json relative to the '
             'project root.')
    parser.add_argument('--gpu-id', type=int, default=0)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--diff-seed', action='store_true')
    parser.add_argument('--deterministic', action='store_true')
    parser.add_argument('--options', nargs='+', action=DictAction,
                        help='(deprecated) use --cfg-options')
    parser.add_argument('--cfg-options', nargs='+', action=DictAction)
    parser.add_argument('--launcher',
                        choices=['none', 'pytorch', 'slurm', 'mpi'],
                        default='none')
    parser.add_argument('--local_rank', type=int, default=0)
    parser.add_argument('--autoscale-lr', action='store_true')
    args = parser.parse_args()

    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)
    if args.options and args.cfg_options:
        raise ValueError(
            '--options and --cfg-options cannot both be specified')
    if args.options:
        warnings.warn('--options is deprecated, use --cfg-options')
        args.cfg_options = args.options
    return args


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    cfg = Config.fromfile(args.config)
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    setup_multi_processes(cfg)

    if cfg.get('cudnn_benchmark', False):
        torch.backends.cudnn.benchmark = True

    # work_dir priority: CLI > config file > derived from config filename
    if args.work_dir is not None:
        cfg.work_dir = args.work_dir
    elif cfg.get('work_dir', None) is None:
        cfg.work_dir = osp.join('./work_dirs',
                                osp.splitext(osp.basename(args.config))[0])

    if args.load_from is not None:
        cfg.load_from = args.load_from
    if args.resume_from is not None:
        cfg.resume_from = args.resume_from
    if args.auto_resume:
        cfg.auto_resume = args.auto_resume

    cfg.gpu_ids = [args.gpu_id]

    if args.autoscale_lr:
        cfg.optimizer['lr'] = cfg.optimizer['lr'] * len(cfg.gpu_ids) / 8

    # distributed init
    if args.launcher == 'none':
        distributed = False
    else:
        distributed = True
        init_dist(args.launcher, **cfg.dist_params)
        _, world_size = get_dist_info()
        cfg.gpu_ids = range(world_size)

    mmcv.mkdir_or_exist(osp.abspath(cfg.work_dir))
    cfg.dump(osp.join(cfg.work_dir, osp.basename(args.config)))

    timestamp = time.strftime('%Y%m%d_%H%M%S', time.localtime())
    log_file  = osp.join(cfg.work_dir, f'{timestamp}.log')
    logger    = get_root_logger(
        log_file=log_file, log_level=cfg.log_level, name='mmdet')

    meta = dict()
    env_info = '\n'.join(
        [f'{k}: {v}' for k, v in collect_env().items()])
    dash = '-' * 60 + '\n'
    logger.info('Environment info:\n' + dash + env_info + '\n' + dash)
    meta['env_info'] = env_info
    meta['config']   = cfg.pretty_text
    logger.info(f'Distributed training: {distributed}')
    logger.info(f'Config:\n{cfg.pretty_text}')

    seed = init_random_seed(args.seed)
    seed = seed + dist.get_rank() if args.diff_seed else seed
    logger.info(
        f'Set random seed to {seed}, deterministic: {args.deterministic}')
    set_random_seed(seed, deterministic=args.deterministic)
    cfg.seed      = seed
    meta['seed']  = seed
    meta['exp_name'] = osp.basename(args.config)

    # ---------------------------------------------------------------- model
    model = build_model(
        cfg.model,
        train_cfg=cfg.get('train_cfg'),
        test_cfg=cfg.get('test_cfg'))
    model.init_weights()
    logger.info(f'Model:\n{model}')

    # Load float pretrained weights BEFORE QAT preparation so that the
    # fake-quantise observers start from a converged parameter set.
    if cfg.get('load_from', None):
        from mmcv.runner import load_checkpoint as _lc
        logger.info(f'Loading float checkpoint from: {cfg.load_from}')
        _lc(model, cfg.load_from, map_location='cpu')
        # Clear load_from so the runner does not try to load it again
        cfg.load_from = None

    # ---------------------------------------------------------- QAT prep
    device = (torch.device(f'cuda:{args.gpu_id}')
              if torch.cuda.is_available() else torch.device('cpu'))
    model  = model.to(device).train()

    # Resolve AXQuantizer config path
    qat_config = args.qat_config
    if qat_config is None:
        qat_config = osp.join(
            _PROJECT_ROOT, 'QAT.axera', 'resnet50', 'config.json')
    if not osp.isfile(qat_config):
        raise FileNotFoundError(
            f'QAT config not found: {qat_config}\n'
            'Provide the path via --qat-config or place config.json at '
            'QAT.axera/resnet50/config.json.')
    logger.info(f'[QAT] AXQuantizer config: {qat_config}')

    # ---- prepare ImgEncoder ----
    img_enc_module = _ImgEncoderModule(model).to(device)
    img_example    = _make_img_example_input(model, device)
    logger.info('[QAT] torch.export ImgEncoder …')
    exported_img   = torch.export.export_for_training(
        img_enc_module, img_example).module()
    img_enc_qat    = prepare_qat_pt2e(
        copy.deepcopy(exported_img), AXQuantizer(qat_config))
    torch.ao.quantization.move_exported_model_to_train(img_enc_qat)
    logger.info('[QAT] ImgEncoder prepared.')

    # ---- prepare BEV backbone+neck ----
    bev_bb_neck_module = _BEVBackboneNeckModule(model).to(device)
    bev_example        = _make_bev_example_input(model, device)
    logger.info('[QAT] torch.export BEV backbone+neck …')
    exported_bev       = torch.export.export_for_training(
        bev_bb_neck_module, bev_example).module()
    bev_bb_neck_qat    = prepare_qat_pt2e(
        copy.deepcopy(exported_bev), AXQuantizer(qat_config))
    torch.ao.quantization.move_exported_model_to_train(bev_bb_neck_qat)
    logger.info('[QAT] BEV backbone+neck prepared.')

    # Inject prepared GraphModules back into the BEVDet instance
    inject_qat_into_bevdet(model, img_enc_qat, bev_bb_neck_qat, device)
    logger.info('[QAT] QAT modules injected into BEVDet.')

    # ---------------------------------------------------------- datasets
    datasets = [build_dataset(cfg.data.train)]
    if len(cfg.workflow) == 2:
        val_dataset = copy.deepcopy(cfg.data.val)
        val_dataset.pipeline = (
            cfg.data.train.dataset.pipeline
            if 'dataset' in cfg.data.train
            else cfg.data.train.pipeline)
        val_dataset.test_mode = False
        datasets.append(build_dataset(val_dataset))

    if cfg.checkpoint_config is not None:
        cfg.checkpoint_config.meta = dict(
            mmdet_version=mmdet_version,
            mmseg_version=mmseg_version,
            mmdet3d_version=mmdet3d_version,
            config=cfg.pretty_text,
            CLASSES=datasets[0].CLASSES,
            PALETTE=(datasets[0].PALETTE
                     if hasattr(datasets[0], 'PALETTE') else None))

    model.CLASSES = datasets[0].CLASSES

    # ------------------------------------------------------------ train
    logger.info('[QAT] Starting QAT fine-tuning …')
    train_model(
        model,
        datasets,
        cfg,
        distributed=distributed,
        validate=(not args.no_validate),
        timestamp=timestamp,
        meta=meta)


if __name__ == '__main__':
    main()
