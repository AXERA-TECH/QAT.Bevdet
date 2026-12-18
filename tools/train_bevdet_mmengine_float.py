#!/usr/bin/env python3
"""Minimal multi-iteration float trainer for the MMEngine BEVDet-R50 port."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from mmengine.config import Config
from mmengine.optim import build_optim_wrapper
from mmengine.runner import set_random_seed
from torch.utils.data import DataLoader, DistributedSampler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from projects.bevdet_mmengine import (  # noqa: E402
    BEVDetR50Smoke, CBGSDataset, NuScenesBEVDetSingleBatchDataset,
    load_float_checkpoint, single_batch_collate)

CAMERA_NAMES = ('CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT',
                'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT')


def parse_args():
    parser = argparse.ArgumentParser(
        description='Train the MMEngine BEVDet-R50 float baseline')
    parser.add_argument(
        '--config',
        default=str(ROOT / 'projects/bevdet_mmengine/smoke_config.py'))
    parser.add_argument('--ann-file', default=None)
    parser.add_argument('--data-root', default=None)
    parser.add_argument('--work-dir', default=None)
    parser.add_argument('--load-from', default=None)
    parser.add_argument('--resume-from', default=None)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--launcher', choices=['none', 'pytorch'], default='none')
    parser.add_argument('--local_rank', '--local-rank', type=int, default=0)
    parser.add_argument('--pool-backend', choices=['reference', 'cuda'],
                        default=None)
    parser.add_argument('--no-with-cp', action='store_true',
                        help='Disable backbone gradient checkpointing to trade '
                             'VRAM for throughput (default: follow config).')
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--max-iters', type=int, default=None,
                        help='Optional global iteration limit for smoke runs.')
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--num-workers', type=int, default=None)
    parser.add_argument('--log-interval', type=int, default=None)
    parser.add_argument('--save-interval', type=int, default=None)
    parser.add_argument('--seed', type=int, default=0)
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


def format_duration(seconds):
    """Format an ETA as hours:minutes:seconds."""
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f'{hours:02d}:{minutes:02d}:{seconds:02d}'


class ModelEMA:
    def __init__(self, model, decay=0.999, updates=0):
        self.model = copy.deepcopy(model).eval()
        self.updates = updates
        self.decay_rate = decay
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def update(self, model):
        self.updates += 1
        decay = self.decay_rate * (1 - math.exp(-self.updates / 2000))
        source = model.state_dict()
        with torch.no_grad():
            for key, value in self.model.state_dict().items():
                if value.dtype.is_floating_point:
                    value.mul_(decay).add_(source[key].detach(),
                                           alpha=1 - decay)


def save_checkpoint(path: Path, model, optim_wrapper, ema, epoch: int,
                    iteration: int, cfg: Config) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(
        dict(
            meta=dict(epoch=epoch, iteration=iteration,
                      config=cfg.pretty_text),
            state_dict=model.state_dict(),
            optimizer=optim_wrapper.state_dict(),
            ema_state_dict=ema.model.state_dict() if ema else None,
            ema_updates=ema.updates if ema else 0,
        ), temporary)
    os.replace(temporary, path)


def resume_checkpoint(path: str, model, optim_wrapper, ema, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    optim_wrapper.load_state_dict(checkpoint['optimizer'])
    if ema and checkpoint.get('ema_state_dict') is not None:
        ema.model.load_state_dict(checkpoint['ema_state_dict'], strict=True)
        ema.updates = int(checkpoint.get('ema_updates', 0))
    meta = checkpoint.get('meta', {})
    return int(meta.get('epoch', 0)), int(meta.get('iteration', 0))


def remove_non_best_checkpoints(work_dir: Path, best_epoch: int) -> None:
    """Keep the regular and EMA checkpoints belonging to the best epoch."""
    keep = {f'epoch_{best_epoch}.pth', f'epoch_{best_epoch}_ema.pth'}
    for path in work_dir.glob('epoch_*.pth'):
        if path.name not in keep:
            path.unlink()
            print(f'Removed non-best checkpoint: {path}')


def main():
    args = parse_args()
    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    distributed = args.launcher != 'none' or world_size > 1
    if distributed and not dist.is_initialized():
        if 'LOCAL_RANK' in os.environ:
            args.local_rank = int(os.environ['LOCAL_RANK'])
        dist.init_process_group(backend='nccl' if torch.cuda.is_available() else 'gloo',
                               init_method='env://')
        world_size = dist.get_world_size()
    rank = dist.get_rank() if distributed else 0
    if args.load_from and args.resume_from:
        raise ValueError('--load-from and --resume-from are mutually exclusive')
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but torch.cuda.is_available() '
                           'is False')
    set_random_seed(args.seed)
    if distributed and torch.cuda.is_available():
        torch.cuda.set_device(args.local_rank)
        device = torch.device('cuda', args.local_rank)
    else:
        device = torch.device(args.device)
    cfg = Config.fromfile(args.config)
    train_dataset_cfg = dict(cfg.get('train_dataset', {}))
    ann_file = args.ann_file or train_dataset_cfg.get(
        'ann_file', 'data/nuscenes/bevdetv2-nuscenes_infos_train.pkl')
    data_root = args.data_root or train_dataset_cfg.get(
        'data_root', str(ROOT / 'data/nuscenes'))
    work_dir = Path(args.work_dir or cfg.get(
        'work_dir', ROOT / 'work_dirs/bevdet-r50-mmengine-float'))
    epochs = args.epochs or cfg.get('train_cfg', {}).get('max_epochs', 1)
    batch_size = args.batch_size or cfg.get('train_dataloader', {}).get(
        'batch_size', 1)
    num_workers = (args.num_workers if args.num_workers is not None else
                   cfg.get('train_dataloader', {}).get('num_workers', 0))
    log_interval = args.log_interval or cfg.get('log_config', {}).get(
        'interval', 10)
    save_interval = args.save_interval or cfg.get('checkpoint', {}).get(
        'interval', 1)
    evaluation_cfg = dict(cfg.get('evaluation', {}))
    evaluate_enabled = evaluation_cfg.get('enabled', False)
    evaluation_interval = evaluation_cfg.get('interval', 1)
    evaluation_metric = evaluation_cfg.get('metric', 'nd_score')
    evaluation_rule = evaluation_cfg.get('rule', 'greater')
    checkpoint_type = evaluation_cfg.get('checkpoint', 'ema')
    if evaluation_metric not in ('nd_score', 'mean_ap'):
        raise ValueError('evaluation.metric must be nd_score or mean_ap')
    if evaluation_rule not in ('greater', 'less'):
        raise ValueError('evaluation.rule must be greater or less')
    if checkpoint_type not in ('ema', 'regular'):
        raise ValueError('evaluation.checkpoint must be ema or regular')
    model_cfg = dict(cfg.model)
    model_cfg.pop('type')
    model_cfg['pool_backend'] = args.pool_backend or model_cfg.get(
        'pool_backend', 'reference')
    if args.no_with_cp:
        model_cfg['with_cp'] = False
    model = BEVDetR50Smoke(**model_cfg).to(device).train()
    if args.load_from:
        report = load_float_checkpoint(model, args.load_from)
        if rank == 0:
            print(f'Loaded float checkpoint: {report["keys"]} exact keys')
    base_model = model
    ema_cfg = cfg.get('ema', None)
    ema = (ModelEMA(base_model, decay=ema_cfg.get('decay', 0.999),
                    updates=ema_cfg.get('init_updates', 0))
           if ema_cfg else None)
    if distributed:
        model = DistributedDataParallel(model, device_ids=[args.local_rank]
                                        if device.type == 'cuda' else None)
    optim_wrapper = build_optim_wrapper(model, cfg.optim_wrapper)

    start_epoch, iteration = 0, 0
    if args.resume_from:
        start_epoch, iteration = resume_checkpoint(
            args.resume_from, base_model, optim_wrapper, ema, device)
        if rank == 0:
            print(f'Resumed epoch={start_epoch}, iteration={iteration}')

    train_dataset_cfg.setdefault('input_size', base_model.input_size)
    train_dataset_cfg.setdefault('camera_names', CAMERA_NAMES)
    use_cbgs = train_dataset_cfg.pop('cbgs', False)
    dataset = NuScenesBEVDetSingleBatchDataset(
        ann_file=ann_file,
        data_root=data_root,
        **{key: value for key, value in train_dataset_cfg.items()
           if key not in ('ann_file', 'data_root')})
    if use_cbgs:
        dataset = CBGSDataset(dataset)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank,
                                 shuffle=True) if distributed else None
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=device.type == 'cuda',
        persistent_workers=num_workers > 0,
        collate_fn=single_batch_collate)
    if rank == 0:
        work_dir.mkdir(parents=True, exist_ok=True)
        print(f'Training samples={len(dataset)}, batches/epoch={len(loader)}, '
              f'cbgs={use_cbgs}, '
              f'device={device}, world_size={world_size}, pool={model_cfg["pool_backend"]}')
    total_iterations = epochs * len(loader)
    if args.max_iters is not None:
        total_iterations = min(total_iterations, args.max_iters)
    training_start = time.perf_counter()

    history_path = work_dir / 'eval_history.json'
    evaluation_history = []
    best_epoch, best_score = None, None
    if rank == 0 and history_path.is_file():
        evaluation_history = json.loads(history_path.read_text(encoding='utf-8'))
        if evaluation_history:
            select = max if evaluation_rule == 'greater' else min
            best_record = select(
                evaluation_history, key=lambda record: record[evaluation_metric])
            best_epoch = int(best_record['epoch'])
            best_score = float(best_record[evaluation_metric])

    schedule = cfg.get('lr_schedule', {})
    base_lrs = [group['lr'] for group in optim_wrapper.optimizer.param_groups]

    def update_learning_rate(current_iteration, current_epoch):
        multiplier = schedule.get('gamma', 0.1) ** sum(
            current_epoch >= milestone for milestone in schedule.get('step', []))
        warmup_iters = schedule.get('warmup_iters', 0)
        if current_iteration < warmup_iters:
            ratio = schedule.get('warmup_ratio', 0.001)
            multiplier *= ratio + (1 - ratio) * current_iteration / warmup_iters
        for group, base_lr in zip(optim_wrapper.optimizer.param_groups, base_lrs):
            group['lr'] = base_lr * multiplier

    stop = False
    for epoch in range(start_epoch, epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        epoch_start = time.perf_counter()
        for batch_index, batch in enumerate(loader):
            batch = move_to_device(batch, device)
            update_learning_rate(iteration, epoch)
            optim_wrapper.zero_grad()
            losses = model(**batch, mode='loss')
            total_loss = sum(losses.values())
            if not torch.isfinite(total_loss):
                raise RuntimeError(
                    f'Non-finite loss at iteration {iteration}: '
                    f'{total_loss.detach().item()}')
            optim_wrapper.backward(total_loss)
            optim_wrapper.step()
            if ema:
                ema.update(base_model)
            iteration += 1
            if iteration == 1 or iteration % log_interval == 0:
                logged_loss = total_loss.detach().clone()
                if distributed:
                    dist.all_reduce(logged_loss, op=dist.ReduceOp.SUM)
                    logged_loss /= world_size
                if rank == 0:
                    elapsed = time.perf_counter() - training_start
                    remaining = (elapsed / iteration *
                                 max(0, total_iterations - iteration))
                    print(f'epoch={epoch + 1}/{epochs} '
                          f'iter={iteration} batch={batch_index + 1}/{len(loader)} '
                          f'loss={logged_loss.item():.6f} '
                          f'lr={optim_wrapper.optimizer.param_groups[0]["lr"]:.8g} '
                          f'time={format_duration(remaining)}')
            if args.max_iters is not None and iteration >= args.max_iters:
                stop = True
                break
        completed_epoch = epoch + 1
        should_evaluate = (evaluate_enabled and
                           completed_epoch % evaluation_interval == 0)
        should_save = (completed_epoch % save_interval == 0 or stop or
                       should_evaluate)
        if should_save:
            if rank == 0:
                checkpoint_path = work_dir / f'epoch_{completed_epoch}.pth'
                save_checkpoint(checkpoint_path, model.module if distributed else model,
                                optim_wrapper, ema, completed_epoch, iteration, cfg)
                print(f'Saved checkpoint: {checkpoint_path}')
                if ema:
                    ema_path = work_dir / f'epoch_{completed_epoch}_ema.pth'
                    torch.save(dict(epoch=completed_epoch,
                                    state_dict=ema.model.state_dict(),
                                    updates=ema.updates), ema_path)
                    print(f'Saved EMA checkpoint: {ema_path}')
        if distributed:
            dist.barrier()
        # Rank 0 performs the potentially long nuScenes evaluation.  Do not
        # place the other ranks in an NCCL barrier while it runs: a full
        # validation can exceed NCCL's 10-minute watchdog timeout.  A
        # filesystem marker provides a non-collective rendezvous instead.
        eval_marker = work_dir / f'.eval_epoch_{completed_epoch}.done'
        if should_evaluate and rank == 0:
            from tools.eval_bevdet_mmengine import evaluate_model

            eval_marker.unlink(missing_ok=True)
            try:
                if checkpoint_type == 'ema':
                    if ema is None:
                        raise RuntimeError(
                            'EMA evaluation requested but ema is not configured')
                    eval_checkpoint = work_dir / f'epoch_{completed_epoch}_ema.pth'
                    eval_model = ema.model
                else:
                    eval_checkpoint = work_dir / f'epoch_{completed_epoch}.pth'
                    eval_model = base_model
                eval_dir = work_dir / 'eval' / f'epoch_{completed_epoch}'
                was_training = eval_model.training
                eval_model.eval()
                try:
                    metrics = evaluate_model(eval_model, cfg, device, eval_dir)
                finally:
                    eval_model.train(was_training)
                record = dict(epoch=completed_epoch,
                              nd_score=float(metrics['nd_score']),
                              mean_ap=float(metrics['mean_ap']),
                              checkpoint=str(eval_checkpoint))
                evaluation_history = [item for item in evaluation_history
                                      if int(item['epoch']) != completed_epoch]
                evaluation_history.append(record)
                evaluation_history.sort(key=lambda item: int(item['epoch']))
                history_path.write_text(
                    json.dumps(evaluation_history, indent=2), encoding='utf-8')
                score = record[evaluation_metric]
                improved = (best_score is None or
                            (score > best_score if evaluation_rule == 'greater'
                             else score < best_score))
                if improved:
                    previous_best = best_epoch
                    best_epoch, best_score = completed_epoch, score
                    print(f'New best epoch={best_epoch}: '
                          f'{evaluation_metric}={best_score:.6f}')
                    if previous_best is not None and previous_best != best_epoch:
                        shutil.rmtree(
                            work_dir / 'eval' / f'epoch_{previous_best}',
                            ignore_errors=True)
                else:
                    shutil.rmtree(eval_dir, ignore_errors=True)
                    print(f'Epoch {completed_epoch} did not improve best '
                          f'{evaluation_metric}={best_score:.6f}')
                if evaluation_cfg.get('keep_best_only', False):
                    remove_non_best_checkpoints(work_dir, best_epoch)
            finally:
                eval_marker.touch()
        elif should_evaluate:
            while not eval_marker.exists():
                time.sleep(1.0)
        if distributed:
            dist.barrier()
        if should_evaluate and rank == 0:
            eval_marker.unlink(missing_ok=True)
        if rank == 0:
            print(f'epoch={completed_epoch} elapsed='
                  f'{time.perf_counter() - epoch_start:.1f}s')
        if stop:
            break
    if rank == 0:
        print(f'Float training finished at iteration {iteration}.')
    if distributed:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
