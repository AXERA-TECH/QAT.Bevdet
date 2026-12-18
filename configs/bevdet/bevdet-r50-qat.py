# Copyright (c) Phigent Robotics. All rights reserved.
# QAT fine-tuning config for BEVDet-R50.
#
# Inherits all model / dataset settings from bevdet-r50.py and overrides
# only the training hyper-parameters that are specific to QAT fine-tuning:
#   - fewer epochs  (QAT is a fine-tuning pass, not training from scratch)
#   - smaller learning rate  (1/10 of the float training LR)
#   - no lr warmup  (weights are already converged)
#   - checkpoint saved every epoch
#
# Usage
# -----
#   python tools/train_bevdet_qat.py configs/bevdet/bevdet-r50-qat.py \
#       --load-from <float_checkpoint.pth> \
#       [--qat-config QAT.axera/resnet50/config.json]

_base_ = ['./bevdet-r50.py']

# ── Optimizer ────────────────────────────────────────────────────────────────
# Use a 10× smaller LR than the float baseline (2e-4 → 2e-5).
# AdamW works well for QAT fine-tuning.
optimizer = dict(type='AdamW', lr=2e-5, weight_decay=1e-7)
optimizer_config = dict(grad_clip=dict(max_norm=5, norm_type=2))

# ── LR schedule ──────────────────────────────────────────────────────────────
# Flat LR for the entire QAT fine-tuning run (no warmup, no decay steps).
# Adjust `max_epochs` to taste; 5–10 epochs is typically sufficient.
lr_config = dict(
    policy='fixed',
)
runner = dict(type='EpochBasedRunner', max_epochs=5)

# ── Workflow ──────────────────────────────────────────────────────────────────
# Run train + val alternately so mAP is tracked each epoch.
workflow = [('train', 1), ('val', 1)]

# ── Checkpointing ─────────────────────────────────────────────────────────────
checkpoint_config = dict(interval=1, max_keep_ckpts=3)

# ── Logging ───────────────────────────────────────────────────────────────────
log_config = dict(
    interval=50,
    hooks=[
        dict(type='TextLoggerHook'),
    ])

# ── EMA ───────────────────────────────────────────────────────────────────────
# Keep the MEGVII EMA hook from the base config; it helps stabilise QAT.
# (Inherited from bevdet-r50.py via custom_hooks.)

# ── Float checkpoint to load ──────────────────────────────────────────────────
# Can be overridden on the command line with --load-from.
# load_from = 'checkpoints/bevdet-r50.pth'
