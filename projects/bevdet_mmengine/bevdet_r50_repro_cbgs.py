"""Original BEVDet-R50-CBGS float training schedule in MMEngine format."""

_base_ = ['./bevdet_r50_repro.py']

# Match configs/bevdet/bevdet-r50-cbgs.py: balance scenes by the categories
# they contain, then shuffle the resulting resampled dataset each epoch.
train_dataset = dict(cbgs=True)

optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=2e-4, weight_decay=1e-2),
    clip_grad=dict(max_norm=5, norm_type=2),
)
lr_schedule = dict(
    warmup='linear', warmup_iters=200, warmup_ratio=0.001,
    policy='step', step=[20], gamma=0.1)
train_cfg = dict(max_epochs=20)
