"""Configuration for a one-batch MMEngine BEVDet-R50 smoke test."""

model = dict(
    type='BEVDetR50Smoke',
    input_size=(64, 176),
    num_cameras=6,
    pool_backend='reference',
    grid_config=dict(
        x=(-16.0, 16.0, 1.0),
        y=(-16.0, 16.0, 1.0),
        z=(-5.0, 3.0, 8.0),
        depth=(1.0, 60.0, 1.0),
    ),
)

optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=2e-4, weight_decay=1e-7),
    clip_grad=dict(max_norm=5.0, norm_type=2),
)

randomness = dict(seed=0, deterministic=False)
