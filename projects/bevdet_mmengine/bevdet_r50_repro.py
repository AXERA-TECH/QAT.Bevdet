"""Original BEVDet-R50 float training schedule in MMEngine format.

This configuration targets the original 24-epoch nuScenes experiment. The
separate trainer provides the training loop; the companion evaluator formats
detections and optionally runs the official nuScenes metrics.
"""

point_cloud_range = [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]
class_names = [
    'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
    'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
]
data_config = dict(
    cams=['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_BACK_LEFT',
          'CAM_BACK', 'CAM_BACK_RIGHT'],
    Ncams=6,
    input_size=(256, 704),
    src_size=(900, 1600),
    resize=(-0.06, 0.11),
    rot=(-5.4, 5.4),
    flip=True,
    crop_h=(0.0, 0.0),
    resize_test=0.0,
)
grid_config = dict(
    x=(-51.2, 51.2, 0.8), y=(-51.2, 51.2, 0.8), z=(-5.0, 3.0, 8.0),
    depth=(1.0, 60.0, 1.0))
bda_aug_conf = dict(
    rot_lim=(-22.5, 22.5), scale_lim=(0.95, 1.05),
    flip_dx_ratio=0.5, flip_dy_ratio=0.5)

model = dict(
    type='BEVDetR50Smoke',
    input_size=data_config['input_size'],
    num_cameras=6,
    pool_backend='cuda',
    # auto: CUDA extension when available, otherwise Python polygon NMS.
    # Set to 'python' to force the dependency-free CPU implementation.
    backbone_pretrained=True,
    rotated_nms_backend='python',
    with_cp=True,
    grid_config=grid_config,
)

train_dataset = dict(
    ann_file='data/nuscenes/bevdetv2-nuscenes_infos_train.pkl',
    data_root='data/nuscenes',
    input_size=data_config['input_size'],
    camera_names=data_config['cams'],
    use_valid_flag=True,
    is_train=True,
    data_config=data_config,
    bda_aug_conf=bda_aug_conf,
    point_cloud_range=point_cloud_range,
)
val_dataset = dict(
    ann_file='data/nuscenes/bevdetv2-nuscenes_infos_val.pkl',
    data_root='data/nuscenes',
    input_size=data_config['input_size'],
    camera_names=data_config['cams'],
    use_valid_flag=True,
    is_train=False,
    data_config=data_config,
    bda_aug_conf=bda_aug_conf,
    point_cloud_range=point_cloud_range,
)

train_dataloader = dict(batch_size=8, num_workers=4, shuffle=True)
val_dataloader = dict(batch_size=1, num_workers=2, shuffle=False)
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=2e-4, weight_decay=1e-7),
    clip_grad=dict(max_norm=5, norm_type=2),
)
lr_schedule = dict(
    warmup='linear', warmup_iters=200, warmup_ratio=0.001,
    policy='step', step=[24], gamma=0.1)
train_cfg = dict(max_epochs=30)
ema = dict(init_updates=10560, decay=0.999)
checkpoint = dict(interval=1, max_keep_ckpts=3)
# Set enabled=True to run official nuScenes evaluation after every epoch.
# keep_best_only retains the best epoch's regular+EMA checkpoint pair.
evaluation = dict(
    enabled=False,
    interval=1,
    checkpoint='ema',
    metric='nd_score',
    rule='greater',
    keep_best_only=True,
)
log_config = dict(interval=50)
seed = 0
