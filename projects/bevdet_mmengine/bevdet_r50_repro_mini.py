"""nuScenes v1.0-mini variant of the BEVDet-R50 smoke configuration.

Only the validation split changes: the mini validation PKL ships with the
repository (``data/nuscenes/mini``), so it can be used to sanity-check float,
ONNX and QAT ONNX accuracy without the full trainval annotations.
"""

_base_ = './bevdet_r50_repro.py'

val_dataset = dict(
    ann_file='data/nuscenes/mini/nuscenes_infos_val.pkl',
    data_root='data/nuscenes/mini',
    input_size=_base_.data_config['input_size'],
    camera_names=_base_.data_config['cams'],
    use_valid_flag=True,
    is_train=False,
    data_config=_base_.data_config,
    bda_aug_conf=_base_.bda_aug_conf,
    point_cloud_range=_base_.point_cloud_range,
)

val_dataloader = dict(batch_size=1, num_workers=2, shuffle=False)
