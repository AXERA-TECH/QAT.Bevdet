本仓库基于[bevdet工程](https://github.com/HuangJunJie2017/BEVDet/tree/dev2.0)，实现了qat模型训练，爱芯axmodel导出和ax650芯片平台上板验证的功能。我们从零复现 BEVDet-R50 的
`浮点 → ONNX → PT2E QAT → pulsar2 axmodel → 上板` 全流程。

| 阶段 | NDS | mAP |
| --- | --- | --- |
| 浮点 PyTorch(原版) | **0.322** | **0.278** |
| 浮点 PyTorch(本工程复现) | **0.3205** | **0.2757** |
| QAT ONNX（ORT 推理） | **0.3101** | **0.2633** |
| axmodel（AX650N 实板） | **0.3103** | **0.2637** |


## 1. 环境安装和数据准备
### 1.1 环境安装

```bash
conda create -n bevdet python=3.9 -y && conda activate bevdet

pip install -r requirements.txt
```

CUDA 加速的 BEVPool/NMS 扩展是可选的，没编译时所有命令加
`--pool-backend reference` 即可，不影响精度。

```bash
python tools/build_bev_pool_v2_ext.py build_ext --inplace
TORCH_CUDA_ARCH_LIST=8.0 python tools/build_rotated_nms_ext.py build_ext --inplace
```
---

### 1.2 数据准备

按照[nuscenes_det.md](docs/en/datasets/nuscenes_det.md)准备数据集

---

## 2. 实施步骤
### 2.1 浮点训练与评测

```bash
# 训练 30 epoch（配置内 max_epochs=30），产物 epoch_N.pth / epoch_N_ema.pth
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 \
  tools/train_bevdet_mmengine_float.py \
  --config projects/bevdet_mmengine/bevdet_r50_repro.py \
  --pool-backend cuda --batch-size 8 --num-workers 4 \
  --work-dir work_dirs/bevdet-r50-mmengine-repro

# 评测全量 val（评测/导出都用 EMA 权重）
python tools/eval_bevdet_mmengine.py \
  --config projects/bevdet_mmengine/bevdet_r50_repro.py \
  --checkpoint work_dirs/bevdet-r50-mmengine-repro/epoch_30_ema.pth \
  --device cuda:0 --pool-backend cuda \
  --output-dir work_dirs/eval-rotated-nms-cuda --version v1.0-trainval
```

> 可视化：`python tools/analysis_tools/vis.py work_dirs/eval-rotated-nms-cuda/results_nusc.json --format image --vis-frames 10`

### 2.2 导出 ONNX 并用 ORT 评测

```bash
python tools/export_bevdet_mmengine_onnx.py \
  projects/bevdet_mmengine/bevdet_r50_repro.py \
  work_dirs/bevdet-r50-mmengine-repro/epoch_30_ema.pth \
  --mode full --output-dir onnx_output_mmengine --verify

python tools/eval_bevdet_mmengine_onnx.py \
  projects/bevdet_mmengine/bevdet_r50_repro.py \
  work_dirs/bevdet-r50-mmengine-repro/epoch_30_ema.pth \
  --onnx-dir onnx_output_mmengine --device cuda:0 --provider cuda \
  --output-dir work_dirs/bevdet-mmengine-onnx-eval --version v1.0-trainval
```

`--verify` 会打印 ONNX 与 PyTorch 的输出比对，应与浮点指标一致（无损）。

### 2.3 QAT 训练 + QAT ONNX 评测

```bash
python tools/train_bevdet_mmengine_qat.py \
  --config projects/bevdet_mmengine/bevdet_r50_repro.py \
  --qat-config QAT.axera/resnet50/config.json \
  --load-from work_dirs/bevdet-r50-mmengine-repro/epoch_30_ema.pth \
  --work-dir work_dirs/bevdet-r50-mmengine-qat \
  --onnx-dir onnx_output_mmengine_qat --onnx-mode full \
  --pool-backend cuda --device cuda:0 --epochs 5

python tools/eval_bevdet_mmengine_qat_onnx.py \
  --config projects/bevdet_mmengine/bevdet_r50_repro.py \
  --onnx-dir onnx_output_mmengine_qat --prefix bevdet_mmengine_qat \
  --device cuda:0 --provider CUDAExecutionProvider --pool-backend cuda \
  --output-dir work_dirs/bevdet-r50-mmengine-qat-onnx-eval --version v1.0-trainval
```

### 2.4 编译 axmodel（pulsar2 build）

```bash
export NPU_CODEBASE=/path/to/npu-codebase   # pulsar2 工具链 checkout
tools/pulsar2_wrapper.sh version            # 期望打印 pulsar2 版本（≥ 3.4）

# 每个 encoder 单独编一次，产物都叫 compiled.axmodel，要改名
pulsar2 build --config QAT.axera/pulsar2/config.json \
  --input onnx_output_mmengine_qat/bevdet_mmengine_qat_image_encoder_qat_slim.onnx \
  --output_dir pulsar2_out/image
cp pulsar2_out/image/compiled.axmodel onnx_output_mmengine_qat/imageencoder.axmodel

pulsar2 build --config QAT.axera/pulsar2/config.json \
  --input onnx_output_mmengine_qat/bevdet_mmengine_qat_bev_encoder_qat_slim.onnx \
  --output_dir pulsar2_out/bev
cp pulsar2_out/bev/compiled.axmodel onnx_output_mmengine_qat/bevencoder.axmodel
```

产物：`imageencoder.axmodel` ≈ 30 MB、`bevencoder.axmodel` ≈ 26 MB。

### 2.5 上板验证（AX650N，全量 6019 帧）

板上读原始 JPEG，跑两个 encoder + numpy LSS 池化，每帧只往共享盘写一个
`stage2_out/*.npy`；训练机在同一块盘上算官方 NDS / mAP。

```bash
# ① 训练机：导出每帧标定到共享盘（6019 帧共 12 MB，板端 pooling 直接读）
S=/data/tmp/bevdet_axmodel_eval                 # 训练机与板子看到的同一块盘
python tools/eval_bevdet_mmengine_qat_axmodel.py --mode export-calib \
  --config projects/bevdet_mmengine/bevdet_r50_repro.py --cache-dir $S
# -> $S/calib/{00000..06018}.npz + layout.json

# ② 板端：只拷脚本 + 2 个 axmodel（58 MB，不传数据）
scp tools/board_bevdet_axmodel_eval.py root@<board>:/root/board_eval/tools/
scp onnx_output_mmengine_qat/imageencoder.axmodel \
    onnx_output_mmengine_qat/bevencoder.axmodel root@<board>:/root/board_eval/axmodels/

# ③ 板端：一条命令跑全量（板上 pooling，中间量不进磁盘）
#    BOARD_NUS = 板子上看到的 nuScenes 目录（NFS 挂载点，下面要有 samples/）
cd /root/board_eval
python3 tools/board_bevdet_axmodel_eval.py --mode run-nuscenes \
  --ann-file      $BOARD_NUS/bevdetv2-nuscenes_infos_val.pkl \
  --nuscenes-root $BOARD_NUS \
  --cache-dir     $S --axmodel-dir axmodels

# ④ 训练机：在同一块盘上算 NDS / mAP
python tools/eval_bevdet_mmengine_qat_axmodel.py --mode evaluate \
  --config projects/bevdet_mmengine/bevdet_r50_repro.py \
  --cache-dir $S --version v1.0-trainval \
  --output-dir work_dirs/bevdet-r50-axmodel-eval
```

---
