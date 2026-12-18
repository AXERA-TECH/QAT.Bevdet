# 为什么 2 卡跑出来的 NDS 只有 0.2521（vs README 0.3205）

## 结论
同一份 config、同一份数据、同一套评测脚本，**唯一差异是训练时的全局 batch 与由此决定的有效学习率**：

| 项 | README 基线（原作者 08-12 那轮） | 我们第一轮（2 卡） |
|---|---|---|
| GPU 数 × bs/卡 | 4 × 8 = **32** | 2 × 8 = **16** |
| iters/epoch | **880** | 1759 |
| 30 epoch 总迭代 | **26400** | **52770** |
| optimizer lr | 2e-4（未按 batch 缩放） | 2e-4（同左） |
| 每样本有效 lr | 1× | **≈2×** |
| lr step 衰减点 | epoch 24（`step=[24]`） | 同左 |
| EMA | decay 0.999, init_updates 10560 | 同左 |
| 结果 | NDS 0.3205 / mAP 0.2757 | NDS 0.2521 / mAP 0.2089 |

> `work_dirs/bevdet-r50-mmengine-repro/epoch_30.pth` 的 `meta`：`epoch=30, iteration=26400`
> `work_dirs/repro-20261126/float/epoch_30.pth` 的 `meta`：`epoch=30, iteration=52770`
> 两者 `meta.config` 文本逐行一致（AdamW lr=2e-4 wd=1e-7 / clip_grad 5 / warmup 200 /
> ema decay 0.999 init_updates 10560 / bs 8 / with_cp True / 同一 pkl）。

### ✅ 复现结果（4 卡重训，2026-11-27 16:07 出指标）

| | NDS | mAP | 相对 README |
|---|---|---|---|
| README 基线（08-12，4 卡 × bs8） | 0.3205 | 0.2757 | — |
| **本轮 4 卡重训** | **0.3184** | **0.2671** | NDS **−0.0021（−0.65%）**、mAP −0.0086（−3.1%） |
| 第一轮 2 卡（batch 16） | 0.2521 | 0.2089 | NDS −0.0684（−21%） |

→ **复现成功**：改回 4 卡后 NDS 从 0.2521 升到 0.3184，与 README 只差 0.0021，
落在 BEVDet 单次训练的随机波动内（同配置重训常见 ±0.005）。

NDS 差的来源可完全拆开（`nd_score = (5·mAP + Σ(1−err))/10`）：

| 项 | README | 本轮 | 对 NDS 的贡献差 |
|---|---|---|---|
| mAP（权重 ×5） | 0.2757 | 0.2671 | **−0.0043**（主因） |
| mATE | 0.795 | 0.815 | −0.0020 |
| mAOE | 0.739 | 0.739 | ~0（**逐位相同**） |
| mAVE | 1.100 | 1.045 | 0（两者都 >1，该项截断为 0） |
| mAAE | 0.360 | 0.312 | **+0.0048**（本轮更好） |
| mASE | 0.280 | 0.285 | −0.0005 |
| 合计 | | | **−0.0020** |

即：mAP 略低、定位略散，但**朝向误差与基线逐位相同**、速度/属性误差反而更低。
没有任何一项是"整体等比变差"——2 卡那轮的指纹（全面变差）消失了。

## 排除项（不是这些原因）
- **ImageNet 预训练确实加载**：epoch_1 的 conv1 与 torchvision resnet50-IMAGENET1K_V1 的
  cosine = 0.9989（原作者 0.9992）；layer4.2.conv3 分别 0.9614 / 0.9521。
- **评测链路本身没问题**：用同一份 `epoch_30_ema.pth`，作者 17:05 测出 0.3205；
  仓库里 `eval-python-nms` / `eval-rotated-nms-cuda` / `bevdet-mmengine-onnx-eval` 三条路径
  都是 0.3205（NMS 后端、PyTorch vs ORT 都不影响）。
- **不是几何/管线 bug**：误差构成是"整体等比变差"，不是某一项异常。

## 误差构成对比（说明是"收敛不足"）
| run | NDS | mAP | trans | scale | orient | vel | attr | car@0.5 | car@2.0 | ped@2.0 | barrier@2.0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| author 30ep | 0.3205 | 0.2757 | 0.795 | 0.280 | 0.739 | 1.100 | 0.360 | 0.1061 | 0.602 | 0.390 | 0.519 |
| **ours 2GPU 30ep** | 0.2521 | 0.2089 | 0.903 | 0.294 | 0.948 | 1.136 | 0.379 | 0.0443 | 0.517 | 0.308 | 0.393 |
| **ours 4GPU 30ep** | **0.3184** | **0.2671** | 0.815 | 0.285 | 0.739 | 1.045 | 0.312 | 0.0860 | 0.597 | 0.383 | 0.538 |
| author 早期(08-05) | 0.2493 | 0.2078 | 0.885 | 0.291 | 0.977 | 1.181 | 0.392 | 0.0515 | 0.505 | 0.309 | 0.367 |
| author QAT+ORT | 0.3101 | 0.2633 | 0.807 | 0.291 | 0.756 | 1.131 | 0.362 | 0.0882 | 0.587 | 0.372 | 0.497 |

我们的 0.2521 与原作者"早期档位 0.2493"几乎逐项重合 → 相当于只跑到了约 2/3 的收敛进度
（trans_err 0.903 vs 0.795、orient_err 0.948 vs 0.739 是定位/朝向整体变差，典型欠收敛）。
另外 conv1 相对 ImageNet 权重的漂移：ours ep30 cos=0.9869 vs author 0.9941
（layer4.2: 0.4028 vs 0.5561），也说明我们每步"走得更狠"（步数翻倍 + lr 未缩放）。

## 处理
按 README 4.1 的原始命令重训（4 卡 × bs8 = 全局 32），驱动脚本 `/tmp/bevdet_repro/run_4gpu.sh`：
- 训练日志 `/tmp/bevdet_repro/run_4gpu.log`，权重 `work_dirs/repro-20261127/float/`
- 实测 world_size=4、batches/epoch=880、lr 峰值 2e-4、607.5 s/epoch → 30 ep ≈ 5 h
- 之后串行：eval-float → ONNX → ORT eval（已带 `--gpu-mem-limit-mb 30000` 修复）→ QAT 5ep
  → QAT ONNX eval → pulsar2 image/bev axmodel

### 实测时间线（2026-11-27）

| 阶段 | 起 | 止 | 耗时 | 结果 |
|---|---|---|---|---|
| 1 训练 30ep | 10:16:47 | 15:23:31 | 5h07m | iteration=26400（=880×30，与基线指纹一致），exit 0 |
| 2 eval-float（全量 6019 帧） | 15:23:31 | 16:07:25 | 43m54s | **NDS 0.3184 / mAP 0.2671** |
| 3 ONNX 导出 + verify | 16:07:25 | 16:07:48 | 23 s | `onnx_output_repro4/bevdet_mmengine.onnx`（222 MB），checker passed |
| 4 ORT 全量 eval（PyTorch + ORT 双跑） | 16:07:48 | 17:32:34 | **84m46s** | PyTorch NDS 0.318428 / **ORT NDS 0.318452**；mAP 0.267096 / 0.267114 |
| 5 QAT 5ep（首次） | 17:32:34 | **20:08:39 崩溃** | 39m49s/epoch（ep1–3 正常） | ep1 18:12、ep2 18:51、ep3 19:30 落盘正常；ep4 保存时 NFS 故障 |
| 5b QAT resume ep4–5 | 11-30 10:38:07 | 11:56:09 | **78m02s** | ep4 11:17:24、ep5 11:56:07 落盘 → QAT 5 epoch 全齐 |
| 5c 导出 full QAT ONNX | 11:56:09 | 11:57:04 | **55 s** | `onnx_output_repro4_qat/*_qat_slim.onnx`，ONNX checker passed |
| 6 QAT ONNX eval | 11:57:06 | 14:36:29 | **2h39m23s** | **NDS 0.305450 / mAP 0.252786**（1.62 s/帧，单路 ORT 三段 session） |
| 7 pulsar2 build image | 14:36:29 | 14:45:40 | 9m11s | `imageencoder.axmodel` 30.7 MB |
| 8 pulsar2 build bev | 14:45:40 | 14:49:18 | 3m38s | `bevencoder.axmodel` 27.2 MB |
| **DONE** | | **2026-11-30 14:49:18** | | 8 个阶段全部完成，exit 0 |

### 最终结果（全流程 vs README）

| 阶段 | 我们的值 | README 基线 | 差 |
|---|---|---|---|
| float PyTorch · NDS | **0.318447** | 0.3205 | **−0.00205（−0.64%）** |
| float PyTorch · mAP | **0.267121** | 0.2757 | −0.00858（−3.11%） |
| float ORT（parity） · NDS / mAP | 0.318452 / 0.267114 | — | vs PyTorch 2.4e-5 / 1.7e-5 |
| **QAT ORT · NDS** | **0.305450** | **0.3101** | **−0.00465（−1.50%）** |
| **QAT ORT · mAP** | **0.252786** | **0.2633** | **−0.01051（−3.99%）** |

量化损失（float → QAT，8-bit image/bev encoder + FP32 head/pool）：

| | NDS | mAP |
|---|---|---|
| 我们 | 0.318452 → 0.305450，**−0.01300（−4.08%）** | 0.267114 → 0.252786，−0.01433（−5.36%） |
| 作者 | 0.3205 → 0.3101，−0.0104（−3.24%） | 0.2757 → 0.2633，−0.0124（−4.50%） |

两者同一量级；我们的量化损失略大 0.8 个百分点，与 float 起点低 0.002 同向，
整体仍是"同配方、同量级"的复现，**NDS 相对误差 1.5% 以内**。

注意：`eval_bevdet_mmengine_qat_onnx.py` 的 `metrics_summary.json` 只写
`mean_ap / nd_score / eval_time`（无 TP 误差分解），因此 QAT 档无法逐项对比
mATE/mASE/mAOE，只能比 NDS/mAP。

产物清单：
- `work_dirs/repro-20261127/eval-qat-onnx/{metrics_summary.json, results_nusc.json, plots/}`
- `onnx_output_repro4_qat/imageencoder.axmodel`（30,703,039 B @ 14:45:40）
- `onnx_output_repro4_qat/bevencoder.axmodel`（27,202,652 B @ 14:49:18）
- 编译上下文 `work_dirs/repro-20261127/pulsar2/{image,bev}/build_context.json`

### ONNX 导出无损（stage 4 parity）

`tools/eval_bevdet_mmengine_onnx.py` 会把同一份 `epoch_30_ema.pth` 分别用
PyTorch 前端和 ONNXRuntime 前端各跑一遍全量 6019 帧，然后对比：

| 路径 | NDS | mAP |
|---|---|---|
| PyTorch（stage 2 独立那次） | 0.318447 | 0.267121 |
| PyTorch（stage 4 内） | 0.318428 | 0.267096 |
| **ONNXRuntime** | **0.318452** | **0.267114** |
| 脚本报告的 parity 差 | **0.000024** | **0.000017** |

差异量级 1e-5 ≈ 两次独立前向的浮点非确定性本身（PyTorch 自己跑两遍就差 2e-5），
所以 **ONNX 图与 PyTorch 等价**，后续 QAT 的起点是干净的。

产出：`work_dirs/repro-20261127/eval-onnx/{pytorch,onnxruntime}/`，各含
`results_nusc.json`（371 MB）、`metrics_summary.json`、`metrics_details.json`、`plots/`。

### 事故：11-27 20:08 QAT 中断（NFS 写失败，非磁盘满）

**现象**：stage 5 在 epoch 4 训练结束后保存权重时崩溃，`run_4gpu.sh` 以
`FATAL: qat training failed` 退出，stage 6/7/8 因此从未执行；此后 2.5 天无人推进。

```
qat epoch=4/5 iter=14050 batch=3499/3517 loss=11.081087 ... eta=00:39:02
Saved QAT checkpoint: .../qat/epoch_4.pth
Traceback ... torch.save(dict(...))  -> ema 保存
RuntimeError: File .../qat/epoch_4_ema.pth cannot be opened.
```

**排查结论（不是磁盘满、不是代码 bug）**：

| 检查 | 结果 |
|---|---|
| `df -h /home` | 20T 总量，用 18T，**剩 2.3T（89%）** → 空间充足 |
| `df -i /home` | inode 用 1% → 充足 |
| 2 GB 写测试到 `work_dirs/repro-20261127/_iotest` | **成功，407 MB/s** → 现在写入正常 |
| `epoch_4.pth` 大小 | **245,903,360 B**，而 ep1–3 都是 894,575,245 B → **被截断** |
| `torch.load('epoch_4.pth')` | `PytorchStreamReader failed ... failed finding central directory` → **损坏** |
| `epoch_3.pth` / `epoch_3_ema.pth` | 均可加载，1992 keys，`meta={'epoch':3,'iteration':10551}`，`ema_updates=21111` → **完整** |

即：11-27 20:08 时 `/home`（NFS `10.122.89.54:/ifs/car_home`）短暂无响应或丢写，
`torch.save` 写 ep4 时被截断，紧接着 ema 文件的 `open()` 直接失败。是**存储侧瞬时故障**，
环境已自行恢复。

**处置**：
1. 损坏的 `epoch_4.pth` 移到 `/tmp/bevdet_repro/quarantine/epoch_4.pth.corrupt_truncated`（保留取证，不删）
2. 用 `--resume-from work_dirs/repro-20261127/qat/epoch_3.pth` 续跑 ep4–ep5
   （脚本 `resume_qat_checkpoint` 会恢复 model / optimizer / ema_state_dict / ema_updates，
   `start_epoch=3` → 循环只跑 epoch 4、5，不会重跑前 3 轮）
3. 恢复驱动脚本 `/tmp/bevdet_repro/resume_stage5_8.sh`：5b(resume) → 6(QAT ONNX eval) → 7/8(pulsar2)，
   日志 `/tmp/bevdet_repro/run_resume.log`，`PYTHONUNBUFFERED=1`（这次不会被 stdout 缓冲骗了）

### 顺带确认的两件事

1. **eval 阶段日志长时间无输出不是卡住**：`tools/eval_bevdet_mmengine.py` 每 10 帧
   `print(f'predicted {n}/{total}')`，但 stdout 重定向到文件时是块缓冲（4–8 KB 才 flush），
   所以 `run_4gpu.log` 里看不到进度。判断是否在推进看 **进程 RSS 增长**（results dict 在累积）
   或 CPU 时间：实测 17 min 时 RSS 1.64→1.81 GB、CPU 时间 = 墙钟的 98%，确认正常。
   需要实时进度就给 python 加 `-u` / `PYTHONUNBUFFERED=1`。
2. **GPU 利用率显示 0% 也是正常的**：config 里 `rotated_nms_backend='python'`，
   后处理 + nuScenes 格式转换都在 CPU，GPU 只在每帧前向的几十毫秒里忙；
   实际耗时瓶颈在 CPU（98% 单核），换算约 0.44 s/帧 × 6019 帧 ≈ 44 min。

## 补充：val-loss 探针（修正上面"欠收敛"的措辞）

`/tmp/bevdet_repro/val_loss.py` 把 checkpoint 加载进同一模型、在同一 val 子集（前 200 帧、
`shuffle=False`）、用同一 loss 函数算 loss，因此跨 run 可比（训练日志里的 loss 不可比，
见下文第 3 点）。

| checkpoint | val loss (200 帧) | 备注 |
|---|---|---|
| ours 4gpu ep4（本轮） | **12.2418** | 对照 08-26 轮 ep4 = 10.8941（那轮 22–26 min/epoch，每 epoch 更新更多） |
| author 08-26 ep4 | 10.8941 | 非基准轮；ep1–21 的 checkpoint 被这轮覆盖了 |
| author 08-12 ep22 | **7.3671** | 基准轮，lr step 衰减之前 |
| author 08-12 ep30 | **7.9277** | 基准轮，NDS **0.3205** |
| ours 2gpu ep30 | **7.8077** | NDS **0.2521** |
| **ours 4GPU ep30（本轮）** | **7.7128** | NDS **0.3184**（与基线只差 0.0021） |

三个要点：
1. **loss 与 NDS 不单调**：基准轮 ep22(7.37) 的 loss 反而低于 ep30(7.93)，但 ep30 的 NDS 更高
   （ep24 lr 降 0.1× 后置信度分布更尖锐，heatmap 类 loss 变大但检测更好）。
   所以"loss 高一截"不能推断"NDS 会掉"。
2. **2 卡那轮不是"拟合不足"**：ep30 val loss 7.81 ≈ 作者的 7.93，但 NDS 0.2521 vs 0.3205。
   差距落在定位/朝向精度（trans_err 0.903 vs 0.795、orient_err 0.948 vs 0.739），即
   有效 lr≈2× 造成的优化路径差异。结论应从"欠收敛"修正为"同等拟合、更差的检测质量"。
3. **同 epoch 跨 run 比 loss 只在步数相同时有意义**：4 卡 880 步/epoch vs 2 卡 1759 步/epoch，
   同 epoch 时后者多更新一倍 → 训练日志 loss 天然更低，与"是否对齐 README"无关。

验证计划：`/tmp/bevdet_repro/watch_ep22.sh` 已 armed —— 本轮跑出 `epoch_22_ema.pth` 后
自动在同一 200 帧上算 loss，与基准轮 ep22 的 7.3671 对照；ep30 实测 **7.7128**。

**ep30 收尾核对（16:47 落盘）**：本轮 ep30 val loss **7.7128** vs 基线 7.9277（−0.215）。
两条曲线形状一致（ep22 → ep30 都上升：7.3395→7.7128 vs 7.3671→7.9277），
我们整体低 0.21（2.7%），但 official NDS 反而低 0.0021（0.3184 vs 0.3205）。

→ **最终确认：val loss 不能用来给 BEVDet checkpoint 排序**（本轮 loss 更低、NDS 更低）。
loss 只用来做"训练轨迹是否复刻成功"的过程核对；结论只认 official metrics。

**验证结果（14:47 首测 + 15:20 配对复核）**：

前 200 帧同口径 val loss：

| | val loss (前 200 帧) |
|---|---|
| 本轮 `epoch_22_ema`（4 卡，26400 步轨迹） | **7.3395** |
| 基准轮 `epoch_22_ema`（08-12，NDS 0.3205 那条血统） | **7.3671** |
| 差 | −0.028 |

扩到 300 帧、逐帧**配对**检验（`/tmp/bevdet_repro/pair_val_loss.py`，同一帧上算两个模型的差）：

| 指标 | 值 |
|---|---|
| mean loss A（本轮） | 7.3052（逐帧 sd 4.773） |
| mean loss B（基准轮） | 7.2770（逐帧 sd 4.781） |
| **配对平均差 A−B** | **+0.0283** |
| 差值的 sd / stderr | 0.851 / **0.049** |
| **配对 t** | **+0.58**（\|t\|<2 → 无显著差异） |
| 95% CI | **[−0.068, +0.125]（含 0）** |
| 逐帧相关 corr(A,B) | **0.9841** |
| （参考）未配对 stderr | 0.390 → 配对把噪声压掉 8 倍 |

要点：
1. 200 帧时的 −0.028 在 300 帧变成 **+0.028**（符号翻转）→ 这点差异就是子集噪声，
   不是"我们更好/更差"。
2. 逐帧相关 0.984 → 两个模型对每一帧的难度判断几乎同步，说明学到的是同一套表示。
3. 旁证：lr step 按配置 `step=[24]` 在 ep24 触发（日志 `lr=0.0002` → `lr=2e-05`）。

→ 结论：本轮第 22 epoch 与 README 基准轮**统计上不可区分**，训练轨迹复刻成功。
ep30 预期 ~7.9、NDS 0.31–0.32。

注：训练日志里打印的 batch loss 不能用来做这个对比 —— 作者没留训练日志，且它含随机增广、
每个 batch 是 32 个样本；只有"固定子集 + 固定顺序 + EMA 权重 + eval 模式"的 val loss 可比。

## 基准轮身份：ckpt `meta` 指纹（关键）

`epoch_N.pth` 的 `meta` 只有 `config`/`epoch`/`iteration` 三个键（`*_ema.pth` 没有 meta），
`iteration` 就是全局 batch 的指纹。

| ckpt | mtime | iteration | 换算 | 结论 |
|---|---|---|---|---|
| `epoch_21.pth` | 08-26 18:18 | **24633** | 1173 × 21 | 3 卡（⌈28130/24⌉=1173），全局 batch 24 |
| `epoch_22.pth` | 08-12 14:35 | **19360** | 880 × 22 | 4 卡（⌈28130/32⌉=880），全局 batch 32 |
| `epoch_30.pth` | 08-12 16:46 | **26400** | 880 × 30 | 4 卡 ← README 0.3205/0.2757 的权重 |

所以 `work_dirs/bevdet-r50-mmengine-repro` 混了两轮：

- **08-12 轮（基准血统，4 卡）**：16 min/epoch，跑到 30 epoch，产出 README 指标；
- **08-26 轮（3 卡，非基准）**：25 min/epoch，只跑到 ep21 就停了，**覆盖了 ep1–21 的 ckpt**。

→ 目录里只有 `ep22..ep30` 属于基准轮，`ep1..ep21` 不能当"同 epoch 参照"（这也是为什么
上一节只能用 08-12 的 ep22/ep30 做 val-loss 锚点）。

### README 里的一个坑

README §4.1 正文是 `CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4`（4 卡），
但注释写"等价：bash train.sh（3 卡）"，而 `train.sh` 里确实是 `--nproc_per_node=3`。
两者**精度上不等价**：

| | 4 卡（README 正文 / 基准轮） | 3 卡（`train.sh` / 08-26 轮） |
|---|---|---|
| 全局 batch | 32 | 24 |
| iters/epoch | 880 | 1173 |
| 30 epoch 总步数 | 26400 | 35190 |
| 每样本有效 lr | 2e-4/32 | 2e-4/24（高 33%） |

复现基准必须用 4 卡。本轮 `run_4gpu.sh` 照抄的是 §4.1 的 4 卡命令。
