# PolyStrokeGraph-Net v2

本目录中的 v2 文件面向最终任务：**曲线轨迹识别提取 / ordered polyline extraction**。主输出是 `pred_polylines`，mask 和 dense centerline 只作为辅助一致性监督与评估光栅化，不再作为主任务。

## 当前正确 v2 文件清单

必须复制到项目根目录的文件：

- `polystrokegraph_net_v2.py`：v2 主模型、multi-scale curve-deformable decoder、stroke-state head、junction head、trajectory-first criterion。
- `polystrokegraph_targets.py`：共享基础 target 工具，v2 仍依赖它生成 normalized polyline、tangent、visibility 和基础 junction。
- `polystrokegraph_targets_v2.py`：v2 target 增强，生成 `gt_visibility_state / gt_visibility_conf / gt_junction_curve / gt_junction_tangent`。
- `evaluate_polystrokegraph.py`：v2 兼容的 centerline-first 验证入口，直接使用 `pred_polylines` 提取轨迹。
- `train_polystrokegraph_v2.py`：v2 单机训练入口。
- `train_polystrokegraph_v2_cluster.sh`：v2 集群训练入口。
- `curve_coordinates.py`：评估 fallback，用于 mask 转 polyline。

旧文件 `polystrokegraph_net.py / train_polystrokegraph.py / train_polystrokegraph_cluster.sh / POLYSTROKEGRAPH_README.md` 是 v1 或旧说明，可保留做 baseline，但不要用于 v2 主线训练。

## v2 核心模块

1. **StrokeContextEncoderV2**：保留高分辨率 stroke stream；可选 `--context_encoder hf` 接入 EUPE/其他 universal encoder，只作为全局上下文调制。
2. **MultiScaleCurveDeformableSampler**：point token 在 H/2、H/4、H/8、H/16 多尺度上沿曲线切向/法向采样。
3. **StrokeStateHead**：预测 visible / gap / occluded / uncertain，分离连续几何与可见 stroke。
4. **JunctionHeadV2**：预测 junction point、curve-pair relation、junction-curve membership 和 passthrough logits。
5. **Trajectory-first criterion**：`geom` 权重最高；render/dense/mask 为辅助项。

## 单机训练

### 1. Geometry stage

```bash
python train_polystrokegraph_v2.py \
  --train_dir data/train --val_dir data/val \
  --img_size 512 --batch_size 4 --epochs 60 \
  --stage geometry --num_queries 32 --polyline_points 128
```

### 2. Visible stage

```bash
python train_polystrokegraph_v2.py \
  --train_dir data/train --val_dir data/val \
  --img_size 512 --batch_size 4 --epochs 100 \
  --stage visible --resume checkpoints_polystrokegraph_v2/best.pth
```

### 3. Full stage

```bash
python train_polystrokegraph_v2.py \
  --train_dir data/train --val_dir data/val \
  --img_size 512 --batch_size 4 --epochs 120 \
  --stage full --resume checkpoints_polystrokegraph_v2/best.pth
```

## 集群训练

```bash
bash train_polystrokegraph_v2_cluster.sh
```

常用覆盖：

```bash
GPU_PROFILE=a40 \
DATA_ROOT=/path/to/dataset_split \
OUT_DIR=checkpoints_psg_v2_a40_geometry \
STAGE=geometry \
IMG_SIZE=512 \
BATCH_SIZE=4 \
ACCUM_STEPS=4 \
bash train_polystrokegraph_v2_cluster.sh
```

## EUPE / universal encoder 接入

默认不开：

```bash
--context_encoder none
```

有本地权重时再启用：

```bash
--context_encoder hf \
--context_model_name /path/to/local/eupe_or_universal_encoder \
--context_dim 768
```

注意：EUPE/universal encoder 只作为 global context adapter，不替代 high-resolution stroke stream。

## 首先观察的验证指标

优先看：

- `centerline_mae_px`
- `centerline_chamfer_px`
- `centerline_success_rate_3px / 5px`
- `extract_centerline_f1_3px / 5px`
- `curve_count_error`
- `extract_fragmentation`
- `debug_polyline_std`
- `debug_visibility_mean`

如果 geometry stage 中 `debug_polyline_std` 很低或所有曲线塌缩，先检查标注坐标归一化、`gt_polyline_valid`、学习率和 query 数量，不要急着开启 full stage。
