#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
cd "${PROJECT_ROOT}"

DATA_ROOT="${DATA_ROOT:-$(find "${PROJECT_ROOT}" -maxdepth 1 -type d -name '*_split' | head -n 1)}"
if [[ -z "${DATA_ROOT}" || ! -d "${DATA_ROOT}" ]]; then
  echo "[ClusterTrain] Cannot find dataset directory. Expected *_split under ${PROJECT_ROOT}."
  exit 1
fi

GPU_PROFILE="$(echo "${GPU_PROFILE:-a40}" | tr '[:upper:]' '[:lower:]')"

case "${GPU_PROFILE}" in
  v100)
    PROFILE_IMG_SIZE=512
    PROFILE_BATCH_SIZE=2
    PROFILE_ACCUM_STEPS=8
    PROFILE_NUM_WORKERS=4
    PROFILE_GRAD_CHECKPOINT=1
    PROFILE_QUERY_LAYERS=3
    PROFILE_ALIGN_TOPK=16
    PROFILE_CROSS_ATTN_TOPK=256
    PROFILE_DN_GROUPS=1
    PROFILE_MEMORY_BOTTLENECK_RATIO=0.375
    ;;
  a40)
    PROFILE_IMG_SIZE=512
    PROFILE_BATCH_SIZE=4
    PROFILE_ACCUM_STEPS=4
    PROFILE_NUM_WORKERS=4
    PROFILE_GRAD_CHECKPOINT=0
    PROFILE_QUERY_LAYERS=3
    PROFILE_ALIGN_TOPK=16
    PROFILE_CROSS_ATTN_TOPK=256
    PROFILE_DN_GROUPS=1
    PROFILE_MEMORY_BOTTLENECK_RATIO=0.375
    ;;
  a100)
    PROFILE_IMG_SIZE=640
    PROFILE_BATCH_SIZE=8
    PROFILE_ACCUM_STEPS=2
    PROFILE_NUM_WORKERS=4
    PROFILE_GRAD_CHECKPOINT=1
    PROFILE_QUERY_LAYERS=3
    PROFILE_ALIGN_TOPK=16
    PROFILE_CROSS_ATTN_TOPK=256
    PROFILE_DN_GROUPS=2
    PROFILE_MEMORY_BOTTLENECK_RATIO=0.5
    ;;
  h100)
    PROFILE_IMG_SIZE=704
    PROFILE_BATCH_SIZE=8
    PROFILE_ACCUM_STEPS=2
    PROFILE_NUM_WORKERS=4
    PROFILE_GRAD_CHECKPOINT=1
    PROFILE_QUERY_LAYERS=3
    PROFILE_ALIGN_TOPK=16
    PROFILE_CROSS_ATTN_TOPK=256
    PROFILE_DN_GROUPS=2
    PROFILE_MEMORY_BOTTLENECK_RATIO=0.5
    ;;
  *)
    echo "[ClusterTrain] Unknown GPU_PROFILE=${GPU_PROFILE}; using conservative A40-like defaults."
    PROFILE_IMG_SIZE=512
    PROFILE_BATCH_SIZE=4
    PROFILE_ACCUM_STEPS=4
    PROFILE_NUM_WORKERS=4
    PROFILE_GRAD_CHECKPOINT=0
    PROFILE_QUERY_LAYERS=3
    PROFILE_ALIGN_TOPK=16
    PROFILE_CROSS_ATTN_TOPK=256
    PROFILE_DN_GROUPS=1
    PROFILE_MEMORY_BOTTLENECK_RATIO=0.375
    ;;
esac

OUT_DIR="${OUT_DIR:-checkpoints_cluster_curve_${GPU_PROFILE}_anchored_polyline_v1}"
LOG_DIR="${LOG_DIR:-${PROJECT_ROOT}/training_logs}"
mkdir -p "${LOG_DIR}" "${OUT_DIR}"

IMG_SIZE="${IMG_SIZE:-${PROFILE_IMG_SIZE}}"
BATCH_SIZE="${BATCH_SIZE:-${PROFILE_BATCH_SIZE}}"
ACCUM_STEPS="${ACCUM_STEPS:-${PROFILE_ACCUM_STEPS}}"
NUM_WORKERS="${NUM_WORKERS:-${PROFILE_NUM_WORKERS}}"
GRAD_CHECKPOINT="${GRAD_CHECKPOINT:-${PROFILE_GRAD_CHECKPOINT}}"
QUERY_LAYERS="${QUERY_LAYERS:-${PROFILE_QUERY_LAYERS}}"
ALIGN_TOPK="${ALIGN_TOPK:-${PROFILE_ALIGN_TOPK}}"
CROSS_ATTN_TOPK="${CROSS_ATTN_TOPK:-${PROFILE_CROSS_ATTN_TOPK}}"
DN_GROUPS="${DN_GROUPS:-${PROFILE_DN_GROUPS}}"
MEMORY_BOTTLENECK_RATIO="${MEMORY_BOTTLENECK_RATIO:-${PROFILE_MEMORY_BOTTLENECK_RATIO}}"

EPOCHS="${EPOCHS:-90}"
LR="${LR:-2e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-4}"
WARMUP_EPOCHS="${WARMUP_EPOCHS:-4}"
LOSS_RAMP_EPOCHS="${LOSS_RAMP_EPOCHS:-0}"
LOSS_PROFILE="${LOSS_PROFILE:-stage1}"
GRAD_CLIP="${GRAD_CLIP:-1.0}"
NUM_QUERIES="${NUM_QUERIES:-32}"
POLYLINE_POINTS="${POLYLINE_POINTS:-128}"
POLYLINE_LOSS_WEIGHT="${POLYLINE_LOSS_WEIGHT:-15.0}"
STROKE_WIDTH="${STROKE_WIDTH:-2}"
CENTERLINE_AREA_LOSS_WEIGHT="${CENTERLINE_AREA_LOSS_WEIGHT:-0.0}"
ANCHOR_LOSS_WEIGHT="${ANCHOR_LOSS_WEIGHT:-2.0}"
QUERY_DIVERSITY_LOSS_WEIGHT="${QUERY_DIVERSITY_LOSS_WEIGHT:-0.03}"
EMA_DECAY="${EMA_DECAY:-0.997}"
MASK_LOGIT_BIAS="${MASK_LOGIT_BIAS:--2.0}"
BG_MASK_LOSS_WEIGHT="${BG_MASK_LOSS_WEIGHT:-1.2}"
EVAL_SCORE_THRESH="${EVAL_SCORE_THRESH:-0.24}"
EVAL_MASK_THRESH="${EVAL_MASK_THRESH:-0.65}"
EVAL_TOP_K="${EVAL_TOP_K:-12}"
EVAL_QUALITY_POWER="${EVAL_QUALITY_POWER:-0.60}"
USE_LEGEND_QUERIES="${USE_LEGEND_QUERIES:-0}"
USE_BATO="${USE_BATO:-0}"
USE_QUERY_ALIGN="${USE_QUERY_ALIGN:-1}"
STRICT_CURVE_LABELS="${STRICT_CURVE_LABELS:-0}"
SAVE_EVERY="${SAVE_EVERY:-10}"
LOG_EVERY="${LOG_EVERY:-10}"
MULTI_SCALE="${MULTI_SCALE:-0}"
SEED="${SEED:-42}"
RESUME="${RESUME:-}"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export OPENCV_NUM_THREADS="${OPENCV_NUM_THREADS:-0}"

ARGS=(
  python -u train.py
  --model sota
  --preset chart
  --train_dir "${DATA_ROOT}/train"
  --val_dir "${DATA_ROOT}/val"
  --output_dir "${OUT_DIR}"
  --img_size "${IMG_SIZE}"
  --batch_size "${BATCH_SIZE}"
  --accum_steps "${ACCUM_STEPS}"
  --epochs "${EPOCHS}"
  --lr "${LR}"
  --weight_decay "${WEIGHT_DECAY}"
  --warmup_epochs "${WARMUP_EPOCHS}"
  --loss_ramp_epochs "${LOSS_RAMP_EPOCHS}"
  --loss_profile "${LOSS_PROFILE}"
  --grad_clip "${GRAD_CLIP}"
  --num_workers "${NUM_WORKERS}"
  --num_queries "${NUM_QUERIES}"
  --query_layers "${QUERY_LAYERS}"
  --align_topk "${ALIGN_TOPK}"
  --cross_attn_topk "${CROSS_ATTN_TOPK}"
  --dn_groups "${DN_GROUPS}"
  --memory_bottleneck_ratio "${MEMORY_BOTTLENECK_RATIO}"
  --polyline_points "${POLYLINE_POINTS}"
  --polyline_loss_weight "${POLYLINE_LOSS_WEIGHT}"
  --stroke_width "${STROKE_WIDTH}"
  --centerline_area_loss_weight "${CENTERLINE_AREA_LOSS_WEIGHT}"
  --anchor_loss_weight "${ANCHOR_LOSS_WEIGHT}"
  --query_diversity_loss_weight "${QUERY_DIVERSITY_LOSS_WEIGHT}"
  --mask_logit_bias "${MASK_LOGIT_BIAS}"
  --bg_mask_loss_weight "${BG_MASK_LOSS_WEIGHT}"
  --eval_score_thresh "${EVAL_SCORE_THRESH}"
  --eval_mask_thresh "${EVAL_MASK_THRESH}"
  --eval_top_k "${EVAL_TOP_K}"
  --eval_quality_power "${EVAL_QUALITY_POWER}"
  --ema_decay "${EMA_DECAY}"
  --save_every "${SAVE_EVERY}"
  --log_every "${LOG_EVERY}"
  --seed "${SEED}"
)

if [[ "${USE_LEGEND_QUERIES}" == "1" ]]; then
  ARGS+=(--legend_queries)
else
  ARGS+=(--no_legend_queries)
fi

if [[ "${USE_BATO}" == "1" ]]; then
  :
else
  ARGS+=(--no_bato)
fi

if [[ "${USE_QUERY_ALIGN}" == "0" ]]; then
  ARGS+=(--no_query_align)
fi

if [[ "${STRICT_CURVE_LABELS}" == "1" ]]; then
  ARGS+=(--strict_curve_labels)
fi

if [[ "${MULTI_SCALE}" == "1" ]]; then
  ARGS+=(--multi_scale)
fi

if [[ "${GRAD_CHECKPOINT}" == "1" ]]; then
  ARGS+=(--grad_checkpoint)
fi

if [[ -n "${RESUME}" ]]; then
  ARGS+=(--resume "${RESUME}")
fi

LOG_PATH="${LOG_DIR}/$(basename "${OUT_DIR}")_$(date +%Y%m%d_%H%M%S).log"
echo "[ClusterTrain] project=${PROJECT_ROOT}"
echo "[ClusterTrain] data=${DATA_ROOT}"
echo "[ClusterTrain] output=${OUT_DIR}"
echo "[ClusterTrain] log=${LOG_PATH}"
echo "[ClusterTrain] gpu_profile=${GPU_PROFILE}"
echo "[ClusterTrain] img_size=${IMG_SIZE}"
echo "[ClusterTrain] batch_size=${BATCH_SIZE}"
echo "[ClusterTrain] accum_steps=${ACCUM_STEPS}"
echo "[ClusterTrain] effective_batch=$((BATCH_SIZE * ACCUM_STEPS))"
echo "[ClusterTrain] epochs=${EPOCHS}"
echo "[ClusterTrain] lr=${LR}"
echo "[ClusterTrain] loss_profile=${LOSS_PROFILE}"
echo "[ClusterTrain] num_queries=${NUM_QUERIES}"
echo "[ClusterTrain] query_layers=${QUERY_LAYERS}"
echo "[ClusterTrain] align_topk=${ALIGN_TOPK}"
echo "[ClusterTrain] cross_attn_topk=${CROSS_ATTN_TOPK}"
echo "[ClusterTrain] dn_groups=${DN_GROUPS}"
echo "[ClusterTrain] memory_bottleneck_ratio=${MEMORY_BOTTLENECK_RATIO}"
echo "[ClusterTrain] polyline_points=${POLYLINE_POINTS}"
echo "[ClusterTrain] polyline_loss_weight=${POLYLINE_LOSS_WEIGHT}"
echo "[ClusterTrain] stroke_width=${STROKE_WIDTH}"
echo "[ClusterTrain] centerline_area_loss_weight=${CENTERLINE_AREA_LOSS_WEIGHT}"
echo "[ClusterTrain] anchor_loss_weight=${ANCHOR_LOSS_WEIGHT}"
echo "[ClusterTrain] query_diversity_loss_weight=${QUERY_DIVERSITY_LOSS_WEIGHT}"
echo "[ClusterTrain] mask_logit_bias=${MASK_LOGIT_BIAS}"
echo "[ClusterTrain] bg_mask_loss_weight=${BG_MASK_LOSS_WEIGHT}"
echo "[ClusterTrain] eval_score_thresh=${EVAL_SCORE_THRESH}"
echo "[ClusterTrain] eval_mask_thresh=${EVAL_MASK_THRESH}"
echo "[ClusterTrain] eval_top_k=${EVAL_TOP_K}"
echo "[ClusterTrain] eval_quality_power=${EVAL_QUALITY_POWER}"
echo "[ClusterTrain] use_legend_queries=${USE_LEGEND_QUERIES}"
echo "[ClusterTrain] use_bato=${USE_BATO}"
echo "[ClusterTrain] use_query_align=${USE_QUERY_ALIGN}"
echo "[ClusterTrain] strict_curve_labels=${STRICT_CURVE_LABELS}"
echo "[ClusterTrain] multi_scale=${MULTI_SCALE}"
echo "[ClusterTrain] command=${ARGS[*]}"

"${ARGS[@]}" 2>&1 | tee "${LOG_PATH}"
