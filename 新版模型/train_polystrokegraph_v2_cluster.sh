#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_ROOT="${MODEL_ROOT:-${SCRIPT_DIR}}"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "${MODEL_ROOT}/.." && pwd)}"
cd "${PROJECT_ROOT}"
export PYTHONPATH="${MODEL_ROOT}:${PROJECT_ROOT}:${PYTHONPATH:-}"

DATA_ROOT="${DATA_ROOT:-$(find "${PROJECT_ROOT}" -maxdepth 1 -type d -name '*_split' | head -n 1)}"
if [[ -z "${DATA_ROOT}" || ! -d "${DATA_ROOT}" ]]; then
  echo "[PSGv2-Cluster] Cannot find dataset directory. Expected *_split under ${PROJECT_ROOT}, or set DATA_ROOT."
  exit 1
fi

GPU_PROFILE="$(echo "${GPU_PROFILE:-a40}" | tr '[:upper:]' '[:lower:]')"
case "${GPU_PROFILE}" in
  v100)
    IMG_SIZE_DEFAULT=512; BATCH_DEFAULT=2; ACCUM_DEFAULT=8; RENDER_DEFAULT=96; DIM_DEFAULT=112; WORKERS_DEFAULT=4 ;;
  a40)
    IMG_SIZE_DEFAULT=512; BATCH_DEFAULT=4; ACCUM_DEFAULT=4; RENDER_DEFAULT=128; DIM_DEFAULT=128; WORKERS_DEFAULT=4 ;;
  a100)
    IMG_SIZE_DEFAULT=640; BATCH_DEFAULT=6; ACCUM_DEFAULT=3; RENDER_DEFAULT=160; DIM_DEFAULT=160; WORKERS_DEFAULT=4 ;;
  h100)
    IMG_SIZE_DEFAULT=704; BATCH_DEFAULT=8; ACCUM_DEFAULT=2; RENDER_DEFAULT=160; DIM_DEFAULT=160; WORKERS_DEFAULT=6 ;;
  *)
    IMG_SIZE_DEFAULT=512; BATCH_DEFAULT=4; ACCUM_DEFAULT=4; RENDER_DEFAULT=128; DIM_DEFAULT=128; WORKERS_DEFAULT=4 ;;
esac

OUT_DIR="${OUT_DIR:-checkpoints_polystrokegraph_v2_${GPU_PROFILE}_centerline_first_v1}"
LOG_DIR="${LOG_DIR:-${PROJECT_ROOT}/training_logs}"
mkdir -p "${OUT_DIR}" "${LOG_DIR}"

IMG_SIZE="${IMG_SIZE:-${IMG_SIZE_DEFAULT}}"
BATCH_SIZE="${BATCH_SIZE:-${BATCH_DEFAULT}}"
ACCUM_STEPS="${ACCUM_STEPS:-${ACCUM_DEFAULT}}"
RENDER_SIZE="${RENDER_SIZE:-${RENDER_DEFAULT}}"
DECODER_DIM="${DECODER_DIM:-${DIM_DEFAULT}}"
NUM_WORKERS="${NUM_WORKERS:-${WORKERS_DEFAULT}}"
EPOCHS="${EPOCHS:-100}"
LR="${LR:-1.5e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-4}"
WARMUP_EPOCHS="${WARMUP_EPOCHS:-5}"
NUM_QUERIES="${NUM_QUERIES:-32}"
POLYLINE_POINTS="${POLYLINE_POINTS:-128}"
DECODER_LAYERS="${DECODER_LAYERS:-4}"
CENTERLINE_SNAP_STRENGTH="${CENTERLINE_SNAP_STRENGTH:-0.0}"
CENTERLINE_SNAP_RADIUS="${CENTERLINE_SNAP_RADIUS:-0.018}"
CENTERLINE_SNAP_GRID="${CENTERLINE_SNAP_GRID:-7}"
CENTERLINE_SNAP_ITERS="${CENTERLINE_SNAP_ITERS:-1}"
CENTERLINE_SNAP_MIN_PROB="${CENTERLINE_SNAP_MIN_PROB:-0.02}"
CENTERLINE_SNAP_DETACH="${CENTERLINE_SNAP_DETACH:-1}"
MAX_JUNCTIONS="${MAX_JUNCTIONS:-32}"
STAGE="${STAGE:-geometry}"
LOSS_OVERRIDES="${LOSS_OVERRIDES:-}"
FREEZE_ENCODER="${FREEZE_ENCODER:-0}"
FREEZE_CENTERLINE_HEAD="${FREEZE_CENTERLINE_HEAD:-0}"
FREEZE_DENSE_HEADS="${FREEZE_DENSE_HEADS:-0}"
SCORE_CALIBRATION_ONLY="${SCORE_CALIBRATION_ONLY:-0}"
STROKE_WIDTH="${STROKE_WIDTH:-2}"
EMA_DECAY="${EMA_DECAY:-0.995}"
GRAD_CLIP="${GRAD_CLIP:-1.0}"
STRICT_CURVE_LABELS="${STRICT_CURVE_LABELS:-0}"
MULTI_SCALE="${MULTI_SCALE:-0}"
NO_TRAIN_AUGMENT="${NO_TRAIN_AUGMENT:-0}"
KEEP_LAST_BATCH="${KEEP_LAST_BATCH:-0}"
ESTIMATE_VISIBILITY="${ESTIMATE_VISIBILITY:-1}"
SEED="${SEED:-42}"
RESUME="${RESUME:-}"
INIT_FROM="${INIT_FROM:-}"
INIT_USE_EMA="${INIT_USE_EMA:-1}"
EVAL_SCORE_THRESH="${EVAL_SCORE_THRESH:-0.04}"
EVAL_MASK_THRESH="${EVAL_MASK_THRESH:-0.50}"
EVAL_TOP_K="${EVAL_TOP_K:-5}"
EVAL_QUALITY_POWER="${EVAL_QUALITY_POWER:-0.0}"
EVAL_NMS_THRESH="${EVAL_NMS_THRESH:-0.030}"
EVAL_CENTERLINE_SCORE_POWER="${EVAL_CENTERLINE_SCORE_POWER:-0.0}"
EVAL_OVERLAP_NMS="${EVAL_OVERLAP_NMS:-0}"
EVAL_DYNAMIC_TOP_K="${EVAL_DYNAMIC_TOP_K:-0}"
EVAL_DYNAMIC_TOP_K_MARGIN="${EVAL_DYNAMIC_TOP_K_MARGIN:-0}"
EVAL_DYNAMIC_TOP_K_MODE="${EVAL_DYNAMIC_TOP_K_MODE:-expected}"
EVAL_EXTRACT_MODE="${EVAL_EXTRACT_MODE:-query}"
EVAL_CENTERLINE_THRESH="${EVAL_CENTERLINE_THRESH:-0.35}"
EVAL_MIN_COMPONENT_PIXELS="${EVAL_MIN_COMPONENT_PIXELS:-12}"
EVAL_TRACE_RADIUS_PX="${EVAL_TRACE_RADIUS_PX:-32}"
EVAL_ONLY="${EVAL_ONLY:-0}"
EVAL_BEFORE_TRAIN="${EVAL_BEFORE_TRAIN:-0}"
EARLY_STOP_PATIENCE="${EARLY_STOP_PATIENCE:-0}"
BEST_METRIC="${BEST_METRIC:-centerline_chamfer_px}"
BEST_MODE="${BEST_MODE:-min}"
TRACK_METRICS="${TRACK_METRICS:-trajectory_score:max,coordinate_score:max,centerline_point_acc_5px:max,centerline_point_acc_8px:max,centerline_success_rate_5px:max,centerline_strict_success_rate_5px:max,centerline_instance_f1_5px:max,centerline_chamfer_px:min,curve_count_error:min,extract_centerline_f1_5px:max}"
SAVE_EVERY="${SAVE_EVERY:-10}"
LOG_EVERY="${LOG_EVERY:-20}"

CONTEXT_ENCODER="${CONTEXT_ENCODER:-none}"
CONTEXT_MODEL_NAME="${CONTEXT_MODEL_NAME:-}"
CONTEXT_DIM="${CONTEXT_DIM:-768}"
UNFREEZE_CONTEXT="${UNFREEZE_CONTEXT:-0}"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export OPENCV_NUM_THREADS=0

find "${MODEL_ROOT}" -type d -name "__pycache__" -prune -exec rm -rf {} +

python - <<'PY'
import polystrokegraph_net_v2 as m
import inspect
import evaluate_polystrokegraph as e
print("[PSGv2-Cluster] import file:", m.__file__)
print("[PSGv2-Cluster] has calibration_stage:", hasattr(m.PolyStrokeLossWeightsV2, "calibration_stage"))
print("[PSGv2-Cluster] evaluate file:", e.__file__)
print("[PSGv2-Cluster] evaluate has nms_thresh:", "nms_thresh" in inspect.signature(e.evaluate_polystrokegraph_batch).parameters)
PY

ARGS=(
  python -u "${MODEL_ROOT}/train_polystrokegraph_v2.py"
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
  --num_workers "${NUM_WORKERS}"
  --stroke_width "${STROKE_WIDTH}"
  --num_queries "${NUM_QUERIES}"
  --polyline_points "${POLYLINE_POINTS}"
  --decoder_dim "${DECODER_DIM}"
  --decoder_layers "${DECODER_LAYERS}"
  --centerline_snap_strength "${CENTERLINE_SNAP_STRENGTH}"
  --centerline_snap_radius "${CENTERLINE_SNAP_RADIUS}"
  --centerline_snap_grid "${CENTERLINE_SNAP_GRID}"
  --centerline_snap_iters "${CENTERLINE_SNAP_ITERS}"
  --centerline_snap_min_prob "${CENTERLINE_SNAP_MIN_PROB}"
  --render_size "${RENDER_SIZE}"
  --max_junctions "${MAX_JUNCTIONS}"
  --context_encoder "${CONTEXT_ENCODER}"
  --context_dim "${CONTEXT_DIM}"
  --stage "${STAGE}"
  --loss_overrides "${LOSS_OVERRIDES}"
  --ema_decay "${EMA_DECAY}"
  --grad_clip "${GRAD_CLIP}"
  --eval_score_thresh "${EVAL_SCORE_THRESH}"
  --eval_mask_thresh "${EVAL_MASK_THRESH}"
  --eval_top_k "${EVAL_TOP_K}"
  --eval_quality_power "${EVAL_QUALITY_POWER}"
  --eval_nms_thresh "${EVAL_NMS_THRESH}"
  --eval_centerline_score_power "${EVAL_CENTERLINE_SCORE_POWER}"
  --eval_dynamic_top_k_margin "${EVAL_DYNAMIC_TOP_K_MARGIN}"
  --eval_dynamic_top_k_mode "${EVAL_DYNAMIC_TOP_K_MODE}"
  --eval_extract_mode "${EVAL_EXTRACT_MODE}"
  --eval_centerline_thresh "${EVAL_CENTERLINE_THRESH}"
  --eval_min_component_pixels "${EVAL_MIN_COMPONENT_PIXELS}"
  --eval_trace_radius_px "${EVAL_TRACE_RADIUS_PX}"
  --best_metric "${BEST_METRIC}"
  --best_mode "${BEST_MODE}"
  --track_metrics "${TRACK_METRICS}"
  --save_every "${SAVE_EVERY}"
  --log_every "${LOG_EVERY}"
  --seed "${SEED}"
)

if [[ -n "${CONTEXT_MODEL_NAME}" ]]; then ARGS+=(--context_model_name "${CONTEXT_MODEL_NAME}"); fi
if [[ "${UNFREEZE_CONTEXT}" == "1" ]]; then ARGS+=(--unfreeze_context); fi
if [[ "${STRICT_CURVE_LABELS}" == "1" ]]; then ARGS+=(--strict_curve_labels); fi
if [[ "${MULTI_SCALE}" == "1" ]]; then ARGS+=(--multi_scale); fi
if [[ "${NO_TRAIN_AUGMENT}" == "1" ]]; then ARGS+=(--no_train_augment); fi
if [[ "${KEEP_LAST_BATCH}" == "1" ]]; then ARGS+=(--keep_last_batch); fi
if [[ "${FREEZE_ENCODER}" == "1" ]]; then ARGS+=(--freeze_encoder); fi
if [[ "${FREEZE_CENTERLINE_HEAD}" == "1" ]]; then ARGS+=(--freeze_centerline_head); fi
if [[ "${FREEZE_DENSE_HEADS}" == "1" ]]; then ARGS+=(--freeze_dense_heads); fi
if [[ "${SCORE_CALIBRATION_ONLY}" == "1" ]]; then ARGS+=(--score_calibration_only); fi
if [[ "${ESTIMATE_VISIBILITY}" == "0" ]]; then ARGS+=(--no_estimate_visibility); fi
if [[ -n "${RESUME}" ]]; then ARGS+=(--resume "${RESUME}"); fi
if [[ -n "${INIT_FROM}" ]]; then ARGS+=(--init_from "${INIT_FROM}"); fi
if [[ "${INIT_USE_EMA}" == "0" ]]; then ARGS+=(--no_init_use_ema); fi
if [[ "${EVAL_ONLY}" == "1" ]]; then ARGS+=(--eval_only); fi
if [[ "${EVAL_BEFORE_TRAIN}" == "1" ]]; then ARGS+=(--eval_before_train); fi
if [[ "${EARLY_STOP_PATIENCE}" != "0" ]]; then ARGS+=(--early_stop_patience "${EARLY_STOP_PATIENCE}"); fi
if [[ "${EVAL_OVERLAP_NMS}" == "1" ]]; then ARGS+=(--eval_overlap_nms); fi
if [[ "${EVAL_DYNAMIC_TOP_K}" == "1" ]]; then ARGS+=(--eval_dynamic_top_k); fi
if [[ "${CENTERLINE_SNAP_DETACH}" == "0" ]]; then ARGS+=(--no_centerline_snap_detach); fi

LOG_PATH="${LOG_DIR}/$(basename "${OUT_DIR}")_$(date +%Y%m%d_%H%M%S).log"
echo "[PSGv2-Cluster] Command: ${ARGS[*]}" | tee "${LOG_PATH}"
echo "[PSGv2-Cluster] freeze_encoder=${FREEZE_ENCODER} freeze_centerline_head=${FREEZE_CENTERLINE_HEAD} freeze_dense_heads=${FREEZE_DENSE_HEADS} score_calibration_only=${SCORE_CALIBRATION_ONLY} eval_only=${EVAL_ONLY} eval_before_train=${EVAL_BEFORE_TRAIN} early_stop_patience=${EARLY_STOP_PATIENCE} loss_overrides=${LOSS_OVERRIDES:-none} eval_nms_thresh=${EVAL_NMS_THRESH} eval_overlap_nms=${EVAL_OVERLAP_NMS} eval_dynamic_top_k=${EVAL_DYNAMIC_TOP_K} eval_dynamic_top_k_mode=${EVAL_DYNAMIC_TOP_K_MODE} eval_dynamic_top_k_margin=${EVAL_DYNAMIC_TOP_K_MARGIN} eval_centerline_score_power=${EVAL_CENTERLINE_SCORE_POWER} eval_extract_mode=${EVAL_EXTRACT_MODE} eval_trace_radius_px=${EVAL_TRACE_RADIUS_PX} centerline_snap_strength=${CENTERLINE_SNAP_STRENGTH} centerline_snap_radius=${CENTERLINE_SNAP_RADIUS} centerline_snap_grid=${CENTERLINE_SNAP_GRID} centerline_snap_iters=${CENTERLINE_SNAP_ITERS}" | tee -a "${LOG_PATH}"
"${ARGS[@]}" 2>&1 | tee -a "${LOG_PATH}"
