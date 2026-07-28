#!/usr/bin/env bash
set -euo pipefail


source /mnt/afs/250010218/miniconda3/bin/activate neurons_v2

# 可选 cache（按需改/删）
export HF_HOME=/mnt/afs/250010218/hf_cache
export HF_HUB_CACHE=/mnt/afs/250010218/hf_cache
export TORCH_HOME=/mnt/afs/250010218/torch_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

export PYTHONPATH="$(pwd)/:${PYTHONPATH:-}"
export MASTER_PORT=$((RANDOM % 64512 + 1024))

# =========================
# Auto-detect GPUs (respect existing CUDA_VISIBLE_DEVICES if user sets it)
# =========================
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    num_gpus=$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')
  else
    num_gpus=0
  fi

  if [[ "${num_gpus}" -le 0 ]]; then
    echo "[WARN] No GPU detected via nvidia-smi. Will run with CPU (num_gpus=0)."
    export CUDA_VISIBLE_DEVICES=""
  else
    CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((num_gpus - 1)))
    export CUDA_VISIBLE_DEVICES
  fi
else
  # user provided
  num_gpus=$(echo "${CUDA_VISIBLE_DEVICES}" | tr -cd ',' | wc -c | tr -d ' ')
  num_gpus=$((num_gpus + 1))
fi

echo "Detected/Using num_gpus = ${num_gpus}"
echo "CUDA_VISIBLE_DEVICES = ${CUDA_VISIBLE_DEVICES}"

# =========================
# Args (match image script)
# Usage:
#   bash run.sh <exp> <stage> <mode> <subj> [dataset]
# Example:
#   bash run.sh i1 125 enhance 1 cc2017
#   bash run.sh i1 125 enhance 1 hcp
# dataset 默认 cc2017，影响 EXP 目录命名和训练参数
# =========================
EXP_ROOT_DIR="EXP"

exp=${1:?missing exp}
stage=${2:?missing stage}
mode=${3:?missing mode}
subj=${4:?missing subj}
dataset=${5:-cc2017}    # 默认 cc2017

# dataset 相关训练参数
if [[ "$dataset" == "hcp" ]]; then
  DATASET_ROOT="/mnt/afs/share/HN_Projs/DATASETS/HCP_preprocessed"
  PRETRAINED_DIR="/mnt/afs/share/HN_Projs/DATASETS/NSD"
  N_FRAMES=8
  NUM_CLASSES=577
else
  DATASET_ROOT="/mnt/afs/share/HN_Projs/DATASETS/cc2017_dataset"
  PRETRAINED_DIR="/mnt/afs/share/HN_Projs/DATASETS/NSD"
  N_FRAMES=6
  NUM_CLASSES=51
fi

# exp 目录带 dataset 前缀加以区分
EXP_DIR="./${EXP_ROOT_DIR}/exp_${dataset}_${exp}/subj_${subj}"

mkdir -p "${EXP_DIR}/inference_results-${mode}"
timestamp=$(date +"%H:%M_%Y-%m-%d")

# =========================
# Fail-fast stage runner (works with tee)
# =========================
run_stage () {
  local name="$1"; shift
  local logfile="$1"; shift

  echo "===================="
  echo "[RUN] Stage ${name}"
  echo "      log -> ${logfile}"
  echo "===================="

  set +e
  ( set -o pipefail; "$@" 2>&1 | tee "${logfile}" )
  local cmd_rc=${PIPESTATUS[0]}
  set -e

  if [[ ${cmd_rc} -ne 0 ]]; then
    echo "[FAIL] Stage ${name} failed (exit=${cmd_rc}). Stop."
    exit ${cmd_rc}
  fi

  echo "[DONE] Stage ${name}"
}

# =========================
# Ensure diffusers version (best effort)
# =========================
ensure_diffusers () {
  local req_ver="$1"
  if python - <<EOF
import sys
try:
  import diffusers
except Exception:
  sys.exit(1)
sys.exit(0 if diffusers.__version__ == "${req_ver}" else 1)
EOF
  then
    echo "[OK] diffusers==${req_ver} already installed"
  else
    echo "[INSTALL] Installing diffusers==${req_ver}"
    pip install "diffusers==${req_ver}"
  fi
}

# 你原 stage1/2 用 diffusers==0.23.0


# =========================
# Stage 1: backbone train (your original stage=1)
# =========================
if [[ "$stage" == *"1"* ]]; then
  ensure_diffusers "0.23.0"
  run_stage "1 (backbone)" \
    "${EXP_DIR}/backbone_log_${timestamp}.txt" \
    accelerate launch --main_process_port "$MASTER_PORT" \
      "train_${exp}.py" \
      --dataset "$dataset" \
      --subj "$subj" \
      --batch_size 6 \
      --num_epochs 150 \
      --mixup_pct 0.33 \
      --max_lr 5e-5 \
      --n_frames "$N_FRAMES" \
      --num_classes "$NUM_CLASSES" \
      --root_dir "$DATASET_ROOT" \
      --pretrained_dir "$PRETRAINED_DIR" \
      --exp_dir "${EXP_DIR}"
fi


# =========================
# Stage 2: recon
# =========================
if [[ "$stage" == *"2"* ]]; then
  if [[ "$mode" == *"enhance"* ]]; then
    run_stage "2 (recon enhance)" \
      "${EXP_DIR}/inference_results-${mode}/recon_enhance_log_${timestamp}.txt" \
      torchrun --nproc_per_node=${num_gpus} eval/recon_keyframe_video_enhance.py \
        --dataset "$dataset" \
        --subj "$subj" \
        --exp "${dataset}_${exp}" \
        --mode "$mode"
  else
    run_stage "2 (recon)" \
      "${EXP_DIR}/inference_results-${mode}/recon_log_${timestamp}.txt" \
      torchrun --nproc_per_node=${num_gpus} eval/recon_keyframe_video.py \
        --dataset "$dataset" \
        --subj "$subj" \
        --exp "${dataset}_${exp}" \
        --mode "$mode"
  fi
fi



# =========================
# Stage 3: caption
# =========================
if [[ "$stage" == *"3"* ]]; then
  run_stage "3 (caption)" \
    "${EXP_DIR}/inference_results-${mode}/cap_log_${timestamp}.txt" \
    python -u eval/caption_image.py \
      --dataset "$dataset" \
      --subj "$subj" \
      --exp "${dataset}_${exp}" \
      --mode "$mode"
fi

# # =========================
# # Stage 4: recon i2i
# # =========================
# if [[ "$stage" == *"4"* ]]; then
#   run_stage "4 (recon i2i)" \
#     "${EXP_DIR}/inference_results-${mode}-${ckpt}/recon_i2i_log_${timestamp}.txt" \
#     python -u eval/recon_i2i_refine.py --subj "$subj" --mode "$mode" --ckpt "$ckpt" --exp "${dataset}_${exp}" --root_dir "$EXP_ROOT_DIR"
# fi

# =========================
# Stage 4: video
# =========================
if [[ "$stage" == *"4"* ]]; then
  if [[ "$mode" == *"enhance"* ]]; then
    ensure_diffusers "0.11.0"
    run_stage "4 (video enhance)" \
      "${EXP_DIR}/inference_results-${mode}/video_enhance_log_${timestamp}.txt" \
      accelerate launch --main_process_port "$MASTER_PORT" \
        eval/neuroclips_video_enhance.py \
        --dataset "$dataset" \
        --exp "${EXP_DIR}/inference_results-${mode}" \
        --subj "$subj"
  else
    ensure_diffusers "0.11.0"
    run_stage "4 (video)" \
      "${EXP_DIR}/inference_results-${mode}/video_log_${timestamp}.txt" \
      accelerate launch --main_process_port "$MASTER_PORT" \
        eval/neuroclips_video.py \
        --dataset "$dataset" \
        --exp "${EXP_DIR}/inference_results-${mode}" \
        --subj "$subj"
  fi
  ensure_diffusers "0.23.0"

fi

# =========================
# Stage 5: metrics
# =========================
if [[ "$stage" == *"5"* ]]; then
  run_stage "5 (metrics)" \
    "${EXP_DIR}/inference_results-${mode}/eval_res_${mode}_${timestamp}.txt" \
    python eval/run_metrics_video.py \
      --dataset "$dataset" \
      --exp "${dataset}_${exp}" \
      --mode "$mode" \
      --subj "$subj" \
      --root_dir "$EXP_ROOT_DIR"
fi
