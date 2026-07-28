#!/usr/bin/env bash
set -euo pipefail

# =========================
# Conda env
# =========================
source /mnt/afs/250010218/miniconda3/bin/activate neurons_v2

export HF_HOME=/mnt/afs/250010218/hf_cache
export HF_HUB_CACHE=/mnt/afs/250010218/hf_cache
export TORCH_HOME=/mnt/afs/250010218/torch_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$(pwd)/:${PYTHONPATH:-}"

export MASTER_PORT=$((RANDOM % 64512 + 1024))

# =========================
# Auto-detect GPUs
# =========================
if command -v nvidia-smi >/dev/null 2>&1; then
  num_gpus=$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')
else
  num_gpus=0
fi

if [ "${num_gpus}" -le 0 ]; then
  echo "[WARN] No GPU detected via nvidia-smi. Will run with CPU (num_gpus=0)."
  export CUDA_VISIBLE_DEVICES=""
else
  # Build: 0,1,2,...,num_gpus-1
  CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((num_gpus - 1)))
  export CUDA_VISIBLE_DEVICES
fi

echo "Detected num_gpus = ${num_gpus}"
echo "CUDA_VISIBLE_DEVICES = ${CUDA_VISIBLE_DEVICES}"

# =========================
# Args
# Usage:
#   bash run.sh <exp> <stage> <mode> <subj>
# Example:
#   bash run.sh i28 12 enhance 2
# =========================
EXP_ROOT_DIR="EXP"

exp=${1:?missing exp}
stage=${2:?missing stage}
mode=${3:?missing mode}
subj=${4:?missing subj}

mkdir -p "./${EXP_ROOT_DIR}/exp_${exp}/subj_${subj}/inference_results-${mode}"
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

  # Run in current shell; capture the *real* command exit code (not tee)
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
# Ensure diffusers version (best effort; no web, offline env)
# =========================
REQ_DIFFUSERS_VER="0.23.0"
if python - <<EOF
import diffusers, sys
sys.exit(0 if diffusers.__version__ == "$REQ_DIFFUSERS_VER" else 1)
EOF
then
  echo "[OK] diffusers==${REQ_DIFFUSERS_VER} already installed"
else
  echo "[INSTALL] Installing diffusers==${REQ_DIFFUSERS_VER}"
  pip install diffusers==${REQ_DIFFUSERS_VER}
fi

# =========================
# Stage 1: multi-subject train
# =========================
if [[ "$stage" == *"1"* ]]; then
  run_stage "1 (multi-subject)" \
    "./${EXP_ROOT_DIR}/exp_${exp}/subj_${subj}/multi_subject_log_${timestamp}.txt" \
    accelerate launch --main_process_port "$MASTER_PORT" \
      train_"$exp".py \
      --subj "$subj" \
      --batch_size 16 \
      --num_epochs 50 \
      --mixup_pct 0.33 \
      --hidden_dim 1024 \
      --max_lr 1e-4 \
      --multi_subject \
      --exp_dir "./${EXP_ROOT_DIR}/exp_${exp}/subj_${subj}"
fi

# =========================
# Stage 2: single-subject train
# =========================
if [[ "$stage" == *"2"* ]]; then
  run_stage "2 (single-subject)" \
    "./${EXP_ROOT_DIR}/exp_${exp}/subj_${subj}/single_subject_log_${timestamp}.txt" \
    accelerate launch --main_process_port "$MASTER_PORT" \
      train_"$exp".py \
      --subj "$subj" \
      --batch_size 16 \
      --num_epochs 150 \
      --mixup_pct 0.33 \
      --hidden_dim 1024 \
      --max_lr 5e-5 \
      --exp_dir "./${EXP_ROOT_DIR}/exp_${exp}/subj_${subj}"
fi

# =========================
# Stage 3: recon
# =========================
if [[ "$stage" == *"3"* ]]; then
  if [[ "$mode" == *"enhance"* ]]; then
    run_stage "3 (recon enhance)" \
      "./${EXP_ROOT_DIR}/exp_${exp}/subj_${subj}/inference_results-${mode}/recon_enhance_log_${timestamp}.txt" \
      torchrun --nproc_per_node=${num_gpus} eval/recon_image_enhance.py --subj "$subj" --exp "$exp" --mode "$mode"
  else
    run_stage "3 (recon)" \
      "./${EXP_ROOT_DIR}/exp_${exp}/subj_${subj}/inference_results-${mode}/recon_log_${timestamp}.txt" \
      torchrun --nproc_per_node=${num_gpus} eval/recon_image.py --subj "$subj" --exp "$exp" --mode "$mode"
  fi
fi

# =========================
# Stage 4: eval
# =========================
if [[ "$stage" == *"4"* ]]; then
  run_stage "4 (metrics image)" \
    "./${EXP_ROOT_DIR}/exp_${exp}/subj_${subj}/inference_results-${mode}/eval_res_${timestamp}.txt" \
    python -u eval/run_metrics_image.py  --mode "$mode" --exp "$exp" --subj "$subj" --root_dir "$EXP_ROOT_DIR"
fi

# =========================
# Stage 5: caption
# =========================
if [[ "$stage" == *"5"* ]]; then
  run_stage "5 (caption)" \
    "./${EXP_ROOT_DIR}/exp_${exp}/subj_${subj}/inference_results-${mode}/cap_log_${timestamp}.txt" \
    python -u eval/caption_image.py --subj "$subj" --exp "$exp" --mode "$mode"
fi

# =========================
# Stage 6: recon i2i
# =========================
if [[ "$stage" == *"6"* ]]; then
  run_stage "6 (recon i2i)" \
    "./${EXP_ROOT_DIR}/exp_${exp}/subj_${subj}/inference_results-${mode}/recon_i2i_log_${timestamp}.txt" \
    python -u eval/recon_i2i_refine.py --subj "$subj" --mode "$mode" --exp "$exp" --root_dir "$EXP_ROOT_DIR"
fi

# =========================
# Stage 7: eval i2i refine
# =========================
if [[ "$stage" == *"7"* ]]; then
  run_stage "7 (metrics i2i refine)" \
    "./${EXP_ROOT_DIR}/exp_${exp}/subj_${subj}/inference_results-${mode}/eval_res_i2i_refine_${timestamp}.txt" \
    python -u eval/run_metrics_image.py --mode "$mode" --exp "$exp" --subj "$subj" --root_dir "$EXP_ROOT_DIR" --i2i_refine
fi

