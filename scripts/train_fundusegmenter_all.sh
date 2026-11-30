#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

# Dedicated retfound conda environment Python binary (per AGENTS.md / GEMINI.md rules)
PYTHON="/workspace/miniconda3/envs/retfound/bin/python"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

# FunduSegmenter 3-Dataset Multi-Seed Baseline Benchmark (raw config):
#   Datasets: DRIVE (592, bs=4, accum=1), STARE (704, bs=4, accum=1), CHASE-DB1 (1008, bs=2, accum=2)
#   Config:   model=RETFound_mae, arch=fundusegmenter, adaptation=frozen,
#             enhance=false (raw), loss=bce,dice, select_metric=dice
MODEL="RETFound_mae"
ARCH="fundusegmenter"
MAE_CKPT="${MAE_CKPT:-RETFound_mae_natureCFP}"
ADAPTATION="${ADAPTATION:-frozen}"
LORA_RANK="${LORA_RANK:-8}"
LORA_ALPHA="${LORA_ALPHA:-16.0}"
DROP_PATH="${DROP_PATH:-0.05}"

EPOCHS="${EPOCHS:-200}"
CROPS_PER_IMAGE="${CROPS_PER_IMAGE:-1}"
NUM_WORKERS="${NUM_WORKERS:-2}"

LR_DECODER="${LR_DECODER:-3e-4}"
LR_LORA="${LR_LORA:-1.5e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.08}"

LOSS_STR="bce,dice"
SELECT_METRIC="dice"
BCE_WEIGHT="${BCE_WEIGHT:-1.0}"
DICE_WEIGHT="${DICE_WEIGHT:-1.0}"
CLDICE_WEIGHT="${CLDICE_WEIGHT:-0.3}"
SKELREC_WEIGHT="${SKELREC_WEIGHT:-0.0}"
CLDICE_ITER="${CLDICE_ITER:-10}"
TOPO_WARMUP_EPOCHS="${TOPO_WARMUP_EPOCHS:-10}"
POS_WEIGHT="${POS_WEIGHT:-0.0}"
GRAD_CHECKPOINTING="${GRAD_CHECKPOINTING:-true}"

# Dataset paths, crop sizes, micro-batch / grad-accum (effective batch = 4), and measured peak VRAM (MiB)
DRIVE_PATH="${DRIVE_PATH:-./data/drive_aug}"
DRIVE_CROP=592
DRIVE_BS=4
DRIVE_ACCUM=1
DRIVE_PEAK_MIB=5800

STARE_PATH="${STARE_PATH:-./data/stare_aug}"
STARE_CROP=704
STARE_BS=4
STARE_ACCUM=1
STARE_PEAK_MIB=7600

CHASE_PATH="${CHASE_PATH:-./data/chase_aug}"
CHASE_CROP=1008
CHASE_BS=2
CHASE_ACCUM=2
CHASE_PEAK_MIB=7800

get_free_vram_mib() {
  nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]'
}

wait_for_vram() {
  local needed_mib="$1"
  while true; do
    local free_mib
    free_mib="$(get_free_vram_mib)"
    if [[ -n "${free_mib}" ]] && [[ "${free_mib}" -ge "${needed_mib}" ]]; then
      return 0
    fi
    echo "[WAIT VRAM] free=${free_mib:-0} MiB < needed=${needed_mib} MiB; sleeping 60s at $(date -u +%H:%M:%S)"
    sleep 60
  done
}

run_exp() {
  local seed="$1"
  local dataset="$2"
  local data_path="$3"
  local crop_size="$4"
  local batch_size="$5"
  local accum_iter="$6"

  local task="fundusegmenter_retfound_mae_${ADAPTATION}_raw_${crop_size}_${dataset}_seed${seed}"
  local out_dir="./output_dir/${task}"
  if [[ -f "${out_dir}/summary.json" ]]; then
    echo "[SKIP] ${task} already completed."
    return 0
  fi
  mkdir -p "${out_dir}"

  local -a extra_args=()
  if [[ "${GRAD_CHECKPOINTING}" == "true" ]]; then
    extra_args+=(--grad_checkpointing)
  fi

  echo "[START] ${task} (data=${data_path}, arch=${ARCH}, crop=${crop_size}, bs=${batch_size}x${accum_iter}, enhance=false, loss=${LOSS_STR}, select=${SELECT_METRIC}) at $(date -u +%H:%M:%S)"
  "${PYTHON}" main_segment.py \
    --dataset "${dataset}" \
    --data_path "${data_path}" \
    --model "${MODEL}" \
    --arch "${ARCH}" \
    --finetune "${MAE_CKPT}" \
    --adaptation "${ADAPTATION}" \
    --lora_rank "${LORA_RANK}" \
    --lora_alpha "${LORA_ALPHA}" \
    --drop_path "${DROP_PATH}" \
    --crop_size "${crop_size}" \
    --crops_per_image "${CROPS_PER_IMAGE}" \
    --batch_size "${batch_size}" \
    --accum_iter "${accum_iter}" \
    --epochs "${EPOCHS}" \
    --num_workers "${NUM_WORKERS}" \
    --lr_decoder "${LR_DECODER}" \
    --lr_lora "${LR_LORA}" \
    --weight_decay "${WEIGHT_DECAY}" \
    --loss "${LOSS_STR}" \
    --bce_weight "${BCE_WEIGHT}" \
    --dice_weight "${DICE_WEIGHT}" \
    --cldice_weight "${CLDICE_WEIGHT}" \
    --skelrec_weight "${SKELREC_WEIGHT}" \
    --cldice_iter "${CLDICE_ITER}" \
    --topo_warmup_epochs "${TOPO_WARMUP_EPOCHS}" \
    --pos_weight "${POS_WEIGHT}" \
    --select_metric "${SELECT_METRIC}" \
    --seed "${seed}" \
    --task "${task}" \
    ${extra_args[@]+"${extra_args[@]}"} > "${out_dir}/stdout.log" 2>&1
  echo "[DONE]  ${task} at $(date -u +%H:%M:%S)"
}

run_pair() {
  local wave_name="$1"
  local s_a="$2" ds_a="$3" path_a="$4" cs_a="$5" bs_a="$6" acc_a="$7"
  local s_b="$8" ds_b="$9" path_b="${10}" cs_b="${11}" bs_b="${12}" acc_b="${13}"

  echo "=================================================================="
  echo "Launching 2-Slot Wave [${wave_name}] (arch=${ARCH}, tag=raw, epochs=${EPOCHS}, grad_ckpt=${GRAD_CHECKPOINTING})"
  echo "  Slot A: ${ds_a} seed${s_a} | crop=${cs_a} | bs=${bs_a} x accum=${acc_a} | path=${path_a}"
  echo "  Slot B: ${ds_b} seed${s_b} | crop=${cs_b} | bs=${bs_b} x accum=${acc_b} | path=${path_b}"
  echo "=================================================================="

  run_exp "${s_a}" "${ds_a}" "${path_a}" "${cs_a}" "${bs_a}" "${acc_a}" &
  local pid_a=$!

  run_exp "${s_b}" "${ds_b}" "${path_b}" "${cs_b}" "${bs_b}" "${acc_b}" &
  local pid_b=$!

  local failed=0
  wait "${pid_a}" || failed=1
  wait "${pid_b}" || failed=1
  if [[ "${failed}" -ne 0 ]]; then
    echo "[ERROR] One or more runs failed in wave '${wave_name}'."
    return 1
  fi
  echo "[WAVE DONE] ${wave_name} completed at $(date -u +%H:%M:%S)"
}

run_dataset() {
  local dataset="$1"
  local data_path="$2"
  local crop_size="$3"
  local batch_size="$4"
  local accum_iter="$5"
  local peak_mib="$6"

  local ds_upper
  ds_upper="$(echo "${dataset}" | tr '[:lower:]' '[:upper:]')"

  echo "=================================================================="
  echo "Dataset [${ds_upper}]: crop=${crop_size} | bs=${batch_size}x${accum_iter} | peak_est=${peak_mib} MiB"
  echo "=================================================================="

  local -a pending=()
  local s
  for s in 0 1 2; do
    local task="fundusegmenter_retfound_mae_${ADAPTATION}_raw_${crop_size}_${dataset}_seed${s}"
    if [[ -f "./output_dir/${task}/summary.json" ]]; then
      echo "[SKIP] ${task} already completed."
    else
      pending+=("${s}")
    fi
  done

  if [[ "${#pending[@]}" -eq 0 ]]; then
    return 0
  fi

  local idx=0
  local n="${#pending[@]}"
  local pair_needed=$((2 * peak_mib + 4096))
  local single_needed=$((peak_mib + 2500))

  while [[ "${idx}" -lt "${n}" ]]; do
    local free_mib
    free_mib="$(get_free_vram_mib)"
    local remaining=$((n - idx))

    if ! pgrep -f "[s]cripts/train_seg_all.sh" >/dev/null 2>&1 \
       && ! pgrep -f "[m]ain_segment.py" >/dev/null 2>&1 \
       && [[ -n "${free_mib}" ]] \
       && [[ "${free_mib}" -ge "${pair_needed}" ]] \
       && [[ "${remaining}" -ge 2 ]]; then
      local s_a="${pending[${idx}]}"
      local s_b="${pending[$((idx + 1))]}"
      echo "[CONCURRENCY] Safe to run 2 seeds in parallel (train_seg_all.sh inactive, free=${free_mib} MiB >= ${pair_needed} MiB)."
      run_pair "${ds_upper} (raw seeds ${s_a},${s_b})" \
        "${s_a}" "${dataset}" "${data_path}" "${crop_size}" "${batch_size}" "${accum_iter}" \
        "${s_b}" "${dataset}" "${data_path}" "${crop_size}" "${batch_size}" "${accum_iter}"
      idx=$((idx + 2))
    else
      local s_cur="${pending[${idx}]}"
      echo "[CONCURRENCY] Sequential mode (free=${free_mib:-0} MiB, needed_single=${single_needed} MiB, pair_needed=${pair_needed} MiB)."
      wait_for_vram "${single_needed}"
      run_exp "${s_cur}" "${dataset}" "${data_path}" "${crop_size}" "${batch_size}" "${accum_iter}"
      idx=$((idx + 1))
    fi
  done
}

echo "=================================================================="
echo "Starting FunduSegmenter RETFound 3-Dataset Baseline (DRIVE / STARE / CHASE-DB1)"
echo "  Arch: ${ARCH} | Model: ${MODEL} | Adaptation: ${ADAPTATION} | Effective Batch Size: 4 | Grad Checkpointing: ${GRAD_CHECKPOINTING}"
echo "  Config: raw (enhance=false, loss=${LOSS_STR}, select=${SELECT_METRIC})"
echo "  Order: DRIVE (592) -> STARE (704) -> CHASE (1008)"
echo "=================================================================="

run_dataset "drive" "${DRIVE_PATH}" "${DRIVE_CROP}" "${DRIVE_BS}" "${DRIVE_ACCUM}" "${DRIVE_PEAK_MIB}"
run_dataset "stare" "${STARE_PATH}" "${STARE_CROP}" "${STARE_BS}" "${STARE_ACCUM}" "${STARE_PEAK_MIB}"
run_dataset "chase" "${CHASE_PATH}" "${CHASE_CROP}" "${CHASE_BS}" "${CHASE_ACCUM}" "${CHASE_PEAK_MIB}"

echo "=================================================================="
echo "All 3x3 = 9 FunduSegmenter runs completed! Aggregating 9-metric Mean ± Std..."
echo "=================================================================="

ADAPTATION="${ADAPTATION}" "${PYTHON}" -c "
import json, os, numpy as np

adapt = os.environ['ADAPTATION']
datasets = [
    ('drive', 592),
    ('stare', 704),
    ('chase', 1008),
]
keys = [
    'pooled_dice',
    'dice_at_best_tau',
    'mean_cldice',
    'pooled_jaccard',
    'pooled_auc',
    'pooled_se',
    'pooled_sp',
    'pooled_acc',
    'pooled_mcc',
]

summary_all = {}
for ds, cs in datasets:
    files = [
        f'./output_dir/fundusegmenter_retfound_mae_{adapt}_raw_{cs}_{ds}_seed{s}/summary.json'
        for s in (0, 1, 2)
    ]
    missing = [f for f in files if not os.path.isfile(f)]
    assert not missing, f'Missing summary.json files for {ds} ({cs}, raw): {missing}'
    rows = [json.load(open(f))['test'] for f in files]
    label = f'FunduSegmenter RETFound | {ds.upper()} ({cs}) | {adapt} | raw | bce,dice | select=dice'
    summary_all[label] = {
        k: {'mean': float(np.mean([r[k] for r in rows])), 'std': float(np.std([r[k] for r in rows]))}
        for k in keys
    }
    m = summary_all[label]
    print(
        f'{label} (n={len(rows)}) | '
        f'Dice@0.5: {m[\"pooled_dice\"][\"mean\"]:.4f}±{m[\"pooled_dice\"][\"std\"]:.4f} | '
        f'Dice@tau*: {m[\"dice_at_best_tau\"][\"mean\"]:.4f}±{m[\"dice_at_best_tau\"][\"std\"]:.4f} | '
        f'clDice: {m[\"mean_cldice\"][\"mean\"]:.4f}±{m[\"mean_cldice\"][\"std\"]:.4f} | '
        f'IoU: {m[\"pooled_jaccard\"][\"mean\"]:.4f}±{m[\"pooled_jaccard\"][\"std\"]:.4f} | '
        f'AUC: {m[\"pooled_auc\"][\"mean\"]:.4f}±{m[\"pooled_auc\"][\"std\"]:.4f} | '
        f'Se: {m[\"pooled_se\"][\"mean\"]:.4f}±{m[\"pooled_se\"][\"std\"]:.4f} | '
        f'Sp: {m[\"pooled_sp\"][\"mean\"]:.4f}±{m[\"pooled_sp\"][\"std\"]:.4f} | '
        f'Acc: {m[\"pooled_acc\"][\"mean\"]:.4f}±{m[\"pooled_acc\"][\"std\"]:.4f} | '
        f'MCC: {m[\"pooled_mcc\"][\"mean\"]:.4f}±{m[\"pooled_mcc\"][\"std\"]:.4f}'
    )

out_json = f'./output_dir/fundusegmenter_retfound_{adapt}_raw_all_datasets_summary.json'
with open(out_json, 'w') as f:
    json.dump(summary_all, f, indent=2)
print(f'Saved aggregated 9-metric 3-dataset summary to {out_json}')
"
