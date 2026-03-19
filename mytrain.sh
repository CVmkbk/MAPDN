#!/usr/bin/env bash

if [ $# -lt 3 ]; then
  echo "Usage: bash $0 <alias> <save_path> <graph_dir>"
  exit 1
fi

ALIAS=$1
SAVE_PATH=$2
GRAPH_DIR=$3

VOLTAGE_BARRIER_TYPE="bowl"

if [ ! -d "$SAVE_PATH" ]; then
  mkdir -p "$SAVE_PATH"
fi

if [ ! -d "$GRAPH_DIR" ]; then
  echo "Error: graph_dir does not exist -> $GRAPH_DIR"
  exit 1
fi

# 1) Vanilla MAAC baseline (full attention)
export CUDA_VISIBLE_DEVICES=0
nohup python -u train_masked_maac.py \
  --alias "0" \
  --mode distributed \
  --scenario case141_3min_final \
  --voltage-barrier-type "$VOLTAGE_BARRIER_TYPE" \
  --alg-config args/alg_args/ablations/maac_masked_full.yaml \
  --save-path "$SAVE_PATH" \
  > "$SAVE_PATH/maac_full_141_${ALIAS}_${VOLTAGE_BARRIER_TYPE}.out" 2>&1 &

# 2) Mask-only
export CUDA_VISIBLE_DEVICES=0
nohup python -u train_masked_maac.py \
  --alias "1" \
  --mode distributed \
  --scenario case141_3min_final \
  --voltage-barrier-type "$VOLTAGE_BARRIER_TYPE" \
  --graph-dir "$GRAPH_DIR" \
  --alg-config args/alg_args/ablations/maac_masked_mask_only.yaml \
  --save-path "$SAVE_PATH" \
  > "$SAVE_PATH/maac_mask_only_141_${ALIAS}_${VOLTAGE_BARRIER_TYPE}.out" 2>&1 &

# 3) Mask + Dynamic Edge Bias (fixed beta, v1)
export CUDA_VISIBLE_DEVICES=0
nohup python -u train_masked_maac.py \
  --alias "2" \
  --mode distributed \
  --scenario case141_3min_final \
  --voltage-barrier-type "$VOLTAGE_BARRIER_TYPE" \
  --graph-dir "$GRAPH_DIR" \
  --alg-config args/alg_args/ablations/maac_masked_mask_prior_fixed_log_b050.yaml \
  --save-path "$SAVE_PATH" \
  > "$SAVE_PATH/maac_mask_prior_fixed_b050_141_${ALIAS}_${VOLTAGE_BARRIER_TYPE}.out" 2>&1 &

# 4) Mask + Dynamic Edge Bias (learnable scalar beta)
export CUDA_VISIBLE_DEVICES=0
nohup python -u train_masked_maac.py \
  --alias "3" \
  --mode distributed \
  --scenario case141_3min_final \
  --voltage-barrier-type "$VOLTAGE_BARRIER_TYPE" \
  --graph-dir "$GRAPH_DIR" \
  --alg-config args/alg_args/ablations/maac_masked_mask_prior_learnable_scalar_log_b050.yaml \
  --save-path "$SAVE_PATH" \
  > "$SAVE_PATH/maac_mask_prior_scalar_b050_141_${ALIAS}_${VOLTAGE_BARRIER_TYPE}.out" 2>&1 &

# 5) Mask + Dynamic Edge Bias (learnable head beta, final version)
export CUDA_VISIBLE_DEVICES=0
nohup python -u train_masked_maac.py \
  --alias "4" \
  --mode distributed \
  --scenario case141_3min_final \
  --voltage-barrier-type "$VOLTAGE_BARRIER_TYPE" \
  --graph-dir "$GRAPH_DIR" \
  --alg-config args/alg_args/ablations/maac_masked_mask_prior_learnable_head_log_b050.yaml \
  --save-path "$SAVE_PATH" \
  > "$SAVE_PATH/maac_mask_prior_head_b050_141_${ALIAS}_${VOLTAGE_BARRIER_TYPE}.out" 2>&1 &

echo "Submitted case141 stage-2 masked-MAAC experiments."
echo "alias=$ALIAS"
echo "voltage_barrier_type=$VOLTAGE_BARRIER_TYPE"
echo "save_path=$SAVE_PATH"
echo "graph_dir=$GRAPH_DIR"