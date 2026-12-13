#!/usr/bin/env bash
# WRHW 一键训练流水线（A100 单卡）
#
# 用法：
#   bash run_all.sh                          # 用扩容语料 data_pool，small，12 epoch
#   USE_POOL=0 bash run_all.sh               # 只用精选 9000 篇（data）
#   PRESET=medium EPOCHS=20 bash run_all.sh  # 更大模型
#   SKIP_PREPARE=1 bash run_all.sh           # 数据已准备好，直接训练
#
# 环境变量：
#   CORPUS  精选语料目录（默认 ../zuowen_corpus/output）
#   POOLDIR 候选池目录（默认 ../zuowen_corpus/pool）
#   USE_POOL 1=使用候选池扩容（默认 1）
#   PRESET  tiny|small|medium（默认 small）
#   EPOCHS  预训练轮数（默认 12）
#   SFT_EPOCHS SFT 轮数（默认 3）
#   OUT     输出目录（默认 out）
set -euo pipefail

PYTHON="${PYTHON:-python3}"
CORPUS="${CORPUS:-../zuowen_corpus/output}"
POOLDIR="${POOLDIR:-../zuowen_corpus/pool}"
USE_POOL="${USE_POOL:-1}"
PRESET="${PRESET:-small}"
EPOCHS="${EPOCHS:-12}"
SFT_EPOCHS="${SFT_EPOCHS:-3}"
OUT="${OUT:-out}"
SKIP_PREPARE="${SKIP_PREPARE:-0}"

if [ "$USE_POOL" = "1" ]; then
  DATA_DIR="${DATA_DIR:-data_pool}"
else
  DATA_DIR="${DATA_DIR:-data}"
fi

echo "=============================================================="
echo " WRHW 流水线"
echo "   preset=$PRESET  epochs=$EPOCHS  sft_epochs=$SFT_EPOCHS"
echo "   data=$DATA_DIR  out=$OUT  use_pool=$USE_POOL"
echo "=============================================================="

# ---- 0. 环境自检 ----
$PYTHON check_env.py --data_dir "$DATA_DIR" || true

# ---- 1. 数据处理 ----
if [ "$SKIP_PREPARE" != "1" ]; then
  echo
  echo ">>> [1/4] 预处理语料"
  if [ "$USE_POOL" = "1" ]; then
    $PYTHON prepare_data.py --src "$CORPUS" --out "$DATA_DIR" \
       --extra_zuowen "$POOLDIR/candidates_epub.csv" \
       --extra_bnu "$POOLDIR/pool_bnu.csv"
  else
    $PYTHON prepare_data.py --src "$CORPUS" --out "$DATA_DIR"
  fi
else
  echo ">>> [1/4] 跳过预处理（SKIP_PREPARE=1）"
fi

# ---- 2. 预训练 ----
echo
echo ">>> [2/4] 预训练"
$PYTHON train.py --preset "$PRESET" --data_dir "$DATA_DIR" --out_dir "$OUT" \
    --epochs "$EPOCHS" --batch_size 32 --seq_len 1024 --lr 6e-4

# ---- 3. SFT ----
echo
echo ">>> [3/4] SFT 指令微调"
$PYTHON sft.py --data_dir "$DATA_DIR" \
    --pretrain "$OUT/pretrain_best.pt" --out_dir "$OUT" --epochs "$SFT_EPOCHS"

# ---- 4. 评测 ----
echo
echo ">>> [4/4] 生成质量评测"
$PYTHON eval.py --ckpt "$OUT/wrhw_sft_best.pt" --data_dir "$DATA_DIR" \
    --n 2 --out "$OUT/eval_report.json" --save_text "$OUT/eval_samples.txt"

echo
echo "=============================================================="
echo " 全部完成"
echo "   pretrain : $OUT/pretrain_best.pt"
echo "   sft      : $OUT/wrhw_sft_best.pt"
echo "   日志     : $OUT/log.csv"
echo "   评测     : $OUT/eval_report.json  $OUT/eval_samples.txt"
echo
echo " 开始写作： $PYTHON sample.py --ckpt $OUT/wrhw_sft_best.pt --chat"
echo "=============================================================="
