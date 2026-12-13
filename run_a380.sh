#!/usr/bin/env bash
# WRHW on Intel Arc A380（6GB / XPU）专用流水线
#
# A380 上必须改的三件事（已在本脚本里配好）：
#   1. seq_len 512（不是 1024）—— XPU 没有 flash attention，注意力显存是 O(T²)
#   2. batch 8 + grad_accum 4 —— 等效 batch 32，显存只需 1.8GB
#   3. SFT max_len 768 + 只跑 1~2 epoch —— 46k 条样本 x 1024 padding 太慢
#
# 用法：
#   bash run_a380.sh                    # 精选语料 data/，全套约 3 小时
#   DATA_DIR=data_pool bash run_a380.sh # 扩容语料，全套约 10~12 小时（过夜）
set -euo pipefail
PYTHON="${PYTHON:-python}"
OUT="${OUT:-out_a380}"
DATA_DIR="${DATA_DIR:-data}"
EPOCHS="${EPOCHS:-12}"
SFT_EPOCHS="${SFT_EPOCHS:-2}"

echo "=============================================================="
echo " WRHW on Arc A380 | data=$DATA_DIR | out=$OUT"
echo " 预计: 预训练约 1.2h(data) / 7.2h(data_pool)，SFT 1 epoch 约 0.5~2.6h"
echo "=============================================================="

$PYTHON check_env.py --data_dir "$DATA_DIR" || true

echo
echo ">>> [1/3] 预训练"
$PYTHON train.py --preset small --data_dir "$DATA_DIR" --out_dir "$OUT" \
    --seq_len 512 --batch_size 8 --grad_accum 4 \
    --epochs "$EPOCHS" --lr 6e-4 --eval_interval 100 --log_interval 20 \
    --resume

echo
echo ">>> [2/3] SFT（A380 必须 batch 4 + max_len 768，1024 会 OOM）"
$PYTHON sft.py --data_dir "$DATA_DIR" \
    --pretrain "$OUT/pretrain_best.pt" --out_dir "$OUT" \
    --epochs "$SFT_EPOCHS" --batch_size 4 --max_len 768 --eval_interval 300

echo
echo ">>> [3/3] 评测"
$PYTHON eval.py --ckpt "$OUT/wrhw_sft_best.pt" --data_dir "$DATA_DIR" \
    --n 1 --max_new_tokens 800 --out "$OUT/eval_report.json" \
    --save_text "$OUT/eval_samples.txt"

echo
echo "完成。写作： $PYTHON sample.py --ckpt $OUT/wrhw_sft_best.pt --chat"
