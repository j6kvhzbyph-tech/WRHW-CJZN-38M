#!/usr/bin/env bash
# WRHW 冒烟测试：2~5 分钟跑通 预处理 -> 预训练 -> SFT -> 生成 全链路。
# 目的不是训出好模型，而是确认代码在你机器上能跑、不会白烧 A100 机时。
#
#   bash smoke_test.sh
set -euo pipefail
PYTHON="${PYTHON:-python3}"
DATA_DIR="${DATA_DIR:-data}"

echo ">>> [0/4] 环境自检"
$PYTHON check_env.py --data_dir "$DATA_DIR" || true

echo
echo ">>> [1/4] 预处理（若已存在则跳过）"
if [ ! -f "$DATA_DIR/train.bin" ]; then
  CORPUS="${CORPUS:-../zuowen_corpus/output}"
  $PYTHON prepare_data.py --src "$CORPUS" --out "$DATA_DIR"
else
  echo "    已存在 $DATA_DIR/train.bin，跳过"
fi

echo
echo ">>> [2/4] tiny 模型训练 60 步"
$PYTHON train.py --preset tiny --data_dir "$DATA_DIR" --out_dir out_smoke \
    --max_steps 60 --batch_size 16 --eval_interval 30 --log_interval 10 \
    --patience 0

echo
echo ">>> [3/4] SFT 20 步"
$PYTHON sft.py --data_dir "$DATA_DIR" --pretrain out_smoke/pretrain_best.pt \
    --out_dir out_smoke --max_steps 20 --batch_size 8 --eval_interval 10 --patience 0

echo
echo ">>> [4/4] 生成一段文字"
$PYTHON sample.py --ckpt out_smoke/wrhw_sft_best.pt --data_dir "$DATA_DIR" \
    --title "我的妈妈" --grade 5 --words 400 --max_new_tokens 200

echo
echo "冒烟测试通过。输出（仅 60 步，内容是乱码属正常）：out_smoke/"
echo "正式训练： bash run_all.sh"
