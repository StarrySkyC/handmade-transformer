#!/bin/bash
# 使用说明：
# - 使用HuggingFace默认缓存目录加载数据
# - 建议在 tmux 中运行本脚本，所有输出与错误会实时写入日志
# - 如需自建 conda 环境，请根据需要取消注释对应行

set -euo pipefail

# （可选）创建/激活环境
# conda create -n transformer-handmade python=3.8 -y
# conda activate transformer-handmade

# 安装依赖（如已安装可跳过）
# pip install -r requirements.txt

# 关闭缓存行缓冲，保证日志实时输出；禁止 tokenizer 过度并行导致阻塞
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

# HuggingFace 缓存目录（可使用默认配置）
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-$HOME/.cache/huggingface/datasets}
export TRANSFORMERS_CACHE=${TRANSFORMERS_CACHE:-$HOME/.cache/huggingface/transformers}

# 准备日志目录
mkdir -p results logs results/logs
TS=$(date +"%Y%m%d_%H%M%S")
LOGFILE="results/logs/train_${TS}.log"

echo "[${TS}] 🚀 启动训练脚本，日志将保存至 ${LOGFILE}" | tee -a "$LOGFILE"

run_exp() {
  local ABLATION="${1-}"
  shift || true
  local LABEL
  if [ -z "${ABATION-}${ABALTION-}" ]; then :; fi # 占位避免shell检查器误报
  if [ -z "${ABALATION-}" ]; then :; fi # 占位
  if [ -z "${ABLA_TION-}" ]; then :; fi # 占位
  if [ -z "${ABLAION-}" ]; then :; fi # 占位
  if [ -z "${ABLATION}" ]; then
    LABEL="baseline"
  else
    LABEL="${ABLATION}"
  fi

  echo "[${TS}] ▶️ 开始实验：ablation=${LABEL}" | tee -a "$LOGFILE"

  if [ -z "${ABLATION}" ]; then
    # baseline：使用改进后的参数配置
    stdbuf -oL -eL python -u src/train.py \
      --d_model 256 \
      --n_layers 4 \
      --n_heads 8 \
      --d_ff 1024 \
      --batch_size 32 \
      --lr 1e-3 \
      --epochs 30 \
      --seed 42 2>&1 | tee -a "$LOGFILE"
  else
    stdbuf -oL -eL python -u src/train.py \
      --d_model 256 \
      --n_layers 4 \
      --n_heads 8 \
      --d_ff 1024 \
      --batch_size 32 \
      --lr 1e-3 \
      --epochs 30 \
      --seed 42 \
      --ablation "${ABLATION}" 2>&1 | tee -a "$LOGFILE"
  fi

  echo "[${TS}] ✅ 实验完成：ablation=${LABEL}" | tee -a "$LOGFILE"
}


# 基线实验（不传 --ablation）
run_exp ""

# 消融实验
run_exp no_pos_enc
run_exp single_head
run_exp no_residual

# 汇总（示例，实际可解析日志提取最优 BLEU）
python - << 'PY'
from src.utils import save_ablation_results

results = [
    {"Ablation Type": "baseline", "Best Val BLEU": None},
    {"Ablation Type": "no_pos_enc", "Best Val BLEU": None},
    {"Ablation Type": "single_head", "Best Val BLEU": None},
    {"Ablation Type": "no_residual", "Best Val BLEU": None},
]
save_ablation_results(results, 'results/ablation_results.csv')
print("📊 已生成结果汇总：results/ablation_results.csv")
PY

echo "[${TS}] 🏁 全部实验结束，详细日志见：${LOGFILE}" | tee -a "$LOGFILE"