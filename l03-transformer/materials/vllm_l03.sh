#!/bin/bash
# 第 3 讲 vLLM 实验（g7e，Qwen3-8B BF16）。
# E4  KV 缓存容量：启动日志里的 "Available KV cache memory" 和 "GPU KV cache size"，与公式 每 token 144 KiB 对照。
# E3b decode 一步的时间随上下文长度：TPOT（第 2 个 token 起每个输出 token 的平均间隔），vLLM 默认开 CUDA Graph。
#     B=1：S = 1K..32K；B=16：S = 1K..16K。输出 128 个 token，ignore-eos。
# E2b prefill 时间随输入长度：TTFT（输出 1 个 token），B=1。
# 关闭前缀缓存，避免同一随机提示在两轮之间命中缓存。
set -e
MODEL=${1:-$HOME/models/Qwen3-8B}
OUT=~/l03/vllm; mkdir -p $OUT
source ~/vllm-env/bin/activate
vllm serve $MODEL --served-model-name qwen3-8b --dtype bfloat16 --max-model-len 40960 \
  --gpu-memory-utilization 0.9 --no-enable-prefix-caching \
  --host 127.0.0.1 --port 8000 > $OUT/server.log 2>&1 &
SP=$!
for i in $(seq 1 360); do curl -s 127.0.0.1:8000/v1/models >/dev/null && break; sleep 5; done
grep -E "KV cache|Maximum concurrency|Model loading took|memory" $OUT/server.log | tee $OUT/kv_capacity.txt

bench() {  # bench <tag> <conc> <in> <out> <n>
  vllm bench serve --backend vllm --base-url http://127.0.0.1:8000 --model qwen3-8b --tokenizer $MODEL \
    --dataset-name random --random-input-len $3 --random-output-len $4 --ignore-eos \
    --max-concurrency $2 --num-prompts $5 --seed $RANDOM \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90 \
    --save-result --result-dir $OUT --result-filename $1.json > $OUT/$1.log 2>&1
  python3 -c "import json;d=json.load(open('$OUT/$1.json'));print('$1','TPOT_p50_ms',round(d['median_tpot_ms'],3),'TTFT_p50_ms',round(d['median_ttft_ms'],2))" | tee -a $OUT/summary.txt
}
bench warmup 16 1024 64 32
for S in 1024 2048 4096 8192 16384 32768; do bench dec_B1_S$S 1 $S 128 4; done
for S in 1024 2048 4096 8192 16384; do bench dec_B16_S$S 16 $S 128 32; done
for P in 1024 2048 4096 8192 16384 32768; do bench pre_P$P 1 $P 1 4; done
kill $SP; wait $SP 2>/dev/null || true
echo VLLM_DONE
