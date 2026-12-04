#!/bin/bash
# 第 1 讲批处理实测：同一个模型，B = 1/4/16/64 个并发请求，每个请求输入 2048、输出 256 个 token。
# 用法: bench_serve.sh <tag> <model_path> [额外的 vllm serve 参数...]
# 结果写到 ~/results/<tag>/B<N>.json
set -e
TAG=$1; MODEL=$2; shift 2
source ~/vllm-env/bin/activate 2>/dev/null || true
OUT=~/results/$TAG; mkdir -p $OUT
vllm serve $MODEL --served-model-name qwen3-8b --dtype bfloat16 --max-model-len 4096 \
  --host 127.0.0.1 --port 8000 "$@" > $OUT/server.log 2>&1 &
SP=$!
for i in $(seq 1 360); do curl -s 127.0.0.1:8000/v1/models >/dev/null && break; sleep 5; done
echo "server ready after $((i*5))s" | tee $OUT/ready.txt
# 预热：第一次请求会触发编译和缓存分配，不计入结果
vllm bench serve --backend vllm --base-url http://127.0.0.1:8000 --model qwen3-8b --tokenizer $MODEL \
  --dataset-name random --random-input-len 2048 --random-output-len 256 --ignore-eos \
  --max-concurrency 64 --num-prompts 64 --seed 1 > $OUT/warmup.log 2>&1
for B in 1 4 16 64; do
  N=$((B*4)); [ $N -lt 8 ] && N=8
  vllm bench serve --backend vllm --base-url http://127.0.0.1:8000 --model qwen3-8b --tokenizer $MODEL \
    --dataset-name random --random-input-len 2048 --random-output-len 256 --ignore-eos \
    --max-concurrency $B --num-prompts $N --seed 0 \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90 \
    --save-result --result-dir $OUT --result-filename B$B.json > $OUT/B$B.log 2>&1
  python3 -c "import json;d=json.load(open('$OUT/B$B.json'));print('B=$B','out_tok/s',round(d['output_throughput'],1),'TPOT_p50_ms',round(d['median_tpot_ms'],2),'TTFT_p50_ms',round(d['median_ttft_ms'],1))" | tee -a $OUT/summary.txt
done
kill $SP; wait $SP 2>/dev/null || true
echo BENCH_DONE $TAG
