#!/bin/bash
# 纯 decode 的单步时间：同一批 B 个请求一起开始，输出 256 和输出 1 的总延迟相减，再除以 255。
# 这样减掉了 prefill，剩下的就是 255 个 decode 步。
# 用法: bench_decode.sh <tag> <model_path> [额外 vllm 参数...]
set -e
TAG=$1; MODEL=$2; shift 2
source ~/vllm-env/bin/activate 2>/dev/null || true
OUT=~/results/$TAG; mkdir -p $OUT
for B in 1 4 16 64; do
  for O in 1 256; do
    vllm bench latency --model $MODEL --dtype bfloat16 --max-model-len 4096 \
      --batch-size $B --input-len 2048 --output-len $O --num-iters-warmup 2 --num-iters 5 \
      --output-json $OUT/lat_B${B}_O${O}.json "$@" > $OUT/lat_B${B}_O${O}.log 2>&1
  done
  python3 - <<EOF | tee -a $OUT/decode.txt
import json
a = json.load(open("$OUT/lat_B${B}_O1.json"))["avg_latency"]
b = json.load(open("$OUT/lat_B${B}_O256.json"))["avg_latency"]
step = (b - a) / 255 * 1000
print(f"B=$B prefill+1步 {a*1000:.1f} ms, 整批 {b*1000:.1f} ms, 每个 decode 步 {step:.2f} ms, decode 吞吐 {$B/step*1000:.0f} token/s")
EOF
done
echo DECODE_DONE $TAG
