#!/bin/bash
# trn2：B=1 时采一段 decode 的 Neuron 设备 profile（rank 0，也就是 4 个逻辑核里的第 1 个）
source /opt/aws_neuronx_venv_pytorch_inference_vllm_0_29_0_1_2_0/bin/activate
export NEURON_SKIP_EFA_AFFINITY=1
cd ~; rm -rf ~/nrt_profile; mkdir -p ~/results/trn2-prof
vllm serve /home/ubuntu/models/Qwen3-8B --served-model-name qwen3-8b --dtype bfloat16 --max-model-len 4096 \
  --host 127.0.0.1 --port 8000 --tensor-parallel-size 4 --max-num-seqs 64 --block-size 32 \
  --profiler-config '{"profiler": "cuda", "delay_iterations": 40, "max_iterations": 8}' \
  --additional-config '{"neuron_profiler": {"activities": ["device_profile", "system_profile"], "neuron_cores": [0], "output_dir": "/home/ubuntu/nrt_profile"}}' \
  > ~/results/trn2-prof/server.log 2>&1 &
SP=$!
for i in $(seq 1 400); do curl -s 127.0.0.1:8000/v1/models >/dev/null && break; sleep 5; done
echo "ready after $((i*5))s"
python3 - <<'EOF'
import json, urllib.request, random
# 先发一个请求预热，再开始 profile，再发一个 2048 输入、128 输出的请求
def go(n):
    random.seed(n)
    prompt = [random.randint(1000, 100000) for _ in range(2048)]
    body = json.dumps({"model": "qwen3-8b", "prompt": prompt, "max_tokens": 128, "ignore_eos": True}).encode()
    urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8000/v1/completions", body,
                           {"Content-Type": "application/json"}), timeout=600).read()
go(0)
urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8000/start_profile", b"", method="POST")).read()
go(1)
urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8000/stop_profile", b"", method="POST")).read()
print("profiled")
EOF
sleep 20
kill $SP; wait $SP 2>/dev/null
find ~/nrt_profile -type f | head -20
echo PROF_DONE
