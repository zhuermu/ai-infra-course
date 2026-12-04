#!/bin/bash
# trn2.3xlarge（1 颗 Trainium2，LNC=2 → 4 个逻辑 NeuronCore）上的第 1 讲实测。在实验机上后台运行。
set -x
source /opt/aws_neuronx_venv_pytorch_inference_vllm_0_29_0_1_2_0/bin/activate
python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__)"
pip list 2>/dev/null | grep -iE 'neuron|vllm' > ~/neuron_pkgs.txt
python - <<'EOF'
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen3-8B", local_dir="/home/ubuntu/models/Qwen3-8B",
                  allow_patterns=["*.json", "*.safetensors", "*.txt", "tokenizer*"])
EOF
neuron-ls > ~/neuron_ls.txt
# trn2.3xlarge 没有 EFA 网卡，跳过 EFA 的 CPU 亲和性设置（报错信息里给的办法，只影响 CPU 绑核，不影响结果正确性）
export NEURON_SKIP_EFA_AFFINITY=1
# 张量并行 4：权重切成 4 份，分到同一颗芯片的 4 个逻辑核上，这样整颗芯片的 HBM 带宽都用上
time bash ~/bench_serve.sh trn2-tp4 /home/ubuntu/models/Qwen3-8B --tensor-parallel-size 4 --max-num-seqs 64 --block-size 32
echo TRN2_DONE
