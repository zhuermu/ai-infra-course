#!/bin/bash
# 第 2 讲 E4：用 Nsight Compute 量矩阵乘实际从显存读写了多少字节，和"每份数据只搬一次"的下限比。
# 在 g7e 上运行：bash ncu_l02.sh > ncu_l02.csv
cat > /tmp/ncu_target.py <<'EOF'
import torch
dev = "cuda"
flush = torch.empty(256 * 2**20, dtype=torch.bfloat16, device=dev).normal_()
for KN, Ms in ((4096, (1, 16, 256, 1024, 4096)), (16384, (1, 256, 4096))):
    w = torch.randn(KN, KN, device=dev, dtype=torch.bfloat16)
    for M in Ms:
        x = torch.randn(M, KN, device=dev, dtype=torch.bfloat16)
        x @ w                      # 预热，不计入（ncu 只采带 NVTX 区间的 kernel）
        flush.sum()                # 读 512 MiB 冲掉 L2，让权重从显存读
        torch.cuda.nvtx.range_push(f"mm_M{M}_K{KN}")
        x @ w
        torch.cuda.nvtx.range_pop()
        torch.cuda.synchronize()
EOF
NCU=$(command -v ncu || ls /opt/nvidia/nsight-compute/*/ncu /usr/local/cuda*/bin/ncu 2>/dev/null | tail -1)
# ncu 默认在每个 kernel 前冲掉缓存（--cache-control all），并把时钟锁在基础频率（--clock-control base），
# 所以这里量到的时间比 gpu_l02.py 的长，只用它的字节数。
sudo -E env PATH="$PATH" "$NCU" --nvtx --nvtx-include "regex:mm_.*/" --csv --page raw \
  --metrics gpu__time_duration.sum,dram__bytes_op_read.sum,dram__bytes_op_write.sum,lts__t_bytes.sum,launch__grid_size \
  "$(command -v python)" /tmp/ncu_target.py
