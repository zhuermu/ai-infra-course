"""第 1 讲 GPU 微基准：矩阵乘能跑到多少 TFLOP/s、显存带宽能跑到多少 GB/s。

用法：python gpu_micro.py > gpu_micro.json
"""
import json
import torch

dev = "cuda"
res = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}


def timed(fn, iters):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / 1000 / iters  # 秒/次


# 1) BF16 矩阵乘（输入 BF16，FP32 累加是 cuBLAS 默认）
mm = []
for n in (1024, 2048, 4096, 8192, 16384):
    a = torch.randn(n, n, device=dev, dtype=torch.bfloat16)
    b = torch.randn(n, n, device=dev, dtype=torch.bfloat16)
    t = timed(lambda: a @ b, 20 if n <= 8192 else 5)
    mm.append({"n": n, "sec": t, "tflops": 2 * n**3 / t / 1e12})
res["bf16_matmul"] = mm

# 2) 矩阵 × 向量（decode 的样子：每个权重只用一次）
mv = []
for n in (4096, 8192, 16384):
    w = torch.randn(n, n, device=dev, dtype=torch.bfloat16)
    for B in (1, 8, 64, 256):
        x = torch.randn(B, n, device=dev, dtype=torch.bfloat16)
        t = timed(lambda: x @ w, 50)
        bytes_w = n * n * 2
        mv.append({"n": n, "B": B, "sec": t, "tflops": 2 * B * n * n / t / 1e12,
                   "weight_GBps": bytes_w / t / 1e9})
res["bf16_matvec"] = mv

# 3) 显存带宽：拷贝（读 + 写各一次）和只读（求和）
bw = []
for gb in (1, 4):
    n = gb * 10**9 // 2
    x = torch.empty(n, device=dev, dtype=torch.bfloat16).normal_()
    y = torch.empty_like(x)
    t = timed(lambda: y.copy_(x), 20)
    bw.append({"GB": gb, "op": "copy(read+write)", "sec": t, "GBps": 2 * n * 2 / t / 1e9})
    t = timed(lambda: x.sum(), 20)
    bw.append({"GB": gb, "op": "sum(read)", "sec": t, "GBps": n * 2 / t / 1e9})
res["bandwidth"] = bw

print(json.dumps(res, ensure_ascii=False, indent=1))
