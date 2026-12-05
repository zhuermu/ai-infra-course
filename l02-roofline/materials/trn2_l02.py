"""第 2 讲 Trainium2 实测：同样的矩阵乘和逐元素运算，用 torch-neuronx（PyTorch 原生 neuron 后端）跑在 1 个逻辑核上。

用法（实验机上）：NEURON_RT_VISIBLE_CORES=0 python trn2_l02.py > trn2_l02.json
trn2.3xlarge 是 1 颗 Trainium2，LNC=2 时分成 4 个逻辑核；这里只用 1 个逻辑核，
所以它分到的算力和带宽按整颗芯片的 1/4 算：BF16 约 166.75 TFLOP/s，HBM 约 725 GB/s（官方值换算）。

计时方法：每个形状用 torch.compile(backend="neuron") 编译成一张图。图里连乘 R 个不同的权重
（y = y @ W1 @ W2 …），R = 1 和 R = 8 各编译一次，(t8 - t1) / 7 就是一次矩阵乘的设备时间，
图启动的固定开销被减掉。第一次调用包含编译，编译时间单独记下来。
"""
import json
import os
import statistics
import sys
import time

import torch
import torch_neuronx  # noqa: F401  注册 neuron 设备

dev = "neuron"
res = {"torch": torch.__version__, "torch_neuronx": torch_neuronx.__version__ if hasattr(torch_neuronx, "__version__") else None,
       "visible_cores": os.environ.get("NEURON_RT_VISIBLE_CORES")}


def sync():
    torch.neuron.synchronize()


def run(fn, iters=10):
    t0 = time.perf_counter()
    fn()
    sync()
    first = time.perf_counter() - t0  # 含编译（或命中编译缓存）
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        sync()
        ts.append(time.perf_counter() - t0)
    return first, statistics.median(ts)


def make_chain(R):
    def f(x, *ws):
        y = x
        for w in ws[:R]:
            y = y @ w
        return y
    return torch.compile(f, backend="neuron", dynamic=False)


# ── 带宽：对一个大张量求和（只读） ─────────────────────────────────────────────
bw = []
rsum = torch.compile(lambda t: t.float().sum(), backend="neuron", dynamic=False)
rscale = torch.compile(lambda t: t * 2, backend="neuron", dynamic=False)
for gib in (1,):
    big = torch.randn(gib * 2**30 // 2, dtype=torch.bfloat16).to(dev)
    first, t = run(lambda: rsum(big))
    bw.append({"op": "sum(read)", "bytes": gib * 2**30, "first_sec": first, "sec": t, "GBps": gib * 2**30 / t / 1e9})
    print(json.dumps(bw[-1]), file=sys.stderr, flush=True)
    first, t = run(lambda: rscale(big))
    bw.append({"op": "x*2(read+write)", "bytes": 2 * gib * 2**30, "first_sec": first, "sec": t, "GBps": 2 * gib * 2**30 / t / 1e9})
    print(json.dumps(bw[-1]), file=sys.stderr, flush=True)
    del big
res["bandwidth"] = bw

# ── 矩阵乘扫描 ───────────────────────────────────────────────────────────────
Ms = [int(m) for m in os.environ.get("L02_MS", "1,16,64,256,1024,4096").split(",")]
KNs = [int(k) for k in os.environ.get("L02_KNS", "4096,8192").split(",")]
mm = []
for KN in KNs:
    ws = [(torch.randn(KN, KN, dtype=torch.bfloat16) / KN**0.5).to(dev) for _ in range(8)]
    for M in Ms:
        x = torch.randn(M, KN, dtype=torch.bfloat16).to(dev)
        f1, f8 = make_chain(1), make_chain(8)
        c1, t1 = run(lambda: f1(x, *ws))
        c8, t8 = run(lambda: f8(x, *ws))
        per = (t8 - t1) / 7
        F_ = 2 * M * KN * KN
        V = 2 * (M * KN + KN * KN + M * KN)
        mm.append({"M": M, "K": KN, "N": KN, "first_R1": c1, "first_R8": c8,
                   "t_R1": t1, "t_R8": t8, "sec": per, "flops": F_, "bytes_min": V, "AI": F_ / V,
                   "TFLOPs": F_ / per / 1e12 if per > 0 else None,
                   "GBps_min": V / per / 1e9 if per > 0 else None})
        print(json.dumps(mm[-1]), file=sys.stderr, flush=True)
    del ws
res["mm_bf16"] = mm

# ── 逐元素：SiLU(G) ⊙ U。一张图（编译器可以融合） vs 两张图（中间结果 T 写回 HBM） ──
G = torch.randn(1024, 12288, dtype=torch.bfloat16).to(dev)
U = torch.randn(1024, 12288, dtype=torch.bfloat16).to(dev)
g_fused = torch.compile(lambda g, u: torch.nn.functional.silu(g) * u, backend="neuron", dynamic=False)
g_silu = torch.compile(lambda g: torch.nn.functional.silu(g), backend="neuron", dynamic=False)
g_mul = torch.compile(lambda t, u: t * u, backend="neuron", dynamic=False)
ew = []
for name, fn, mib in (("silu_mul_one_graph", lambda: g_fused(G, U), 72),
                      ("silu_mul_two_graphs", lambda: g_mul(g_silu(G), U), 120),
                      ("silu_only", lambda: g_silu(G), 48)):
    first, t = run(fn, 20)
    ew.append({"name": name, "first_sec": first, "sec": t, "bytes_theory": mib * 2**20,
               "GBps_effective": mib * 2**20 / t / 1e9})
    print(json.dumps(ew[-1]), file=sys.stderr, flush=True)
res["elementwise"] = ew
print(json.dumps(res, indent=1))
