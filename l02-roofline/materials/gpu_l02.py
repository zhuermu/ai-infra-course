"""第 2 讲 GPU 实测：把矩阵乘、逐元素运算、FP8 矩阵乘的点画到屋顶线下面。

用法：python gpu_l02.py > gpu_l02.json
  E0 先测两条"斜线"：显存只读带宽（4 GB，远大于 L2）和 L2 只读带宽（16 MiB，放得进 L2）。
  E1 BF16 矩阵乘 Y = X W 扫描：K = N ∈ {4096, 16384}，M = 1 … 8192 翻倍取点；
     每个点测两遍：hot（权重留在 L2，和第 1 讲同样的测法）和 cold（每次计时前写一遍 512 MiB 冲掉 L2）。
  E2 FFN 激活链 Z = SiLU(G) ⊙ U，G、U 是 [1024, 12288] 的 BF16：分开执行 vs torch.compile 融合；
     再加一步 FP8 量化，比较三步分开、前两步融合、三步全融合。
  E3 FP8（e4m3）矩阵乘扫描，和 E1 同样的形状（torch._scaled_mm，按张量的 scale）。
"""
import json
import statistics
import torch
import torch.nn.functional as F

dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = False
props = torch.cuda.get_device_properties(0)
res = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda,
       "sm_count": props.multi_processor_count,
       "l2_bytes": getattr(props, "L2_cache_size", None)}

flush_buf = torch.empty(256 * 2**20, dtype=torch.bfloat16, device=dev).normal_()  # 512 MiB


def flush():
    # 读一遍 512 MiB，L2 里原来的内容被挤掉。用"读"而不是"写"：写会在 L2 里留下脏数据，
    # 下一个 kernel 读数据时要先把这些脏数据写回显存，计时就被污染了（第一版就踩了这个坑）。
    flush_buf.sum(dtype=torch.float32)


def timed(fn, iters=30, cold=False):
    """每次单独计时，取中位数。cold=True 时每次计时前先冲掉 L2（冲缓存的时间不算进去）。"""
    for _ in range(3):
        fn()
    ts = []
    for _ in range(iters):
        if cold:
            flush()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) / 1000)
    return statistics.median(ts)


def timed_loop(fn, iters):
    """连续跑 iters 次取平均：用于很短的操作，减少单次计时的误差。"""
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / 1000 / iters


# ── E0：两条斜线 ─────────────────────────────────────────────────────────────
bw = []
x = torch.empty(2 * 10**9, dtype=torch.bfloat16, device=dev).normal_()  # 4 GB
t = timed_loop(lambda: x.sum(dtype=torch.float32), 20)
bw.append({"level": "dram", "bytes": x.numel() * 2, "sec": t, "GBps": x.numel() * 2 / t / 1e9})
del x
for mib in (8, 16, 32):
    y = torch.empty(mib * 2**20 // 2, dtype=torch.bfloat16, device=dev).normal_()
    t = timed_loop(lambda: y.sum(dtype=torch.float32), 2000)
    bw.append({"level": f"l2?{mib}MiB", "bytes": y.numel() * 2, "sec": t, "GBps": y.numel() * 2 / t / 1e9})
res["bandwidth"] = bw


def mm_point(M, K, N, sec, bytes_per_el=2, out_bytes=2):
    F_ = 2 * M * K * N
    V = bytes_per_el * (M * K + K * N) + out_bytes * M * N
    return {"M": M, "K": K, "N": N, "sec": sec, "flops": F_, "bytes_min": V,
            "AI": F_ / V, "TFLOPs": F_ / sec / 1e12, "GBps_min": V / sec / 1e9}


# ── E1：BF16 矩阵乘扫描 ──────────────────────────────────────────────────────
Ms = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
e1 = []
for KN in (4096, 16384):
    w = torch.randn(KN, KN, device=dev, dtype=torch.bfloat16) / KN**0.5
    for M in Ms:
        xm = torch.randn(M, KN, device=dev, dtype=torch.bfloat16)
        for cold in (False, True):
            t = timed(lambda: xm @ w, 30 if M <= 2048 else 10, cold=cold)
            e1.append({**mm_point(M, KN, KN, t), "cold": cold})
    del w
res["e1_bf16_mm"] = e1

# ── E2：逐元素运算与融合 ─────────────────────────────────────────────────────
# 两种大小：原书的 [1024, 12288]（每个张量 24 MiB，整套放得进 128 MiB 的 L2），
# 和 [8192, 12288]（每个 192 MiB，放不进 L2，必须走显存）。
scale = torch.tensor(0.05, device=dev)
act_fused = torch.compile(lambda g, u: F.silu(g) * u)
act_quant_fused = torch.compile(lambda g, u, s: ((F.silu(g) * u) / s).to(torch.float8_e4m3fn))
e2 = []
for rows in (1024, 8192):
    G = torch.randn(rows, 12288, device=dev, dtype=torch.bfloat16)
    U = torch.randn(rows, 12288, device=dev, dtype=torch.bfloat16)
    unit = G.numel() * 2  # 一个 BF16 张量的字节数

    def act_sep():
        T = F.silu(G)
        return T * U

    def act_quant_sep():
        T = F.silu(G)
        Z = T * U
        return (Z / scale).to(torch.float8_e4m3fn)

    def act_quant_2fused():
        Z = act_fused(G, U)
        return (Z / scale).to(torch.float8_e4m3fn)

    # 字节数按"一个 BF16 张量 = 1 份"数：分开 5 份，融合 3 份；带量化：6.5 / 4.5 / 2.5 份
    for name, fn, units in [("silu_mul_separate", act_sep, 5),
                            ("silu_mul_fused", lambda: act_fused(G, U), 3),
                            ("silu_mul_quant_separate", act_quant_sep, 6.5),
                            ("silu_mul_quant_2fused", act_quant_2fused, 4.5),
                            ("silu_mul_quant_fused", lambda: act_quant_fused(G, U, scale), 2.5)]:
        for cold in (False, True):
            t = timed(fn, 50 if rows == 1024 else 20, cold=cold)
            e2.append({"rows": rows, "name": name, "cold": cold, "sec": t, "bytes_theory": units * unit,
                       "GBps_effective": units * unit / t / 1e9})
    del G, U
res["e2_elementwise"] = e2

# ── E3：FP8 矩阵乘扫描 ───────────────────────────────────────────────────────
e3 = []
try:
    one = torch.tensor(1.0, device=dev)
    for KN in (4096, 16384):
        w8 = (torch.randn(KN, KN, device=dev) / KN**0.5).to(torch.float8_e4m3fn)  # (N, K) 行优先
        for M in Ms:
            if M < 16:
                continue  # _scaled_mm 要求 M 是 16 的倍数
            x8 = torch.randn(M, KN, device=dev).to(torch.float8_e4m3fn)
            f = lambda: torch._scaled_mm(x8, w8.t(), scale_a=one, scale_b=one, out_dtype=torch.bfloat16)
            f()
            for cold in (False, True):
                t = timed(f, 30 if M <= 2048 else 10, cold=cold)
                e3.append({**mm_point(M, KN, KN, t, bytes_per_el=1, out_bytes=2), "cold": cold})
        del w8
except Exception as ex:  # noqa: BLE001
    res["e3_error"] = repr(ex)
res["e3_fp8_mm"] = e3

print(json.dumps(res, indent=1))
