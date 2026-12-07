"""把第 3 讲的实测结果和公式值对照（读 g7e/ 下的原始记录，只用标准库）。

斜线和水平线沿用第 2 讲在同一台 g7e 上的实测：显存读取 1524 GB/s，BF16 矩阵乘最高 416.7 TFLOP/s。
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(__file__))
from calc_l03 import QWEN3_8B, flops, kv_per_token, params  # noqa: E402

H = os.path.join(os.path.dirname(__file__), "g7e")
R, P_PEAK = 1524e9, 416.7e12
cfg = QWEN3_8B
c = kv_per_token(cfg)
W = 2 * params(cfg)["总数"]
W_step = W - 2 * params(cfg)["词嵌入"]  # decode 每步读的权重：词嵌入只查 B 行

print("== E2 prefill：浮点运算次数 ÷ 时间（B=1, S=0）==")
hf = {int(m[1]): float(m[2]) / 1e3 for m in re.finditer(r"prefill (\d+) ([\d.]+) ms", open(f"{H}/prefill_hf.txt").read())}
print("   P     F(TFLOPs)  注意力占比 | transformers 时间  TFLOP/s  ÷实测峰值 | vLLM TTFT  TFLOP/s  ÷实测峰值")
for P in sorted(hf):
    F = flops(cfg, 1, 0, P)
    v = json.load(open(f"{H}/vllm/pre_P{P}.json"))["median_ttft_ms"] / 1e3
    print(f"  {P:6d} {F['合计'] / 1e12:9.2f}  {100 * F['注意力'] / F['合计']:5.1f}% | {hf[P] * 1e3:8.1f} ms {F['合计'] / hf[P] / 1e12:7.1f} {F['合计'] / hf[P] / P_PEAK:6.0%}"
          f" | {v * 1e3:7.1f} ms {F['合计'] / v / 1e12:7.1f} {F['合计'] / v / P_PEAK:6.0%}")

print("\n== E2b prefill P=8192 的 GPU kernel 时间分类（transformers）==")
F = flops(cfg, 1, 0, 8192)
k = json.load(open(f"{H}/kernels_prefill_P8192.json"))


def cat(name):
    if re.search(r"fmha|flash|attention", name, re.I):
        return "注意力"
    if re.search(r"gemm|gemv|cublas|nvjet|splitKreduce", name, re.I):
        return "矩阵乘"
    if "direct_copy" in name or "copy_kernel" in name:
        return "复制与类型转换"
    return "其余逐元素与归约"


agg = {}
for n, v in k.items():
    agg[cat(n)] = agg.get(cat(n), 0) + v["us_total"] / 1e6
tot = sum(agg.values())
for n, t in sorted(agg.items(), key=lambda x: -x[1]):
    print(f"  {n:10s} {t * 1e3:7.1f} ms  {t / tot:5.1%}")
print(f"  矩阵乘：{(F['线性层'] + F['输出头']) / 1e12:.1f} TFLOPs ÷ {agg['矩阵乘'] * 1e3:.1f} ms = {(F['线性层'] + F['输出头']) / agg['矩阵乘'] / 1e12:.0f} TFLOP/s")
print(f"  注意力：{F['注意力'] / 1e12:.1f} TFLOPs ÷ {agg['注意力'] * 1e3:.1f} ms = {F['注意力'] / agg['注意力'] / 1e12:.0f} TFLOP/s")

print("\n== E3 decode 一步：读写字节 ÷ 实测带宽（vLLM，CUDA Graph，ITL 中位数）==")
print("  B      S   每步读(GB)  下界(ms)  实测 ITL(ms)  ÷  | TPOT(ms)")
for B, Ss in ((1, (1024, 2048, 4096, 8192, 16384, 32768)), (16, (1024, 2048, 4096, 8192, 16384))):
    for S in Ss:
        d = json.load(open(f"{H}/vllm/dec_B{B}_S{S}.json"))
        ctx = S + 64  # 输出 128 个 token，上下文从 S 涨到 S+128，取中点
        byt = W_step + B * c * ctx
        lb = byt / R
        itl = d["median_itl_ms"] / 1e3
        print(f"  {B:2d} {S:6d}  {byt / 1e9:9.2f}  {lb * 1e3:8.2f}  {itl * 1e3:10.2f}  {lb / itl:5.0%} | {d['median_tpot_ms']:7.2f}")

print("\n== E3a transformers decode 一步（StaticCache，CUDA 事件；GPU kernel 时间分类）==")
dj = json.load(open(f"{H}/gpu_l03_decode.json"))
for row in dj["decode_hf"]:
    B, S = row["B"], row["S"]
    k = json.load(open(f"{H}/kernels_decode_B{B}_S{S}.json"))
    agg = {}
    for n, v in k.items():
        agg[cat(n)] = agg.get(cat(n), 0) + v["us_total"] / 1e6
    kv = B * c * S
    print(f"  B={B} S={S}: 一步 {row['event_sec'] * 1e3:.1f} ms，kernel 合计 {row['gpu_kernel_sec'] * 1e3:.1f} ms；下界 {(W_step + kv) / R * 1e3:.1f} ms")
    for n, t in sorted(agg.items(), key=lambda x: -x[1]):
        print(f"      {n:10s} {t * 1e3:7.2f} ms")
    print(f"      矩阵乘读权重 {W_step / 1e9:.2f} GB ÷ 时间 = {W_step / agg['矩阵乘'] / 1e9:.0f} GB/s；"
          f"KV {kv / 1e9:.2f} GB ÷ 注意力时间 = {kv / agg['注意力'] / 1e9:.0f} GB/s")

print("\n== E4 KV 缓存容量（vLLM 启动日志）==")
log = open(f"{H}/vllm/server.log").read()
avail = float(re.search(r"Available KV cache memory: ([\d.]+) GiB", log)[1])
toks = int(re.search(r"GPU KV cache size: ([\d,]+) tokens", log)[1].replace(",", ""))
print(f"  日志：可用于 KV 的显存 {avail} GiB，KV 缓存 {toks:,d} 个 token")
print(f"  公式：{toks:,d} × {c:,d} 字节 = {toks * c / 2**30:.2f} GiB；{avail} GiB ÷ 144 KiB = {avail * 2**30 / c:,.0f} 个 token")
print(f"  8K 请求可同时放 {toks // 8192} 条（按 KV 缓存 token 数）；40,960 上限的请求 {toks / 40960:.2f} 条")
