"""第 3 讲 GPU 实验（g7e，RTX PRO 6000 Blackwell Server Edition，Qwen3-8B BF16，Hugging Face transformers）。

E2  prefill 时间随输入长度 P（B=1，S=0），只算末尾 1 个 token 的 logits，CUDA 事件计时取中位数。
E3a decode 一步的 GPU kernel 时间分类（B=1/16，S=8192），用 torch.profiler 统计每个 kernel 的 GPU 时间。
    KV 缓存用 StaticCache 预先分配，再用随机数填满前 S 个位置：计时只关心读写字节数，不关心数值。
    （DynamicCache 每步把整份缓存拼接一次，会多出一次整份 KV 的复制，所以不用它。）
E2b prefill P=8192 的 kernel 时间分类。
结果写到 gpu_l03.json，kernel 明细写到 kernels_*.json。
"""
import json
import os
import statistics
import sys
import time

import torch
from torch.profiler import ProfilerActivity, profile
from transformers import AutoModelForCausalLM, StaticCache

MODEL = os.path.expanduser("~/models/Qwen3-8B")  # 加 --skip-prefill 只跑 decode 部分
OUT_JSON = "gpu_l03_decode.json" if "--skip-prefill" in sys.argv else "gpu_l03.json"
dev = "cuda"
torch.manual_seed(0)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
cfg = model.config
V = cfg.vocab_size
out = {"env": {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
               "attn": model.config._attn_implementation}}


def timed(fn, reps):
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        a.record(); fn(); b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) / 1e3)
    return statistics.median(ts), ts


def kernel_table(fn, tag, steps=3):
    fn(); torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
        for _ in range(steps):
            fn()
        torch.cuda.synchronize()
    rows = {}
    for e in prof.key_averages():
        t = e.device_time_total if hasattr(e, "device_time_total") else e.cuda_time_total
        if e.device_type.name == "CUDA" and t > 0:
            rows[e.key] = {"us_total": t / steps, "count": e.count / steps}
    json.dump(rows, open(f"kernels_{tag}.json", "w"), indent=1)
    return rows


# ---------- E2 prefill ----------
@torch.no_grad()
def prefill(P):
    ids = torch.randint(0, V, (1, P), device=dev)
    return lambda: model(input_ids=ids, use_cache=False, logits_to_keep=1)


out["prefill"] = []
for P in ((1024, 2048, 4096, 8192, 16384, 32768) if "--skip-prefill" not in sys.argv else ()):
    f = prefill(P)
    with torch.no_grad():
        f(); f()
        med, ts = timed(f, 5)
    out["prefill"].append({"P": P, "sec": med, "all": ts})
    print("prefill", P, round(med * 1e3, 2), "ms", flush=True)
if "--skip-prefill" not in sys.argv:
    with torch.no_grad():
        kernel_table(prefill(8192), "prefill_P8192", steps=2)


# ---------- E3a decode kernel breakdown ----------
@torch.no_grad()
def decode(B, S):
    cache = StaticCache(config=cfg, max_cache_len=S + 1)
    nkv, dh = cfg.num_key_value_heads, cfg.head_dim
    pos = torch.arange(S, device=dev)
    for li in range(cfg.num_hidden_layers):
        k = torch.randn(B, nkv, S, dh, device=dev, dtype=torch.bfloat16)
        cache.update(k, torch.randn_like(k), li, {"cache_position": pos})
        del k
    ids = torch.randint(0, V, (B, 1), device=dev)
    cp = torch.tensor([S], device=dev)

    # 每一步都写到同一个位置 S：计时只看一步。StaticLayer 每次 update 会把写入位置加 1，
    # 所以每步之前把它拨回 S（每层一个 fill_ 小 kernel，GPU 时间可以忽略，明细里单独可见）。
    def step():
        for layer in cache.layers:
            layer.cumulative_length.fill_(S)
        return model(input_ids=ids, past_key_values=cache, cache_position=cp, use_cache=True, logits_to_keep=1)
    return step


out["decode_hf"] = []
for B, S in ((1, 8192), (16, 8192), (1, 32768)):
    f = decode(B, S)
    with torch.no_grad():
        f(); f()
        med, ts = timed(f, 10)
        t0 = time.perf_counter()
        for _ in range(10):
            f()
        torch.cuda.synchronize()
        wall = (time.perf_counter() - t0) / 10
        rows = kernel_table(f, f"decode_B{B}_S{S}", steps=5)
    gpu_busy = sum(r["us_total"] for r in rows.values()) / 1e6
    out["decode_hf"].append({"B": B, "S": S, "event_sec": med, "wall_sec": wall, "gpu_kernel_sec": gpu_busy,
                             "n_kernels": sum(r["count"] for r in rows.values())})
    print("decode", B, S, "event", round(med * 1e3, 2), "ms gpu-kernels", round(gpu_busy * 1e3, 2), "ms", flush=True)
    del f
    torch.cuda.empty_cache()

json.dump(out, open(OUT_JSON, "w"), indent=1)
print("DONE")
