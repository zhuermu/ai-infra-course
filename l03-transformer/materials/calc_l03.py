"""第 3 讲配套计算：从 config.json 算参数量、浮点运算次数、KV 缓存和容量预算。

只用 Python 标准库。用法：
    python3 calc_l03.py                 # 用内置的 Qwen3-8B 配置
    python3 calc_l03.py config.json     # 换成任意 Hugging Face 风格的 decoder-only 配置

计数口径：一次乘加记 2 次浮点运算；GB = 1e9 字节，GiB = 2**30 字节；BF16 每元素 2 字节。
只统计矩阵乘的浮点运算（权重投影、QK^T、AV、输出头），归一化、RoPE、Softmax、SiLU、残差单独列为“非矩阵运算”，不计入 F。
"""
import json
import sys

QWEN3_8B = {  # Hugging Face Qwen/Qwen3-8B config.json 中用到的字段
    "num_hidden_layers": 36, "hidden_size": 4096, "intermediate_size": 12288,
    "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
    "vocab_size": 151936, "tie_word_embeddings": False, "max_position_embeddings": 40960,
}
GB, GiB, KiB = 1e9, 2**30, 2**10


def shape(cfg):
    L, d, f = cfg["num_hidden_layers"], cfg["hidden_size"], cfg["intermediate_size"]
    nq, nkv = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    dh = cfg.get("head_dim") or d // nq
    V = cfg["vocab_size"]
    return L, d, f, nq, nkv, dh, V


def params(cfg):
    """按矩阵逐项数参数。归一化向量按 Qwen3 的结构计：每层 2 个 d 维 + Q、K 各一个 dh 维（QK Norm），末端 1 个 d 维。"""
    L, d, f, nq, nkv, dh, V = shape(cfg)
    attn = d * nq * dh + 2 * d * nkv * dh + nq * dh * d   # W_Q, W_K, W_V, W_O
    ffn = 3 * d * f                                       # gate, up, down
    norm_layer = 2 * d + 2 * dh
    emb = V * d
    head = 0 if cfg.get("tie_word_embeddings") else V * d
    total = L * (attn + ffn + norm_layer) + emb + head + d
    return {"每层注意力投影": attn, "每层 FFN": ffn, "每层归一化": norm_layer,
            "词嵌入": emb, "输出头": head, "末端归一化": d,
            "注意力投影合计": L * attn, "FFN 合计": L * ffn, "归一化合计": L * norm_layer + d,
            "总数": total}


def n_pair(B, S, P):
    """有效因果查询—键配对数：第 i 个新 token 看到 S + i 个位置。"""
    return B * (P * S + P * (P + 1) // 2)


def flops(cfg, B, S, P, m_out=None):
    """一次调用的矩阵浮点运算次数，分三项。m_out 默认每条请求只算末尾 1 个 token 的 logits。"""
    L, d, f, nq, nkv, dh, V = shape(cfg)
    p = params(cfg)
    m = B * P
    m_out = B if m_out is None else m_out
    linear = L * 2 * (p["每层注意力投影"] + p["每层 FFN"]) * m
    attn = L * 4 * nq * dh * n_pair(B, S, P)
    head = 2 * m_out * d * V
    return {"线性层": linear, "注意力": attn, "输出头": head, "合计": linear + attn + head}


def kv_per_token(cfg, b=2):
    L, d, f, nq, nkv, dh, V = shape(cfg)
    return 2 * L * nkv * dh * b


def b_max(mem_bytes, weight_bytes, kv_per_req, workspace=2 * GiB):
    return int((mem_bytes - weight_bytes - workspace) // kv_per_req)


def main():
    cfg = json.load(open(sys.argv[1])) if len(sys.argv) > 1 else QWEN3_8B
    L, d, f, nq, nkv, dh, V = shape(cfg)

    print("== 1. 参数量 ==")
    p = params(cfg)
    for k, v in p.items():
        print(f"  {k:10s} {v:>15,d}")
    W = 2 * p["总数"]
    print(f"  BF16 权重 {W / GB:.2f} GB = {W / GiB:.2f} GiB")
    groups = {"嵌入与输出头": p["词嵌入"] + p["输出头"], "注意力投影": p["注意力投影合计"],
              "FFN": p["FFN 合计"], "归一化": p["归一化合计"]}
    for k, v in groups.items():
        print(f"  {k:8s} {v / 1e9:7.3f} B  {100 * v / p['总数']:5.1f}%")
    print(f"  一层里 FFN 占投影参数 {p['每层 FFN'] / (p['每层 FFN'] + p['每层注意力投影']):.1%}")
    print(f"  每层权重参数的 2 倍 = {2 * (p['每层注意力投影'] + p['每层 FFN']):,d}（F 式里乘 m 的系数）")

    print("\n== 2. 浮点运算次数 ==")
    print(f"  小例子：S=2, P=3 的配对数 = {n_pair(1, 2, 3)}")
    for name, (B, S, P) in {"prefill B=1 S=0 P=8192": (1, 0, 8192),
                            "decode  B=1 S=8192 P=1": (1, 8192, 1)}.items():
        F = flops(cfg, B, S, P)
        print(f"  {name}: N_pair={n_pair(B, S, P):,d}")
        for k, v in F.items():
            print(f"    {k:4s} {v / 1e9:12.3f} GFLOPs  {100 * v / F['合计']:5.1f}%")
    print(f"  2N 法则：2 × 参数量 = {2 * p['总数'] / 1e9:.2f} GFLOPs")
    print("  decode 一步（B=1）注意力占比随上下文 S：")
    for S in (1024, 2048, 4096, 8192, 16384, 32768):
        F = flops(cfg, 1, S, 1)
        print(f"    S={S:6d}  合计 {F['合计'] / 1e9:6.2f} GFLOPs  注意力 {100 * F['注意力'] / F['合计']:5.1f}%")
    print("  prefill（B=1, S=0）注意力占比随输入长度 P：")
    for P in (1024, 2048, 4096, 8192, 16384, 32768):
        F = flops(cfg, 1, 0, P)
        print(f"    P={P:6d}  合计 {F['合计'] / 1e12:7.2f} TFLOPs  注意力 {100 * F['注意力'] / F['合计']:5.1f}%")
    print("  练习 1：m 相同、注意力不同")
    for B, S, P in ((4, 4096, 1024), (1, 4096, 4096)):
        F = flops(cfg, B, S, P)
        print(f"    B={B} S={S} P={P}: 线性 {F['线性层'] / 1e12:.2f} T，注意力 {F['注意力'] / 1e12:.2f} T，输出头 {F['输出头'] / 1e9:.2f} G")

    print("\n== 3. KV 缓存 ==")
    c = kv_per_token(cfg)
    print(f"  每 token {c:,d} 字节 = {c / KiB:.0f} KiB；8K 上下文 {c * 8192 / GiB:.3f} GiB")
    print(f"  若不用 GQA（KV 头数 = 查询头数 {nq}），每 token {c * nq // nkv / KiB:.0f} KiB")
    Rw = W - 2 * p["词嵌入"]  # decode 每步读的共享权重：嵌入只查 B 行，不整表读
    print(f"  decode 每步读的共享权重（不含词嵌入）{Rw / GB:.2f} GB")
    for H in (2048, 8192, 32768):
        print(f"    上下文 {H:5d}：KV 读取量超过权重读取量的最小 batch = {int(Rw // (c * H)) + 1}")
    # 一步 decode 的算术强度
    for B in (1, 16):
        F = flops(cfg, B, 8192, 1)["合计"]
        bytes_ = Rw + B * c * 8192
        print(f"  decode B={B} S=8192：F={F / 1e9:.1f} GFLOPs，读 {bytes_ / GB:.2f} GB，强度 {F / bytes_:.2f} FLOP/byte")

    print("\n== 4. 完整回答的累计读取（B=1, S=0, P=8192, G=1025）==")
    H, G = 8192, 1025
    nd = G - 1
    tok = nd * H + nd * (nd - 1) // 2
    print(f"  decode 次数 {nd}，累计读取 {tok:,d} 个 token 的 KV = {tok * c / GiB:.0f} GiB；结束时保存 {(H + nd) * c / GiB:.2f} GiB")
    for G in (513, 1025):
        nd = G - 1
        tok = nd * H + nd * (nd - 1) // 2
        print(f"  练习 2：G={G}: n_d={nd}，新增 KV {nd * c / 2**20:.0f} MiB，最终 KV {(H + nd) * c / GiB:.3f} GiB，累计读取 {tok * c / GiB:.0f} GiB")

    print("\n== 5. 容量预算（工作区预留 2 GiB，官方容量，推算）==")
    cards = {"RTX 4090（24 GB）": 24 * GB, "L40S（48 GB）": 48 * GB,
             "RTX PRO 6000 Server（96 GB）": 96 * GB, "H100 SXM（80 GB）": 80 * GB,
             "Trainium2 整颗芯片（96 GiB）": 96 * GiB, "Trainium3 整颗芯片（144 GiB）": 144 * GiB}
    for name, mem in cards.items():
        row = [f"{H // 1024}K:{max(b_max(mem, W, c * H), 0)}" for H in (2048, 4096, 8192, 16384, 32768)]
        print(f"  {name:28s} " + "  ".join(row))
    print(f"  练习 3：RTX PRO 6000 Server 8K，工作区 3 GiB → {b_max(96 * GB, W, c * 8192, 3 * GiB)}")
    print(f"  反推权重预算：24 GB，2 GiB 工作区，4 条 8K 请求，BF16 → 最多 {(24 * GB - 2 * GiB - 4 * c * 8192) / 2 / 1e9:.2f} B 参数")

    print("\n== 6. 前缀复用（练习 4）==")
    total, hit, G = 1443, 1392, 128
    S, P = hit, total - hit
    full, reuse = n_pair(1, 0, total), n_pair(1, S, P)
    print(f"  S={S} P={P} G={G} n_d={G - 1}，结束时上下文 {S + P + G - 1}，本轮新增 KV {(P + G - 1) * c / 2**20:.1f} MiB")
    print(f"  投影行数 {total} → {P}，减少 {1 - P / total:.1%}；配对数 {full:,d} → {reuse:,d}，减少 {1 - reuse / full:.1%}")


if __name__ == "__main__":
    main()
