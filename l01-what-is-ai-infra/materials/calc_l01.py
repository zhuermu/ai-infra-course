"""第 1 讲配套计算：放得下吗、生成一个 token 至少多久、批处理转折点在哪。

只用 Python 标准库。换模型、换卡：改 HW 和下面的参数即可。
    python3 calc_l01.py
"""

# 官方值（出处见 sources.md）。tflops 指 BF16 稠密峰值，bw 单位 GB/s，cap 单位 GB（十进制）。
GiB = 2**30 / 1e9  # 1 GiB = 1.0737 GB
HW = {
    "L40S (g6e)":            {"cap": 48,          "bw": 864,  "tflops": 362.05},
    "RTX PRO 6000 S (g7e)":  {"cap": 96,          "bw": 1597, "tflops": 500.0},  # 官网 1 PFLOP 为含稀疏值，按一半推算
    "H100 SXM":              {"cap": 80,          "bw": 3350, "tflops": 989.4},
    "Trainium2 (1 chip)":    {"cap": 96 * GiB,    "bw": 2900, "tflops": 667},
    "Trainium3 (1 chip)":    {"cap": 144 * GiB,   "bw": 4900, "tflops": 671},
}


def speedup(f, s):
    """Amdahl 定律：比例 f 的部分加速 s 倍，整体加速多少倍。"""
    return 1 / ((1 - f) + f / s)


def table():
    print(f"{'硬件':22}{'容量GB':>8}{'带宽GB/s':>10}{'BF16 TF':>9}{'读1GB ms':>10}{'算力/带宽':>10}{'B*(1字节)':>10}")
    for k, h in HW.items():
        ridge = h["tflops"] * 1e12 / (h["bw"] * 1e9)  # 每读 1 字节要做多少次运算
        print(f"{k:22}{h['cap']:8.1f}{h['bw']:10.0f}{h['tflops']:9.1f}{1e3 / h['bw']:10.3f}{ridge:10.0f}{ridge / 2:10.0f}")


def fit(params, bytes_per_param, extra_gb=0.0):
    """权重 + 额外（KV、工作区）要几张卡。只按容量算，不考虑切分是否整齐。"""
    need = params * bytes_per_param / 1e9 + extra_gb
    print(f"\n需要 {need:.2f} GB：")
    for k, h in HW.items():
        n = 1
        while n * h["cap"] < need:
            n += 1
        left = n * h["cap"] - need
        print(f"  {k:22} 至少 {n} 张，剩 {left:6.2f} GB")


def step(params, bytes_per_param, B=1, kv_bytes_per_req=0.0):
    """一步 decode 的两个下界（毫秒）。读取 = 权重一遍 + 每个请求的 KV；计算 = 2 * B * 参数数。"""
    R = params * bytes_per_param + B * kv_bytes_per_req
    F = 2 * B * params
    print(f"\nB={B}，读取 {R / 1e9:.2f} GB，计算 {F / 1e9:.0f} GFLOPs：")
    for k, h in HW.items():
        tr = R / (h["bw"] * 1e9) * 1e3
        tc = F / (h["tflops"] * 1e12) * 1e3
        t = max(tr, tc)
        print(f"  {k:22} 读取 {tr:7.2f} ms  计算 {tc:6.3f} ms  下界 {t:7.2f} ms  "
              f"吞吐上界 {B / t * 1e3:8.0f} token/s")


if __name__ == "__main__":
    table()
    print("\nAmdahl：编码占 20%/30%/70%/80%，编码快 5 倍 →",
          [round(speedup(f, 5), 2) for f in (0.2, 0.3, 0.7, 0.8)])
    # 例题：70B 稠密模型（DeepSeek-R1-Distill-Llama-70B，70,553,706,496 个参数）
    N70 = 70_553_706_496
    fit(N70, 2)                         # BF16
    fit(N70, 1, extra_gb=73.73 - 70.55)  # 8 比特（含量化附加数据，共 73.73 GB）
    step(70e9, 1, B=1)                  # 手算版：按 70e9 个参数、每个 1 字节
    step(70e9, 1, B=8)
    # Qwen3-8B 实测对照：36 层、8 个 KV 头、头维 128 → 每个 token 的 KV = 2*36*8*128*2 字节
    kv_tok = 2 * 36 * 8 * 128 * 2
    ctx = 2048 + 128  # 输入 2048，输出 256，平均上下文约 2176
    for B in (1, 4, 16, 64):
        step(7.57e9, 2, B=B, kv_bytes_per_req=kv_tok * ctx)  # 7.57e9：36 层 + 输出层，去掉词表嵌入（按 config.json 算，见 reading.md 8.0 节）
