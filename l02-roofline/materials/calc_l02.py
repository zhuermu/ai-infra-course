"""第 2 讲配套计算：算术强度、屋顶线、转折点。只用 Python 标准库。

    python calc_l02.py            打印本讲所有例题的数
换一张卡：改 CHIPS；换一个算子：调 matmul() / show()。
"""
import math

# 官方值（稠密）。P 单位 TFLOP/s，R 单位 GB/s。※ 为由官方"含稀疏"值减半的推算值。
CHIPS = {
    "L40S（g6e）": {"P": 362.05, "R": 864},
    "RTX PRO 6000 Server（g7e）※": {"P": 500, "R": 1597},
    "H100 SXM": {"P": 989.4, "R": 3350},
    "Trainium2（整颗）": {"P": 667, "R": 2900},
    "Trainium3（整颗）": {"P": 671, "R": 4900},
    "Trainium2（1 个逻辑核，LNC=2）": {"P": 667 / 4, "R": 2900 / 4},
    "RTX 4090（原书例子，BF16 输入 FP32 累加）": {"P": 165.2, "R": 1008},
}
MiB = 2**20


def matmul(M, K, N, b_in=2, b_w=2, b_out=2):
    """Y = X W：X 是 M×K，W 是 K×N。返回 (FLOPs, 最少字节数, 算术强度)。"""
    F = 2 * M * K * N
    V = b_in * M * K + b_w * K * N + b_out * M * N
    return F, V, F / V


def ridge(chip):
    c = CHIPS[chip]
    return c["P"] * 1e12 / (c["R"] * 1e9)


def attainable(chip, I):
    """屋顶线：min(P, R × I)，单位 TFLOP/s。"""
    c = CHIPS[chip]
    return min(c["P"], c["R"] * 1e9 * I / 1e12)


def m_star(chip, d=4096):
    """K = N = d 的方阵投影，计算时间等于搬运时间的行数：M* = I* d / (d - 2 I*)。"""
    Is = ridge(chip)
    return Is * d / (d - 2 * Is) if d > 2 * Is else math.inf


def times(chip, M, K, N, **kw):
    F, V, I = matmul(M, K, N, **kw)
    c = CHIPS[chip]
    return F / (c["P"] * 1e12), V / (c["R"] * 1e9), I


def tiled_bytes(M, K, N, m, n, b=2):
    """分块矩阵乘：m×n 输出块，每块独立读自己的输入。A 读 N/n 遍，W 读 M/m 遍，C 写一次。"""
    return b * M * K * (N / n) + b * K * N * (M / m) + b * M * N


if __name__ == "__main__":
    print("== Q 投影 K = N = 4096，BF16 ==")
    for M in (1, 16, 256, 1024, 8192, 10**9):
        F, V, I = matmul(M, 4096, 4096)
        tag = "∞" if M == 10**9 else M
        print(f"M={tag:>6}: F={F/1e6:12.1f} MFLOPs  V={V/MiB:10.2f} MiB  I={I:7.1f} FLOP/byte")
    print("极限 2KN/(2(K+N)) =", 4096 * 4096 / (4096 + 4096))

    print("\n== 屋顶线交点 I* = P / R，以及 Q 投影的转折行数 M* ==")
    for chip in CHIPS:
        print(f"{chip:<34} I* = {ridge(chip):6.1f}   M*(d=4096) = {m_star(chip):7.1f}")

    print("\n== RTX 4090 上 M = 1 与 M = 256 的两段时间（原书例子）==")
    for M in (1, 256):
        tc, tm, I = times("RTX 4090（原书例子，BF16 输入 FP32 累加）", M, 4096, 4096)
        print(f"M={M}: 计算 {tc*1e6:.2f} μs  搬运 {tm*1e6:.2f} μs  I={I:.1f}")

    print("\n== 分块：M=1024, K=4096, N=12288，k=32 ==")
    M, K, N = 1024, 4096, 12288
    F = 2 * M * K * N
    print(f"三份矩阵各搬一次：{2*(M*K+K*N+M*N)/MiB:.0f} MiB")
    for t in (32, 64, 128):
        V = tiled_bytes(M, K, N, t, t)
        S = 2 * t * 32 + 2 * 32 * t + 4 * t * t
        print(f"{t}×{t}: 片上 {S/1024:.0f} KiB  访问 {V/MiB:.0f} MiB  I = {F/V:.1f}")

    print("\n== 融合：Z = SiLU(G) ⊙ U，[1024, 12288] BF16，每个张量 24 MiB ==")
    for name, mib in (("分开执行", 120), ("SiLU 与乘法融合", 72), ("再分开量化", 156),
                      ("前两步融合 + 量化", 108), ("三步全融合", 60)):
        print(f"{name:<14} {mib:4d} MiB")
    print("分开 / 融合 时间比（带宽相同）= 72 / 120 =", 72 / 120)

    print("\n== Little 定律：在途请求数 = 带宽 × 延迟 / 每次字节 ==")
    for R in (1.008e12, 1.792e12):
        print(f"R={R/1e9:.0f} GB/s, 128 B, 500 ns: 需要 {math.ceil(R*500e-9/128)} 个在途请求")
    print("只有 128 个在途请求时的有效带宽:", 128 * 128 / 500e-9 / 1e9, "GB/s")
