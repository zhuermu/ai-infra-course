"""从 vLLM 的 PyTorch Profiler 记录里取出 GPU kernel 的时间段，统计每个 decode 步 GPU 忙了多久、空了多久，并画时间线。

用法: python timeline.py g7e/prof out.png
"""
import gzip, json, sys, glob
from pathlib import Path


def load(d):
    f = glob.glob(f"{d}/*.pt.trace.json.gz")[0]
    ev = json.load(gzip.open(f))["traceEvents"]
    kern = sorted((e["ts"], e["ts"] + e["dur"]) for e in ev
                  if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset"))
    # 同名标注有两份：user_annotation 是 CPU 一侧发 kernel 的时间段，gpu_user_annotation 是 GPU 上执行的时间段
    steps = sorted((e["ts"], e["ts"] + e["dur"], e["name"]) for e in ev
                   if e.get("ph") == "X" and e.get("cat") == "gpu_user_annotation"
                   and str(e.get("name", "")).startswith("execute_context_0(0)_generation_1"))
    cpu = sorted(e["dur"] / 1000 for e in ev
                 if e.get("ph") == "X" and e.get("cat") == "user_annotation"
                 and str(e.get("name", "")).startswith("execute_context_0(0)_generation_1"))
    print(f"  CPU 发完一步的 kernel 用时（中位数）{cpu[len(cpu) // 2]:.2f} ms")
    return kern, steps


def busy(kern, a, b):
    """[a, b] 区间里 GPU 至少有一个 kernel 在跑的时间（合并重叠）。"""
    tot, cur_s, cur_e = 0.0, None, None
    for s, e in kern:
        if e < a or s > b:
            continue
        s, e = max(s, a), min(e, b)
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                tot += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        tot += cur_e - cur_s
    return tot


root = Path(sys.argv[1])
rows = {}
for mode in ("eager", "graph"):
    kern, steps = load(root / mode)
    # 相邻两个 decode 步开始时间之差 = 一步的墙钟时间（含 CPU 一侧的开销）
    starts = [s for s, _, _ in steps]
    walls = [(starts[i + 1] - starts[i]) / 1000 for i in range(len(starts) - 1)]
    bs = [busy(kern, starts[i], starts[i + 1]) / 1000 for i in range(len(starts) - 1)]
    nk = [sum(1 for s, e in kern if starts[i] <= s < starts[i + 1]) for i in range(len(starts) - 1)]
    rows[mode] = dict(kern=kern, starts=starts, walls=walls, busy=bs, nk=nk)
    w = sorted(walls)[len(walls) // 2]; b = sorted(bs)[len(bs) // 2]
    print(f"{mode}: 每步墙钟 {w:.2f} ms，GPU 忙 {b:.2f} ms（{b / w:.0%}），每步 kernel 数 {sorted(nk)[len(nk)//2]}")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for fp in ("/System/Library/Fonts/PingFang.ttc", "/System/Library/Fonts/STHeiti Medium.ttc"):
        if Path(fp).exists():
            font_manager.fontManager.addfont(fp)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=fp).get_name()
            break
    fig, ax = plt.subplots(figsize=(14, 3))
    for y, mode in enumerate(("graph", "eager")):
        r = rows[mode]
        t0 = r["starts"][2]; t1 = r["starts"][4]  # 画两个完整的 decode 步
        segs = [((s - t0) / 1000, (e - s) / 1000) for s, e in r["kern"] if s < t1 and e > t0]
        ax.broken_barh(segs, (y - 0.35, 0.7), color="#2f6fb0" if mode == "graph" else "#c0504d")
        for st in r["starts"][2:5]:
            ax.axvline((st - t0) / 1000, color="#888", lw=0.8, ls="--")
    ax.set_yticks([0, 1]); ax.set_yticklabels(["CUDA Graph", "eager"])
    ax.set_xlabel("时间（ms）：两个 decode 步，竖虚线是每一步的开始；色块是 GPU 上正在跑的 kernel，空白是 GPU 在等")
    fig.tight_layout(); fig.savefig(sys.argv[2], dpi=150)
    print("saved", sys.argv[2])
except ImportError:
    print("没有 matplotlib，跳过画图")
