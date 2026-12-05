# 第 2 讲出处（核对于 2026-12-05）

## 原书与论文

- 李博杰，《深入理解 AI Infra：量化分析与系统设计》，github.com/bojieli/ai-infra-book（Apache-2.0）。本讲改编自：
  - 第 4.1.1 节：Qwen3-8B Q 投影的 F、V、算术强度，强度极限 2048。
  - 第 4.3.3 节：Little 定律，3938 个在途请求、32.8 GB/s 的例子。
  - 第 4.8.1 节：执行时间模型、Roofline 公式、RTX 4090 上 M* ≈ 178.1，两阶段依赖 20 μs 的例子。
  - 第 5.2.1–5.2.2 节：M=1024、K=4096、N=12288 的分块例子，6168 / 3096 / 1560 MiB。
  - 第 5.3.1 节：FFN 激活融合 120 → 72 MiB，原书实测 14.2 → 7.7 μs；加量化 156 / 108 / 60 MiB。
- Williams、Waterman、Patterson，*Roofline: An Insightful Visual Performance Model for Multicore Architectures*，Communications of the ACM 52(4)，2009。

## 硬件参数（官方值，非实测）

| 芯片 | 项目 | 数值 | 出处 |
|---|---|---|---|
| RTX PRO 6000 Blackwell Server Edition | FP16/BF16 Tensor Core | 1 PFLOP（按惯例为含稀疏值，稠密约 500 TFLOP/s，推算） | nvidia.com 产品页 Specifications |
| 同上 | FP8 / FP4 Tensor Core | 2 PFLOPS / 4 PFLOPS | 同上 |
| 同上 | 显存 / 带宽 | 96 GB GDDR7 / 1597 GB/s | 同上 |
| 同上 | L2 缓存 | 128 MiB | PyTorch `get_device_properties().L2_cache_size`（实验机读出） |
| 同上 | 每个 SM 共享内存上限 | 100 KB（计算能力 12.x） | 原书第 5.2.2 节引 CUDA 编程指南 |
| L40S、H100、Trainium2、Trainium3 | 峰值与带宽 | 见第 1 讲 sources.md | 同第 1 讲 |
| NeuronCore-v3（Trainium2 的核） | Tensor Engine | BF16/FP16/TF32 79 TFLOPS，cFP8 158 TFLOPS，结构化稀疏最高 316 | Neuron 文档 NeuronCore-v3 Architecture |
| 同上 | Vector / Scalar Engine | FP32 共 1 TFLOPS / 1.2 TFLOPS | 同上 |
| 同上 | 片上 SRAM | 每核 28 MB，软件管理 | 同上 |
| Trainium2 | 整颗芯片 BF16 | 667 TFLOPS（与核页 8 × 79 = 632 不一致，两者都列） | Neuron 文档 Trainium2 Architecture |

一个逻辑核（LNC=2）的屋顶线：667 ÷ 4 ≈ 166.75 TFLOP/s（或 2 × 79 = 158），2.9 TB/s ÷ 4 ≈ 725 GB/s。均为由官方值换算的推算值。

## 实测（2026-12-05，原始记录在 demo/）

| 机器 | 软件 | 脚本 | 记录 |
|---|---|---|---|
| g7e.2xlarge，1 × RTX PRO 6000 Server | PyTorch 2.11.0+cu130（DLAMI 自带），驱动 595.112.13，Nsight Compute 2026.4.0 | `gpu_l02.py`、`ncu_l02.sh` | `g7e/gpu_l02.json`、`g7e/ncu_l02.csv`、`g7e/env.txt` |
| trn2.3xlarge，1 × Trainium2，LNC=2，只用 1 个逻辑核 | torch-neuronx 2.14.3.0.1（原生 neuron 后端），neuronx-cc 2.28.7631.0，PyTorch 2.14.0，Neuron Explorer | `trn2_l02.py`、`trn2_profile_l02.py` | `trn2/trn2_l02.json`、`trn2/trn2_l02.log`、`trn2/prof_mm_M1.txt`、`trn2/prof_mm_M4096.txt`、`trn2/pkgs.txt` |

测量口径：
- g7e：每个点单独用 CUDA 事件计时，取 30 次（大形状 10 次）中位数。冷测在每次计时前读 512 MiB 冲掉 L2。第一版用"写 512 MiB"冲缓存，脏数据写回污染了计时，已作废重跑。
- trn2：每个形状编译两张图（1 次和 8 次连乘），时间差 ÷ 7 为单次矩阵乘时间，各取 10 次中位数。Profiler 数据是单张图（含启动开销）。
- ncu 默认在每个 kernel 前冲缓存并锁基础频率，只取它的字节数，不取时间。

## 首次使用的环境坑

- trn2 上 torch-neuronx 2.14 是 PyTorch 原生后端（`device="neuron"`、`torch.compile(backend="neuron")`），不再有 `torch_xla`。
- `neuron-profile` 已改名为 `neuron-explorer`，旧命令会提示改用新名字。
- trn2 第一次对 4 GiB 张量求和时出现 DMA 执行超时（NRT status 1203），改为 1 GiB 后正常。
- g7e 的 ncu 需要单独装（apt 包 nsight-compute-2026.4.0），这张卡的显存字节指标叫 `dram__bytes_op_read` / `dram__bytes_op_write`。
