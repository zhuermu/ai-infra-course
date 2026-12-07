# 第 1 讲出处（核对于 2026-12-04）

## 硬件参数（官方值，非实测）

| 芯片 | 显存 | 带宽 | BF16 稠密峰值 | 出处 |
|---|---|---|---|---|
| NVIDIA L40S（EC2 g6e） | 48 GB GDDR6 | 864 GB/s | 362.05 TFLOPS（带稀疏 733） | NVIDIA L40S 数据表（PNY 托管 PDF） |
| NVIDIA RTX PRO 6000 Blackwell Server Edition（EC2 g7e） | 96 GB GDDR7 | 1597 GB/s | 官网标 FP16/BF16 "1 PFLOP"，同页 FP4 为 4 PFLOPS，按惯例为含稀疏值；稠密约 0.5 PFLOP/s，待实测核对 | nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition/ |
| NVIDIA H100 SXM | 80 GB HBM3 | 3.35 TB/s | 989.4 TFLOPS | 原书第 1 章引 NVIDIA H100 数据表 |
| AWS Trainium2（单芯片，8 × NeuronCore-v3） | 96 GiB | 2.9 TB/s | 667 TFLOPS（BF16/FP16/TF32）；FP8 1299；稀疏 2563；FP32 181 | Neuron 文档 Trainium2 Architecture |
| AWS Trainium3（单芯片，8 × NeuronCore-v4） | 144 GiB | 4.9 TB/s | 671 TFLOPS（BF16/FP16/TF32）；MXFP8/MXFP4 2517；FP32 183 | Neuron 文档 Trainium3 Architecture |

其他 Trainium 官方数字：
- Trainium（第一代）：BF16 191 TFLOPS，HBM 32 GiB，0.8 TB/s，SBUF 48 MiB，芯片间互联 384 GB/s。
- Trainium2：SBUF 224 MiB，DMA 3.5 TB/s，NeuronLink-v3 每芯片 1.28 TB/s，16 个 CC-Core。
- Trainium3：SBUF 256 MiB，DMA 4.9 TB/s，NeuronLink-v4 每芯片 2.56 TB/s。
- Trn3 UltraServer：最多 144 颗 Trainium3，20.7 TB HBM3e，706 TB/s，362 PFLOP MXFP8（aws.amazon.com/cn/ai/machine-learning/trainium/）。
- Trainium4：产品页（aws.amazon.com/ai/machine-learning/trainium/，2026-12-07 查看）写明 Trainium 已到第四代，Trainium4 标为 Coming Soon。官方只给相对 Trainium3 的倍数：MXFP4 算力 10 倍、MXFP8 算力 5 倍、BF16 算力 9 倍、显存容量 2 倍、显存带宽 5 倍；未公布具体数值。
- Trn2 实例 16 颗 Trainium2；Trn2 UltraServer 64 颗，通过 NeuronLink 连接（同上页面，以及 Trn2 发布博客 2024-12-03）。
- G7e：最多 8 张 RTX PRO 6000 Server，每张 96 GB；官方称推理性能最高为 G6e 的 2.3 倍，显存 2 倍、显存带宽 1.85 倍（AWS 博客，2026-01-20）。

## 原书

- 李博杰，《深入理解 AI Infra：量化分析与系统设计》第 1 章，github.com/bojieli/ai-infra-book（Apache-2.0）。本讲的六层分工、70B 例题、批处理转折点、实测为什么到不了上限的方法，改编自该章。

## 实测（2026-12-04，脚本和结果摘要在 materials/）

| 机器 | 软件 | 记录 |
|---|---|---|
| g7e.2xlarge，1 × RTX PRO 6000 Blackwell Server Edition | vLLM 0.34.0，PyTorch 2.14.0+cu130（微基准用 DLAMI 自带的 PyTorch 2.11） | `materials/gpu_micro.json`、`materials/g7e_decode_graph.txt` |
| trn2.3xlarge，1 × Trainium2，LNC=2 | vLLM 0.29.0 + vllm-neuron 0.29.0.1.2.0，neuronx-cc 2.28.7631.0，Neuron DLAMI multi-framework Ubuntu 24.04 | `materials/trn2_prof_summary.txt` |

- 模型：Qwen/Qwen3-8B（Hugging Face），BF16。负载：输入 2048、输出 256，`--ignore-eos`，随机 token。
- g7e 纯 decode 步：`materials/bench_decode.sh`，`vllm bench latency` 输出 256 与输出 1 的平均延迟相减后除以 255，每档 2 次预热、5 次测量取平均。
- 在线服务：`materials/bench_serve.sh`，`vllm bench serve`，并发上限 B，请求数 4B（至少 8），先用 64 个请求预热。
- trn2 纯 decode 步用在线服务 ITL 中位数代替。g7e 上两种测法对照：B=16 为 15.14 / 14.93 ms，B=64 为 26.19 / 26.21 ms。
- trn2 启动时 vllm-neuron 的提示（server.log）：Neuron 分块 prefill 目前一次只处理 1 个请求，不支持 prefill 与 decode 混合在同一个 batch。
- trn2 启动时缺 EFA 报错，按报错信息设置 `NEURON_SKIP_EFA_AFFINITY=1`（只影响 CPU 绑核）。
- trn2 profile：vllm-neuron 的 `/start_profile` 接口，`delay_iterations=40, max_iterations=8`，rank 0；`neuron-explorer view --output-format summary-text` 输出。正文只用了其中的绝对时间和字节数（total_exec_time、dma_active_time、tensor_engine_active_time、cc_op_time、hbm_read_bytes），没有用摘要里的百分比字段。
- 第一轮 trn2 测量时，前一次失败启动留下的测试进程和新进程同时向服务发请求，结果作废，已删除；正文用的是清理后重跑的结果。

## 软件栈状态（引用时注明日期）

- vllm-project/vllm-neuron README（2026-12-04 读取）：官方验证的模型列表里 Qwen3 为 32B（Dense），"Perf Tuning: In progress"；Qwen3-8B 不在列表中。
- vllm-neuron 文档 how-to-profile-workloads.md：profile 接口用法。

## 历史节点

- Google 第一代 TPU：Jouppi 等，*In-Datacenter Performance Analysis of a Tensor Processing Unit*，ISCA 2017；Google Cloud 博客 2017 年对该论文的介绍（语音搜索每天 3 分钟需要数据中心翻倍的估算）。
- AWS：Trn1 正式可用（AWS What's New，2022-10-10）；Trn1 发布博客提到 Trainium 是继 Inferentia 之后的第二款 AWS 机器学习芯片，Annapurna Labs 2015 年并入 AWS（AWS 日本博客 2022-12）；Trn2 正式可用（AWS 博客，2024-12-03）；Trn3 UltraServer 正式可用、Trainium3 为 AWS 首款 3nm AI 芯片（AWS What's New，2025-12）；AWS AI Factories（aboutamazon.com，2025-12-02）：把包括 NVIDIA 平台和 Trainium 在内的 AWS AI 基础设施部署在客户自己的数据中心。
- Inferentia 2018 年 re:Invent 发布、Trainium 2020 年 re:Invent 发布、Trainium2 2023 年 re:Invent 发布：写视频前再逐条对一次 AWS 官方发布页。
