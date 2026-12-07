# 第 3 讲出处（核对于 2026-12-06）

## 原书与论文

- 李博杰，《深入理解 AI Infra：量化分析与系统设计》，github.com/bojieli/ai-infra-book（Apache-2.0）。本讲改编自第 2 章：
  - 第 2.1.1 节：RNN 与因果 Transformer 的依赖（图 2-1、2-2）。
  - 第 2.1.2 节：Qwen3-8B 配置表；例题 2-1（每层 41,943,040 + 150,994,944 个参数，F_linear = 385,875,968 m）。
  - 第 2.1.3 节：Q、K、V 与查询—键配对数 N_pair = B(PS + P(P+1)/2)，F_attn = 16,384 N_pair（图 2-3、2-4）。
  - 第 2.1.4 节：SwiGLU（图 2-5）、一层骨架（图 2-6）、表 2-1、整模型 F 式；8K prefill 133.6 TFLOPs，8K 上下文 decode 一步 20.0 GFLOPs；练习 2-2。
  - 第 2.2.1–2.2.2 节：KV 缓存每 token 144 KiB；三类数据；例题 2-2（B* = 13 / 51）。
  - 第 2.2.3 节：例题 2-3（累计读取 8,912,384 个 token、约 1224 GiB）；练习 2-3。
  - 第 2.6.2 节：容量公式、RTX 4090 例子（4 / 2 / 9 条）、70B 量化例子（73.726 GB 1 条，39.500 GB 14 条，32K 3 条）、反推权重预算（约 85.1 亿参数）；练习 2-7。
  - 第 2.6.3 节：分词器差异（523 / 501 个 token）；练习 2-8。
  - 第 2 章"谬误与陷阱"：KV 容量变小不等于注意力计算量同比变小。
- Vaswani 等，*Attention Is All You Need*，NeurIPS 2017。
- Kaplan 等，*Scaling Laws for Neural Language Models*，arXiv:2001.08361，2020，第 2.1 节（每 token 前向计算量 ≈ 2N + 2 n_layer n_ctx d_attn，N 不含嵌入）。

## 模型配置（官方值）

| 项 | 值 | 出处 |
|---|---|---|
| Qwen3-8B 配置 | L = 36，d = 4096，f = 12288，32 个查询头，8 个 KV 头，head_dim 128，词表 151936，tie_word_embeddings = false，max_position_embeddings = 40960，bfloat16 | huggingface.co/Qwen/Qwen3-8B 的 config.json（副本：`demo/e1/qwen3-8b-config.json`） |
| Qwen3-8B 权重总字节 | 16,381,470,720 | 同仓库 model.safetensors.index.json 的 metadata.total_size |

## 硬件参数（官方值，非实测）

| 芯片 | 项 | 值 | 出处 |
|---|---|---|---|
| RTX 4090、L40S、H100 SXM、RTX PRO 6000 Server | 显存容量 | 24 GB、48 GB、80 GB、96 GB | 第 1 讲 sources.md |
| Trainium2 | 显存 | 96 GiB，2.9 TB/s | Neuron 文档 Trainium2 Architecture |
| Trainium2 | HBM 组成 | 四组 HBM，每组 24 GB（文档写法），每组由两个物理 NeuronCore 共用；LNC = 2 时一颗芯片 4 个逻辑核 | Neuron 文档 Logical NeuronCore configuration |
| Trainium3 | 显存 | 144 GiB | 第 1 讲 sources.md |

## 软件机制（按官方文档，本讲未实测）

- vLLM Neuron 的 Block KV：KV 缓存按块分配，每条请求按实际 token 数申请；prefill 长度和 decode batch 补齐到预编译的档，补齐部分不分配块、不写 KV。出处：AWS Neuron 2.34 文档 *Padding and Batching with Block KV*。
- vLLM Neuron 的 decode 读 KV 量：默认每一步每条请求读取 ceil(max_model_len / block_size) 个块；可选 `decode_context_length_buckets` 按上下文长度分档编译。文档例子：max_model_len 131072、实际 4K 的请求约多读 32 倍。出处：AWS Neuron 文档 *Decode Context-Length Bucketing*（latest，Neuron 2.34）。
- transformers 5.22.2 的 SDPA 封装：CUDA 上只有 attention_mask 为 None 时才用 SDPA 的 enable_gqa，否则调用 repeat_kv 展开 KV 头。出处：实验机上 `transformers/integrations/sdpa_attention.py` 源码（`use_gqa_in_sdpa` 与第 113–118 行）。

## 实测（2026-12-06，g7e.2xlarge）

- 环境见 `demo/g7e/env.txt`：驱动 595.112.13，PyTorch 2.14.0，transformers 5.22.2，vLLM 0.34.0（FLASH_ATTN 后端，CUDA Graph，chunked prefill max_num_batched_tokens = 8192，关闭前缀缓存）。
- 屋顶线：沿用第 2 讲同一台机器的实测（显存读取 1524 GB/s，BF16 矩阵乘最高 416.7 TFLOP/s）。
- E1 参数量：`demo/e1/safetensors_shapes.json`（只读 safetensors 文件头，399 个张量）。
- E2 prefill：`demo/g7e/prefill_hf.txt`（transformers），`demo/g7e/vllm/pre_P*.json`（vLLM TTFT）。
- E2b、E3a kernel 分类：`demo/g7e/kernels_*.json`，`demo/g7e/gpu_l03_decode.json`。
- E3 decode：`demo/g7e/vllm/dec_B*_S*.json`（ITL、TPOT 中位数）。
- E4 KV 容量：`demo/g7e/vllm/server.log`（Available KV cache memory 68.21 GiB；GPU KV cache size 493,056 tokens；7704 块）。
- 对照计算：`demo/analyze_l03.py`，输出在 `demo/analyze_l03.out`。

## Trainium

本讲没有 Trainium 实测：第 2 讲用的 trn2.3xlarge 预留容量已于 2026-12-05 19:30（北京时间）到期。Trainium 部分只用官方参数和文档机制做推算。
