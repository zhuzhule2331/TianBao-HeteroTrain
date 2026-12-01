# TianBao-HeteroTrain — 消费级双卡上的异构全参数大模型训练

**研究型发布，不是可直接部署的生产训练器。仓库只包含 CPU 可审计工具；不包含权重、语料、Checkpoint 或 GPU 运行环境。**

本项目记录一套在单节点双 RTX 3090 24 GiB、WSL2、无可用 GPU P2P 条件下运行的实验性 AI Infra 训练系统。训练对象是 MiniCPM-o 4.5 的**语言骨干**，精确参数量 **8,189,195,264**；正式实验性语料 SFT 提交到 **Step 2516**。这不是完整多模态模型训练，也不是生产模型晋升。

核心问题很具体：**在两张 24 GiB 消费卡、没有 P2P 的条件下，如何容纳 8.19B 语言骨干的全参数 SFT 状态？** 本项目的答案不是“模型能塞进单卡”，而是 FSDP2 pageable 混合 CPU Offload、每 rank 常驻 16 层、FP32 CPU master、BF16 动量 + 随机舍入、CPU AVX-512/CUDA 异构 AdamW、串行/Overlap 更新，以及事务式 Checkpoint 协议。

## 已核验快照

| 项目 | 结果 | 范围 |
|---|---:|---|
| 语言骨干参数量 | 8,189,195,264 | MiniCPM-o 4.5 语言模块 |
| 最终提交步数 | 2,516 | 实验性真实语料 SFT |
| 最大真实序列 | 7,939 tokens | 最终训练报告 |
| 历史固定样本 8K ABBA | 141.653759 → 265.394299 input tok/s | H 级；16,371 inputs / 17 targets |
| 合成 32K 单步容量 | 194.569906 s；336.824955 input tok/s | P10 BF16 + Activation Offload；重置优化器 |
| 合成 40K 分层推理 | 40,952 prompt + 8 decode；KV 5.625 GiB | 容量实验，不是训练 |
| 短文本 DP1→DP2 | 216.853948 → 113.247167 s；1.914873× | 189 题；189/189 答案一致 |

完整事实表见 [`benchmarks/claims.json`](benchmarks/claims.json)，聚合数值见 [`benchmarks/verified_metrics.json`](benchmarks/verified_metrics.json)。引用任何数字前先读 [`docs/limitations.md`](docs/limitations.md)。

## 为什么难

8.19B BF16 权重已经约 15.25 GiB；再加梯度、FP32 master 和 AdamW 动量，传统全参 AdamW 含梯度训练态约 **91.52 GiB**，无梯度 Checkpoint 态约 **76.27 GiB**。两张 24 GiB 卡无法直接放下，且没有可用 P2P。因此系统采用：

- FSDP2 pageable CPU Offload，`pin_memory=False`；
- 每 rank 16 个常驻层，其余层卸载到 CPU；
- embedding/head CPU 放置；
- FP32 CPU master，BF16 m/v，随机舍入；
- CPU AVX-512/CUDA 原生 AdamW 路径，serial/overlap 调度；
- TT_RAW_V1 事务式 Checkpoint、完整读回校验和恢复审计。

GPU 常驻层仍然是 FSDP 分片，不是 Pipeline Parallel；两台 GPU 也不是 TP/CP。

## 仓库里实际有什么

这里不是原始服务器训练目录，也不是可直接启动的训练引擎。

| 源码类别 | 含义 | 当前处理 |
|---|---|---|
| `ORIGINAL_VERIFIED` | 有最终归档或候选索引哈希的历史 Python | `historical/original_python/` 中选定快照 |
| `ORIGINAL_UNVERIFIED` | 找到历史源码，但未在本机重新执行 | 多数历史快照；`tonight_train_fix1.py` 在候选索引中标记 changed |
| `PORTED` | 为公开仓库新增的 CPU 工具 | `src/` 下的容量、事实、事件、归档、manifest 工具 |
| `EDUCATIONAL` | 独立教学实现 | CLI 与测试 |
| `MISSING` | 最终归档没有 | 原生 `.cu/.cpp/.so`、构建产物、权重、Checkpoint 二进制、完整原始 plan |

历史 Python 使用 `.py.txt` 后缀，故意不可直接执行。最终归档没有原生 CUDA/C++ 优化器源码，因此本仓库**不伪造**原生实现。详见 [`docs/source_provenance.md`](docs/source_provenance.md) 与 [`native/README.md`](native/README.md)。

## 快速开始（仅 CPU）

Python 3.10+，只用标准库。

```bash
cd TianBao-HeteroTrain
PYTHONPATH=src python -m tianbao_heterotrain claims
PYTHONPATH=src python -m tianbao_heterotrain metrics
PYTHONPATH=src python -m tianbao_heterotrain budget
PYTHONPATH=src python -m tianbao_heterotrain manifest historical/example_manifest.json
PYTHONPATH=src python -m unittest discover -s tests -v
```

私有归档只读校验，不解包、不执行：

```bash
PYTHONPATH=src python -m tianbao_heterotrain verify /path/to/TianBao_FINAL_PRIVATE_*.tar.gz
```

## 阅读顺序

1. [`docs/architecture.md`](docs/architecture.md) — 拓扑与数据流；
2. [`docs/memory_model.md`](docs/memory_model.md) — 静态账本及其排除项；
3. [`docs/optimizer_design.md`](docs/optimizer_design.md) — master/moment、随机舍入、serial/overlap；
4. [`docs/checkpoint_protocol.md`](docs/checkpoint_protocol.md) — TT_RAW_V1 与恢复边界；
5. [`docs/experiment_history.md`](docs/experiment_history.md) — 历史里程碑与失败；
6. [`docs/limitations.md`](docs/limitations.md) — 禁止声称的内容。

## 配套仓库

CPU-only Explorer、Agent Skill 和交互式 Demo 独立发布：

**https://github.com/zhuzhule2331/HeteroTrain-Explorer**

## 许可证与数据边界

原创代码与文档使用 **Non-Commercial Research and Portfolio License（`LicenseRef-NC-Research-1.0`）**。第三方库、模型与数据保持各自条款。本仓库不分发模型权重、tokenizer、语料、原始日志、Checkpoint 二进制、私有证据、服务器路径、GPU UUID 或凭据。详见 [`LICENSE`](LICENSE) 与 [`NOTICE`](NOTICE)。
