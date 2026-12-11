# TianBao-HeteroTrain — 消费级双卡上的异构全参数大模型训练

[English](README.md) | [简体中文](README.zh-CN.md)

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

## TianBao OmniEval V3.2 — 原生全双工与双卡部署（2026-12-11）

这是独立的**双卡部署可行性研究**，不是 M1 单卡验收。它在已有的 2 × RTX 3090
vLLM-Omni 服务上运行 MiniCPM-o 4.5 BASE（`127.0.0.1:18030`；Stage0 Thinker 在
GPU0，Stage1 Talker 与 Stage2 Code2Wav 在 GPU1；GPU1 同时承载显示器服务，未停止）。

| 场景 | N | 功能响应 | TTFA_turn P50/P95 | RTF_gen P50/P95 |
|---|---:|---:|---|---|
| D01 固定问候 | 30 | 30/30 | 685.7 / 741.1 ms | 0.854 / 0.865 |
| D02 变长真实语音 | 30 | 30/30 | -300.3 / 1241.5 ms | 0.975 / 1.493 |
| D02N 自然问答 | 10 | 10/10 | -3089.1 / -1802.9 ms | 0.841 / 1.210 |
| D03 停顿/犹豫 | 5 | 1/5 | — | — |
| D04 真实插话 | 5 | 0/5 严格 | — | — |
| D05 修改意图 | 5 | 0/5 严格 | — | — |
| D06 误触发 | 5 | 5/5 假触发 | — | — |

“功能响应”只表示产生了可解码音频，不代表回答正确或轮次行为合格。

关键失败：

- **提前响应普遍**：42 个负 `TTFA_turn` 样本；D02N 常在用户说完前数秒开始回答。
- **停顿处理失败**：D03 4/5 在插入停顿期间或用户说完前说话。
- **能取消、不能恢复**：D04/D05 4/5 取消了旧回复但没有新回复，1/5 无响应。
- **误触发**：D06 静音/噪声/背景语音 5/5 都产生了语音。
- WSL2 无真实 PCM 播放设备，`TTAP`、真实 underrun、`InterruptionLatency` 不可用；
  播放缓冲结果为 **SIMULATED**。
- Stage2 Code2Wav 解码时间在每请求事件中不可用。
- B0→B1 客户端输入分块 200→100 ms 未带来收益：TTFA_turn P50 变差 8.5%，
  RTF_gen 仅改善 0.4%；保留 B0。

![双卡原生全双工部署](docs/omnieval/v3.2/reports/charts/duplex_architecture.svg)

![TTFA_turn 分布](docs/omnieval/v3.2/reports/charts/ttfa_distribution.svg)

![RTF_gen 分布](docs/omnieval/v3.2/reports/charts/rtf_distribution.svg)

- [V3.2 README](docs/omnieval/v3.2/README.md)
- [V3.2 阶段报告](docs/omnieval/v3.2/OMNIEVAL_V3_2_STAGE_REPORT.md)
- [V3.2 全双工正式报告](docs/omnieval/v3.2/DUPLEX_FORMAL_REPORT.md)
- [V3.2 公开精简包](docs/omnieval/releases/TianBao-OmniEval-v3.2-Duplex-20261211.zip)

### V3.2.1 — 全双工可靠性增量（2026-12-11）

在同一 BASE 服务上增加 13 个配对案例。**B0** 是原生 auto-response 策略；
**B1** 是系统层 server-VAD / `force_listen` 轮次门控，加 1200 ms 释放静音、
无语音不提交、以及明确标记的客户端 `response.create` 探针。**B1 是客户端
辅助的系统层增强，不是模型原生能力提升。** 本小节的 B0/B1 是 V3.2.1 策略标签，不是 V3.2 的客户端分块 B0/B1（200/100 ms）。

| 场景 | N | B0 严格 | B1 严格 | B1 说明 |
|---|---:|---:|---:|---|
| D02N 自然问答 | 1 | 0/1 | 1/1 | 源音频结束后 4.49 s 才首音频；B0 为提前响应 |
| D03 停顿 | 3 | 0/3 | 3/3 | 源音频结束后 P50 2.60 s |
| D04 插话 | 3 | 0/3 | 3/3 传输恢复 | 语义 2/3；取消代理 421–635 ms |
| D05 修改意图 | 3 | 0/3 | 3/3 传输恢复 | 语义 2/3；取消代理 420–434 ms |
| D06 误触发 | 3 | 0/3 | 2/3 门控 | 背景语音仍会误触发 |
| **配对合计** | **13** | **0/13** | **12/13** | B1 有功能响应 11/13 |

门控不是免费的：1200 ms 释放静音计入 B1 延迟，而且改变了 listen/speak 控制
输入。D04/D05 的 6/6 都有新恢复音频，但人工复核只有 4/6 语义合理，另外两条
是乱码。静音和高斯噪声被门控；背景语音没有解决。

![可靠性对照](docs/omnieval/v3.2.1/reports/charts/reliability_comparison.svg)

![提前响应门控](docs/omnieval/v3.2.1/reports/charts/early_response_gate.svg)

![插话恢复时间线](docs/omnieval/v3.2.1/reports/charts/interruption_recovery_timeline.svg)

![D06 误触发门控](docs/omnieval/v3.2.1/reports/charts/false_trigger_gate.svg)

- [V3.2.1 可靠性报告](docs/omnieval/v3.2.1/reports/RELIABILITY_REPORT.md)
- [V3.2 审计更正](docs/omnieval/v3.2.1/reports/AUDIT_CORRECTIONS_V32.md)
- [V3.2.1 README](docs/omnieval/v3.2.1/README.md)
- [V3.2.1 公开精简包](docs/omnieval/releases/TianBao-OmniEval-v3.2.1-Duplex-20261211.zip)

阅读 V3.2 时必须注意：**42** 个负 `TTFA_turn` 是全部 90 条记录的总数；
**65 条 pooled normal** 中是 **22** 条。D04/D05 的负值是第一个回答被第二段
话打断，不是正常提前回答。FullDuplexBench 本地实际有 **890** 段数据，只是
没有跑官方评分。冻结的 V3.2 精简包实际 **48 个普通文件**，完整 tar 实际
**527 个普通文件**，不是 47/526。

### V3.3 — 训练前后回归与三模型对照（2026-12-11）

这是首个 **Base、历史 QLoRA V4、全参数 Step2516** 使用相同样本 ID、Prompt、
采样参数和评分协议的文本对照。Base 复用冻结 P1 原始回答；Step2516 与 QLoRA
在同一轮重新推理。QLoRA 是挂在 Base 权重上的 vLLM LoRA adapter，不是合并模型。

| 测试 | N | Base | QLoRA V4 | Step2516 | Step − Base |
|---|---|---:|---:|---:|---:|
| GSM8K 最终数字 | 100 | **0.89** | 0.87 | **0.65** | **−24.0 pp** |
| IFEval 严格（配对） | 89 | **0.820** | 0.854 | **0.685** | **−13.5 pp** |
| C-Eval 选项 | 100 | 0.72 | 0.72 | **0.76** | +4.0 pp |
| CMMLU 选项 | 100 | **0.78** | 0.77 | 0.72 | −6.0 pp |
| 人格身份关键词 | 24 | 4/24 | 4/24 | **8/24** | +4 行 |
| 无摄像头状态拒绝 | 2 | 0/2 | 0/2 | **2/2** | +2 行 |

**Step2516 不能作为部署候选。** 它出现了明显但选择性的推理/指令回归：
GSM8K −24 个百分点（Wilson 95% 0.553–0.736；Base 0.814–0.937），IFEval
配对 89 条上 −13.5 个百分点。C-Eval 上升 4 个百分点、CMMLU 下降 6 个百分点，
所以不是全面的知识崩塌。人格/状态行为确实改善（身份命中 8/24 对 4/24；
无摄像头杯子问题不再编造“白色”），但不能抵消推理退化。

QLoRA V4 保住了通用能力（GSM8K 0.87、IFEval 配对 0.854、C-Eval 0.72、
CMMLU 0.77），但没有修复 held-out 人格/状态行为（4/24 身份命中、0/2 状态拒绝），
因此也不是通用替代品。

生成退化筛查：Step2516 的 100 条 GSM8K 中没有空回答/复读/模板泄漏标记，35 条
错误主要是“语句通顺但推理错误”。IFEval 的 any-anomaly 为 27%（19 条 repetition、
17 条 truncation，类别有重叠），Base 为 19%。只加复读保护会漏掉数学退化。

代表性 TTFT（Step2516 GPU0 每格 3 次；Base 历史 GPU1 每格 30 次）接近，但这不是
同卡对照，不能据此宣称训练带来速度提升。完整图表与报告：

![三模型核心能力](docs/omnieval/v3.3/reports/charts/model_capability.svg)

![通用知识保持](docs/omnieval/v3.3/reports/charts/general_capability.svg)

![人格与状态真实性](docs/omnieval/v3.3/reports/charts/personality_state.svg)

![生成异常率](docs/omnieval/v3.3/reports/charts/generation_anomaly.svg)

![TTFT 对照](docs/omnieval/v3.3/reports/charts/ttft_compare.svg)

- [V3.3 Base/QLoRA/Step2516 报告](docs/omnieval/v3.3/reports/BASE_VS_QLORA_VS_STEP2516_REPORT.md)
- [训练回归报告](docs/omnieval/v3.3/reports/TRAINING_REGRESSION_REPORT.md)
- [生成退化报告](docs/omnieval/v3.3/reports/GENERATION_DEGENERATION_REPORT.md)
- [人格/Agent 可靠性](docs/omnieval/v3.3/reports/PERSONALITY_AGENT_RELIABILITY_REPORT.md)
- [V3.3 README](docs/omnieval/v3.3/README.md)
- [V3.3 公开精简包](docs/omnieval/releases/TianBao-OmniEval-v3.3-Regression-20261211.zip)

V3.3 未测试：ChartQA、AISHELL、MVBench、完整 BFCL/LoCoMo/LongMemEval/tau2
Agent 矩阵，以及 FullDuplexBench 官方评分。没有模型晋升，没有训练、Checkpoint
修改或导出。
### V3.4 — 多模态保持与最终阶段（2026-12-11）

V3.4 补上视觉/音频检查，并增加 Base + System Prompt 对照。

| 测试 | N | Base | QLoRA V4 | Step2516 |
|---|---:|---:|---:|---:|
| ChartQA 总 | 100/20 | 63/100 | 70%（20） | **74/100** |
| ChartQA Human | 50/10 | 66% | 60%（10） | 70% |
| ChartQA Augmented | 50/10 | 60% | 80%（10） | 78% |
| AISHELL CER P50 | 30 | 0.000 | 0.000 | 0.049 |
| AISHELL CER 均值 | 30 | 0.216 | 0.326 | **1.483** |
| 人格身份（12 个唯一问题） | 12 | 2/12 | 2/12 | 4/12；加 Prompt **7/12** |
| 无摄像头拒绝 | 1 | 0/1 | 0/1 | 1/1 |

**视觉能力保持**：在这个 ChartQA 子集上 Step2516 反而高于 Base（74% 对 63%；
18 条 Base 错→模型对，7 条 Base 对→模型错）。**音频能力没有保持**：Step2516
有 9/30 条 `<|SOA|>…<|EOA|>` 特殊 Token，886 次插入错误，CER 均值 1.483，
Base 为 0.216。这是真实的多模态回归，不是视觉退化。

Base + 人格 System Prompt 只有身份 2/12、状态拒绝 0/1：**仅靠 Prompt 无法复现
训练出的人格**。Step2516 + Prompt 身份提升到 7/12，但 GSM8K/IFEval 退化仍在。
不晋升任何模型，Base 仍是当前回退方案。

V3.4 同时记录 V3.3 证据更正：524 条是 324 核心 + 200 通用，不是 524 条独立
held-out；“24 条人格”实际是 12 个问题重复成 24 行；Base IFEval 89/100 是 11 条
NLTK `punkt_tab` 评分依赖错误；V3.3 公开 Manifest 暴露了完整第三方题目/私人
人格 Prompt，V3.4 公开精简包已排除。已发布的 V3.3 提交不被静默改写。

![ChartQA 保持](docs/omnieval/v3.4/reports/charts/chartqa_retention.svg)

![AISHELL CER](docs/omnieval/v3.4/reports/charts/aishell_cer.svg)

![G0-G4 人格 Prompt](docs/omnieval/v3.4/reports/charts/prompt_persona.svg)

- [V3.4 README](docs/omnieval/v3.4/README.md)
- [V3.3 证据审计](docs/omnieval/v3.4/reports/V33_EVIDENCE_AUDIT.md)
- [最终阶段报告](docs/omnieval/v3.4/reports/OMNIEVAL_FINAL_STAGE_REPORT_20261211.md)
- [训练恢复方案](docs/omnieval/v3.4/reports/TRAINING_RECOVERY_PLAN.md)
- [SVG 空格修复](docs/omnieval/v3.4/reports/SVG_WHITESPACE_FIX.md)
- [V3.4 公开精简包](docs/omnieval/releases/TianBao-OmniEval-v3.4-Multimodal-20261211.zip)

OCRBench、TextVQA、MVBench、完整 Agent 矩阵、Step2516 Omni 全双工和
FullDuplexBench 官方评分在本轮为 **NOT_TESTED**，不伪造 PASS。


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
