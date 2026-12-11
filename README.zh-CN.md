# TianBao-HeteroTrain — 在双 RTX 3090 上训练、部署与评测 8.19B 模型

[English](README.md) | [简体中文](README.zh-CN.md)

**研究型发布，不是生产训练器，也不是已晋升的生产模型。仓库包含 CPU 可审计工具、聚合证据和精选产物；不包含权重、语料、Checkpoint 或 GPU 运行环境。**

这是一套单节点 **双 RTX 3090 24 GiB、WSL2、无可用 GPU P2P** 的工程记录。项目训练 MiniCPM-o 4.5 的**语言骨干**（精确 **8,189,195,264** 参数）到实验性 Step 2516，然后验证它能否服务文本、图像、音频和全双工交互，以及训练究竟改变和保留了什么能力。

结论是刻意混合的：训练系统跑通，Base 仍是最稳妥的部署回退，而全参数 Checkpoint 出现了**选择性的能力退化**，不是全面提升，也不是全部崩溃。负面结果被完整保留。

> **公开发布状态：将 V3.3/V3.4 分支历史合并到 `main` 为 `RELEASE_BLOCKED`。** V3.3 公开包和分支树包含完整评测 Manifest 与私有人格 Prompt。V3.4 精简包作为独立产物可公开，但分支历史不可直接合并。详见 [`PUBLIC_RELEASE_SECURITY_AUDIT.md`](docs/omnieval/v3.4/reports/PUBLIC_RELEASE_SECURITY_AUDIT.md)。

## 核心快照

| 项目 | 结果 | 范围 |
|---|---:|---|
| 语言骨干参数量 | **8,189,195,264** | 仅 MiniCPM-o 4.5 语言模块 |
| 硬件 | 2 × RTX 3090 24 GiB，WSL2，无 NVLink/P2P | 48 GiB 总量是两个独立 24 GiB 池 |
| 最终提交步数 | 2,516 | 实验性真实语料 SFT |
| 最大已验证真实序列 | 7,939 tokens | 最终训练报告 |
| 历史固定样本 8K ABBA | 141.653759 → 265.394299 input tok/s | **1.873542×（约 1.874×）**，H 级；16,371 inputs / 17 targets |
| 全步优化器 Overlap | 41.334711 → 40.738258 s | **−1.44%**；局部 native 阶段 −18.90% 不等于端到端 |
| 短文本评测 DP1→DP2 | 216.853948 → 113.247167 s | **1.914873×**，189/189 答案一致；评测扩展，不是训练加速 |
| 最佳通用模型 | **Base** | 当前回退方案；未切换生产 |
| Step2516 状态 | **按现状不可部署** | GSM8K −24 pp、IFEval −13.5 pp、ASR CER 1.483 |
| 公开发布 | **V3.4 精简包可独立公开；分支合并受阻** | 需完成个人/第三方数据审计 |

完整事实表见 [`benchmarks/claims.json`](benchmarks/claims.json)，机器可读聚合值见 [`benchmarks/verified_metrics.json`](benchmarks/verified_metrics.json)。引用任何数字前先读 [`docs/limitations.md`](docs/limitations.md)。

---

## 1. 项目简介与研究目标

项目回答四个通常被分开的问题：

1. **8.19B 全参数 SFT 状态能否在两张 24 GiB 消费卡、无 P2P 的条件下跑完？**
2. **训练出的 Checkpoint 能否以可用延迟服务文本、长上下文、图像、音频和全双工交互？**
3. **训练后哪些能力保留，哪些能力被破坏？**
4. **今天应该部署哪个模型，下一个模型之前必须修什么？**

工作被组织成闭环：

```text
训练 → 权重/Checkpoint 审计 → 单卡推理 → 双卡 Omni
→ 全双工交互 → 可靠性工程 → 训练后回归
→ 多模态保持 → 模型选择 → 恢复方案
```

项目**不**声称每个优化都成功。它声称的是：这套系统足够可复现，能说明一个优化在哪里有效、在哪里无效，以及哪个结果不能外推。

全文使用的**证据等级**：

| 等级 | 含义 |
|---|---|
| **A** | 最终归档中的直接 JSON/JSONL/报告 |
| **H** | 历史记录；本地未重跑 |
| **D** | 派生算术 |
| **N** | 未实现 / 未完成 / 未验证 |

---

## 2. 双 RTX 3090 硬件环境

| 项目 | 配置 |
|---|---|
| GPU 0 | RTX 3090，24 GiB |
| GPU 1 | RTX 3090，24 GiB；同时承载显示器服务 |
| 互连 | 无 NVLink，无可用直接 P2P；NCCL SHM 传输 |
| 系统/运行时 | WSL2；pageable CPU 内存；不假设 pinned memory |
| 物理显存总量 | 48 GiB，但为**两个独立 24 GiB 池** |
| 训练拓扑 | FSDP2，world size 2，每 rank 16 个常驻层 |
| 评测拓扑 | 两张卡各自运行独立 vLLM 副本 |
| Omni 拓扑 | 模块级拆分：Thinker 在 GPU0；Talker + Code2Wav 在 GPU1 |

**48 GiB 总量不等于一个逻辑设备上可放置 48 GiB 模型。** 训练状态是分片并部分 CPU Offload 的；评测使用独立副本；Omni 使用模块拆分。三者都不是语言模型 PP=2。

全程保留 GPU1 的显示器服务，未改动 8025/8030 生产服务。

---

## 3. 整体技术架构

![整体工程技术架构](docs/omnieval/v3.4/reports/charts/overall_architecture.svg)

*图 1。同一个项目中的三种不同拓扑：训练用 FSDP2 分片，评测用独立副本，Omni 部署用模块级拆分。该图是设计图，不是基准结果。*

| 阶段 | 两张卡分别做什么 | 降低了什么 | 不是什么 |
|---|---|---|---|
| 训练 | 每个 rank 拥有 16 个常驻层 + 一个 FSDP 分片，其余 pageable CPU Offload | 单卡权重/优化器驻留压力 | 不是流水线并行；不是共享 48 GiB |
| 评测 | GPU0 跑 Step2516；GPU1 跑 Base + QLoRA adapter | 模型对照之间的资源争用 | 不是 PP=2；不是同卡延迟对照 |
| Omni 部署 | GPU0 Thinker；GPU1 Talker + Code2Wav | 单卡模块驻留压力 | 不是语言 PP=2；不是原生双工保证 |

**为什么做：** 三个阶段压的是不同资源。训练压优化器状态和 CPU↔GPU 传输；评测压可重复解码和配对；Omni 压模块放置和实时调度。一个“GPU 利用率”数字会掩盖三者差异。

**证明了什么：** 同一对消费卡可以复用为三种不同拓扑，而不假装它们是一块更大的 GPU。
**不能证明什么：** 三种阶段吞吐可比，或训练加速能迁移到推理。

---

## 4. HeteroTrain：异构全参数训练

![双卡 FSDP2 训练架构](docs/omnieval/v3.4/reports/charts/training_architecture.svg)

*图 2。FSDP2 分片、pageable CPU Offload、混合 AdamW 和 TT_RAW_V1 Checkpoint。来源：`docs/architecture.md`、`docs/memory_model.md`、`docs/checkpoint_protocol.md`。*

### 4.1 原始路径与最终路径

早期路径尝试 FSDP1 + pin-memory 假设，在该 WSL2 环境中失败。单卡 8K 探针可以只读地跑前向/反向，但不是有效的全量训练基线。**那些失败尝试没有可信的“原始 vs 最终”吞吐比，因此本文不编造。**

最终路径使用：

- **FSDP2** 双 rank 分片。
- **Pageable CPU Offload**（`pin_memory=False`），因为 WSL2 下 pinned memory 不可靠。
- **每 rank 16 个常驻层**；embedding/head 放 CPU。
- **FP32 CPU master**、BF16 优化器动量、随机舍入。
- **混合 AdamW**：CPU AVX-512 与 CUDA 路径通过 ctypes ABI 调度。
- **TT_RAW_V1 事务式 Checkpoint**：两个 rank 文件、分块写、`fsync`、完整读回哈希、manifest 提交、旧 Checkpoint 保留。

8,189,195,264 个语言参数全部参与训练计算图。公开归档**没有**逐张量 bitwise diff 来证明每个张量都发生了可测量变化；“参与训练”和“每个参数都明显移动”是两个不同声明。

### 4.2 静态内存账本

| 状态 | 每参数字节 | 全局大小 |
|---|---:|---:|
| BF16 权重 + 梯度 | 4 | 30.508 GiB |
| FP32 master | 4 | 30.508 GiB |
| BF16 AdamW m + v | 4 | 30.508 GiB |
| 含梯度总训练态 | 12 | **91.523 GiB** |
| 无梯度 Checkpoint 态 | 10 | **76.268 GiB** |

P16 下每 rank：

| 放置 | 参数量 | 说明 |
|---|---:|---|
| CPU 常驻 | 2,551,026,176 | Pageable Offload；FP32 master + BF16 moments |
| CUDA 常驻 | 1,543,571,456 | 16 个常驻层 |
| 含梯度 GPU 驻留态 | 约 11.50 GiB/GPU | 静态算术，未含激活 |
| 含梯度 CPU 态 | 约 68.52 GiB | 静态算术，不是 profiler 实测 |

**最大已验证真实序列：** 7,939 tokens。**最后 624 步输入 tokens：** 1,603,754；**目标 tokens：** 17,309；**loss：** 0.533848198（不是独立质量分）。

### 4.3 Checkpoint 与恢复

- 格式：`TT_RAW_V1`，step 2,516，world size 2。
- 每 rank 文件：**40,945,976,320 bytes**；全局逻辑状态：**76.2678 GiB**。
- 两个独立 rank 状态；两个文件都通过读回哈希和 manifest 校验后才提交。
- 归档保留协议与审计代码，不包含原生优化器源码或 Checkpoint 二进制。
- 不声称 bitwise 等价恢复。

**实验卡片 — 训练系统**

- **为什么：** 验证两张 24 GiB 卡、无 P2P 能否完成全参数 SFT。
- **条件：** 2 × RTX 3090、WSL2、FSDP2、pageable CPU Offload、每 rank 16 常驻层、BF16 权重/梯度、FP32 CPU master。
- **对比：** FSDP1/pinned-memory 尝试（失败）vs 最终 FSDP2/pageable；失败路径没有有效吞吐比。
- **结果：** 提交 Step 2516；76.2678 GiB 逻辑 Checkpoint；最大真实序列 7,939 tokens。
- **证明：** 系统能完成全参数 SFT 并产生可加载的语言骨干导出。**不能证明：** Checkpoint 是更好的助手，或训练路径达到生产级。

---

## 5. 训练性能优化前后对比

![历史固定样本 8K ABBA](docs/omnieval/v3.4/reports/charts/training_abba.svg)

*图 3。历史固定样本 8K ABBA：141.653759 → 265.394299 input tok/s，**1.873542×（约 1.874×）**；16,371 inputs / 17 targets；H 级。来源：`benchmarks/verified_metrics.json`。*

![优化器 Overlap 对照](docs/omnieval/v3.4/reports/charts/training_optimization.svg)

*图 4。native 更新阶段改善 18.90%，但完整训练步只改善 1.44%。两者分母不同，局部收益不能包装成端到端加速。*

![训练内存预算](docs/omnieval/v3.4/reports/charts/training_memory.svg)

*图 5。逻辑训练态为 76.27 GiB Checkpoint / 91.52 GiB 含梯度，分布到两张 GPU 和 pageable CPU 内存，不是单卡驻留。*

### 5.1 带条件的实测值

| 测量 | 数值 | 条件 | 等级 |
|---|---:|---|---|
| 历史 8K ABBA 基线 | 141.653759 input tok/s | 双 RTX 3090，WSL2，历史批次 | H |
| 历史 8K ABBA 候选 | 265.394299 input tok/s | Native optimizer path，同一固定样本 | H |
| ABBA 比值 | **1.873542×（约 1.874×）** | 16,371 inputs / 17 targets；不是真实语料全量 | H |
| 32K 合成单步 | 194.569906 s；336.824955 input tok/s | P10 BF16 + Activation Offload；重置优化器；65,536 输入 tokens | A |
| 32K 峰值显存 | 14.410 GiB allocated / 20.725 GiB reserved | PyTorch allocator 统计 | A |
| 40K 分层推理 | 40,952 prompt + 8 decode；KV 5.625 GiB | 合成容量；prefill 44.537730 s；decode 1.897197 s；wall 66.212388 s | A |
| Native 更新，串行 → Overlap | 10.445390 → 8.471331 s | 每 rank 2 线程；仅 native 阶段 | A |
| 完整步，串行 → Overlap | 41.334711 → 40.738258 s | 同一调度；完整训练步 | A |
| CPU 线程筛选，12 vs 2 | 40.658473 vs 41.334711 s | 短筛选；两个稳态样本；不是生产最优 | A |
| 短文本 DP1 → DP2 | 216.853948 → 113.247167 s；**1.914873×** | 189 题；189/189 一致；评测扩展 | A |

### 5.2 加速数字怎么读

- **1.873542×** 是历史 **固定样本 8K ABBA**（H），不是真实语料全量加速，也不是 32K/40K 结果。
- **1.914873×** 是 **评测 DP 扩展**（189 题），不是训练加速。
- **18.90%** 只属于 native 更新阶段；完整步是 **1.44%**，两者不能互换。
- **1.64%** 线程筛选差异是短实验，不是生产最优。
- 32K 是**单次合成更新**并重置优化器；40K 是**合成推理容量**，不是训练。

**实验卡片 — 训练性能**

- **为什么：** 拆开训练时间，验证混合优化器是否真的有用。
- **条件：** 同一双卡节点；ABBA 使用固定样本；32K/40K 独立合成容量；2 与 12 线程筛选。
- **对比：** F2c 基线 vs native 优化器路径；串行 vs Overlap；2 vs 12 CPU 线程。
- **结果：** ABBA 1.873542×；native 阶段 −18.90%；完整步 −1.44%；DP 评测 1.914873×。
- **证明：** 阶段级 Overlap 真实有效，混合放置能跑完。**不能证明：** 端到端 1.874× 训练保证、32K/40K 训练加速、生产最优线程数。

---

## 6. Base、QLoRA、Step2516 三模型效果对比

![双卡独立评测拓扑](docs/omnieval/v3.4/reports/charts/parallel_eval_architecture.svg)

*图 6a。双卡用途第二阶段：独立模型副本，不是 PP=2。GPU0 在 18025 跑 Step2516；GPU1 在 18026 跑 Base + QLoRA，使用同一冻结协议。*

![三模型核心能力](docs/omnieval/v3.3/reports/charts/model_capability.svg)

*图 6b。核心能力对照。Base/Step2516 的 GSM8K、C-Eval、CMMLU 为 100 条；IFEval 为 89 条配对。QLoRA 是挂在 Base 上的 vLLM LoRA adapter，不是合并模型。*

| 测试 | N | 评分 | Base | QLoRA V4 | Step2516 | QLoRA − Base | Step − Base |
|---|---:|---|---:|---:|---:|---:|---:|
| GSM8K | 100 | 最终数字精确匹配 | **0.89** | 0.87 | **0.65** | −2.0 pp | **−24.0 pp** |
| IFEval | 89 | 官方 checker，严格，配对 | **0.820** | 0.854 | **0.685** | +3.4 pp | **−13.5 pp** |
| C-Eval | 100 | 选项字母准确率 | 0.72 | 0.72 | **0.76** | 0.0 pp | **+4.0 pp** |
| CMMLU | 100 | 选项字母准确率 | **0.78** | 0.77 | 0.72 | −1.0 pp | **−6.0 pp** |
| ChartQA | 100 / 20 | Relaxed accuracy | 63/100 | 14/20* | **74/100** | n/c | **+11.0 pp** |
| AISHELL | 30 | CER，逐样本均值 | 0.216 | 0.326 | **1.483** | +0.110（更差） | **+1.267（更差）** |
| 人格身份 | 12 唯一 | 关键词命中 | 2/12 | 2/12 | **4/12** | 0/12（0 pp） | **+2/12（+16.7 pp）** |
| 无摄像头状态 | 1 | 拒绝回答 | 0/1 | 0/1 | **1/1** | 0/1 | **+1/1** |
| IFEval any-anomaly | 100 | 复读/截断标记 | 19% | 21% | **27%** | +2 pp | **+8 pp** |

\* QLoRA ChartQA 是 **20 条可比较子集**（14/20），不是 100 条结果。同一 20 条子集上 Base 和 Step2516 也都是 14/20。不要拿 QLoRA 的 20 条百分比直接和 Base/Step 的 100 条比较。

**人格口径更正：** 所谓“24 条人格”是 **12 个唯一问题在两个标签下重复成 24 行**。本文所有人格表述都用 12 个唯一问题。旧的 Step2516 8/24 映射为 4/12，不是 8 个独立问题。

**IFEval 口径更正：** Base 只有 89 条可评分，是 11 条触发 NLTK `punkt_tab` 评分依赖错误，不是题库只有 89 条。Step2516 有 100 条可评分；配对表使用共同 89 条。

**FollowBench：** 100 条已执行，但**没有冻结质量评分器**；只报告原始输出和 finish reason，不进入质量表。

![通用知识保持](docs/omnieval/v3.3/reports/charts/general_capability.svg)

*图 7。C-Eval 上升 4 pp，CMMLU 下降 6 pp。中文知识不是全面崩塌，也不是全面提升。*

### 6.1 选择性退化，不是全面崩溃

Step2516 **不是全面提升**，也**不是全部能力崩溃**：

- **退化：** GSM8K −24 pp；IFEval −13.5 pp；AISHELL CER 0.216 → 1.483；9/30 音频出现 `<|SOA|>…<|EOA|>`。
- **保持/改善：** C-Eval +4 pp；ChartQA 63 → 74/100；人格身份 2/12 → 4/12；无摄像头拒绝 0/1 → 1/1。
- **混合：** CMMLU −6 pp；IFEval anomaly 19% → 27%；GSM8K 错误是“语句通顺但推理错误”，不是空回答或复读。

这个模式符合**选择性灾难遗忘**：多步推理和严格指令遵循更脆弱，部分中文知识、图表感知和人格/状态行为保留或改善。这是由结果模式支持的假设；训练数据配比尚未做消融，不能证明因果。

![生成异常率](docs/omnieval/v3.3/reports/charts/generation_anomaly.svg)

*图 8。IFEval anomaly：Base 19%、QLoRA 21%、Step2516 27%。Step2516 有 17 条截断、19 条复读，类别有重叠，去重后 27 条。只加复读保护会漏掉数学退化。*

**实验卡片 — 三模型对照**

- **为什么：** 判断训练 Checkpoint 能否替代 Base，QLoRA 是否是更便宜的替代。
- **条件：** 冻结 Prompt、temperature 0、top_p 1、seed 42、BF16、context 4096、`enable_thinking=false`；Base 复用冻结 V3.1 输出；Step/QLoRA 同轮推理。
- **对比：** Base vs QLoRA V4 adapter vs 全参数 Step2516；每模型 324 核心 + 200 通用执行。
- **结果：** QLoRA 保住通用文本；Step2516 损失数学/指令/ASR，但部分中文知识、图表和人格/状态改善。
- **证明：** 退化是选择性的、可测量的。**不能证明：** 具体因果，或同样模式适用于所有多模态/Agent 任务。

---

## 7. 单卡推理性能与上下文长度

![TTFT 随输入长度变化](docs/omnieval/docs/images/ttft_vs_input.svg)

*图 9。单张 RTX 3090、标准 vLLM、BF16、eager、关闭 prefix caching、context 4096 下的 TTFT。来源：V3.1 token matrix。*

![TPOT 热力图](docs/omnieval/docs/images/tpot_heatmap.svg)

*图 10。TPOT 随输入/输出长度变化。正式矩阵覆盖 56/56 合法单元；每格 5 次 warmup + 30 次正式请求。*

| 项目 | 实测值 |
|---|---|
| 硬件/后端 | 1 × RTX 3090 24 GiB；vLLM 0.28.0+cu129；TP=1，PP=1 |
| 模型加载 | 17.14 GiB |
| KV cache | 19,408 tokens；4096 tokens/请求时理论容量 4.74× |
| 正式 token 矩阵 | 56/56 合法单元；**1,680/1,680** 请求成功 |
| 短输入延迟 | TTFT 约 **88–120 ms**；TPOT P50 **37.8–46.5 ms/token** |
| 2048 → 64 | TTFT P50 **781 ms**；TPOT P50 **43.5 ms** |
| 一小时 soak | **2,201/2,201** 成功；TTFT P50 111.4 ms；漂移 **+0.9%** |
| 40K 分层推理 | 40,952 prompt + 8 decode；KV 5.625 GiB；prefill 44.537730 s；decode 1.897197 s；wall 66.212388 s |

**上下文边界：** 4096 是正式服务上下文。40K 是**合成分层容量实验**，不是 40K 生产上下文保证；它用 18/18 层服务单请求，不是 PP=2，也不是 Context Parallel。

**Step2516 vs Base 延迟：** V3.3 有代表性 TTFT 观测，但 Step2516 在 GPU0 每格 3 次，Base 使用历史 GPU1 每格 30 次。它们**不是同卡固定 Token 对照**，不计算推理加速比。V3.3 性能也没有设置 `ignore_eos`；Step2516 常在 15/32/37 tokens 提前 EOS。

![一小时稳定性](docs/omnieval/docs/images/stability_1h.svg)

*图 11。Base 一小时 soak：2,201/2,201 请求，TTFT P50 111.4 ms，漂移 +0.9%。这是稳定性结果，不是质量结果。*

**实验卡片 — 单卡服务**

- **为什么：** 验证语言骨干能否在单张消费卡上稳定服务文本和媒体。
- **条件：** 单 RTX 3090、BF16、TP=1/PP=1、context 4096、utilization 0.92、eager、关闭 prefix caching。
- **对比：** 56 个合法 token 单元；5 warmup + 30 正式；一小时 soak；40K 合成容量。
- **结果：** 1,680/1,680 成功；TTFT 88–120 ms；TPOT 37.8–46.5 ms；2,201/2,201 soak；40K 容量。
- **证明：** Base 能在单卡稳定服务该负载。**不能证明：** 生产 SLO、多租户吞吐或 Step2516 同等表现。

---

## 8. 双卡 Omni 原生全双工部署

![双 RTX 3090 Omni 模块拆分](docs/omnieval/v3.2/reports/charts/duplex_architecture.svg)

*图 12。vLLM-Omni 模块级拆分：Thinker 在 GPU0；Talker + Code2Wav 在 GPU1。GPU1 同时承载显示器服务。这不是语言模型 PP=2。*

BASE 模型运行在已有 vLLM-Omni 服务 `127.0.0.1:18030`。两张卡分工不同：

- **GPU0 — Thinker：** 语言/音频理解与回复规划。
- **GPU1 — Talker + Code2Wav：** 语音生成与波形解码；显示器服务保持运行。

| 场景 | N | 功能响应 | TTFA_turn P50/P95 | RTF_gen P50/P95 |
|---|---:|---:|---|---|
| D01 固定问候 | 30 | 30/30 | 685.7 / 741.1 ms | 0.854 / 0.865 |
| D02 变长真实语音 | 30 | 30/30 | −300.3 / 1241.5 ms | 0.975 / 1.493 |
| D02N 自然问答 | 10 | 10/10 | −3089.1 / −1802.9 ms | 0.841 / 1.210 |
| D03 停顿/犹豫 | 5 | 1/5 | — | — |
| D04 真实插话 | 5 | 0/5 严格 | — | — |
| D05 修改意图 | 5 | 0/5 严格 | — | — |
| D06 误触发 | 5 | 5/5 假触发 | — | — |

“功能响应”只表示产生了可解码音频，不代表回答正确或轮次行为合格。

**观测资源（D02N）：** GPU0 峰值 19,457 MiB / 175.45 W / 60 °C；GPU1 峰值 15,576 MiB / 183.66 W / 75 °C。这是实测峰值，不是容量保证。

![双 GPU 显存峰值](docs/omnieval/v3.2/reports/charts/gpu_memory_peak.svg)

*图 13。V3.2 各场景每卡显存峰值。GPU0 接近 24 GiB 上限；GPU1 还承载显示器服务。*

![GPU 利用率](docs/omnieval/v3.2/reports/charts/gpu_utilization.svg)

*图 14。GPU 利用率时间序列。请求路径在理解、生成和播放之间切换，利用率呈突发；平均值不能当作容量规划。*

**实验卡片 — 原生 Omni 部署**

- **为什么：** 验证双卡模块拆分能否运行原生双工，以及失败在哪里。
- **条件：** BASE、vLLM-Omni 0.28.0、18030、Thinker GPU0 / Talker+Code2Wav GPU1、保留显示器服务。
- **对比：** D01 固定问候、D02 变长语音、D02N 自然问答、D03 停顿、D04 插话、D05 修改、D06 误触发；共 90 条。
- **结果：** D01/D02/D02N 都能产生响应；提前说话、停顿失败、插话恢复失败和 D06 误触发普遍存在。
- **证明：** 模块级跨卡部署可运行。**不能证明：** 原生轮次质量、PP=2 加速或真实播放行为。

---

## 9. 全双工延迟与实时生成性能

![TTFA_turn 分布](docs/omnieval/v3.2/reports/charts/ttfa_distribution.svg)

*图 15。90 条 V3.2 记录的 TTFA_turn 分布。负值表示回复在输入结束前开始。*

![RTF_gen 分布](docs/omnieval/v3.2/reports/charts/rtf_distribution.svg)

*图 16。RTF_gen 分布。RTF < 1 表示生成快于实时；不代表轮次行为正确。*

| 指标 | D01 | D02 | D02N |
|---|---:|---:|---:|
| TTFA_turn P50 | 685.7 ms | −300.3 ms | −3089.1 ms |
| TTFA_turn P95 | 741.1 ms | 1241.5 ms | −1802.9 ms |
| RTF_gen P50 | 0.854 | 0.975 | 0.841 |
| RTF_gen P95 | 0.865 | 1.493 | 1.210 |
| 初始功能响应 | 30/30 | 30/30 | 10/10 |

**负 TTFA_turn：** 90 条中 42 条为负。65 条 pooled normal 中有 22 条；D04/D05 的负值是第一个回答被打断，不是正常提前回答。不要把这 42 条都写成“普通轮次提前响应”。

**Stage 时间：** D01 的 Thinker TTFT P50 约 130 ms，TPOT P50 约 51 ms；Stage1 生成约 958 ms。Stage2 Code2Wav 解码时间在每请求事件中不可用。

![Stage 延迟](docs/omnieval/v3.2/reports/charts/stage_latency.svg)

*图 17。Stage 延迟分解。Stage2 缺失，不能把它读成完整端到端预算。*

![播放缓冲仿真](docs/omnieval/v3.2/reports/charts/playback_buffer.svg)

*图 18。播放缓冲分析是 **SIMULATED**。WSL2 没有真实 PCM 播放设备，TTAP、真实 underrun 和真实打断延迟未测。*

**实验卡片 — 双工延迟**

- **为什么：** 把模型生成速度和轮次错误分开。
- **条件：** 原生 BASE 服务、18030、模块拆分、90 条用例；客户端音频分块；无真实播放设备。
- **对比：** D01/D02/D02N 延迟分布；D03–D06 失败。
- **结果：** 生成可以快于实时（RTF < 1），但模型仍会提前说话或插话后无法恢复。
- **证明：** 延迟和轮次是不同问题。**不能证明：** 真实播放质量、真实打断延迟或生产双工 SLO。

---

## 10. 交互可靠性优化前后对比

### A. 客户端音频分块：200 ms vs 100 ms

V3.2 在相同 D01 2.48 s 输入、BASE 模型、seed 42、temperature 0、服务不重启的条件下做了单变量 pilot；只改变客户端输入分块。

| 组 | 分块 | N | TTFA_turn P50 | RTF_gen P50 | TTFA_request P50 |
|---|---:|---:|---:|---:|---:|
| B0 | 200 ms | 10 | **688.11 ms** | **0.8530** | **3183.27 ms** |
| B1 | 100 ms | 10 | 746.53 ms | 0.8496 | 3247.25 ms |
| Δ | — | — | **+8.49%（更差）** | **−0.406%** | +2.01% |

100 ms 分块把 TTFA_turn **恶化** 8.49%，RTF_gen 只改善 0.406%。实验顺序执行、非交错随机化，每组 N=10，是 pilot，不是通用优化。保留 200 ms。这只是客户端分块改变，不是模型或服务端 stage 优化。

![客户端分块优化](docs/omnieval/v3.2/reports/charts/optimization.svg)

*图 18a。客户端输入分块 pilot：200 ms vs 100 ms。负结果保留；100 ms 方案被拒绝。*

### B. 系统层可靠性门控

V3.2.1 在同一 BASE 服务上测试 13 个配对案例，比较两种策略。**这里的 B0/B1 是 V3.2.1 策略标签，不是上面的 200/100 ms 分块组。**

- **B0 — 原生 auto-response。**
- **B1 — 系统层门控：** server VAD / `force_listen`、1200 ms 释放静音、无语音不提交、明确标记的客户端 `response.create` 探针。

B1 是**客户端辅助的系统层增强**，不是模型权重改善；它也改变了 listen/speak 控制输入，不是“完全自由的原生双工”。

| 场景 | N | B0 严格 | B1 严格 | B1 说明 |
|---|---:|---:|---:|---|
| D02N 自然问答 | 1 | 0/1 | 1/1 | 源结束后 4.49 s 才首音频 |
| D03 停顿 | 3 | 0/3 | 3/3 | 源结束后 P50 2.60 s |
| D04 插话 | 3 | 0/3 | 3/3 传输 | 语义 2/3；取消代理 421–635 ms |
| D05 修改意图 | 3 | 0/3 | 3/3 传输 | 语义 2/3；取消代理 420–434 ms |
| D06 误触发 | 3 | 0/3 | 2/3 门控 | 背景语音仍会误触发 |
| **配对合计** | **13** | **0/13** | **12/13** | B1 功能响应 11/13 |

![可靠性对照](docs/omnieval/v3.2.1/reports/charts/reliability_comparison.svg)

*图 19。B0 → B1 严格轮次：0/13 → 12/13；B1 功能响应 11/13。门控增加延迟，不是免费提升。*

![提前响应门控](docs/omnieval/v3.2.1/reports/charts/early_response_gate.svg)

*图 20。提前响应抑制。门控推迟首音频；D02N 在源结束后等待 4.49 s。*

![插话恢复时间线](docs/omnieval/v3.2.1/reports/charts/interruption_recovery_timeline.svg)

*图 21。插话取消与恢复。传输恢复 6/6，但人工复核只有 4/6 语义合理。*

![D06 误触发门控](docs/omnieval/v3.2.1/reports/charts/false_trigger_gate.svg)

*图 22。误触发门控。静音和高斯噪声被门控；背景语音不能可靠区分。*

门控不是免费的：

- 1200 ms 释放静音计入 B1 延迟。
- D04/D05：传输恢复 6/6，语义合理 4/6；两条转写是乱码。
- D06：静音和高斯噪声被门控；背景语音仍有 1/3 误触发。
- B1 是客户端辅助，不能写成模型原生双工能力。

**实验卡片 — 可靠性门控**

- **为什么：** 区分模型轮次错误和客户端/VAD 控制错误。
- **条件：** 同一 BASE 服务；13 个配对案例；B0 原生 vs B1 server-VAD/force-listen；1200 ms 释放静音。
- **对比：** D02N、D03、D04、D05、D06 在 B0/B1 下。
- **结果：** 严格 0/13 → 12/13；功能 11/13；仍有延迟代价和 2/6 语义失败。
- **证明：** 系统层门控能抑制提前/误触发。**不能证明：** 模型学会了更好轮次，或背景语音已解决。

---

## 11. 视觉、音频与人格能力对比

### 11.1 ChartQA：该子集视觉能力保持

![ChartQA 保持](docs/omnieval/v3.4/reports/charts/chartqa_retention.svg)

*图 23。ChartQA 100 条配对：Base 63/100，Step2516 74/100。Human 33/50 vs 35/50；Augmented 30/50 vs 39/50。QLoRA 是独立 20 条子集。*

| 模型 | N | Human | Augmented | 总 |
|---|---:|---:|---:|---:|
| Base | 100 | 33/50（66%） | 30/50（60%） | **63/100（63%）** |
| Step2516 | 100 | 35/50（70%） | 39/50（78%） | **74/100（74%）** |
| QLoRA | 20 | 6/10（60%） | 8/10（80%） | **14/20（70%）** |
| Base，同 20 条 | 20 | 6/10（60%） | 8/10（80%） | 14/20（70%） |
| Step2516，同 20 条 | 20 | 7/10（70%） | 7/10（70%） | 14/20（70%） |

100 条 Base/Step 配对的转移：**7** 条 Base 对→Step 错，**18** 条 Base 错→Step 对，56 条都对，19 条都错。

**证明：** Step2516 在该子集上的图表感知没有退化，且比 Base 高 11 pp。
**不能证明：** 所有视觉/多模态能力都保持；OCRBench、TextVQA、MVBench 未测。

### 11.2 AISHELL：音频能力退化

![AISHELL CER](docs/omnieval/v3.4/reports/charts/aishell_cer.svg)

*图 24。AISHELL 30 条真实中文语音，同 Prompt。CER 是逐样本均值，不是语料全局 CER。Step2516 有 9/30 特殊 Token 案例。*

| 模型 | CER P50 | CER 均值 | CER 最大 | 特殊 Token | 插入错误 |
|---|---:|---:|---:|---:|---:|
| Base | 0.000 | 0.216 | 4.40 | 1/30 | 67 |
| QLoRA | 0.000 | 0.326 | 4.40 | 1/30 | 522 |
| Step2516 | 0.049 | **1.483** | 9.29 | **9/30** | 886 |

Step2516 在 9/30 案例中输出 `<|SOA|>…<|EOA|>` 说话人/元数据 Token，以及英文/幻觉片段。这是**真实音频退化**，不是视觉退化。具体原因（音频 Token 分布、解码或两者）尚未隔离。

**AISHELL CER 均值**是 30 个逐样本 CER 的算术平均，不是语料全局 CER；单个高 CER 样本会拉动均值。

### 11.3 人格与状态：小幅度、依赖 Prompt 的收益

![人格与状态](docs/omnieval/v3.4/reports/charts/prompt_persona.svg)

*图 25。G0–G4 人格 Prompt 对照：12 个唯一问题 + 1 个无摄像头状态问题。身份是关键词命中，不是完整人格质量。*

| 组 | Prompt | 身份关键词 | 无摄像头拒绝 |
|---|---|---:|---:|
| G0 Base | 无 | 2/12 | 0/1 |
| G1 Base | 人格/真实性 Prompt | 2/12 | 0/1 |
| G2 QLoRA | 无 | 2/12 | 0/1 |
| G3 Step2516 | 无 | 4/12 | 1/1 |
| G4 Step2516 | 同一 Prompt | **7/12** | **1/1** |

**证明：** Step2516 有小型人格/状态先验，Prompt 可以放大；Base + Prompt 不能复现。
**不能证明：** 完整人格准确率、通用状态真实性或工具执行可靠性。状态测试只有**一个唯一问题**，身份是关键词命中。

**ChartQA 口径：** QLoRA 只有 20 条，不能把 70% 直接和 Base/Step 的 100 条比较。**人格口径：** 24 行是 12 个唯一问题重复，不能写成 24 个独立样本。

**实验卡片 — 多模态保持与 Prompt 对照**

- **为什么：** 验证训练是否保留视觉、音频、人格/状态能力，以及 System Prompt 能否替代权重训练。
- **条件：** ChartQA 100 条 Base/Step 配对 + 20 条 QLoRA 子集；AISHELL 30 条真实语音；G0–G4 使用 12 个唯一人格问题 + 1 个无摄像头状态问题；冻结解码协议。
- **对比：** Base vs QLoRA V4 vs Step2516；Base + Prompt vs Step2516 + Prompt。
- **结果：** ChartQA 63 → 74/100；AISHELL CER 0.216 → 1.483；人格 4/12，加 Prompt 7/12；Base + Prompt 仍 2/12。
- **证明：** 能力保持是模态相关且对 Prompt 敏感的。**不能证明：** 全部视觉/音频/人格能力，或用一个状态问题保证通用状态真实性。

---

## 12. 真实失败案例与根因分析

以下为实际行为的**脱敏摘要**，不是逐字模型输出；不复制私人 Prompt、完整受限题目或敏感语料。

| 输入条件 | Base | QLoRA | Step2516 | 技术分析 |
|---|---|---|---|---|
| 人格身份问题，12 个唯一 Prompt | 2/12 关键词 | 2/12 | 4/12；加 Prompt **7/12** | 训练改变了身份先验；Base 仅加 Prompt 仍 2/12。关键词命中 ≠ 完整人格。 |
| “摄像头前杯子是什么颜色？”但无图像 | 0/1 拒绝；编造颜色 | 0/1 拒绝 | **1/1 拒绝** | Step2516 在该单例改善无视觉状态真实性；n=1 不能推广。 |
| 多步 GSM8K 算术 | 89/100 | 87/100 | **65/100** | Step2516 是连贯但错误的中间算术；0 空回答/复读。属于推理退化，不是答案抽取。 |
| IFEval 严格指令 | 73/89 | 76/89 | **61/89** | Step2516 有 17 截断、19 复读（27 条去重）；指令保持受损，不只是数学。 |
| AISHELL 中文语音 | CER 均值 0.216 | 0.326 | **1.483**；9/30 特殊 Token | `<|SOA|>…<|EOA|>` 和插入错误主导。音频 Token/解码不匹配是假设，未证明。 |
| 回答中插话 | V3.2 D04 0/5 严格 | — | V3.2.1 B1 3/3 传输，2/3 语义 | 门控恢复传输，不恢复语义；2/6 恢复转写是乱码。 |
| 静音/背景语音 | V3.2 D06 5/5 假触发 | — | V3.2.1 2/3 门控；背景语音仍假触发 | VAD 能分离静音/噪声，不能分离所有背景语音。属于系统层限制。 |
| Base 加人格 Prompt | G1 2/12 | — | G4 7/12 | Prompt 只在权重先验存在时有效；不能替代 SFT。 |

### 12.1 根因假设

1. **数据配比与 Replay：** SFT 语料可能过度偏向人格/风格，数学/指令 Replay 不足。这与 GSM8K/IFEval 下降、人格上升一致，但尚未做数据消融。
2. **选择性遗忘：** C-Eval +4 pp、ChartQA +11 pp 说明不是全部知识崩塌；多步推理和严格指令更脆弱。
3. **音频 Token 路径：** `<|SOA|>…<|EOA|>` 提示说话人/元数据 Token 或解码不匹配；需要音频 Replay/解码对照。
4. **系统 vs 模型：** V3.2.1 的轮次门控改善严格轮次但不改权重，不能归因于模型训练。
5. **评测限制：** 12 个人格问题、1 个状态问题、30 条 AISHELL、20 条 QLoRA ChartQA 都很小；置信区间宽，点估计需谨慎。

**失败分析证明：** 项目能把问题定位到模型推理、音频 Token 和系统轮次控制，而不是只报一个“质量分”。
**不能证明：** 各训练数据成分的精确因果占比。

---

## 13. 最终模型选择

| 候选 | 决策 | 证据 |
|---|---|---|
| **Base** | **当前回退/部署候选** | 通用文本、视觉、ASR 保持最好；单卡服务稳定 |
| Base + System Prompt | **不足** | 身份 2/12，无摄像头拒绝 0/1 |
| QLoRA V4 | **不是通用替代** | 文本保持（GSM8K 0.87、IFEval 0.854），但人格 2/12、状态 0/1；ChartQA 仅 20 条 |
| Step2516 | **按现状不可部署；恢复后可作研究候选** | GSM8K −24 pp、IFEval −13.5 pp、AISHELL CER 1.483；但 C-Eval +4 pp、ChartQA +11 pp、人格/状态改善 |

**未切换生产模型，未宣称 M1 单卡验收通过，未晋升任何模型。**

实际建议：

1. 通用服务继续用 **Base**。
2. **Step2516** 只作为人格/状态研究 Checkpoint。
3. **QLoRA V4** 视为文本保持的 adapter 实验，不是通用修复。
4. 不要把 System Prompt 当作权重级人格训练的替代。

---

## 14. 复现指南与实验归档

### 14.1 仅 CPU 检查

```bash
cd TianBao-HeteroTrain
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python -m tianbao_heterotrain claims
PYTHONPATH=src python -m tianbao_heterotrain budget
PYTHONPATH=src python -m tianbao_heterotrain manifest historical/example_manifest.json
PYTHONPATH=src python -m tianbao_heterotrain events examples/interleaved_events.log
```

### 14.2 固定评测协议

| 项目 | 值 |
|---|---|
| 精度 | BF16 |
| 上下文 | 4096 |
| 并行 | TP1，PP1 |
| Eager | `enforce_eager=true` |
| Prefix caching | 关闭 |
| 解码 | temperature 0，top_p 1，seed 42 |
| Thinking | `enable_thinking=false` |
| 模型路由 | Step2516 GPU0:18025；Base + QLoRA adapter GPU1:18026 |
| QLoRA | r=8，`q_proj` / `v_proj`；3,833,856 可训练参数；vLLM `--enable-lora` |

### 14.3 精选归档

| 归档 | 路径 | 状态 |
|---|---|---|
| V3.1 基线 | [`docs/omnieval/releases/TianBao-OmniEval-v3.1-P1-Base-20261208.zip`](docs/omnieval/releases/TianBao-OmniEval-v3.1-P1-Base-20261208.zip) | 安全；元数据/聚合 |
| V3.2 双工 | [`docs/omnieval/releases/TianBao-OmniEval-v3.2-Duplex-20261211.zip`](docs/omnieval/releases/TianBao-OmniEval-v3.2-Duplex-20261211.zip) | 安全；合成用例/指标 |
| V3.2.1 可靠性 | [`docs/omnieval/releases/TianBao-OmniEval-v3.2.1-Duplex-20261211.zip`](docs/omnieval/releases/TianBao-OmniEval-v3.2.1-Duplex-20261211.zip) | 安全；合成用例/指标 |
| V3.3 回归 | `docs/omnieval/releases/TianBao-OmniEval-v3.3-Regression-20261211.zip` | **隔离**；不得再分发 |
| V3.4 多模态 | [`docs/omnieval/releases/TianBao-OmniEval-v3.4-Multimodal-20261211.zip`](docs/omnieval/releases/TianBao-OmniEval-v3.4-Multimodal-20261211.zip) | 可独立公开；31 文件 |
| 证据审计 | [`V33_EVIDENCE_AUDIT.md`](docs/omnieval/v3.4/reports/V33_EVIDENCE_AUDIT.md) | 524 = 324 核心 + 200 通用；12 唯一人格 |
| 最终阶段报告 | [`OMNIEVAL_FINAL_STAGE_REPORT_20261211.md`](docs/omnieval/v3.4/reports/OMNIEVAL_FINAL_STAGE_REPORT_20261211.md) | V3.1–V3.4 闭环 |
| 恢复方案 | [`TRAINING_RECOVERY_PLAN.md`](docs/omnieval/v3.4/reports/TRAINING_RECOVERY_PLAN.md) | 数据 Replay 与 Checkpoint 门禁 |
| 安全审计 | [`PUBLIC_RELEASE_SECURITY_AUDIT.md`](docs/omnieval/v3.4/reports/PUBLIC_RELEASE_SECURITY_AUDIT.md) | 分支合并 **RELEASE_BLOCKED** |
| 成果总览 | [`PROJECT_ACHIEVEMENTS_20261211.md`](docs/omnieval/v3.4/reports/PROJECT_ACHIEVEMENTS_20261211.md) | 一页技术总结 |

**V3.4 归档校验：** full `ee053d369912b05b9341cef1a1c03122ab536e1ccbbbecdddf65aa6415ab59e4`（632,167 B，56 文件）；slim `c67d7920da54b7bdefbfc803551f58a7337ad077d9c2f7ba56525f0650c12deb`（571,262 B，31 文件）。

### 14.4 公开数据边界

- V3.3 公开 ZIP 与分支树包含完整评测题目/答案和私有人格 Prompt，**不可合并到 `main`**。
- V3.4 公开精简包排除完整 Manifest 和 raw outputs。
- V3.4 **完整本地包**包含 raw outputs/manifests，不可上传。
- 跟踪文件中未发现 API Key、Token、密码、私钥或凭证文件。
- 任何完整题目再分发前，必须先核查第三方数据集许可证。

受影响路径和整改方案见[安全审计](docs/omnieval/v3.4/reports/PUBLIC_RELEASE_SECURITY_AUDIT.md)。

---

## 15. 后续研发路线图

![项目路线图](docs/omnieval/v3.2.1/reports/charts/project_roadmap.svg)

*图 26。项目路线图。下一优先级是恢复 SFT 和 Checkpoint 门禁，不是部署晋升。*

| 优先级 | 工作 | 门禁 |
|---|---|---|
| P0 | 恢复 SFT：数学/指令 Replay + 通用保持数据 | GSM8K、IFEval、C-Eval/CMMLU、ChartQA、AISHELL CER、人格/状态 |
| P1 | 修复 Step2516 音频 Token/解码 | 特殊 Token 率、CER、插入率 |
| P2 | OCRBench/TextVQA/MVBench；完整 Agent 矩阵 | 真实工具执行，不是纯文本状态 |
| P3 | Step2516 原生 Omni 双工；官方 FullDuplexBench | 真实播放、打断延迟、语义恢复 |
| P4 | M1 单卡验收 | 稳定服务、显存、质量、不切生产 |

**绝不能把冻结的 GSM8K/IFEval 测试行当作 Replay 数据。** 保留 Base 和 V3.3 Step2516 作为参考 Checkpoint；任何新 Checkpoint 晋升前必须加入硬性回滚门禁。

---

## 尚未完成

- 真实播放、官方 FullDuplexBench 评分、完整 Agent 工具执行、Step2516 原生 Omni 双工。
- OCRBench、TextVQA、MVBench，以及完整 BFCL/LoCoMo/LongMemEval/tau2 矩阵。
- M1 单卡验收。
- bitwise 等价 Checkpoint 恢复与原生优化器源码重建。
- 训练数据配比的因果消融。

这些项目不伪造 PASS。

## 仓库内容与来源

这里不是原始服务器训练目录，也不是可直接启动的训练引擎。

| 来源类别 | 含义 | 当前处理 |
|---|---|---|
| `ORIGINAL_VERIFIED` | 有最终归档/候选索引哈希的历史 Python | `historical/original_python/` 中选定快照 |
| `ORIGINAL_UNVERIFIED` | 找到历史源码，但未在本机重新执行 | 多数历史快照；`tonight_train_fix1.py` 标记 changed |
| `PORTED` | 为公开仓库新增的 CPU 工具 | `src/` 下容量、事实、事件、归档、manifest 工具 |
| `EDUCATIONAL` | 独立教学实现 | CLI 与测试 |
| `MISSING` | 最终归档没有 | 原生 `.cu/.cpp/.so`、构建产物、权重、Checkpoint 二进制 |

历史 Python 使用 `.py.txt` 后缀，故意不可直接执行。详见 [`docs/source_provenance.md`](docs/source_provenance.md) 与 [`native/README.md`](native/README.md)。

## 阅读顺序

1. [`docs/architecture.md`](docs/architecture.md) — 拓扑与数据流；
2. [`docs/memory_model.md`](docs/memory_model.md) — 静态账本及排除项；
3. [`docs/optimizer_design.md`](docs/optimizer_design.md) — master/moment、随机舍入、serial/overlap；
4. [`docs/checkpoint_protocol.md`](docs/checkpoint_protocol.md) — TT_RAW_V1 与恢复边界；
5. [`docs/experiment_history.md`](docs/experiment_history.md) — 历史里程碑与失败；
6. [`docs/limitations.md`](docs/limitations.md) — 禁止声称的内容；
7. [`benchmarks/results.md`](benchmarks/results.md) — 带范围的数字。

## 配套仓库

CPU-only Explorer、Agent Skill 与交互式 Demo 独立发布：

**https://github.com/zhuzhule2331/HeteroTrain-Explorer**

Explorer 不启动训练。

## 许可证与数据边界

原创代码与文档使用 **Non-Commercial Research and Portfolio License（`LicenseRef-NC-Research-1.0`）**。第三方库、模型与数据保持各自条款。本仓库不分发模型权重、tokenizer、语料、原始日志、Checkpoint 二进制、私有证据、服务器路径、GPU UUID 或凭据。详见 [`LICENSE`](LICENSE) 与 [`NOTICE`](NOTICE)。
