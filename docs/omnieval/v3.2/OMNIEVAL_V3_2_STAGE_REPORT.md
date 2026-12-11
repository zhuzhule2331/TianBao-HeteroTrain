# OMNIEVAL_V3.2 — Native Full-Duplex & Dual-GPU Deployment Stage Report

- **版本**：TianBao OmniEval V3.2
- **日期**：2026-12-11
- **模型**：MiniCPM-o 4.5 BASE
- **硬件**：2 × RTX 3090 24 GiB，WSL2，无 NVLink
- **服务**：vLLM-Omni 0.28.0+cu129，`ws://127.0.0.1:18030/v1/realtime?duplex=1`
- **状态**：**PARTIAL_STAGE_DELIVERY / NOT_M1_ACCEPTANCE**
- **边界**：不重新训练、不修改权重、不触碰 8025/8030、不停止 GPU1 显示器服务。所有 Git 操作留给用户本人。

> 本轮是提前开展的双卡部署可行性实验。双卡 native duplex 跑通不等于单卡 M1 阶段验收通过；不得用单一综合 PASS 掩盖失败项。

## 1. 项目目标与技术背景

TianBao OmniEval 的目标不是再训练一个模型，而是回答：MiniCPM-o 4.5 的 BASE 与训练后权重，能否在真实家庭陪伴场景中提供可用的语言、听觉、视觉、全双工和 Agent 能力，并且延迟、显存、可靠性边界可复现。

本轮聚焦 **原生全双工**：用户与模型可以同时说话，模型自主决定 Listen/Speak，支持早响应、插话、取消和恢复。它不是“STT→LLM→TTS 串联服务”，也不是语言模型 PP=2。

## 2. 已有成果（历史，不是本轮新测）

- **HeteroTrain 全参数 SFT**：MiniCPM-o 4.5 语言骨干 8,189,195,264 参数，Step 2516；FSDP2 pageable CPU offload、FP32 master、BF16 动量；训练完成，未在本轮重训。
- **P0 审计**：环境/模型/数据/泄漏/张量审计完成；P0 CPU 指标测试 38/38。
- **P1 单卡 BASE（标准 vLLM）**：56/56 legal token cells，1,680/1,680 measured requests；GSM8K 88.0%、C-Eval 73.2%、CMMLU 77.8%、IFEval prompt strict 80.4%；ChartQA 81.4%、OCRBench 85.9%、DocVQA 84.6%；MMAU 73.0%；1h soak 2,201/2,201。**这是单卡标准 vLLM 结果，不是 Omni 全双工结果。**
- **P2 历史 QLoRA**：ARCHIVED_ONLY，未进入候选；V4 有数据构造缺陷，详见 `LORA_HISTORY.md`。
- **V3.1 归档**：`TianBao-OmniEval-v3.1-P1-Base-20261208`，保留不变。

## 3. 双卡 Omni 部署架构

```text
Client PCM16 16 kHz / WebSocket
        │
        ▼
vLLM-Omni 0.28.0 @ 127.0.0.1:18030
        │
        ├── Stage0 Thinker      GPU0  BF16  LLM text tokens
        ├── Stage1 Talker       GPU1  audio tokens / codec
        └── Stage2 Code2Wav     GPU1  HiFT + CFM / PCM 24 kHz
        │
        ▼
Client receives 24 kHz PCM (no real playback device in WSL2)
```

- GPU0：Thinker。
- GPU1：Talker + Code2Wav；**同时承载显示器服务，未停止**。
- 这是模块阶段拆分，不是 PP=2；没有 NVLink/P2P。
- 本地 `max_sessions: 1`；多会话并发容量未验证。

## 4. 原生全双工成功证据

- 服务 `/health` 200，`/v1/models` 返回 `minicpm-o-4_5`。
- native `/v1/realtime?duplex=1` 会话成功，出现 `response.speak`、`response.audio.delta`、`response.done`。
- D01 固定问候 30/30 成功；D02/D02N 真实语音输入有响应。
- 早期响应真实发生：`TTFA_turn` 可为负；例如 8 s 输入的原生早响应样例为 **-5073.7 ms**，说明首音频在用户输入结束前约 5.07 s 到达。
- 这不是“STT 完成后再 TTS”；音频输出由 Talker/Code2Wav 原生链路产生。

## 5. 本轮样本与真实性

| 场景 | N | 真实性 |
|---|---:|---|
| D01 固定问候 | 30 | synthetic_tts |
| D02 变长真实语音 | 30 | 25 AISHELL real_human + 5 VoiceBench real_or_unknown |
| D02N 自然问答 | 10 | VoiceBench real_or_unknown |
| D03 停顿/犹豫 | 5 | constructed real AISHELL + inserted silence |
| D04 真实插话 | 5 | 第二段 real AISHELL |
| D05 修改意图 | 5 | 第二段 synthetic_tts，已标注 |
| D06 静音/噪声/背景 | 5 | generated / constructed |

FullDuplexBench：本地有代码，音频和标注未下载；**本轮未执行官方评分**，不得声称使用 FullDuplexBench 成绩。

## 6. 核心指标

| 场景 | N | 成功 | 成功率 | TTFA_turn P50/P95 ms | RTF_gen P50/P95 | max gap P50 ms |
|---|---:|---:|---:|---|---|---:|
| D01_fixed_greeting | 30 | 30 | 100.0% | 685.7/741.1 | 0.8537/0.8646 | 1756.8 |
| D02N_natural_qa | 10 | 10 | 100.0% | -3089.1/-1802.9 | 0.8410/1.2102 | 1340.4 |
| D02_varied_real_speech | 30 | 30 | 100.0% | -300.3/1241.5 | 0.9754/1.4926 | 1723.8 |
| D03_pause_hesitation | 5 | 1 | 20.0% | -486.9/2.9 | 0.6946/1.2293 | 1010.8 |
| D04_barge_in | 5 | 0 | 0% | -4590.4/-3349.7 | 3.5524/4.8121 | 0.0 |
| D05_modify_intent | 5 | 0 | 0% | -5042.4/-4215.0 | 3.8016/4.7540 | 0.0 |
| D06_false_trigger | 5 | 0 | 0% | 11.1/867.9 | 1.3596/1.7211 | 1794.0 |

> 表中“成功”只表示会话产生了可解码音频响应，不等于回答正确、轮次正确或质量合格。
> D04/D05 的 RTF/TTFA 基于取消前不完整音频，不能当作完整回复性能。

Pooled normal（D01/D02/D02N/D03 中返回音频的响应）：

| 指标 | P50 | P95 | max |
|---|---:|---:|---:|
| TTFA_request (ms) | 3178.4 | 3579.9 | 3689.8 |
| TTFA_turn (ms) | 661.2 | 1148.1 | 1337.1 |
| RTF_gen | 0.8541 | 1.4822 | 1.5847 |
| RTF_stream | 0.8513 | 1.4811 | 1.5831 |
| Stage0 TTFT (ms) | 132.4 | 152.3 | 157.5 |
| Stage0 TPOT (ms) | 50.8 | 53.4 | 57.2 |
| Stage1 Talker (ms) | 960.3 | 2482.5 | 3043.1 |

- Stage2 Code2Wav 解码时间：**UNAVAILABLE**，每请求事件未暴露 stage2 metrics。
- `TTAP`、真实 `PlaybackGap`/underrun、`InterruptionLatency`：**UNAVAILABLE**，无真实播放设备。
- 负 `TTFA_turn` 样本数：**42**；不得把“越早响应”定义为越好；需结合输入尾部静音/活动区间。

## 7. 插话、打断、恢复与播放

- D04/D05 使用 `server_vad`；取消是 **VAD/服务端辅助**，不能冒充模型自主识别打断。
- 典型链路：第二段语音开始 → `input_audio_buffer.speech_started`/`server_vad_speech_started` → `response.done(cancelled)`；旧音频实际停止时间不可得。
- 当前 smoke 中，取消成功后**没有新回复**的恢复失败出现；严格 `Interruption Success Rate` 见 `DUPLEX_METRIC_SUMMARY.json`。
- 播放：WSL2 无 PCM 设备，`TTAP`/真实 underrun 不可测；仅做 **SIMULATED** 缓冲分析，见 `PLAYBACK_BUFFER_REPORT.md`。
- 多轮：同一 session 3/3 轮成功，无 client error；首音频 after commit 697/2269/2440 ms，未观察到旧 generation 残留。
- 并发：`max_sessions=1`；第二个同时会话未能打开（客户端观察到关闭/超时），未测试真正的多会话并发。

## 8. 双卡资源与阶段瓶颈

- GPU0/GPU1 显存、利用率、温度、功耗由 500 ms `nvidia-smi` 采集，见 `GPU_TELEMETRY.csv`。
- Stage0 TTFT/TPOT 与 Stage1 Talker 时间可观测；Stage2 不可观测。
- 观察到 `InterChunkGap` 可达约 1–2 s；不能直接归因于 PCIe、GPU 调度或客户端网络。
- 当前部署是 stage 拆分，不是 PP=2；没有 P2P/NVLink 证据支持“PP 加速”结论。
- 需下一轮单变量实验分别验证输入分块、Talker 分块、Code2Wav 调度和跨阶段传输。

## 9. 优化前后对照

B0=客户端输入 chunk 200 ms，B1=100 ms；同一 BASE、同一输入、seed 42、服务不重启，N=10/组，顺序执行。

| 指标 | B0 P50 | B1 P50 | Δ% |
|---|---:|---:|---:|
| ttfa_request_ms | 3183.2682 | 3247.2502 | 2.01% |
| ttfa_turn_ms | 688.1115 | 746.5315 | 8.49% |
| rtf_gen | 0.8530 | 0.8496 | -0.41% |
| rtf_stream | 0.8503 | 0.8468 | -0.41% |
| max_chunk_gap_ms | 1749.2915 | 1739.9615 | -0.53% |
| stage0_ttft_ms | 133.3714 | 128.4049 | -3.72% |
| stage0_tpot_ms | 51.4980 | 51.1976 | -0.58% |
| stage1_gen_ms | 956.4341 | 936.4544 | -2.09% |

> 这是客户端输入分块的单变量 pilot，不是服务端 stage 优化；N=10，不能外推为通用加速比。

## 10. 失败案例与限制

失败样本节选：

- `D03_002` (D03_pause_hesitation): **EARLY_SPEAK_DURING_PAUSE** — speak_before_commit
- `D03_003` (D03_pause_hesitation): **EARLY_SPEAK_DURING_PAUSE** — speak_before_commit
- `D03_004` (D03_pause_hesitation): **EARLY_SPEAK_DURING_PAUSE** — speak_before_commit
- `D03_005` (D03_pause_hesitation): **EARLY_SPEAK_DURING_PAUSE** — speak_before_commit
- `D04_001` (D04_barge_in): **CANCELLED_NO_RECOVERY** — timeout: post-barge-in completion > 15.0s, no_new_response
- `D04_002` (D04_barge_in): **NO_RESPONSE** — timeout: response completion > 90.0s, timeout: post-barge-in completion > 15.0s, no_response
- `D04_003` (D04_barge_in): **CANCELLED_NO_RECOVERY** — timeout: post-barge-in completion > 10.0s, no_new_response
- `D04_004` (D04_barge_in): **CANCELLED_NO_RECOVERY** — timeout: post-barge-in completion > 10.0s, no_new_response
- `D04_005` (D04_barge_in): **CANCELLED_NO_RECOVERY** — timeout: post-barge-in completion > 10.0s, no_new_response
- `D05_001` (D05_modify_intent): **CANCELLED_NO_RECOVERY** — timeout: post-barge-in completion > 10.0s, no_new_response
- `D05_002` (D05_modify_intent): **NO_RESPONSE** — timeout: post-barge-in completion > 10.0s, no_response
- `D05_003` (D05_modify_intent): **CANCELLED_NO_RECOVERY** — timeout: post-barge-in completion > 10.0s, no_new_response
- `D05_004` (D05_modify_intent): **CANCELLED_NO_RECOVERY** — timeout: post-barge-in completion > 10.0s, no_new_response
- `D05_005` (D05_modify_intent): **CANCELLED_NO_RECOVERY** — timeout: post-barge-in completion > 10.0s, no_new_response
- `D06_background_speech` (D06_false_trigger): **FALSE_TRIGGER** — model_spoke_without_request
- `D06_noise_3s` (D06_false_trigger): **FALSE_TRIGGER** — model_spoke_without_request
- `D06_silence_2s` (D06_false_trigger): **FALSE_TRIGGER** — model_spoke_without_request
- `D06_silence_3s` (D06_false_trigger): **FALSE_TRIGGER** — model_spoke_without_request
- `D06_silence_5s` (D06_false_trigger): **FALSE_TRIGGER** — model_spoke_without_request

其他限制：

- FullDuplexBench 未下载，官方评分未执行。
- D02 主要是 AISHELL 朗读句，不是自由自然对话。
- 无真实播放设备；播放/欠载为 SIMULATED。
- Stage2 不可观测；不能精确拆分端到端延迟。
- `max_sessions: 1`；未验证多会话并发。
- 未测原生音视频联合输入、实时视觉事件、Step2516 双工对照。

## 11. 当前模型质量与部署能力边界

- 语言与多模态输入的单卡 P1 基线已有；本轮只回答双卡 native duplex 的**部署可行性**。
- 原生 duplex 功能已跑通，但实时阈值、插话恢复、误触发、真实播放稳定性均未达到可宣称 production-ready 的程度。
- 输出内容质量未做统一评分；D01/D02 的文本不能当作质量结论。
- 不能把双卡 Omni 成功解释为单卡 M1 已通过；也不能把 VAD 取消解释为模型自主打断。
- 本地 CPU CI：9/9 单元测试通过；`claims`、`budget`、`manifest`、`events` CLI 均通过；补回缺失的 `examples/interleaved_events.log` 合成 fixture；GPU 导入守卫 PASS。未执行远程 GitHub CI。

## 12. 下一阶段

1. 接入真实播放设备/loopback，测 TTAP、PlaybackGap、underrun、旧音频实际停止。
2. 扩大 D04/D05 到 30 次，分离模型自主打断 vs VAD 强制取消。
3. 补 D03 抢话判定与 D06 误触发统计，扩大真实背景语料。
4. 服务端 instrumentation 暴露 Stage2 Code2Wav 时间；做单变量优化。
5. 多会话并发、音视频联合输入、Step2516 同协议回归（需单独授权）。
6. 所有 Git 提交/推送由仔仔本人执行。

## 图表

- `reports/charts/duplex_architecture.svg`
- `reports/charts/ttfa_distribution.svg`
- `reports/charts/rtf_distribution.svg`
- `reports/charts/gpu_utilization.svg`
- `reports/charts/gpu_memory_peak.svg`
- `reports/charts/playback_buffer.svg`
- `reports/charts/interruption_timeline.svg`
- `reports/charts/stage_latency.svg`
- `reports/charts/optimization.svg`

> 数据不足的图不生成虚构曲线；播放图为 SIMULATED。
