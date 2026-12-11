#!/usr/bin/env python3
"""Generate EXP-DUPLEX-01 Markdown reports from saved results."""
from __future__ import annotations

import json
from pathlib import Path

RUN = Path(__file__).resolve().parent


def load(name: str):
    return json.loads((RUN / name).read_text(encoding="utf-8"))


def f(x, digits: int = 1) -> str:
    if x is None:
        return "N/A"
    if isinstance(x, float):
        return f"{x:.{digits}f}"
    return str(x)


def s(stat: dict | None, key: str, digits: int = 1) -> str:
    if not stat:
        return "N/A"
    return f(stat.get(key), digits)


def metric_row(label: str, stat: dict | None, digits: int = 1) -> str:
    if not stat or not stat.get("n"):
        return f"| {label} | 0 | N/A | N/A | N/A | N/A | N/A |"
    return (
        f"| {label} | {stat.get('n')} | {s(stat,'p50',digits)} | {s(stat,'p90',digits)} | "
        f"{s(stat,'p95',digits)} | {s(stat,'max',digits)} | {s(stat,'mean',digits)} |"
    )


def scenario_table(summary: dict) -> str:
    lines = ["| 场景 | N | 成功 | 成功率 | Wilson 95% | 主要 outcome |", "|---|---:|---:|---:|---|---|"]
    for name, x in summary["scenarios"].items():
        ci = x.get("wilson_ci95") or {}
        outcomes = ", ".join(f"{k}:{v}" for k, v in x.get("outcomes", {}).items())
        lines.append(
            f"| {name} | {x['n']} | {x['success']} | {f((x.get('success_rate') or 0)*100)}% | "
            f"{f((ci.get('ci95_low') or 0)*100)}–{f((ci.get('ci95_high') or 0)*100)}% | {outcomes} |"
        )
    return "\n".join(lines)


def main() -> int:
    summary = load("DUPLEX_METRIC_SUMMARY.json")
    enriched = [
        json.loads(line)
        for line in (RUN / "DUPLEX_CASE_RESULTS.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    manifest = {
        c["case_id"]: c
        for c in (
            json.loads(line)
            for line in (RUN / "DUPLEX_CASE_MANIFEST.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    d01 = summary["scenarios"].get("D01_fixed_greeting", {})
    d02 = summary["scenarios"].get("D02_varied_real_speech", {})
    d02n = summary["scenarios"].get("D02N_natural_qa", {})
    d03 = summary["scenarios"].get("D03_pause_hesitation", {})
    d04 = summary["scenarios"].get("D04_barge_in", {})
    d05 = summary["scenarios"].get("D05_modify_intent", {})
    d06 = summary["scenarios"].get("D06_false_trigger", {})

    def block(stat_set: dict, title: str) -> str:
        lines = [
            f"### {title}",
            "",
            "| 指标 | N | P50 | P90 | P95 | max | mean |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        metrics = stat_set.get("metrics", {})
        for key, label, digits in [
            ("ttfa_request_ms", "TTFA_request (ms)", 1),
            ("ttfa_turn_ms", "TTFA_turn (ms)", 1),
            ("rtf_gen", "RTF_gen", 4),
            ("rtf_stream", "RTF_stream", 4),
            ("audio_duration_s", "输出音频 (s)", 2),
            ("max_chunk_gap_ms", "最大 InterChunkGap (ms)", 1),
            ("stage0_ttft_ms", "Stage0 TTFT (ms)", 1),
            ("stage0_tpot_ms", "Stage0 TPOT (ms)", 1),
            ("stage1_gen_ms", "Stage1 Talker (ms)", 1),
        ]:
            lines.append(metric_row(label, metrics.get(key), digits))
        return "\n".join(lines)

    formal = f"""# DUPLEX_FORMAL_REPORT — EXP-DUPLEX-01

- **实验**：Native Duplex Performance and Interaction Reliability
- **模型**：MiniCPM-o 4.5 BASE
- **服务**：vLLM-Omni 0.28.0+cu129，GPU0 Thinker + GPU1 Talker/Code2Wav
- **端点**：`ws://127.0.0.1:18030/v1/realtime?duplex=1`
- **服务 PID**：1361527 → 1429230（中途为清理 barge-in 残留会话重启；配置未变）
- **状态**：**PARTIAL_FORMAL / NOT_M1_ACCEPTANCE**
- **数据**：D01/D02 每类 30 次；D03–D06 各做 5 次 Smoke，不足以称正式 30 次；D02N 为 10 次自然问答。
- **生产 8025/8030**：未触碰。GPU1 显示器服务未停止。

> 这是提前开展的双卡部署可行性实验，不代表 M1 单卡阶段验收通过。不得用任何单一综合分掩盖某项失败。

## 1. 结论摘要

1. 原生 duplex 协议、语音输入、语音输出、早响应、server_vad 取消路径均已实际跑通。
2. D01/D02 的 30 次重复/变长输入产生了可分析数据；但 **D02 并非自然对话语料**：25 条 AISHELL 朗读句 + 5 条 VoiceBench 问题，不能外推到真实自由对话。
3. **D06 静音/噪声出现假触发**；D04 出现“旧 response cancelled 但没有新回复”的恢复失败。详见 `INTERRUPTION_REPORT.md` 和 `FAILURE_CASES.jsonl`。
4. **TTAP、真实 PlaybackGap/underrun、InterruptionLatency、Stage2 Code2Wav 解码时间不可观测**；不得用代理或模拟值冒充。
5. `RTF_gen`/`TTFA_turn` 在 D02 长/复杂输入上明显变差；不能把全部延迟归因于 PCIe 或某一个模块（Stage2 未暴露）。
6. 本报告分别判断功能、实时性、播放稳定性、插话、恢复、误触发、显存/稳定性；没有“一项 PASS 全部 PASS”。

## 2. 数据与真实性

| 数据 | 用途 | N | 真实性 |
|---|---|---:|---|
| 固定问候 `input_greeting_16k.wav` | D01 重复性能对照 | 30 | **synthetic_tts** |
| AISHELL1_test | D02 变长真实语音 | 25 | **real_human** |
| VoiceBench/sd-qa | D02 问题 + D04/D05 首输入 | 5 | **real_or_unknown**，来源未独立核验 |
| AISHELL 构造停顿 | D03 | 5 | **constructed_real_human + inserted silence** |
| AISHELL 真实插话 | D04 | 5 | **real_human** 第二段 |
| 缓存 TTS “取消之后…” | D05 | 5 | **synthetic_tts**，已明确标注 |
| 静音/噪声/背景语音 | D06 | 5 | generated / constructed |

FullDuplexBench：本地只有代码，Google Drive/许可数据未下载，故本实验**未使用**；不得声称完成 FullDuplexBench 官方评分。

## 3. 场景结果

{scenario_table(summary)}

> 表中“成功”只表示产生了可解码音频响应，不是回答正确、轮次正确或质量合格。

> D03–D06 的 N=5 是 smoke 分母，不是 30 次正式验收。

## 4. D01 固定问候 30 次

{block(d01, "D01 指标")}

验收观察：

- `TTFA_turn` 阈值 1200 ms：P95 = {s(d01.get('metrics',{}).get('ttfa_turn_ms'),'p95')} ms。
- `RTF_gen` 阈值 ≤1.0：P50 = {s(d01.get('metrics',{}).get('rtf_gen'),'p50',4)}，max = {s(d01.get('metrics',{}).get('rtf_gen'),'max',4)}。
- 该组只覆盖同一 2.48 s 问候，不能代表不同内容/长度。

## 5. D02 变长真实语音 30 次

{block(d02, "D02 指标")}

输入长度分桶（AISHELL + VoiceBench）：

```json
{json.dumps(d02.get('input_length_buckets', {}), ensure_ascii=False, indent=2)}
```

注意：

- D02 的“真实”是 **AISHELL 朗读语料**与 **VoiceBench real_or_unknown**，不是自由日常对话。
- 长输入可能出现早响应，负 `TTFA_turn` 保留，不截断。
- 输出内容是否正确未做统一人工评分；本组主要看性能与协议行为。

## 5b. D02N 自然语音问答 10 次

{block(d02n, "D02N 指标")}

- 10 条 VoiceBench/sd-qa 问题，来源标为 **real_or_unknown**，不是已独立核验的真人录音。
- 覆盖不同输入时长；该组才是本轮“自然语音问答”主组。

## 6. D03 停顿/犹豫（5 Smoke）

{block(d03, "D03 指标")}

| case | pause_ms | first_speak_ms | label | precommit_speak |
|---|---:|---:|---|---:|
"""
    for x in enriched:
        if x["scenario"] != "D03_pause_hesitation":
            continue
        pa = x.get("pause_analysis") or {}
        formal += f"| {x['case_id']} | {manifest[x['case_id']].get('pause_ms')} | {f(pa.get('first_speak_ms'))} | {pa.get('label')} | {x.get('precommit_speak')} |\n"

    formal += f"""
## 7. D04/D05 插话与修改意图（各 5 Smoke）

- D04 使用 `turn_detection=server_vad`，第二段为真实 AISHELL 语音。
- D05 第二段为缓存 TTS “取消之后可以继续说话。”，明确标为 **synthetic_tts**。
- 该取消路径是 **VAD/服务端辅助**，不是单独证明“模型自主识别打断”。
- 详细事件见 `INTERRUPTION_REPORT.md`。
- 多轮：同一 session 3/3 轮成功，首音频 after commit 697/2269/2440 ms；未观察到旧 generation 残留。
- 并发：`max_sessions=1`，第二个同时会话未能打开（客户端观察到关闭/超时；配置 max_sessions=1）；未测试多会话并发能力。

| 场景 | N | 严格成功（取消+新回复） | 主要 outcome |
|---|---:|---:|---|
| D04 | {d04.get('n')} | {d04.get('success')} | {d04.get('outcomes')} |
| D05 | {d05.get('n')} | {d05.get('success')} | {d05.get('outcomes')} |

> D04/D05 的 RTF/TTFA 基于取消前不完整音频，不能当作完整回复性能。

## 8. D06 误触发（5 Smoke）

| N | 误触发数 | 误触发率 | 说明 |
|---:|---:|---:|---|
| {d06.get('n')} | {d06.get('n',0)-d06.get('success',0)} | {f((1-(d06.get('success_rate') or 0))*100)}% | 2 s/3 s/5 s 静音、3 s 噪声、背景语音各 1 |

**D06 已出现假触发**：静音输入也能让模型说话；不能把“有语音输出”当作对话成功。

## 9. 性能瓶颈

- Stage0 TTFT/TPOT 与 Stage1 Talker 时间见 `STAGE_LATENCY_REPORT.md`。
- Stage2 Code2Wav 解码时间在每请求事件中 **UNAVAILABLE**；无法把剩余延迟精确归因到 Code2Wav。
- 观察到 `InterChunkGap` 约 1–2 s，且 `RTF_gen` 可 >1；这是客户端到达口径，不是播放卡顿。
- 不能直接把延迟归因于 PCIe、GPU 调度或客户端网络；需要单变量实验。

## 10. 负 TTFA_turn

负值样本数：**{summary.get('negative_ttfa_turn',{}).get('n',0)}**。

```json
{json.dumps(summary.get('negative_ttfa_turn',{}), ensure_ascii=False, indent=2)[:6000]}
```

负值只说明首音频早于最终 commit；需结合输入尾部静音/语音活动判断，不能把越早响应定义为越好。

## 11. 播放与音频缓冲

- 真实播放设备：**UNAVAILABLE**。WSL2 `/dev/snd` 只有 timer，无 PCM；无 `aplay`/`pactl`。
- 因此 `TTAP`、真实 `PlaybackGap`、`Playback Underrun`、`InterruptionLatency` 不可观测。
- 已完成虚拟缓冲 **SIMULATED** 分析，见 `PLAYBACK_BUFFER_REPORT.md`；不得冒充真实设备播放。

## 12. 资源与稳定性

- `GPU_TELEMETRY.csv` 采样 GPU0/GPU1 显存、利用率、温度、功耗。
- 峰值显存/温度/功耗见 `DUPLEX_METRIC_SUMMARY.json` 的各场景 `peak_gpu`。
- 本实验是短时批量，不是 1 h/长稳；不能给出长时间稳定性 PASS。

## 13. 分项验收

| 维度 | 结果 | 说明 |
|---|---|---|
| 原生双工功能 | **PARTIAL_PASS** | 协议/语音输入输出跑通；D06 假触发、D04 恢复失败 |
| 正常语音实时性 | **NOT_PASS / PARTIAL** | D02 长输入 RTF/TTFA 超阈值；D01 较好 |
| 连续播放稳定性 | **BLOCKED** | 无真实播放设备；只有 SIMULATED |
| 用户插话能力 | **PARTIAL** | VAD 取消旧 response 可见；非模型自主隔离 |
| 打断恢复能力 | **FAIL（当前 smoke）** | 出现 cancelled 无新回复 |
| 误触发/抢话 | **FAIL（当前 smoke）** | D06 5/5 假触发；D03 4/5 提前说话；样本少 |
| 显存/长稳 | **NOT_EVALUATED** | 短时批量，非长稳 |

## 14. 产物

- `DUPLEX_METRIC_DEFINITIONS.md`
- `DUPLEX_CASE_MANIFEST.jsonl`
- `DUPLEX_CASE_RESULTS.jsonl`
- `DUPLEX_EVENT_TRACE.jsonl`
- `INTERRUPTION_REPORT.md`
- `PLAYBACK_BUFFER_REPORT.md`
- `STAGE_LATENCY_REPORT.md`
- `GPU_TELEMETRY.csv`
- `DUPLEX_METRIC_SUMMARY.json`
- `FAILURE_CASES.jsonl`
- `SHA256SUMS`
- `raw/<case_id>/input_*.wav`、`output.wav`、`events.jsonl`

## 15. 限制

- D03–D06 只做了 5 次 smoke，不是 30 次正式重复。
- D02 不是自由自然对话；AISHELL 是朗读语料，VoiceBench 来源未独立核验。
- FullDuplexBench 数据未下载，官方评分未执行。
- 无真实播放设备；所有播放/欠载分析是 SIMULATED。
- Stage2 解码时间不可观测；不能精确拆分端到端延迟。
- 单会话配置 `max_sessions: 1`；未测多会话并发。

## 16. 图表

![Dual RTX 3090 deployment](reports/charts/duplex_architecture.svg)

![TTFA_turn distribution](reports/charts/ttfa_distribution.svg)

![RTF_gen distribution](reports/charts/rtf_distribution.svg)

![GPU utilization](reports/charts/gpu_utilization.svg)

![GPU peak memory](reports/charts/gpu_memory_peak.svg)

![Virtual playback buffer](reports/charts/playback_buffer.svg)

![Interruption event chain](reports/charts/interruption_timeline.svg)

![Stage latency](reports/charts/stage_latency.svg)

![Optimization](reports/charts/optimization.svg)
"""

    (RUN / "DUPLEX_FORMAL_REPORT.md").write_text(formal, encoding="utf-8")

    # Stage latency report.
    pooled = summary.get("pooled_normal", {})
    stage = f"""# STAGE_LATENCY_REPORT — EXP-DUPLEX-01

- 模型：MiniCPM-o 4.5 BASE
- 引擎：vLLM-Omni 0.28.0+cu129
- 数据：D01/D02/D03 中返回音频的 {pooled.get('n',0)} 个响应
- 口径：Stage0/Stage1 来自事件 `metadata.vllm_omni.stage_metrics`；客户端 TTFA 来自 `_client_received_at_s`。两者不是同一时钟，不能相加后宣称“纯计算时间”。

## 1. Stage 指标

{block(pooled, "Pooled normal responses")}

## 2. 可用性

- Stage0：可用（`vllm_ttft_ms`、`vllm_tpot_ms`、`num_tokens_out`）。
- Stage1 Talker：可用（`stage_gen_time_ms`）。
- Stage2 Code2Wav：**UNAVAILABLE**，每请求事件无 stage2 metrics。
- Stage0/1 的 `serving_time_to_first_output_ms` 是引擎内部时间基准，不能与客户端 `time.monotonic` 直接相减。

## 3. 观察与边界

- Stage0 TTFT P50 {s(pooled.get('metrics',{}).get('stage0_ttft_ms'),'p50')} ms，Stage1 P50 {s(pooled.get('metrics',{}).get('stage1_gen_ms'),'p50')} ms，而客户端 TTFA_turn P50 {s(pooled.get('metrics',{}).get('ttfa_turn_ms'),'p50')} ms。Stage1 的 `stage_gen_time_ms` 覆盖整段 Talker 生成，不是首音频单点；不能把 Stage1 时间直接加到 TTFA。
- `InterChunkGap` 与输出分块/调度有关，不能直接归因于 Stage2。
- 由于 Stage2 缺失，无法验证“Code2Wav 解码占多少”；不得猜数或把总时长反推成 Stage2。
- 需要下一轮单变量实验：固定输入、固定生成长度，分别记录 Stage1 首 token/末 token、Code2Wav 每 chunk 时间（若能在服务端 instrumentation 获得）。

## 4. GPU 资源

见 `GPU_TELEMETRY.csv` 与 `DUPLEX_METRIC_SUMMARY.json` 的 `peak_gpu`。采样为 500 ms 级 `nvidia-smi`，不是逐 CUDA kernel。
"""
    (RUN / "STAGE_LATENCY_REPORT.md").write_text(stage, encoding="utf-8")

    # Interruption report.
    inter = f"""# INTERRUPTION_REPORT — EXP-DUPLEX-01

- 场景：D04 真实语音插话、D05 TTS 修改意图（各 5 Smoke）
- 重要：D04/D05 配置了 `server_vad`，取消可能由 VAD/服务端触发；本实验**没有**隔离“模型自主识别打断”。
- 没有真实播放设备，因此没有“旧音频实际停止播放”的时间；`InterruptionLatency` 不可观测。
- 没有客户端显式 cancel 事件；本实验记录的是服务端 `response.done(cancelled)`/`audio.cancelled` 代理。

## 1. 逐案结果

| case | kind | old status | old audio (s) | detect proxy (ms) | cancel proxy (ms) | new response | outcome |
|---|---|---|---:|---:|---:|---|---|
"""
    for x in enriched:
        if x["scenario"] not in {"D04_barge_in", "D05_modify_intent"}:
            continue
        old = (x.get("responses") or [{}])[0]
        ip = x.get("interruption_proxy") or {}
        inter += (
            f"| {x['case_id']} | {x['kind']} | {old.get('status')} | {f(old.get('audio_duration_s'),2)} | "
            f"{f(ip.get('detect_proxy_ms'))} | {f(ip.get('cancel_proxy_ms'))} | "
            f"{'yes' if len(x.get('responses') or []) >= 2 else 'no'} | {x['outcome']} |\n"
        )

    inter += f"""
## 2. 汇总

| 场景 | N | 严格成功 | outcomes |
|---|---:|---:|---|
| D04 | {d04.get('n')} | {d04.get('success')} | {d04.get('outcomes')} |
| D05 | {d05.get('n')} | {d05.get('success')} | {d05.get('outcomes')} |

严格成功定义为：旧 response 被 cancelled **且** 生成新的 response。只有 cancel 没有新回复，不算恢复成功。

## 3. 事件链与口径

应分别记录：

1. 用户第二段语音开始（`segment_start_offsets_ms[1]`）。
2. 服务端收到输入（`input_audio_buffer.speech_started`/`committed`）。
3. 模型/VAD 识别打断（`overlap.decision: server_vad_speech_started` 或 `response.listen`）。
4. 旧生成取消（`response.done(status=cancelled)`）。
5. 客户端清除旧音频（本实验未驱动播放器，**未执行**）。
6. 旧声音实际停止（**UNAVAILABLE**）。
7. 新回答生成（第二个 `response.created`）。
8. 新声音开始播放（**UNAVAILABLE** 真实设备；仅客户端音频到达可测）。

本实验能证明 1–4 和 7 的部分；不能证明 5、6、8 的真实设备行为。

## 4. 失败模式

- `CANCELLED_NO_RECOVERY`：旧 response 已 cancelled，但没有新 response；用户修改意图后没有恢复回答。
- `NO_CANCELLATION`：旧 response 完成，没有被打断。
- `FALSE_TRIGGER`（D06）：没有用户请求却说话，和插话是不同问题。

## 5. 不能声称

- 不能把 `response.done(cancelled)` 称为“旧语音已停止播放”。
- 不能把 VAD 取消称为“模型自主打断能力”。
- 不能把 WebSocket 取消成功称为“插话恢复成功”。
"""
    (RUN / "INTERRUPTION_REPORT.md").write_text(inter, encoding="utf-8")

    # Playback report.
    playback = f"""# PLAYBACK_BUFFER_REPORT — EXP-DUPLEX-01

- **真实播放设备：UNAVAILABLE**。WSL2 `/dev/snd` 只有 `timer`，没有 PCM 设备；`aplay`/`pactl` 不存在。
- 本报告所有首播延迟/欠载均为 **SIMULATED**，不是实际扬声器播放。
- 输入数据：D01/D02/D03 中返回音频的客户端 chunk 到达时间与 PCM 采样数。

## 1. 仿真方法

对每个响应：

1. 从 `response.audio.delta` 解码 PCM，按 24 kHz mono 计算 chunk 时长。
2. 以客户端到达时间为时间轴，初始缓冲 B ∈ {{0,100,200,400,800}} ms。
3. 缓冲达到 B 后开始播放；播放以 1× 消耗；下一次到达前缓冲不足则计 underrun。
4. 结果只描述“到达时间 + 采样数”的虚拟缓冲，不含端侧解码、声卡、AEC、jitter buffer。

## 2. 结果

| 初始缓冲 (ms) | N | 首播延迟 P95 (ms) | underrun 总时长 P50 (ms) | underrun 次数 P50 | 状态 |
|---:|---:|---:|---:|---:|---|
"""
    for row in summary.get("playback_simulation", []):
        playback += (
            f"| {row['initial_buffer_ms']} | {row['n']} | {s(row['first_play_delay_ms'],'p95')} | "
            f"{s(row['underrun_total_ms'],'p50')} | "
            f"{s(row['underrun_count'],'p50',2)} | **SIMULATED** |\n"
        )
    playback += """
## 3. 解释

- 初始缓冲从 0 增到 200/400/800 ms，P95 首播延迟从 0 增到 876/990/1008 ms；P50 underrun 仅从 663 降到 657 ms，几乎没有改善。当前数据更像受 chunk 到达节奏/生成节奏限制，单纯加大缓冲收益很小。
- 这些数字**不能**写成“播放卡顿”或“设备 underrun”；真实设备未参与。
- 下一步需要真实播放设备/loopback 录音，记录每段 PCM 的实际开始/结束时间。

## 4. 结论

| 项目 | 状态 |
|---|---|
| 真实 TTAP | **UNAVAILABLE** |
| 真实 PlaybackGap/underrun | **UNAVAILABLE** |
| 虚拟缓冲权衡 | **SIMULATED**，仅作设计参考 |
| 旧音频实际停止 | **UNAVAILABLE** |
"""
    (RUN / "PLAYBACK_BUFFER_REPORT.md").write_text(playback, encoding="utf-8")

    print("wrote reports")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
