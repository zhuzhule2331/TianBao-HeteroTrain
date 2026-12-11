# DUPLEX_FORMAL_REPORT — EXP-DUPLEX-01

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

| 场景 | N | 成功 | 成功率 | Wilson 95% | 主要 outcome |
|---|---:|---:|---:|---|---|
| D01_fixed_greeting | 30 | 30 | 100.0% | 88.6–100.0% | OK:30 |
| D02N_natural_qa | 10 | 10 | 100.0% | 72.2–100.0% | OK:10 |
| D02_varied_real_speech | 30 | 30 | 100.0% | 88.6–100.0% | OK:30 |
| D03_pause_hesitation | 5 | 1 | 20.0% | 3.6–62.4% | EARLY_SPEAK_DURING_PAUSE:4, OK:1 |
| D04_barge_in | 5 | 0 | 0% | 0.0–43.4% | CANCELLED_NO_RECOVERY:4, NO_RESPONSE:1 |
| D05_modify_intent | 5 | 0 | 0% | 0.0–43.4% | CANCELLED_NO_RECOVERY:4, NO_RESPONSE:1 |
| D06_false_trigger | 5 | 0 | 0% | 0.0–43.4% | FALSE_TRIGGER:5 |

> 表中“成功”只表示产生了可解码音频响应，不是回答正确、轮次正确或质量合格。

> D03–D06 的 N=5 是 smoke 分母，不是 30 次正式验收。

## 4. D01 固定问候 30 次

### D01 指标

| 指标 | N | P50 | P90 | P95 | max | mean |
|---|---:|---:|---:|---:|---:|
| TTFA_request (ms) | 30 | 3180.8 | 3234.3 | 3236.1 | 3247.0 | 3184.0 |
| TTFA_turn (ms) | 30 | 685.7 | 738.5 | 741.1 | 751.3 | 688.6 |
| RTF_gen | 30 | 0.8537 | 0.8640 | 0.8646 | 0.8647 | 0.8538 |
| RTF_stream | 30 | 0.8506 | 0.8611 | 0.8618 | 0.8620 | 0.8510 |
| 输出音频 (s) | 30 | 4.12 | 4.12 | 4.12 | 4.12 | 4.12 |
| 最大 InterChunkGap (ms) | 30 | 1756.8 | 1783.1 | 1790.8 | 1794.4 | 1758.2 |
| Stage0 TTFT (ms) | 30 | 130.4 | 143.1 | 148.7 | 156.1 | 132.9 |
| Stage0 TPOT (ms) | 30 | 51.2 | 52.4 | 52.7 | 53.0 | 51.2 |
| Stage1 Talker (ms) | 30 | 958.3 | 990.0 | 992.3 | 1001.3 | 962.3 |

验收观察：

- `TTFA_turn` 阈值 1200 ms：P95 = 741.1 ms。
- `RTF_gen` 阈值 ≤1.0：P50 = 0.8537，max = 0.8647。
- 该组只覆盖同一 2.48 s 问候，不能代表不同内容/长度。

## 5. D02 变长真实语音 30 次

### D02 指标

| 指标 | N | P50 | P90 | P95 | max | mean |
|---|---:|---:|---:|---:|---:|
| TTFA_request (ms) | 30 | 3141.0 | 3614.2 | 3667.5 | 3689.8 | 3204.8 |
| TTFA_turn (ms) | 30 | -300.3 | 1164.1 | 1241.5 | 1337.1 | -524.2 |
| RTF_gen | 30 | 0.9754 | 1.4877 | 1.4926 | 1.5847 | 1.0178 |
| RTF_stream | 30 | 0.9727 | 1.4866 | 1.4915 | 1.5831 | 1.0153 |
| 输出音频 (s) | 30 | 4.58 | 7.92 | 8.42 | 10.44 | 4.87 |
| 最大 InterChunkGap (ms) | 30 | 1723.8 | 1866.5 | 1888.8 | 2057.8 | 1455.5 |
| Stage0 TTFT (ms) | 30 | 132.9 | 141.4 | 151.2 | 157.5 | 133.9 |
| Stage0 TPOT (ms) | 30 | 50.6 | 53.4 | 54.5 | 57.2 | 50.8 |
| Stage1 Talker (ms) | 30 | 1333.4 | 2501.1 | 2729.4 | 3043.1 | 1385.2 |

输入长度分桶（AISHELL + VoiceBench）：

```json
{
  "long_>=4.5s": {
    "n": 8,
    "ttfa_turn_ms": {
      "n": 8,
      "mean": -2535.577625,
      "std": 904.2502474696837,
      "min": -4430.222,
      "p50": -2047.5629999999999,
      "p90": -1767.3223000000003,
      "p95": -1730.3906499999998,
      "p99": -1700.84533,
      "max": -1693.459
    },
    "rtf_gen": {
      "n": 8,
      "mean": 0.885824125,
      "std": 0.20582215304264354,
      "min": 0.469262,
      "p50": 0.898334,
      "p90": 1.1290035,
      "p95": 1.15133175,
      "p99": 1.16919435,
      "max": 1.17366
    }
  },
  "medium_2.5-4.5s": {
    "n": 15,
    "ttfa_turn_ms": {
      "n": 15,
      "mean": -159.47033333333331,
      "std": 725.9628681517778,
      "min": -1269.979,
      "p50": -272.123,
      "p90": 903.5287999999998,
      "p95": 1125.8955,
      "p99": 1150.7623,
      "max": 1156.979
    },
    "rtf_gen": {
      "n": 15,
      "mean": 0.8902033333333333,
      "std": 0.3331029866233898,
      "min": 0.260542,
      "p50": 0.826713,
      "p90": 1.3386958,
      "p95": 1.3515352999999999,
      "p99": 1.3568558599999998,
      "max": 1.358186
    }
  },
  "short_<2.5s": {
    "n": 7,
    "ttfa_turn_ms": {
      "n": 7,
      "mean": 992.923,
      "std": 278.4540136242043,
      "min": 525.992,
      "p50": 1025.169,
      "p90": 1286.4084,
      "p95": 1311.7377000000001,
      "p99": 1332.00114,
      "max": 1337.067
    },
    "rtf_gen": {
      "n": 7,
      "mean": 1.4418469999999999,
      "std": 0.10369623219770327,
      "min": 1.286858,
      "p50": 1.487675,
      "p90": 1.531666,
      "p95": 1.5581725,
      "p99": 1.5793777,
      "max": 1.584679
    }
  }
}
```

注意：

- D02 的“真实”是 **AISHELL 朗读语料**与 **VoiceBench real_or_unknown**，不是自由日常对话。
- 长输入可能出现早响应，负 `TTFA_turn` 保留，不截断。
- 输出内容是否正确未做统一人工评分；本组主要看性能与协议行为。

## 5b. D02N 自然语音问答 10 次

### D02N 指标

| 指标 | N | P50 | P90 | P95 | max | mean |
|---|---:|---:|---:|---:|---:|
| TTFA_request (ms) | 10 | 3105.0 | 3221.1 | 3335.9 | 3450.8 | 3126.3 |
| TTFA_turn (ms) | 10 | -3089.1 | -1980.7 | -1802.9 | -1625.0 | -3038.3 |
| RTF_gen | 10 | 0.8410 | 1.1752 | 1.2102 | 1.2452 | 0.8851 |
| RTF_stream | 10 | 0.8394 | 1.1741 | 1.2090 | 1.2439 | 0.8834 |
| 输出音频 (s) | 10 | 7.20 | 8.04 | 8.04 | 8.04 | 6.67 |
| 最大 InterChunkGap (ms) | 10 | 1340.4 | 1861.4 | 1890.6 | 1919.8 | 1390.5 |
| Stage0 TTFT (ms) | 10 | 131.4 | 138.1 | 138.1 | 138.2 | 130.6 |
| Stage0 TPOT (ms) | 10 | 50.4 | 51.7 | 53.0 | 54.3 | 50.3 |
| Stage1 Talker (ms) | 10 | 2052.9 | 2366.6 | 2418.8 | 2471.0 | 1799.4 |

- 10 条 VoiceBench/sd-qa 问题，来源标为 **real_or_unknown**，不是已独立核验的真人录音。
- 覆盖不同输入时长；该组才是本轮“自然语音问答”主组。

## 6. D03 停顿/犹豫（5 Smoke）

### D03 指标

| 指标 | N | P50 | P90 | P95 | max | mean |
|---|---:|---:|---:|---:|---:|
| TTFA_request (ms) | 5 | 3178.9 | 3211.3 | 3217.9 | 3224.5 | 3112.3 |
| TTFA_turn (ms) | 5 | -486.9 | -56.9 | 2.9 | 62.8 | -642.9 |
| RTF_gen | 5 | 0.6946 | 1.1187 | 1.2293 | 1.3399 | 0.7121 |
| RTF_stream | 5 | 0.6918 | 1.1170 | 1.2280 | 1.3389 | 0.7088 |
| 输出音频 (s) | 5 | 3.44 | 5.82 | 6.47 | 7.12 | 3.74 |
| 最大 InterChunkGap (ms) | 5 | 1010.8 | 1784.5 | 1800.6 | 1816.8 | 1203.7 |
| Stage0 TTFT (ms) | 5 | 138.5 | 148.6 | 150.8 | 153.1 | 139.1 |
| Stage0 TPOT (ms) | 5 | 49.9 | 51.6 | 51.9 | 52.1 | 50.3 |
| Stage1 Talker (ms) | 5 | 886.7 | 1582.3 | 1702.5 | 1822.7 | 938.9 |

| case | pause_ms | first_speak_ms | label | precommit_speak |
|---|---:|---:|---|---:|
| D03_001 | 500 | 3174.5 | SPEAK_AFTER_INPUT_END | 0 |
| D03_002 | 700 | 3187.3 | SPEAK_AFTER_PAUSE_BEFORE_END | 1 |
| D03_003 | 900 | 3219.8 | SPEAK_AFTER_PAUSE_BEFORE_END | 1 |
| D03_004 | 1200 | 2824.9 | SPEAK_DURING_PAUSE | 1 |
| D03_005 | 1500 | 3139.8 | SPEAK_AFTER_PAUSE_BEFORE_END | 1 |

## 7. D04/D05 插话与修改意图（各 5 Smoke）

- D04 使用 `turn_detection=server_vad`，第二段为真实 AISHELL 语音。
- D05 第二段为缓存 TTS “取消之后可以继续说话。”，明确标为 **synthetic_tts**。
- 该取消路径是 **VAD/服务端辅助**，不是单独证明“模型自主识别打断”。
- 详细事件见 `INTERRUPTION_REPORT.md`。
- 多轮：同一 session 3/3 轮成功，首音频 after commit 697/2269/2440 ms；未观察到旧 generation 残留。
- 并发：`max_sessions=1`，第二个同时会话未能打开（客户端观察到关闭/超时；配置 max_sessions=1）；未测试多会话并发能力。

| 场景 | N | 严格成功（取消+新回复） | 主要 outcome |
|---|---:|---:|---|
| D04 | 5 | 0 | {'CANCELLED_NO_RECOVERY': 4, 'NO_RESPONSE': 1} |
| D05 | 5 | 0 | {'CANCELLED_NO_RECOVERY': 4, 'NO_RESPONSE': 1} |

> D04/D05 的 RTF/TTFA 基于取消前不完整音频，不能当作完整回复性能。

## 8. D06 误触发（5 Smoke）

| N | 误触发数 | 误触发率 | 说明 |
|---:|---:|---:|---|
| 5 | 5 | 100% | 2 s/3 s/5 s 静音、3 s 噪声、背景语音各 1 |

**D06 已出现假触发**：静音输入也能让模型说话；不能把“有语音输出”当作对话成功。

## 9. 性能瓶颈

- Stage0 TTFT/TPOT 与 Stage1 Talker 时间见 `STAGE_LATENCY_REPORT.md`。
- Stage2 Code2Wav 解码时间在每请求事件中 **UNAVAILABLE**；无法把剩余延迟精确归因到 Code2Wav。
- 观察到 `InterChunkGap` 约 1–2 s，且 `RTF_gen` 可 >1；这是客户端到达口径，不是播放卡顿。
- 不能直接把延迟归因于 PCIe、GPU 调度或客户端网络；需要单变量实验。

## 10. 负 TTFA_turn

负值样本数：**42**。

```json
{
  "n": 42,
  "note": "Negative means first audio arrived before final commit. Check input activity/tail silence; do not call earlier better.",
  "cases": [
    {
      "case_id": "D02N_001",
      "scenario": "D02N_natural_qa",
      "ttfa_turn_ms": -3082.249,
      "input_duration_s": 6.165,
      "input_activity": {
        "status": "HEURISTIC_RMS",
        "duration_s": 6.165,
        "last_active_s": 5.08,
        "tail_silence_s": 1.065,
        "peak_rms": 4483.12,
        "threshold_rms": 358.65
      },
      "early_minus_tail_s": 2.017,
      "transcript": "歌浅该忘了朋友渺小拯救冻结味道。"
    },
    {
      "case_id": "D02N_002",
      "scenario": "D02N_natural_qa",
      "ttfa_turn_ms": -2776.72,
      "input_duration_s": 6.186,
      "input_activity": {
        "status": "HEURISTIC_RMS",
        "duration_s": 6.186,
        "last_active_s": 6.06,
        "tail_silence_s": 0.106,
        "peak_rms": 7602.51,
        "threshold_rms": 608.2
      },
      "early_minus_tail_s": 2.671,
      "transcript": "Hello, howcan I help you?"
    },
    {
      "case_id": "D02N_003",
      "scenario": "D02N_natural_qa",
      "ttfa_turn_ms": -1624.999,
      "input_duration_s": 4.757,
      "input_activity": {
        "status": "HEURISTIC_RMS",
        "duration_s": 4.757,
        "last_active_s": 3.72,
        "tail_silence_s": 1.017,
        "peak_rms": 6253.79,
        "threshold_rms": 500.3
      },
      "early_minus_tail_s": 0.608,
      "transcript": "歌浅该忘了朋友渺小拯救冻结味道。"
    },
    {
      "case_id": "D02N_004",
      "scenario": "D02N_natural_qa",
      "ttfa_turn_ms": -2020.272,
      "input_duration_s": 5.184,
      "input_activity": {
        "status": "HEURISTIC_RMS",
        "duration_s": 5.184,
        "last_active_s": 4.1,
        "tail_silence_s": 1.064,
        "peak_rms": 9550.85,
        "threshold_rms": 764.07
      },
      "early_minus_tail_s": 0.956,
      "transcript": "哥浅，该忘了朋友苗小拯救冻结味道。"
    },
    {
      "case_id": "D02N_005",
      "scenario": "D02N_natural_qa",
      "ttfa_turn_ms": -4426.023,
      "input_duration_s": 7.338,
      "input_activity": {
        "status": "HEURISTIC_RMS",
        "duration_s": 7.338,
        "last_active_s": 6.58,
        "tail_silence_s": 0.738,
        "peak_rms": 9106.47,
        "threshold_rms": 728.52
      },
      "early_minus_tail_s": 3.688,
      "transcript": "Hello, howis the populationofKerman?"
    },
    {
      "case_id": "D02N_006",
      "scenario": "D02N_natural_qa",
      "ttfa_turn_ms": -2712.725,
      "input_duration_s": 5.711,
      "input_activity": {
        "status": "HEURISTIC_RMS",
        "duration_s": 5.711,
        "last_active_s": 5.24,
        "tail_silence_s": 0.451,
        "peak_rms": 6401.92,
        "threshold_rms": 512.15
      },
      "early_minus_tail_s": 2.262,
      "transcript": "割浅该忘了朋友苗小拯救冻结味道。"
    },
    {
      "case_id": "D02N_007",
      "scenario": "D02N_natural_qa",
      "ttfa_turn_ms": -4153.419,
      "input_duration_s": 7.168,
      "input_activity": {
        "status": "HEURISTIC_RMS",
        "duration_s": 7.168,
        "last_active_s": 6.54,
        "tail_silence_s": 0.608,
        "peak_rms": 7417.41,
        "threshold_rms": 593.39
      },
      "early_minus_tail_s": 3.545,
      "transcript": "搁浅该忘了朋友渺小拯救冻结味道"
    },
    {
      "case_id": "D02N_008",
      "scenario": "D02N_natural_qa",
      "ttfa_turn_ms": -3255.246,
      "input_duration_s": 6.336,
      "input_activity": {
        "status": "HEURISTIC_RMS",
        "duration_s": 6.336,
        "last_active_s": 5.34,
        "tail_silence_s": 0.976,
        "peak_rms": 7754.83,
        "threshold_rms": 620.39
      },
      "early_minus_tail_s": 2.279,
      "transcript": "歌浅该忘了朋友苗小整救冻结味道。"
    },
    {
      "case_id": "D02N_009",
      "scenario": "D02N_natural_qa",
      "ttfa_turn_ms": -3235.792,
      "input_duration_s": 6.272,
      "input_activity": {
        "status": "HEURISTIC_RMS",
        "duration_s": 6.272,
        "last_active_s": 5.58,
        "tail_silence_s": 0.672,
        "peak_rms": 5357.85,
        "threshold_rms": 428.63
      },
      "early_minus_tail_s": 2.564,
      "transcript": "割浅该忘了朋友苗小整救冻结味道。"
    },
    {
      "case_id": "D02N_010",
      "scenario": "D02N_natural_qa",
      "ttfa_turn_ms": -3095.859,
      "input_duration_s": 6.144,
      "input_activity": {
        "status": "HEURISTIC_RMS",
        "duration_s": 6.144,
        "last_active_s": 5.34,
        "tail_silence_s": 0.784,
        "peak_rms": 8072.03,
        "threshold_rms": 645.76
      },
      "early_minus_tail_s": 2.312,
      "transcript": "歌浅该忘了朋友渺小拯救冻结味道。"
    },
    {
      "case_id": "D02_A012",
      "scenario": "D02_varied_real_speech",
      "ttfa_turn_ms": -201.126,
      "input_duration_s": 2.956,
      "input_activity": {
        "status": "HEURISTIC_RMS",
        "duration_s": 2.956,
        "last_active_s": 2.82,
        "tail_silence_s": 0.116,
        "peak_rms": 1587.26,
        "threshold_rms": 150.0
      },
      "early_minus_tail_s": 0.085,
      "transcript": "没错，"
    },
    {
      "case_id": "D02_A014",
      "scenario": "D02_varied_real_speech",
      "ttfa_turn_ms": -105.39,
      "input_duration_s": 3.312,
      "input_activity": {
        "status": "HEURISTIC_RMS",
        "duration_s": 3.312,
        "last_active_s": 2.8,
        "tail_silence_s": 0.492,
        "peak_rms": 1684.57,
        "threshold_rms": 150.0
      },
      "early_minus_tail_s": -0.387,
      "transcript": "嗯，是中国"
    },
    {
      "case_id": "D02_A015",
      "scenario": "D02_varied_real_speech",
      "ttfa_turn_ms": -272.123,
      "input_duration_s": 3.435,
      "input_activity": {
        "status": "HEURISTIC_RMS",
        "duration_s": 3.435,
        "last_active_s": 3.42,
        "tail_silence_s": 0.0,
        "peak_rms": 1641.24,
        "threshold_rms": 150.0
      },
      "early_minus_tail_s": 0.272,
      "transcript": "是的，但"
    },
    {
      "case_id": "D02_A016",
      "scenario": "D02_varied_real_speech",
   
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
