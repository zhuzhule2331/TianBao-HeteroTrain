# DUPLEX_METRIC_DEFINITIONS — EXP-DUPLEX-01

- **实验**：EXP-DUPLEX-01 Native Duplex Performance and Interaction Reliability
- **模型**：MiniCPM-o 4.5 BASE
- **后端**：vLLM-Omni 0.28.0+cu129
- **端点**：`ws://127.0.0.1:18030/v1/realtime?duplex=1`
- **指标契约版本**：`duplex-metrics-v1` + 本文件补充
- **日期**：2026-12-11

## 1. 时钟与时间轴

| 时钟 | 来源 | 用途 | 限制 |
|---|---|---|---|
| 客户端单调时钟 | `time.monotonic()`，事件字段 `_client_received_at_s` | TTFA、RTF_stream、InterChunkGap、打断/恢复的客户端侧 | 不含服务端发送时刻；只代表客户端收到 |
| 服务端事件序 | `server_event_seq` | 事件先后顺序、确定是否发生 cancel/listen | 没有独立的服务端发送时间戳 |
| 引擎 stage metrics | 事件 `metadata.vllm_omni.stage_metrics` | Stage0 TTFT/TPOT、Stage1 生成耗时 | duration 口径，不能直接和客户端 wall clock 对齐 |
| 音频设备时钟 | 无可用 PCM 设备 | TTAP、实际播放停止 | **UNAVAILABLE**；WSL2 `/dev/snd` 只有 timer，无 PCM |

所有 `*_ms` 都是基于客户端单调时钟的相对时间。若字段是 `None`，表示未观测，不是 0。

- `request_start`：开始向 WebSocket 发送第一个用户音频 segment 的客户端时刻。
- `final_commit`：发送最后一个 `input_audio_buffer.commit` 的客户端时刻。
- `segment_start/end_offsets_ms`：每个输入 segment 相对 `request_start` 的起点/终点。
- 对 D04/D05，第二段输入的开始时刻是 `segment_start_offsets_ms[1]`，这是打断起点；不得把它当成“模型识别打断”的时刻。

## 2. 指标定义

| 指标 | 定义 | 数据来源 | 状态 |
|---|---|---|---|
| `TTFA_request` | `request_start` → 第一个非空可解码 `response.audio.delta` 到达客户端 | 客户端事件 | **MEASURED** |
| `TTFA_turn` | `final_commit` → 第一个音频到达；可为负，负值表示用户输入结束前已开始响应 | 客户端事件 | **MEASURED** |
| `TTAP` | `request_start` → 第一段音频在真实输出设备开始播放 | 设备播放时间戳 | **UNAVAILABLE**（无 PCM 设备） |
| `RTF_gen` | `response.created` → `response.done` 的客户端墙钟 / 解码音频秒数 | 客户端事件 + PCM 采样数 | **MEASURED**（客户端口径） |
| `RTF_stream` | 首段音频到达 → 末段音频到达的墙钟 / 解码音频秒数 | 客户端事件 + PCM 采样数 | **MEASURED**（客户端口径） |
| `Peak Memory` | GPU0/GPU1 采样中的最大 `memory.used` | `nvidia-smi` 250–500 ms 采样 | **MEASURED** |
| `InterChunkGap` | 同一 response 相邻 `response.audio.delta` 到达时间差 | 客户端事件 | **MEASURED** |
| `PlaybackGap` | 真实播放中非预期无音频间隔 | 设备时间戳 | **UNAVAILABLE** |
| `Playback Underrun` | 真实播放缓冲降到 0 的次数/时长 | 设备时间戳 | **UNAVAILABLE**；仅虚拟缓冲 **SIMULATED** |
| `InterruptionDetect Latency` | 第二段用户语音开始 → 第一个服务端识别/响应事件 | 客户端事件序 | **PROXY_ONLY**；无法区分模型自主识别与 VAD |
| `Cancel Latency` | 第二段开始 → 旧 response 的 `response.done(status=cancelled)` 或 `audio.cancelled` | 客户端事件序 | **SERVER_CONFIRMED_PROXY** |
| `Interruption Latency` | 第二段开始 → 旧音频实际停止播放 | 设备播放停止时间 | **UNAVAILABLE**；server cancel 不等于扬声器停止 |
| `RecoveryLatency` | 第二段输入结束或最终 commit → 新 response 的首音频 | 客户端事件 | **MEASURED only if new response exists** |
| `Listen/Speak overlap` | 服务端 `response.listen` / `response.speak` 状态区间重叠 | 客户端事件序 | **EVENT_LEVEL_PROXY**，不是声学重叠 |
| `False Trigger Rate` | D06 中无请求却出现 `response.speak`/`response.audio.delta` 的会话比例 | 客户端事件 | **MEASURED**（本数据） |
| `Interruption Success Rate` | D04/D05 中旧 response 被取消且新 response 生成的比例 | 客户端事件 + 终态 | **MEASURED**（严格定义） |
| 会话成功率 | 配置成功、协议事件完整、无 client error 的会话比例 | 客户端/服务端事件 | **MEASURED** |
| `Stage0 TTFT` | Stage0 首次输出时间 | 引擎 stage metrics `vllm_ttft_ms` | **MEASURED** |
| `Stage0 TPOT` | Stage0 每输出 token 时间 | 引擎 stage metrics `vllm_tpot_ms` | **MEASURED** |
| `Stage1 Talker 生成耗时` | Talker stage `stage_gen_time_ms` | 引擎 stage metrics | **MEASURED** |
| `Stage2 Code2Wav 解码耗时` | Code2Wav stage 时间 | 每请求事件中没有 stage2 metrics | **UNAVAILABLE** |
| `GPU0/1 显存、利用率、温度、功耗` | 采样峰值/最大 | `nvidia-smi` | **MEASURED**（采样间隔内峰值） |

## 3. 事件语义

- `response.listen`：模型选择听；**不是**“没有收到请求”的同义词。
- `response.speak`：模型选择说；不保证音频已到达客户端。
- `response.audio.delta`：客户端收到可解码音频块；不是设备已播放。
- `response.done`：服务端 response 终态；可能是 `completed` 或 `cancelled`。
- `audio.cancelled` / `input.cancelled`：服务端取消/输入取消；不是设备停止。
- `playback.acknowledged`：客户端 ack 被接受；不是实际播放完成。
- `input_audio_buffer.speech_started/stopped`：输入侧 VAD 事件；不能直接当作模型打断识别。

## 4. 不可观测与禁止推断

1. 没有真实播放设备时，禁止把 `response.audio.delta` 到达间隔称为播放卡顿。
2. 没有设备停止时间时，禁止把 `response.done(cancelled)` 称为“旧语音已停止播放”。
3. 没有 Stage2 metrics 时，Stage2 解码时间写 `UNAVAILABLE`，不得用总时长反推。
4. 客户端 `RTF_gen` 是“客户端首末事件/音频秒数”的口径，不等于 Stage0+Stage1 的纯计算时间。
5. 负 `TTFA_turn` 不截断为 0；它是早期响应，需结合输入语音活动区间判断是否合理。
6. 不能把不同 Prompt、不同重复次数混在一个分母里；D01 是同一输入重复，D02 是不同输入。

## 5. 统计口径

- 每个指标报告 `n / mean / std / min / P50 / P90 / P95 / P99 / max`。
- 成功率用 Wilson 95% 区间。
- 失败、超时、无响应、假触发、取消成功但无恢复，分别单列，不合并成“综合 PASS”。
- `UNAVAILABLE`、`NOT_OBSERVED`、`SIMULATED` 三种状态必须保留，不得填 0 或猜测。
