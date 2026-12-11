# INTERRUPTION_REPORT — EXP-DUPLEX-01

- 场景：D04 真实语音插话、D05 TTS 修改意图（各 5 Smoke）
- 重要：D04/D05 配置了 `server_vad`，取消可能由 VAD/服务端触发；本实验**没有**隔离“模型自主识别打断”。
- 没有真实播放设备，因此没有“旧音频实际停止播放”的时间；`InterruptionLatency` 不可观测。
- 没有客户端显式 cancel 事件；本实验记录的是服务端 `response.done(cancelled)`/`audio.cancelled` 代理。

## 1. 逐案结果

| case | kind | old status | old audio (s) | detect proxy (ms) | cancel proxy (ms) | new response | outcome |
|---|---|---|---:|---:|---:|---|---|
| D04_001 | barge_in | cancelled | 0.84 | 412.7 | 416.8 | no | CANCELLED_NO_RECOVERY |
| D04_002 | barge_in | None | N/A | 612.8 | N/A | no | NO_RESPONSE |
| D04_003 | barge_in | cancelled | 0.76 | 411.0 | 415.3 | no | CANCELLED_NO_RECOVERY |
| D04_004 | barge_in | cancelled | 0.84 | 614.0 | 618.0 | no | CANCELLED_NO_RECOVERY |
| D04_005 | barge_in | cancelled | 0.76 | 614.4 | 618.6 | no | CANCELLED_NO_RECOVERY |
| D05_001 | modify | cancelled | 0.76 | 412.4 | 417.1 | no | CANCELLED_NO_RECOVERY |
| D05_002 | modify | None | N/A | 412.0 | N/A | no | NO_RESPONSE |
| D05_003 | modify | cancelled | 0.76 | 412.1 | 416.8 | no | CANCELLED_NO_RECOVERY |
| D05_004 | modify | cancelled | 0.84 | 412.9 | 417.0 | no | CANCELLED_NO_RECOVERY |
| D05_005 | modify | cancelled | 0.76 | 411.2 | 415.3 | no | CANCELLED_NO_RECOVERY |

## 2. 汇总

| 场景 | N | 严格成功 | outcomes |
|---|---:|---:|---|
| D04 | 5 | 0 | {'CANCELLED_NO_RECOVERY': 4, 'NO_RESPONSE': 1} |
| D05 | 5 | 0 | {'CANCELLED_NO_RECOVERY': 4, 'NO_RESPONSE': 1} |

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
