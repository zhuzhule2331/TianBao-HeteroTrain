# PLAYBACK_BUFFER_REPORT — EXP-DUPLEX-01

- **真实播放设备：UNAVAILABLE**。WSL2 `/dev/snd` 只有 `timer`，没有 PCM 设备；`aplay`/`pactl` 不存在。
- 本报告所有首播延迟/欠载均为 **SIMULATED**，不是实际扬声器播放。
- 输入数据：D01/D02/D03 中返回音频的客户端 chunk 到达时间与 PCM 采样数。

## 1. 仿真方法

对每个响应：

1. 从 `response.audio.delta` 解码 PCM，按 24 kHz mono 计算 chunk 时长。
2. 以客户端到达时间为时间轴，初始缓冲 B ∈ {0,100,200,400,800} ms。
3. 缓冲达到 B 后开始播放；播放以 1× 消耗；下一次到达前缓冲不足则计 underrun。
4. 结果只描述“到达时间 + 采样数”的虚拟缓冲，不含端侧解码、声卡、AEC、jitter buffer。

## 2. 结果

| 初始缓冲 (ms) | N | 首播延迟 P95 (ms) | underrun 总时长 P50 (ms) | underrun 次数 P50 | 状态 |
|---:|---:|---:|---:|---:|---|
| 0 | 65 | 0.0 | 663.0 | 2.00 | **SIMULATED** |
| 100 | 65 | 0.0 | 663.0 | 2.00 | **SIMULATED** |
| 200 | 65 | 875.7 | 657.9 | 2.00 | **SIMULATED** |
| 400 | 65 | 989.5 | 657.0 | 2.00 | **SIMULATED** |
| 800 | 65 | 1008.0 | 657.0 | 2.00 | **SIMULATED** |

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
