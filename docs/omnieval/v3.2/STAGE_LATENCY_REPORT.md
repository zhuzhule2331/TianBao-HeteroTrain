# STAGE_LATENCY_REPORT — EXP-DUPLEX-01

- 模型：MiniCPM-o 4.5 BASE
- 引擎：vLLM-Omni 0.28.0+cu129
- 数据：D01/D02/D03 中返回音频的 65 个响应
- 口径：Stage0/Stage1 来自事件 `metadata.vllm_omni.stage_metrics`；客户端 TTFA 来自 `_client_received_at_s`。两者不是同一时钟，不能相加后宣称“纯计算时间”。

## 1. Stage 指标

### Pooled normal responses

| 指标 | N | P50 | P90 | P95 | max | mean |
|---|---:|---:|---:|---:|---:|
| TTFA_request (ms) | 65 | 3178.4 | 3431.8 | 3579.9 | 3689.8 | 3188.1 |
| TTFA_turn (ms) | 65 | 661.2 | 795.0 | 1148.1 | 1337.1 | 26.4 |
| RTF_gen | 65 | 0.8541 | 1.3452 | 1.4822 | 1.5847 | 0.9186 |
| RTF_stream | 65 | 0.8513 | 1.3443 | 1.4811 | 1.5831 | 0.9159 |
| 输出音频 (s) | 65 | 4.12 | 7.08 | 7.75 | 10.44 | 4.44 |
| 最大 InterChunkGap (ms) | 65 | 1754.9 | 1826.0 | 1860.8 | 2057.8 | 1575.8 |
| Stage0 TTFT (ms) | 65 | 132.4 | 145.7 | 152.3 | 157.5 | 133.9 |
| Stage0 TPOT (ms) | 65 | 50.8 | 52.9 | 53.4 | 57.2 | 51.0 |
| Stage1 Talker (ms) | 65 | 960.3 | 1980.6 | 2482.5 | 3043.1 | 1155.7 |

## 2. 可用性

- Stage0：可用（`vllm_ttft_ms`、`vllm_tpot_ms`、`num_tokens_out`）。
- Stage1 Talker：可用（`stage_gen_time_ms`）。
- Stage2 Code2Wav：**UNAVAILABLE**，每请求事件无 stage2 metrics。
- Stage0/1 的 `serving_time_to_first_output_ms` 是引擎内部时间基准，不能与客户端 `time.monotonic` 直接相减。

## 3. 观察与边界

- Stage0 TTFT P50 132.4 ms，Stage1 P50 960.3 ms，而客户端 TTFA_turn P50 661.2 ms。Stage1 的 `stage_gen_time_ms` 覆盖整段 Talker 生成，不是首音频单点；不能把 Stage1 时间直接加到 TTFA。
- `InterChunkGap` 与输出分块/调度有关，不能直接归因于 Stage2。
- 由于 Stage2 缺失，无法验证“Code2Wav 解码占多少”；不得猜数或把总时长反推成 Stage2。
- 需要下一轮单变量实验：固定输入、固定生成长度，分别记录 Stage1 首 token/末 token、Code2Wav 每 chunk 时间（若能在服务端 instrumentation 获得）。

## 4. GPU 资源

见 `GPU_TELEMETRY.csv` 与 `DUPLEX_METRIC_SUMMARY.json` 的 `peak_gpu`。采样为 500 ms 级 `nvidia-smi`，不是逐 CUDA kernel。
