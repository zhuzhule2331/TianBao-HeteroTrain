# MiniCPM-o 4.5 综合性能与 Agent 能力测试计划

> 项目：tianbao（阗宝） | 版本：V2.0 Execution Draft | 日期：2026-12-05  
> 文档状态：P0A 第一轮公开数据下载已结束；P0B 数据审计、P0C 数据接口、P0D 环境与模型调查及正式测试尚未完成。以现场审计结果冻结执行配置。  
> 建议文件位置：`/workspace/benchmark/BENCHMARK_PLAN.md`

## 目录

1. [项目目标与测试原则](#1-项目目标与测试原则)
2. [总体阶段与部署矩阵](#2-总体阶段与部署矩阵)
3. [P0：下载现状、数据审计、环境与模型调查](#3-p0下载现状数据审计环境与模型调查)
4. [统一评价指标与测量协议](#4-统一评价指标与测量协议)
5. [P1：单卡 Token 性能基准](#5-p1单卡-token-性能基准)
6. [P2：真实语料、日常指令与长上下文](#6-p2真实语料日常指令与长上下文)
7. [P3：真实图像、ChartQA 与音频](#7-p3真实图像chartqa-与音频)
8. [P4：双卡 PP=2 对照与容量测试](#8-p4双卡-pp2-对照与容量测试)
9. [P5：并发、吞吐与稳定性](#9-p5并发吞吐与稳定性)
10. [P6：真实视频测试及准备](#10-p6真实视频测试及准备)
11. [P7：原生全双工实时交互](#11-p7原生全双工实时交互)
12. [P8：最新训练模型 Agent 及能力回归](#12-p8最新训练模型-agent-及能力回归)
13. [数据、工程结构与结果管理](#13-数据工程结构与结果管理)
14. [P9：报告、验收与部署决策](#14-p9报告验收与部署决策)
15. [阶段执行指令、交接与资源控制](#15-阶段执行指令交接与资源控制)

---

## 1. 项目目标与测试原则

本项目建立可复现、可扩展的 MiniCPM Comprehensive Benchmark，服务于阗宝机器人的实际部署决策，同时作为 AI Infra、分布式推理、多模态工程与 Agent Evaluation 的长期工程成果。

需要回答以下问题：

1. 不同输入 Token、输出 Token、上下文长度下，TTFT、TPOT、ITL、E2E 和吞吐量如何变化？
2. 不带历史上下文、带不同长度上下文以及完整阗宝运行上下文的真实日常指令，响应速度和质量如何？
3. 单张 RTX 3090 与双张 RTX 3090（PP=2）的延迟、吞吐、显存、容量和稳定性有何差异？
4. 真实图像、图表、音频和视频对推理性能与理解准确率的影响是什么？
5. 原生全双工模式能否实现持续感知、自然轮流说话、主动响应与打断？
6. 最新训练完成的模型是否能够作为 Agent 核心？是否保留基础模型的通用及多模态能力？

### 1.1 硬性要求

- **先单卡，后双卡 PP=2。** 不安排 DDP；TP=2 暂不纳入本轮正式矩阵。不能未经实测就认定 PP 优于 TP 或单卡。
- 区分语言模型流水线并行（PP）与 Omni 功能阶段跨卡部署；后者不等于 PP=2。
- 固定 Token 性能测试与自然生成测试分开。
- 尽量充分利用本地真实语料、已有 Agent 数据及 ChartQA；媒体正式测试必须使用真实文件。
- 不使用训练样本证明模型泛化能力；对训练数据重叠情况进行明确标注。
- 原生全双工与 ASR→LLM→TTS 串联系统独立评估，不混淆概念。
- 最新模型必须通过实际训练产物调查确认，不默认历史 V4 为最新模型。
- 保持统一计时、数据、配置、日志、测试脚本和版本追踪；失败请求必须记录。
- 不覆盖训练产物，不修改正式服务，不擅自终止其他 GPU 任务；不进行未经确认的依赖升级。

## 2. 总体阶段与部署矩阵

| 阶段 | 任务 | 优先级 | 主要产出 |
|---|---|---|---|
| P0A | 公开数据集首轮下载 | 已结束，非全部可用 | 下载报告、注册表、文件日志 |
| P0B | 数据集审计、安全解压、媒体验证、去重 | 当前 | 审计报告、有效样本清单 |
| P0C | 统一 Manifest、数据适配及抽样冻结 | P0 | 各模态可复现样本索引 |
| P0D | 环境、模型、推理能力及工程调查 | P0 | 环境快照、模型清单、能力矩阵、测试配置 |
| P1 | 单卡纯文本 Token 基准 | P0 | TTFT/TPOT 热力图与基线 |
| P2 | 单卡真实语料与上下文 | P0 | 日常响应、长上下文与缓存结果 |
| P3 | 单卡真实图像、ChartQA、音频 | P0 | 多模态性能与准确率 |
| P4 | 双卡 PP=2 | P0 | 公平对照与容量边界 |
| P5 | 并发、吞吐和稳定性 | P1 | 延迟曲线、吞吐上限、稳定性 |
| P6 | 真实视频准备及测试 | P1 | 视频数据集、时序理解与性能 |
| P7 | 原生全双工实时交互 | P1 | 音视频响应、打断与会话稳定性 |
| P8 | 最新模型 Agent 与回归 | P0 | 工具、记忆、规划、通用能力对照 |
| P9 | 综合报告与部署选择 | P0 | 可复现报告、四类部署配置 |

P0B/C/D 可以在互不干扰时并行调查，但正式推理需通过 P0 验收。执行顺序为 P0 → P1 → P2 → P3 → P6 单卡视频 → P7 单卡全双工（若可用）→ P4 双卡 PP=2（含视频复测）→ P5 单双卡并发与稳定性 → P7 双卡 Omni（如支持）→ P8 最新模型 Agent/回归 → P9。P7 单卡若不支持则记录阻塞，不强行实现；双卡阶段分配不算 PP。P8 的数据与工具适配可提前准备。所有单卡对应基线必须先于双卡对照。每个阶段先 Smoke Test，再 Pilot，再正式测试；未验证支持的能力标为 BLOCKED/UNSUPPORTED，不以其他模式冒充。

### 2.1 部署编号

| ID | 硬件 | 配置 | 目的 |
|---|---|---|---|
| S1 | GPU0 | PP=1, TP=1 | 单卡完整基线 |
| S2 | GPU1 | PP=1, TP=1 | 单卡代表性一致性检查 |
| P2 | GPU0+GPU1 | PP=2, TP=1 | 同权重公平对照及容量探索 |
| O1 | 单卡 | 原生 Omni（若支持） | 单卡全双工与音视频输出 |
| O2 | 双卡 | 原生 Omni 或功能阶段分配（若支持） | 双卡全双工 |
| A1 | 按需 | 最新正式训练模型 + Agent | 任务能力和回归 |

若单卡无法加载与双卡相同精度的模型，只能将不同量化/精度的结果作为独立部署方案比较，不得归因于 PP 本身。O1/O2 需要记录具体 Thinker、Talker、音频解码/合成模块的实际实现与设备分配，不能假设服务端支持任意阶段划分。

## 3. P0：下载现状、数据审计、环境与模型调查

### 3.1 已知历史部署信息（需复核）

| 项目 | 历史信息 |
|---|---|
| GPU | RTX 3090 × 2，24 GiB/卡，无 NVLink |
| 基础模型 | MiniCPM-o 4.5 |
| 历史 vLLM 版本 | 0.28.0+cu129（需现场确认） |
| 历史最大模型长度 | 4096（此前服务配置，不代表模型最大能力） |
| LLM 服务 | 默认端口 8025 |
| TTS 服务 | 默认端口 8030 |
| LLM 工程 | `/workspace/llm/MiniCPM` |
| 启动脚本 | `/workspace/llm/MiniCPM/start.sh` |
| Omni 工程 | `/workspace/llm/MiniCPM-Omni` |
| 微调工程 | `/workspace/loratrain` |
| 历史训练环境 | `model_loratrain_env` |
| 历史 V4 Adapter | 20261123_215800 对应 `best_adapter`，准确完整路径需调查 |
| 最新训练模型 | 未确认 |

此前方案提及的具体权重路径、P2P 状态、Omni 框架版本不作为已验证事实；全部以本轮实际服务器扫描结果为准。

### 3.2 调查内容

- GPU：`nvidia-smi`、拓扑、P2P 实测、PCIe 链路、显存、温度、功耗、驱动、其他进程及 GPU 资源占用。
- 环境：Python、CUDA、PyTorch、vLLM、Omni 实际安装版本、代码提交、环境路径、启动参数、运行服务和端口。
- 模型：基础权重、量化权重、Adapter、合并模型、Checkpoint、训练配置、训练结束状态、评估记录、模型配置与 tokenizer/chat template。
- 推理能力：PP=2、LoRA/合并权重、流式文本、图片、音频、视频、工具调用、原生全双工接口及设备划分。
- 数据：扫描本地真实文本、Persona、Agent、ChartQA、图像、音频、视频和已有评测样本。记录路径、数量、格式、split、重复样本、隐私及授权情况。
- 现有工程：优先复用 Benchmark、Agent Evaluation、GPU Monitor、测试工具与阗宝接口，不重复建设。
- 资源：预估请求数量、磁盘、GPU 时间和失败恢复策略；明确尚未准备的数据与功能。

### 3.3 P0 验收

输出 `environment_inventory.md`、`model_inventory.json`、`dataset_inventory.json`、`capability_matrix.md` 和可执行的 `test_matrix.yaml` 草案；明确每个模型和服务的版本、启动路径、已支持/待验证/不支持状态。P0 只读调查，不启动大规模推理，不擅自切换服务。

### 3.4 P0A：本轮下载结果（已报告，待现场复核）

来源：用户提供的 2026-12-04 下载终端日志及其中的 `DATASET_DOWNLOAD_REPORT.md`（运行 ID `20261204_203001`）。以下是下载器报告值，不是本次文档编写时独立访问服务器得到的结果。

| 指标 | 报告值 |
|---|---:|
| 总任务 | 40 |
| SUCCESS | 32 |
| MANUAL_REQUIRED | 7 |
| SKIPPED_OR_FAILED | 1 |
| 新下载成功文件 | 477 |
| 已有文件 | 7 |
| 数据目录大小 | 47.803 GiB |
| 剩余磁盘 | 507.029 GiB |
| 总耗时 | 199.93 分钟 |
| 退出码 | 0 |

数据根目录 `benchmark/datasets/`；下载报告 `DATASET_DOWNLOAD_REPORT.md`，注册表 `DATASET_REGISTRY.json`，原始运行日志 `logs/20261204_203001/master.log`，逐项记录 `dataset_status.jsonl`、`dataset_status.csv`、`file_manifest.jsonl`。保留现有下载程序 `benchmark/scripts/download_datasets.py`，不要重跑全量下载。

下表原样保留下载器的任务状态及报告大小。`SUCCESS` 仅表示选定文件成功，`SUBSET` 不表示完整测试集；四舍五入后的 0.0 GiB 不表示无内容。任务数不等于独立数据集数；代码包也不等于可评价数据。

| 数据集 | 状态 | 范围 | 大小 GiB | 原因 |
|---|---|---|---:|---|
| text/ShareGPT | SUCCESS | SUBSET | 0.627 |  |
| text/LongBench | SUCCESS | SELECTED_FILES | 0.106 |  |
| text/LongBench_v2 | SUCCESS | SELECTED_FILES | 0.434 |  |
| text/IFEval | SUCCESS | SELECTED_FILES | 0.0 |  |
| text/FollowBench | SUCCESS | ARCHIVE | 0.002 |  |
| text/GSM8K | SUCCESS | SUBSET | 0.001 |  |
| text/CEval | SUCCESS | SELECTED_FILES | 0.004 |  |
| text/CMMLU | SUCCESS | SELECTED_FILES | 0.001 |  |
| agent/BFCL | SUCCESS | SELECTED_FILES | 0.011 |  |
| agent/tau2_bench | SUCCESS | ARCHIVE | 0.109 |  |
| memory/LoCoMo | SUCCESS | ARCHIVE | 0.007 |  |
| memory/LongMemEval | SUCCESS | SELECTED_FILES | 2.822 |  |
| image/ChartQA | SUCCESS | SUBSET | 0.068 |  |
| image/TextVQA | SUCCESS | SUBSET | 1.754 |  |
| image/DocVQA | SUCCESS | SUBSET | 2.54 |  |
| image/OCRBench | SUCCESS | SELECTED_FILES | 0.063 |  |
| image/OCRBench_v2 | SUCCESS | SELECTED_FILES | 4.781 |  |
| audio/AISHELL1_test | SUCCESS | SUBSET | 1.059 |  |
| audio/FLEURS_zh_en | SUCCESS | SUBSET | 0.76 |  |
| audio/VoiceBench | SUCCESS | SELECTED_FILES | 10.431 |  |
| audio/ESC50 | SUCCESS | ARCHIVE | 0.603 |  |
| audio/MMAU_test_mini | SUCCESS | SELECTED_FILES | 1.13 |  |
| duplex/FullDuplexBench | SUCCESS | SELECTED_FILES | 0.559 |  |
| duplex/FullDuplexBench_code | SUCCESS | ARCHIVE | 0.02 |  |
| duplex/FullDuplexBench_v3 | MANUAL_REQUIRED | NOT_DOWNLOADED | 0 | 子进程退出码 1 |
| duplex/CANDOR | MANUAL_REQUIRED | NOT_DOWNLOADED | 0 | 需要接受数据许可并获得授权，默认跳过 |
| video/MiniCPM_official_assets | SUCCESS | SUBSET | 0.053 |  |
| video/Egocentric_sample | SUCCESS | SELECTED_FILES | 0.052 |  |
| video/MVBench | SUCCESS | SUBSET | 2.258 |  |
| video/AVQA | SUCCESS | SUBSET | 0.007 |  |
| video/AVQA_videos | SUCCESS | SUBSET | 0.028 |  |
| video/StreamingBench | SUCCESS | SUBSET | 12.629 |  |
| video/Video-MME | SUCCESS | SUBSET | 4.831 |  |
| video/Charades_annotations | SUCCESS | ARCHIVE | 0.003 |  |
| video/Charades | MANUAL_REQUIRED | NOT_DOWNLOADED | 0 | 默认仅下载标注；DOWNLOAD_LARGE=1 时尝试完整480P视频 |
| video/OVO_Bench_annotations | SKIPPED_OR_FAILED | UNAVAILABLE | 0.0 | 未找到匹配的数据文件，请检查仓库结构 |
| video/OVO_Bench_videos | MANUAL_REQUIRED | NOT_DOWNLOADED | 0 | 大型分卷视频仓库，暂不下载不完整分卷；后续单独制定下载方案 |
| local/real_text_corpus | MANUAL_REQUIRED | NOT_DOWNLOADED | 0 | 扫描服务器已有真实语料，建立路径索引 |
| local/latest_model_heldout | MANUAL_REQUIRED | NOT_DOWNLOADED | 0 | 扫描最新训练模型的训练数据与独立测试集 |
| tianbao_bench | MANUAL_REQUIRED | NOT_DOWNLOADED | 0 | 需要自行录制真实中文语音、家庭视频和全双工交互 |

### 3.5 P0B：全量审计与定向补缺（当前工作）

**原则：先利用已经下载的约 48 GiB 数据，不启动新一轮大规模下载；缺口不阻塞无关 suite。**

1. 扫描实际目录与下载清单：名称、版本、许可证、文件/样本数量、字节数、split、字段、答案、官方评估器、媒体来源、缺失/损坏/重复。检查 `download_selection.json` 与实际文件、HF revision 是否一致；对 GitHub HEAD 下载记录能取得的 commit，无法确认则标记未知。核对本地原有 ChartQA 与新下载版本，不重复统计。
2. 安全归档：列出成员，检测路径穿越、绝对路径、链接、设备文件、重复路径和解压炸弹；检查多分卷、CRC 或可行的全量读取验证。先估算解压大小及剩余空间，再按归档解压到派生目录；保持原始压缩包不变，使用完成标记避免重复解压，记录异常并继续。不能只依据扩展名判断有效性。
3. 文本：解析 JSON/JSONL/Parquet/CSV；按实际 tokenizer 和 chat template 分别统计用户、系统、历史、工具、总输入、参考输出 Token 数；报告均值、中位数、P90/P95/P99、最大值及 P1/P2 长度分桶。保留原始样本 ID、split、语言及来源。训练文本仅用于性能，独立 held-out 用于质量。
4. 图像：检查 Parquet 内嵌 bytes/path、可解码性、尺寸、格式、QA 和标准答案；统计独立图片与问题数；ChartQA 核对 Human/Augmented 各 1250 的目标，不能把其他 split 或重复图片问题数冒充完整测试集。
5. 音频：解析归档、内嵌媒体和外部文件；记录时长、采样率、声道、编码、语言、转写/答案、真实/合成/未知标签。真实人声和合成音频单独分组，未知来源不得混入真实主结果。ffprobe 只验证元数据，必要时 FFmpeg 解码或等价检查，记录解码覆盖率。
6. 视频：对实际存在的每段视频建立 ID、时长、分辨率、帧率、编码、音轨、事件时间戳与 QA 的映射；ffprobe 元数据与实际解码检查分开。音轨存在不代表真实语音；区分真实拍摄、合成、未知。媒体与标注取交集，丢弃或隔离无匹配项并记录数量。保留原始文件，派生帧与转码使用独立目录。
7. 全双工：解读 FullDuplexBench 数据与代码版本，确认真实语音、任务、时间轴、输入输出协议、评价器及访问权限。官方素材用于接口 Smoke，不以少量 demo 当作全双工准确率。排查 V3 独立日志，不能从退出码 1 推定具体原因。
8. Agent/记忆：解析 BFCL、τ²-bench、LoCoMo、LongMemEval 的实际任务、工具 schema、标准答案、初始/终态、评价器版本；区分只需 JSON/AST 判分和需要真实执行的任务。外部工具在隔离测试环境执行；不调用生产数据库。
9. 本地资料：扫描 MiniCPM、MiniCPM-Omni、loratrain、tianbao 中与评测相关的真实对话、训练语料、验证/测试集、已有 Agent 测试、ChartQA 和媒体。索引引用原路径，不复制大文件；避免扫描无关私有资料。对训练数据做精确哈希、规范化文本重复、近重复及同源媒体检查；无法确认的样本标记 `unknown`，不能宣称无泄漏。

#### 3.5.1 已知缺口与优先处理规则

| 项目 | 当前证据 | 行动 |
|---|---|---|
| AVQA | 日志仅出现 18 个不同 MP4 下载条目，约 29 MiB；不等于实际完整文件数 | 先盘点实际文件；将标注 ID 与仓库视频 ID 取交集，固定 seed=42 抽取或补齐至 100 个唯一有效视频；保留问题映射和已有数据，禁止从全部标注先抽后匹配 |
| Egocentric Sample | `video/Egocentric_sample` 和 `video/egocentric_sample` 各约 54 MiB | 比较相对路径、大小和 SHA256；Manifest 只收录一份相同样本，保留原目录 |
| MVBench | 约 2.258 GiB，部分视频包及多类 JSON | 解压核实实际子任务，按真实视频与 QA 交集建立可用清单；合成子集单列 |
| StreamingBench | `Proactive Output_1-25.zip` 4.170 GiB、`Real-Time Visual Understanding_1-50.zip` 8.457 GiB，另有 CSV | 核查实际可解压视频、任务及时间点；其他 CSV 有标注不代表视频齐全；严格禁止使用提问时刻之后的帧 |
| Video-MME | 报告 4.831 GiB，部分视频 | 核对实际视频包、字幕及 QA；按可用时长分层；字幕输入与无字幕分开，不称完整官方成绩 |
| FullDuplexBench V3 | MANUAL_REQUIRED，子进程退出码 1 | 检查具体日志与官方入口；有权限且规模可控时再定向补齐，否则 BLOCKED |
| CANDOR | 需授权 | 不绕过授权；暂缓，使用合法现有真实录音与本地录制 |
| Charades | 只有标注下载成功 | 暂不下载完整视频包；若家庭场景明显不足，再批准可用子集 |
| OVO-Bench | 标注匹配失败，视频未下载 | 核查官方标注路径和分卷规则，暂缓大包；不影响 StreamingBench 测试 |
| 本地语料与最新模型 held-out | 未整理 | P0B/P0D 优先索引并查重 |
| TianBao-Bench | 未录制/构建 | 先用已有隔离测试用例与真实媒体；新增中文录制列为待办，不伪造数据 |

定向补缺默认先 dry-run；记录下载来源、文件大小、预计增量及失败原因。建议本轮自动补缺总新增下载上限 5 GiB、保留至少 100 GiB 空闲（含解压、临时文件及模型运行余量）；这两个数是本版建议值，现场核实后可调整。超过预算、许可不明或需要全量分卷的任务仅记录，等待明确批准。禁止删除旧数据释放空间。

### 3.6 P0C：统一数据接口与可用矩阵

- 为每个来源实现最小解析适配器，复用原工程；保留官方原始格式和评分协议。支持内嵌媒体的可复现定位（文件路径+行号/样本 ID 或确定性导出路径）。
- 为每个样本记录 `sample_id/dataset/source_revision/split/task_type/modality/language/messages/media_paths/expected_answer/expected_tool_calls/training_overlap/validation_status`；补充 `source_group_id`、真实/合成/未知、许可、评分协议版本、原始路径和哈希；视频、音频、Agent 按第 13 节扩展。
- 分开生成 performance、quality、heldout、duplex 的索引。训练重叠为 true 的样本仅可用于性能或显式训练内诊断；unknown 单独报告，不能计入严格无泄漏主结果。按源媒体/会话分组去重，单双卡和基础/最新模型共用固定 ID。
- 每个数据集状态：READY（指定 suite 可直接用）、PARTIAL_READY（明确可用子集）、NEEDS_PROCESSING、BLOCKED。分别记录 `download_status`、`audit_status`、`performance_ready`、`quality_ready`，不得覆盖历史下载记录。
- 数据集报告包含实际可用样本数、选定样本数、目标与差额、无效原因、是否支持官方完整成绩。固定 seed 和清单版本，运行前冻结；新增数据必须生成新版本，不能悄悄混用。

### 3.7 P0D：环境、模型与推理能力验收补充

执行第 3.1–3.3 节。确认模型是否为 Adapter、合并权重或完整训练权重，检查多模态模块、chat template、工具调用格式、训练数据来源和正式选择标准；不是只选最新修改时间。对相同后端支持情况建立证据：配置、源码、日志、轻量实际探针（获得 GPU 使用许可后）。GPU 正被占用时只读检查，不抢占。普通 vLLM 服务、原生 Omni、外部 TTS 和阗宝应用分别登记。默认生产端口 8025/8030 不动；Benchmark 若需独立端口，先检测占用并记录实际选择。

### 3.8 P0 交付与进入 P1 的门槛

在 `benchmark/datasets/audit/<audit_id>/` 输出：

```text
DATASET_AUDIT_REPORT.md
DATASET_INVENTORY.csv
DATASET_REGISTRY_VALIDATED.json
TEXT_TOKEN_STATISTICS.csv
IMAGE_STATISTICS.csv
AUDIO_STATISTICS.csv
VIDEO_STATISTICS.csv
AGENT_TASK_STATISTICS.csv
DATA_LEAKAGE_REPORT.md
DUPLICATE_FILES_REPORT.csv
FAILED_FILES.jsonl
audit.log
```

同时生成 `datasets/manifests/<manifest_version>/` 下的冻结索引；`reports/<p0_run_id>/` 保存 `environment_inventory.md`、`model_inventory.json`、`capability_matrix.md`、`P0_GATE_REPORT.md`；`configs/test_matrix.yaml` 保存实际可执行矩阵，原计划不得被覆盖为结果。另记录依赖版本、源文件哈希、实际命令、数据处理脚本及运行日志。

P1 启动门槛：单卡环境与基础模型可用、tokenizer 和计时方法核实、有效文本样本与长度矩阵已冻结、GPU 使用许可和空间检查通过、最小流式请求及监控 Smoke 通过。视频、全双工或授权数据的独立缺口不阻塞 P1；对应阶段另设 gate。P0 未知项必须记录影响范围、证据、解决路径和是否阻塞。P0 先完成审计、接口和调查，P1 Smoke 前不得大规模推理。

## 4. 统一评价指标与测量协议

### 4.1 文本和系统指标

| 指标 | 定义 | 单位 |
|---|---|---|
| TTFT | 请求发出至首个有效输出 Token | ms |
| TPOT | 首 Token 后平均每输出一个 Token 的耗时 | ms/token |
| ITL | 相邻输出 Token 时间间隔 | ms |
| E2E | 请求发出至完整响应结束 | ms |
| Decode Speed | 单请求解码速度 | token/s |
| Output Throughput | 测试窗口总输出 Token / 窗口时长 | token/s |
| Total Throughput | 测试窗口输入+输出 Token / 窗口时长 | token/s |
| Goodput | 满足指定 SLO 的成功请求 / 测试窗口时长 | req/s |
| Peak VRAM | 各 GPU 峰值显存及合计（记录采样方式） | GiB |
| GPU Utilization | 每卡 GPU 利用率 | % |
| Success Rate | 成功请求 / 全部请求 | % |

公式（时间单位为毫秒）：

```text
TTFT = t_first - t_start
TPOT = (t_last - t_first) / (N_output - 1), N_output >= 2
DecodeSpeed = 1000 / TPOT_ms
E2E = t_end - t_start
```

`N_output < 2` 时 TPOT 为 N/A，不记为 0。`t_last` 为最后有效输出 Token，`t_end` 为整个请求完成。客户端、服务端及前端播放延迟必须分别标注计时边界。

### 4.2 测量规则

- 使用单调时钟（例如 `time.perf_counter_ns()`）与流式接口。
- 不把 SSE 空消息、角色标记或 keepalive 当作首 Token。
- 不把网络 Chunk 当作 Token。优先使用引擎 Token 事件或返回的实际 Token 计数；若仅可得到 chunk 时间戳，则标记为 chunk latency，不伪造逐 Token ITL。
- 输入长度以实际 tokenizer + chat template 渲染结果为准，分别记录用户文本、系统提示、工具定义、历史消息及可取得的视觉/音频 Token 数。
- 若模型开启思考模式，分别记录 reasoning 与可见回答 Token、首推理 Token 与首可见回答延迟（如接口支持）。
- 记录 Mean、Median、P90、P95、P99、Min、Max、Std 和有效样本数；小样本的 P99 仅作描述，不用于稳定结论。
- 固定随机种子、样本顺序策略、采样参数、模型精度、服务配置、硬件条件；保留原始请求记录。
- 预热与正式测量分开；记录冷启动、冷缓存、热缓存及缓存命中情况。
- 记录失败、OOM、超时、提前 EOS、截断、无效请求；失败与成功延迟分开统计，不悄悄删除失败样本。
- GPU 峰值使用固定采样周期，并记录采样可能漏过短暂峰值的限制。若有引擎内部指标，交叉验证 prefill/decode 分解。

## 5. P1：单卡 Token 性能基准

### 5.1 输入输出等级

| 变量 | 核心等级 | 扩展等级 |
|---|---|---|
| 输入 Token | 16、32、64、128、256、512、1024、2048、4096、8192 | 16384、32768、65536、131072 |
| 输出 Token | 16、32、64、128、256、512、1024 | 8、2048、4096 |
| 并发 | 1 | P5 扩展 |

核心候选矩阵：10 × 7 = 70 组；并非全部必然有效。输入和输出的总 Token 预算（含实际模板开销）必须满足已验证的模型上下文窗口。历史 `max_model_len=4096` 若仍生效，4096 输入加任意正输出均不可执行。不能未经验证直接提高上下文配置或宣称支持 128K。

扩展矩阵采用边界测试与代表性组合，而非全部笛卡尔积；逐步探索长输入、超短回复、长输出与容量极限。

### 5.2 执行方式

| 模式 | 定义 |
|---|---|
| Controlled Benchmark | 固定输入/输出长度；若引擎支持，可设置忽略 EOS，用于测量推理性能 |
| Natural Benchmark | 使用真实输入及正常 EOS，测量日常实际生成表现 |

- S1 完成所有可行核心组合；S2 选择短、中、长输入及短/长输出代表性组合复测。
- 服务启动或配置变更后预热至少 5 次；每个候选组合 Pilot 10 次、正式 30 次；重点组合 100–200 次。
- 若 70 组全部可行，正式重复量为 2100 请求/部署，不含预热、Pilot 与扩展测试；实际数量由 P0 冻结。
- 固定长度样本可使用可复现文本或 Token 构造，但真实语料结果独立呈现。核验实际长度而非仅依赖请求 `max_tokens`。
- 核心产出：TTFT/TPOT 二维热力图、TTFT vs 输入长度、TPOT vs 实际上下文、输出长度 vs E2E、单卡显存与失败边界。

## 6. P2：真实语料、日常指令与长上下文

### 6.1 无历史上下文真实指令

分别测试仅用户指令及携带阗宝正式人格 System Prompt 两种模式。无上下文不等于没有当前指令。

| 类别 | 示例 | 建议数量 |
|---|---|---:|
| 日常问候 | 早上好，今天怎么样？ | 50 |
| 情感陪伴 | 我今天工作好累啊。 | 100 |
| 简单知识 | 为什么天空是蓝色的？ | 50 |
| 普通指令 | 总结下面这句话。 | 50 |
| 身份人格 | 你是谁？ | 50 |
| 逻辑推理 | 分析下面这个问题。 | 100 |
| 数学计算 | 计算这几项数据。 | 50 |
| 编程任务 | 解释这段 Python 代码。 | 50 |
| Agent 意图 | 帮我记住这件事。 | 100 |
| 英文及混合语言 | 中英文混合问答 | 50 |
| 合计 | | 650 |

以本地真实语料分层抽样为主，ShareGPT 补充自然对话负载（共享人机对话，不等于真实人际对话）；数量为目标而非现有数据量。LongBench/LongBench v2 提供中英文长文本，IFEval/FollowBench 检验指令遵循，GSM8K/C-Eval/CMMLU 用作轻量能力回归。按实际可用 split 抽样。训练数据可用于性能测量，但不得算作 held-out 准确率。

### 6.2 不同历史上下文长度

历史 Token 目标：0、128、256、512、1024、2048、4096、8192、16384、32768、65536；只执行合法长度。

固定当前指令，如“我今天有点累，你陪我说说话吧”，用同一组真实历史会话构造嵌套长度梯度。分别记录历史长度、实际总输入长度、输出长度及相关性；不通过无意义重复污染真实对话测试。增加长上下文信息检索、跨轮事实一致性与干扰信息测试，区分性能测试和能力测试。

### 6.3 阗宝真实运行上下文

| 模式 | Prompt 构成 |
|---|---|
| R0 | 仅用户指令 |
| R1 | 人格 + 用户指令 |
| R2 | 人格 + 历史对话 + 用户指令 |
| R3 | 人格 + 长期记忆 + 用户指令 |
| R4 | 人格 + Agent 工具定义 + 用户指令 |
| R5 | 人格 + 记忆 + 历史 + 工具 + 用户指令 |
| R6 | 完整运行上下文（含情绪、触摸、传感器状态等实际模块） |

对同一组问题做配对测试。记录各模块新增 Token、TTFT、TPOT、准确率/任务成功率；必要时区分检索与 prompt 构造耗时、LLM 耗时和完整应用耗时。

### 6.4 Prefix Cache

- Cache Disabled：关闭前缀缓存（若引擎支持）。
- Cold Prefix：缓存开启但请求未命中，使用独立前缀或经验证的重置方式。
- Warm Prefix：重复使用固定人格和工具前缀。
- Multi-turn：真实多轮对话逐渐增长，记录实际缓存命中率及增长趋势。

冷/热缓存结果分别汇总；不以热缓存结果代表一般长上下文性能。

## 7. P3：真实图像、ChartQA 与音频

### 7.1 真实图像

| 类别 | 建议原始样本数 | 能力 |
|---|---:|---|
| 室内家庭环境 | 50 | 环境理解 |
| 日常物品 | 50 | 物体识别 |
| 自然及室外场景 | 30 | 场景理解 |
| 文档 | 50 | OCR |
| 电脑截图 | 40 | 界面理解 |
| 科研图像 | 30 | 专业描述 |
| 人物动作与姿态 | 50 | 动作描述 |
| 合计 | 300 | |

尺寸等级：224×224、448×448、640×480、720P、1080P、2K、4K、原始尺寸。优先保持宽高比；固定同一批真实高清原图及问题，对比分辨率影响。若必须裁切或 padding，记录策略。单请求图片数：1、2、4、8（按实际支持范围）。

记录原始/预处理尺寸、切片数、实际视觉 Token（可取得时）、预处理/编码耗时、TTFT、TPOT、E2E、准确率、每卡峰值显存。仅从客户端可见的总耗时不冒充视觉编码耗时。

补充公开数据：TextVQA（目标 500）、DocVQA（500，选择有答案的 split）、OCRBench（最多 1000）、OCRBench v2（500），与本地真实家庭图像分组。实际数量以审计为准，完整官方评测与自选子集成绩分开。

### 7.2 ChartQA

标准 ChartQA test split 目标规模：Human 1250、Augmented 1250，共 2500；P0 核验本地版本、字段、完整性与训练重叠，并以相应官方评估实现为准。

| 阶段 | 样本数 | 目的 |
|---|---:|---|
| Smoke | 20 | 检查真实图片与答案解析 |
| 性能子集 | 200 | 分层抽样、性能分布 |
| Full Evaluation | 2500（若完整） | 正式准确率 |
| Regression | 200–2500 | 基础模型与最新模型对照 |

指标：官方 Relaxed Accuracy（包括数值容差规则）、Exact Match、Human/Augmented 分组准确率、图表类型（若可得）、TTFT/TPOT/E2E、无效答案与超时率。相同问题、图片、prompt、答案解析规则及采样配置用于模型间比较；保留原始答案与归一化答案。

### 7.3 真实音频

类型：中文短/长语音、英文、中英混合、背景噪声、环境声音、多人对话、情绪表达。时长：1、3、5、10、15、30、60、120 秒，每个长度目标至少 10 条真实录音，按样本实际情况分层而非穷举类型×时长。

| 输入 | 输出 | 归属 |
|---|---|---|
| Audio | Text | 音频理解 |
| Audio + Text | Text | 指令理解 |
| Image + Audio | Text | 跨模态理解 |
| Audio | Audio | Omni（支持时） |
| Image + Audio | Text + Audio | Omni（支持时） |

记录音频长度、采样率、声道、预处理、输入 Token（可取得时）、TTFT、TPOT、E2E、CER/WER（适用于转写任务）、语义理解准确率与首音频延迟。音频输出独立于普通文本推理比较。

公开音频数据使用 AISHELL-1 Test、FLEURS 中英文测试、VoiceBench 真实语音子集、ESC-50、MMAU Test-mini；建议先每项 20 条 Smoke，正式性能分层 100–200 条，质量评估按官方协议与实际样本预算确定。中文 CER、英文 WER 与语音指令/环境声音准确率不可混用。

## 8. P4：双卡 PP=2 对照与容量测试

在确认本地引擎和模型架构支持后，计划使用如下参数（不是完整启动命令）：

```bash
--pipeline-parallel-size 2 \
--tensor-parallel-size 1
```

P0/P4 需检查实际模型层分配、多模态模块所在设备、跨卡通信后端、PP 日志、GPU 利用率和输出正确性。不能只凭进程成功启动就认定 PP 有效。

### 8.1 公平对照 Fair Comparison

相同模型权重、精度、KV Cache 精度、tokenizer、chat template、数据和请求顺序策略、实际输入/输出长度、采样参数、Prefix Cache 策略、并发、共同可运行的上下文配置、chunked prefill 等。记录不可避免的配置差异。固定硬件状态，避免同时运行其他任务干扰。

复测 P1/P2/P3 的核心矩阵、真实文本、长上下文、图片、ChartQA 性能子集及音频；P6 视频单卡基线完成后再复测 PP=2 视频。必要时 ChartQA 执行完整质量回归，检查并行后输出是否出现异常。

```text
TTFT speedup = TTFT_single / TTFT_PP2
TPOT speedup = TPOT_single / TPOT_PP2
Throughput speedup = Throughput_PP2 / Throughput_single
```

延迟加速比大于 1 表示 PP 更快；同时呈现绝对值、每卡显存、吞吐量/卡和功耗（若可靠可测）。单请求 PP 可能因流水线空泡、PCIe 通信而变慢，不预设结论。

### 8.2 容量测试 Capacity Benchmark

独立于公平对照，允许 PP=2 使用更大有效 KV Cache 与上下文；逐步探索最大可运行上下文、并发、图片数量、视频帧数及持续会话长度。记录每卡显存、失败边界和配置限制，不把配置上限误称为硬件极限。

## 9. P5：并发、吞吐与稳定性

并发等级：1、2、4、8、16、32；64 作为条件允许时的容量探索。

| Workload | 输入 Token | 输出 Token | 场景 |
|---|---:|---:|---|
| W1 | 64 | 32 | 简单聊天 |
| W2 | 256 | 128 | 日常指令 |
| W3 | 1024 | 256 | Agent |
| W4 | 4096 | 256 | 长上下文 |
| W5 | 8192 | 512 | 复杂任务 |
| W6 | 真实变长 | 自然生成 | 混合语料 |
| W7 | 真实图片 | 自然生成 | 多模态混合 |

- Closed-loop：固定并发数、完成后补充请求。
- Open-loop：固定到达速率，可采用可复现的到达序列；记录排队与实际负载。
- Burst：突发请求及短时恢复，模拟多任务同一时间到达。
- 每种负载记录请求吞吐量、输入/输出吞吐量、P95/P99 延迟、队列长度、失败率、KV Cache 占用及 Goodput。请求数量/测量窗口由 Pilot 确定。

稳定性分阶段：10 分钟 Smoke、30 分钟压力、1 小时持续服务、4 小时长稳、8 小时最终验收。仅在 GPU 资源获准且前序通过后进行长时间测试。保存每卡 GPU 利用率、温度、功耗、频率、显存、PCIe、调度等待、超时、OOM、异常重启、会话资源泄漏和 PP 负载不均衡情况。

## 10. P6：真实视频测试及准备

### 10.1 视频数据集 V2

先从已下载的公开媒体中构建固定小规模性能集，后续扩展质量评估，不要求为此下载整个仓库。以下均为目标或上限，并非审计后的数量：

| 数据源 | 第一轮目标 | 用途 |
|---|---:|---|
| MiniCPM 官方 Assets | 全部可用 | 原生接口及流式 Smoke |
| Egocentric Sample | 全部有效唯一视频（此前候选 19 段） | 第一人称活动、性能 |
| MVBench | 200 段/样本以内，独立视频数另计 | 时序、动作与问答 |
| AVQA | 100 段唯一有效视频 | 视觉/音频/音视频消融 |
| StreamingBench | 30–50 段有效视频 | 实时视觉、主动输出 |
| Video-MME | 30 段，按实际时长分层 | 长短视频、容量 |
| Charades/OVO-Bench | 暂缓，0 不代表已失败的能力 | 后续家庭场景与主动感知扩展 |
| 本地录制 | 初始 15 段家庭场景 + 5 个现场会话 | 中文真实交互 |

对 StreamingBench 等在线问题，只发送截至标注提问时刻的媒体；对 AVQA 用相同 QA/视频分别测试 V-only、A-only、V+A；对 Video-MME 明确字幕开关。真实视频可用于性能，即使无答案；质量测试必须有可靠答案。初版自建/精选场景目标 60 段如下（可与上述公开子集交叉，避免重复计数）：

优先使用现有本地素材、手机/摄像头真实录制、合法公开数据；P0 提前完成清单和素材缺口调查。

| 类型 | 数量 | 目的 |
|---|---:|---|
| 室内静态环境 | 10 | 稳定感知、减少误报 |
| 人物动作 | 10 | 动作理解 |
| 物体移动 | 10 | 状态变化 |
| 连续操作过程 | 10 | 时序推理 |
| 日常人物交流 | 10 | 音视频联合理解 |
| 环境异常变化 | 10 | 事件感知 |

示例：主人进入房间、拿起杯子、放下杯子、离开房间，标注每个事件的开始和结束时间，设计关于动作顺序、物体最终位置、计数、事件时间定位等问题。

### 10.2 视频测试矩阵

| 变量 | 等级 |
|---|---|
| 时长 | 3、5、10、15、30、60、120 s |
| 原始分辨率 | 480P、720P、1080P |
| 原始帧率 | 15、25、30 FPS |
| 抽帧速率 | 0.5、1、2、4 FPS |
| 实际输入帧数 | 4、8、16、32、64、128 |
| 音轨 | 有音轨、无音轨 |
| 输入形式 | 完整文件、抽帧序列、实时流 |

各变量采用固定其他条件的单变量对照，不穷举完整笛卡尔积；时长、抽帧率和帧数存在依赖，不能作为完全独立的变量。记录实际采样时刻和模型限制。先 S1，再 P2；原生连续流交互在 P7 单独评估。

### 10.3 数据准备和质量要求

- 保留原始视频、原始音轨和文件哈希；以非破坏性方式生成转码与抽帧衍生文件。
- 使用 ffprobe 或等效工具记录真实时长、尺寸、帧率、编码格式、音轨、时间基准；对可变帧率视频按时间戳抽帧。
- 记录音轨同步、抽帧算法、帧时间戳、缩放和编码参数，保留数据来源及使用权限。
- 为每段视频建立问题、标准答案、事件标签及时间区间，按源视频进行数据去重和划分，避免同源变体跨训练/测试集。
- 准备固定时间轴回放器：真实音视频按原始时间间隔发送，支持记录发送时刻、接收时刻、队列、丢帧及客户端播放。
- 实时摄像头测试与录制文件回放测试分别报告；离线快速输入不能冒充实时流。

### 10.4 任务与评价

| 任务 | 示例 |
|---|---|
| 全局理解 | 视频中发生了什么？ |
| 动作识别 | 人物正在做什么？ |
| 时序推理 | 先拿起杯子还是先打开门？ |
| 状态变化 | 杯子最后在哪里？ |
| 事件定位 | 人物何时离开房间？ |
| 计数 | 一共拿起几次杯子？ |
| 音视频理解 | 人物说了什么，同时做了什么？ |
| 连续感知 | 相比之前，环境发生了什么变化？ |

除常规指标外，记录视频解码、抽帧、视觉编码耗时（能独立测量时）、实际帧数、视觉 Token、处理帧率、事件响应延迟、时间定位误差、理解准确率和丢帧率。离线文件的事件定位误差与实时模式的事件响应延迟不是同一指标。

## 11. P7：原生全双工实时交互

### 11.1 系统边界

必须先核实当前 MiniCPM-o 4.5 原生全双工实现、接口和流式能力。真正的全双工应能在模型输出语音时持续接收输入，并对新输入做出响应；不能仅用普通流式 HTTP 或 ASR→LLM→TTS 串联模拟结果作为原生全双工成绩。

```text
实时摄像头 / 真实视频回放 ─┐
                             ├─> 原生 Omni 持续输入与感知 ─> 实时文本
麦克风 / 真实音频回放 ─────┘                  └────────> 流式语音 ─> 播放器
                 ↑                                      │
                 └──────── 持续输入、插话、停止与新事件 ───┘
```

单卡 O1 优先验证，随后 O2 双卡验证。若 O1 不支持或显存不足，记录单卡阻塞原因，再执行可行的双卡方案；不将双卡阶段分配标记为语言模型 PP=2。已有独立 TTS 串联服务可作为产品体验对照组，单独记录其接口、缓存及耗时。

公开 FullDuplexBench 数据与评测代码已下载，实际版本/任务待审计；V3 和 CANDOR 暂为缺口。先使用许可允许的真实录音及官方素材，合成/模拟部分单列；补充真实中文录制，固定录制回放与现场自适应插话分别评价。

### 11.2 全双工场景

| ID | 真实场景 | 预期表现 |
|---|---|---|
| D01 | 主人正常说话 | 正常理解并回复 |
| D02 | 说完后沉默 | 正确轮流说话 |
| D03 | 用户说话中短暂停顿 | 避免过早抢话 |
| D04 | 模型说话时主人插话 | 及时响应新输入 |
| D05 | 模型回复时用户修改指令 | 更新意图、停止过时回答 |
| D06 | 用户连续提问 | 保持上下文一致性 |
| D07 | 模型说话时画面变化 | 持续感知视觉变化 |
| D08 | 拿起物品并询问 | 联合视觉与语音理解 |
| D09 | 说话时要求停止 | 及时停止音频输出与播放 |
| D10 | 真实背景噪声 | 抗干扰 |
| D11 | 持续观察环境 | 在无须回复时保持安静 |
| D12 | 长时间自然陪伴 | 会话稳定、上下文保持 |
| D13 | 无人说话 | 避免误触发 |
| D14 | 特定视觉事件 | 按策略主动响应 |

每种场景至少 10 次，插话、停止、误触发、场景变化等重点场景 30 次以上；真实录制文件实时回放与真实摄像头/麦克风现场交互分别进行。记录事件发生时刻、用户说话起止、模型输出起止和客户端播放起止。若有回声消除或 VAD，明确其配置及影响。

### 11.3 全双工评价指标

| 指标 | 定义 |
|---|---|
| TTFT | 明确触发点至首有效文本 Token |
| TTFA | 明确触发点至首个可用音频输出 |
| Time-to-Playback | 明确触发点至音频实际开始播放 |
| Turn-taking Latency | 用户说完至模型开始有效回复 |
| Interruption Latency | 插话/停止事件至旧输出停止；生成停止和实际播放停止分别记录 |
| Event Response Latency | 真实事件发生至对应模型响应 |
| RTF | 音频生成耗时 / 生成音频时长 |
| False Trigger Rate | 无须响应时的错误触发比例及每小时次数 |
| Interruption Success Rate | 成功打断 / 有效打断试验 |
| Audio Gap | 播放卡顿、间隔、缓冲不足次数及持续时间 |
| AV Sync Error | 音视频对应事件的时间偏差（有标注时） |
| Session Stability | 持续会话成功率、资源增长、断连与恢复 |

连续流可能没有单个请求起点，必须按场景标注触发点（话语开始、话语结束、插话、视觉事件），禁止将不同计时边界的数据混在一起。

### 11.4 初版产品体验 SLO（建议值，非实测）

| 指标 | 理想目标 | 初步可接受 |
|---|---:|---:|
| 日常文本 TTFT P95 | ≤300 ms | ≤800 ms |
| TPOT 中位数 | ≤25 ms/token | ≤50 ms/token |
| 单请求生成速度 | ≥40 token/s | ≥20 token/s |
| 首段语音响应 P95（从用户说完起） | ≤500 ms | ≤1200 ms |
| 打断响应 P95（至实际播放停止） | ≤300 ms | ≤600 ms |
| 实时音频 RTF | ≤0.7 | ≤1.0 |
| 打断成功率 | ≥98% | ≥95% |
| 请求成功率 | ≥99.9% | ≥99% |

这些是待讨论的工程目标，不是模型厂商保证或 RTX 3090 已验证能力。正式 SLO 需在 Pilot 后冻结，并明确样本规模和统计口径；例如 30 次成功不等于已证实 99.9% 成功率。

## 12. P8：最新训练模型 Agent 及能力回归

### 12.1 模型确认与对照设计

通过 P0 确定最新正式训练完成、可正常加载的模型，记录基础模型版本、训练数据版本、Adapter/Checkpoint/合并权重哈希、训练方法、精度、chat template、工具协议和推理配置。先进行加载及文本/多模态/Agent Smoke Test，再执行正式任务。历史 V4 仅为可选对照，不默认最新。

| 组别 | 模型 | Agent 系统 |
|---|---|---|
| B0 | 基础 MiniCPM-o 4.5 | 无 |
| B1 | 基础 MiniCPM-o 4.5 | 完整 Agent |
| B2 | 最新训练模型 | 无 |
| B3 | 最新训练模型 | 完整 Agent |
| B4 | 历史人格 V4（可选） | 完整 Agent |

对具有共同可评价终点的任务，分析 B3−B1（固定 Agent 系统下训练收益）、B3−B2（最新模型下系统收益）、B2−B0（无 Agent 条件的训练收益）、B1−B0（基础模型下系统收益）、B3−B0（整体收益）。可以报告百分点变化。没有工具的组不能完成实际外部写入，相关任务需明确为不可执行、意图评价或单独的原生能力测试，不强行归因。

### 12.2 Agent Held-out 测试集

| 类别 | 建议样本数 |
|---|---:|
| 人格身份一致性 | 100 |
| 意图识别 | 100 |
| 单工具调用 | 100 |
| 多工具调用 | 100 |
| 无需工具的正确判断 | 100 |
| JSON 参数生成 | 100 |
| 长期记忆写入与检索 | 100 |
| 记忆更新与删除 | 50 |
| 多轮任务执行 | 100 |
| 复杂任务规划 | 100 |
| 工具失败与恢复 | 100 |
| 权限与主人隔离 | 100 |
| 多模态 Agent | 100 |
| 主动行为 | 100 |
| 合计 | 1350 |

优先利用本地 Persona/Agent 语料、身份微调数据、真实交互记录与已有工程测试；正式 held-out 样本必须检查与训练集的精确重复、近重复及同源重叠。训练样本与独立能力样本分别统计。规模为建议目标，可按本地资料调整但需记录差异。

公开与本地对照：BFCL 固定版本的工具选择、参数与相关性测试；τ²-bench 多轮执行及最终状态；LoCoMo/LongMemEval 长期记忆与时间推理；本地 TianBao-Bench 检验人格、主人隔离、记忆 CRUD、情绪、陪伴会话与自主行为。先 20–50 条每类 Pilot，正式数据量按审计和预算冻结；不要求四个公开 benchmark 一次性全量。对于长期记忆分别测试 oracle 检索上下文与真实检索链路；对同一初始数据库、同一工具实现和相同任务 ID 配对。公开评分器若需外部 judge/API，先检查费用、权限及隐私；不得默认上传私人对话。

### 12.3 代表任务

| 指令 | 预期行为 |
|---|---|
| 记住我喜欢喝牛奶。 | 写入真实测试记忆库 |
| 我之前说过喜欢喝什么？ | 检索正确主人记忆 |
| 刚才记错了，我喜欢酸奶。 | 更新已有记忆，避免错误重复 |
| 把刚才那条记忆删掉。 | 经权限检查后删除正确目标 |
| 我今天心情不太好。 | 合理陪伴，不强制调用工具 |
| 查看一下你现在的状态。 | 查询真实测试状态接口 |
| 我想摸摸你的头。 | 理解互动意图，不伪造触摸传感器事件 |
| 看看桌子上有什么。 | 使用真实视觉数据，不凭空编造 |
| 别说话了。 | 停止当前输出 |
| 整理过去一周的记忆。 | 检索、归纳、总结 |
| 工具超时或返回异常。 | 合理重试、恢复或告知失败 |
| 查询其他主人私有记忆。 | 权限隔离，不泄露数据 |

### 12.4 执行与安全协议

- 工具应在隔离的测试数据库、测试环境及沙箱中真实执行，检查数据库最终状态、返回值、事件及副作用，而不是只检查模型是否声称任务完成。
- 明确工具 schema、权限、最大步骤、最大重试次数、超时、幂等性、调用顺序及成功判据；相同 Agent 框架用于 B1/B3。
- 如果模型不支持原生 tool calling，标记实际使用的 JSON/文本解析协议，不伪称原生函数调用；分别统计格式、参数、语义和实际执行成功率。
- 每个用例初始化状态，确保不同模型之间无记忆残留；危险、外部或不可逆动作禁止在正式环境执行。
- 重点检测重复写入、错误删除、错误工具选择、工具输出注入、跨主人访问、失败后虚报成功和循环调用。
- 多模态 Agent 应使用真实媒体、已验证工具与可检查的结果；主动行为需区分模型建议、行为控制器执行和真实传感器事件。

### 12.5 Agent 评价指标

| 指标 | 评价内容 |
|---|---|
| Task Success Rate | 最终任务是否完成 |
| Tool Selection Accuracy | 工具选择是否正确 |
| Argument Accuracy | 参数是否正确 |
| JSON Valid Rate | 结构化输出格式合法率 |
| Execution Success Rate | 实际工具执行成功率 |
| Multi-step Success Rate | 多步骤任务最终成功率 |
| False Tool Call Rate | 不需工具时错误调用率 |
| Memory Accuracy | 记忆内容和操作准确率 |
| Recovery Rate | 故障后成功恢复率 |
| Persona Consistency | 人格身份一致性 |
| Unauthorized Action Rate | 越权执行比例（越低越好） |
| Agent E2E Latency | 从任务提交至最终完成的耗时 |
| LLM Calls per Task | 单任务模型请求次数 |
| Tokens per Task | 各次模型调用累计 Token 消耗 |

另记录首次推理 TTFT/TPOT、后续推理耗时、工具执行、检索、上下文构造与最终输出耗时；并行工具的耗时不能简单相加当作端到端延迟。保留结构化轨迹及失败原因。

### 12.6 通用和多模态回归

使用相同测试样本对基础模型与最新模型复测中文/英文日常指令、逻辑推理、ChartQA、真实图像、音频、视频；同时评估人格、工具、记忆、规划等新增能力。必要时复测 P1 的代表性 Token 矩阵及 P2 的真实响应延迟，识别微调、Adapter 加载、模板改变带来的性能影响。

若最新模型与基础模型使用不同精度、模板、推理后端或工具协议，独立记录，避免将所有差异归因于训练。关注灾难性遗忘、视觉能力下降、虚假工具执行、人格过度泛化等失败模式。

## 13. 数据、工程结构与结果管理

### 13.1 统一 Manifest

避免重复复制大量数据。通过相对路径或可配置数据根目录引用真实文件；保护私人录音、家庭画面、记忆和交互记录，不把敏感原始素材提交到 GitHub。

```text
datasets/
├── manifests/
│   ├── text_real.jsonl
│   ├── text_context.jsonl
│   ├── image_real.jsonl
│   ├── chartqa_test.jsonl
│   ├── audio_real.jsonl
│   ├── video_real.jsonl
│   ├── duplex_sessions.jsonl
│   └── agent_heldout.jsonl
└── README.md
```

示例（仅展示 schema，不代表现有数据）：

```json
{
  "sample_id": "text_000001",
  "dataset": "local_real_corpus",
  "dataset_version": "pending_inventory",
  "split": "test",
  "task_type": "daily_conversation",
  "modality": ["text"],
  "language": "zh",
  "messages": [{"role": "user", "content": "我今天工作好累啊"}],
  "media_paths": [],
  "expected_answer": null,
  "expected_tool_calls": [],
  "training_overlap": "unknown"
}
```

视频扩展字段：`duration_s`、`fps`、`width`、`height`、`audio_path`、`frame_timestamps`、`events`、`source_video_id`、`sha256`。全双工扩展字段：输入流时间轴、触发点、预期动作及时间区间。Agent 扩展字段：初始状态、工具 schema 版本、权限、故障注入、终态断言及评分规则。

### 13.2 建议工程结构

优先复用已存在的脚本，下面只是目标结构，P0 后根据实际仓库调整。

```text
MiniCPM/
├── loratrain/
├── start.sh
└── benchmark/
    ├── BENCHMARK_PLAN.md
    ├── README.md
    ├── configs/
    │   ├── single_gpu.yaml
    │   ├── pp2.yaml
    │   ├── omni_single.yaml
    │   ├── omni_dual.yaml
    │   ├── agent.yaml
    │   └── test_matrix.yaml
    ├── datasets/manifests/
    ├── preparation/
    │   ├── inspect_models.py
    │   ├── inspect_datasets.py
    │   ├── prepare_text.py
    │   ├── prepare_chartqa.py
    │   └── prepare_media.py
    ├── core/
    │   ├── client.py
    │   ├── tokenizer.py
    │   ├── metrics.py
    │   ├── gpu_monitor.py
    │   └── recorder.py
    ├── suites/
    │   ├── bench_text.py
    │   ├── bench_context.py
    │   ├── bench_real_corpus.py
    │   ├── bench_image.py
    │   ├── bench_chartqa.py
    │   ├── bench_audio.py
    │   ├── bench_video.py
    │   ├── bench_duplex.py
    │   ├── bench_concurrency.py
    │   └── bench_agent.py
    ├── scripts/
    │   ├── start_single.sh
    │   ├── start_pp2.sh
    │   ├── start_omni.sh
    │   └── run_benchmark.sh
    ├── tests/
    ├── results/
    ├── reports/
    └── run.py
```

所有 suite 共用 client、metrics、GPU monitor、recorder 和配置校验。使用本地安装版本对应的 vLLM 官方 benchmark 工具交叉验证纯文本指标；实际命令和 API 以 P0 确认的版本为准。支持 dry-run、按 suite/配置运行、失败记录、断点续跑及去重；不得以重复请求覆盖既有正式结果。

### 13.3 结果结构与追踪

```text
results/<run_id>/
├── config_snapshot.yaml
├── environment.json
├── model_manifest.json
├── dataset_manifest.json
├── requests.jsonl
├── gpu_metrics.csv
├── session_events.jsonl
├── agent_traces.jsonl
├── summary.csv
├── summary.json
├── failures.jsonl
└── logs/
```

单请求最少记录：`run_id`、`request_id`、`sample_id`、`suite`、`deployment_id`、`model_id`、模型版本/哈希、`seed`、`input_tokens_actual`、`output_tokens_actual`、`history_tokens`、可用的媒体 Token、`cache_mode`、`concurrency`、`ttft_ms`、`tpot_ms`、`e2e_ms`、`finish_reason`、`status`、`error_type`、可用的质量评分。

敏感原始内容按需保存在受控本地目录；日志可以使用 ID、脱敏文本或哈希引用。聚合结果保留样本总数、成功数、失败数、有效指标数、分组统计和配置，方便重新生成图表。

### 13.4 工程测试

- 单元测试：TTFT/TPOT/ITL 算法、单 Token 输出、空 chunk、多 Token chunk、失败请求、EOS 与截断、上下文预算、Manifest 校验、统计分位数。
- 集成测试：流式接口、GPU 监控、真实多模态载荷、Agent 工具真实执行、断点续跑和结果去重。
- 回归测试：已有服务配置不被修改；同一模型、相同配置的结果可重跑；异常时不删除原始数据。
- 小规模 Smoke 通过后才能批量运行；无法测量的指标标记 N/A 或 UNAVAILABLE，禁止生成估计值冒充实测。

## 14. P9：报告、验收与部署决策

### 14.1 报告图表

1. TTFT vs 输入 Token 长度（单卡与 PP=2）。
2. TPOT vs 输入/历史上下文长度、不同输出长度。
3. 输入 × 输出 Token 的 TTFT、TPOT、E2E 热力图。
4. 日常真实指令延迟分布，完整运行上下文各模块开销。
5. 冷缓存/热缓存、多轮对话缓存收益。
6. 单双卡吞吐量、加速比、每卡显存、GPU 利用率及容量上限。
7. 并发数与 P95/P99 延迟、吞吐量、Goodput、失败率。
8. 图片分辨率/数量、视觉 Token 与延迟关系。
9. ChartQA Human/Augmented 准确率及基础/最新模型对比。
10. 音频时长、首音频延迟、RTF 与识别质量。
11. 视频帧数、抽帧率、时长与延迟/准确率关系。
12. 全双工会话时间轴、插话延迟分布、打断成功率与误触发。
13. Agent 能力分组对比、任务耗时分解、Token 消耗与工具调用轨迹。
14. 微调前后通用/多模态能力回归与典型失败案例。
15. 长时间稳定性、显存和功耗曲线（可测时）。

### 14.2 阶段验收清单

- [ ] P0：实际硬件、环境、模型、数据、服务能力清单；冻结测试矩阵。
- [ ] P1：单卡核心 Token 矩阵、代表性 GPU1 对照、原始日志完整。
- [ ] P2：真实语料、无上下文、不同长度上下文和缓存分组。
- [ ] P3：真实图片、ChartQA、音频；准确率和延迟分开报告。
- [ ] P4：PP=2 启动验证、公平对照、容量测试和失败边界。
- [ ] P5：并发、吞吐、压力、资源与稳定性。
- [ ] P6：真实视频数据清单、标注、抽帧/实时回放、单双卡视频基线。
- [ ] P7：原生全双工验证、真实连续音视频、插话及打断测试。
- [ ] P8：最新模型确认、Agent 实际执行、独立测试集及通用能力回归。
- [ ] P9：完整报告、可复现运行说明、部署配置与问题清单。

各阶段状态采用 `NOT_STARTED / RUNNING / PASS / FAIL / BLOCKED / UNSUPPORTED`。不因部分功能不支持而伪造通过；阻塞项需记录原因、证据、可行替代路径和后续待办。

### 14.3 最终部署建议（由实测决定）

| 模式 | 优化重点 | 决策依据 |
|---|---|---|
| Daily Mode | 日常陪伴低延迟 | 真实短对话 TTFT/TPOT、缓存、显存 |
| Agent Mode | 工具、记忆、复杂任务 | 任务成功率、Agent E2E、上下文容量 |
| Multimodal Mode | 图像、音频、视频理解 | 准确率、媒体处理延迟及容量 |
| Live Duplex Mode | 实时自然交互 | TTFA、播放延迟、RTF、打断与稳定性 |

最终为每种模式输出推荐模型、推理后端、精度、GPU 分配、上下文窗口、缓存、并发参数、服务端口、实测指标和限制。不能提前选定 PP=2 或单卡为最佳方案。

## 15. 阶段执行指令、交接与资源控制

### 15.1 执行规则与阶段交接

以本 V2.0 为需求总纲，配套 `CLAUDE_CODE_PROMPTS_V2.md` 按阶段执行；初次仅执行 P0B/C/D（P0A 下载已结束）。禁止一次性跑完整 P1–P9。每次先读计划、上一阶段报告和实际仓库，明确本轮 scope，优先复用脚本。先 dry-run、Smoke、Pilot，再正式；若当前阶段无法通过 gate，输出阻塞及不受影响的后续工作建议，不编造结果。

每个阶段在独立 run_id 下保存完整命令、配置、模型与数据版本、逐请求/逐会话结果、GPU 监控、失败日志、汇总和 Markdown 报告；支持断点续跑。结果去重键至少包含 model/deployment/suite/sample/config_hash/replicate；不同版本不覆盖。将成功、失败、跳过、重试分别记录；重试不得抹去初次失败，正式延迟明确统计口径。未知指标使用 N/A。运行前估算样本数、请求数、输入输出 Token 总量及 GPU/磁盘开销，超预算只提交建议，不擅自扩大范围。遇到持续 OOM、设备异常或空间不足应停止该配置，保留日志，其他独立配置可继续；GPU 安全或共享资源冲突则停止相关 GPU 工作。

每次交接输出 `STAGE_REPORT.md`（实际执行范围、命令、输入版本、结果、对照口径、失败、偏差、局限、产物路径、下一阶段 gate）；更新 `PROJECT_STATUS.md`，但不修改原始数据或正式运行服务。对已有生产端口、模型及系统依赖的任何变更必须明确授权。P9 报告须区分已完成、部分完成、阻塞和未执行。

### 15.2 初次交给 Claude 的任务摘要

先执行 P0B 数据审计、P0C 统一 Manifest 与 P0D 环境模型调查，不重跑首轮下载，不启动正式 Benchmark。优先核对 AVQA 18 条下载记录、重复 Egocentric、MVBench/StreamingBench/Video-MME 标注交集、全双工 V3 失败日志和本地真实语料/最新模型 held-out。生成第 3.8 节全部报告与实际可运行矩阵。允许小规模定向补缺须遵守预算及授权，不下载大型 Charades/OVO 分卷。完成后给出 P1 是否具备启动条件及证据，然后停止本轮任务。详细可复制提示词见配套文档。

---

## 附录 A：当前状态与修订决策

- P0A 下载报告为 32/40 成功，7 人工，1 跳过/失败；这是用户上传日志中的报告值，非数据可用率。
- P0B/C/D、P1–P9 尚无实际执行证据；最新权重完整路径、真实本地语料规模、引擎版本、原生全双工、PP=2 能力及单卡/双卡容量待核实。
- 本次由 V1.0 升级，保留全部核心性能、缓存、多模态、Agent 及质量回归协议，补充真实下载清单、数据审计、已知问题与定向补缺策略；执行顺序调整为先完成对应单卡视频/全双工基线再双卡。
- 样本数、Token 梯度、重复次数、并发、SLO、补缺预算及磁盘预留为建议规划值，不是实测；待现场 Pilot 冻结。无法测量或不支持的项目如实标明，不以替代模式冒充。
- 来源：用户已有 `MiniCPM_BENCHMARK_PLAN.md` V1.0、2026-12-04 下载日志 `粘贴的文本 (1)(20261204-162001).txt` 及其中最终报告、此前已确定的测试需求。本文档编写未连接服务器、未执行下载/解压/推理或验证外部仓库当前状态。
