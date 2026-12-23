# vllm-ascend-skills

面向昇腾 NPU 的 vLLM Ascend 工作流 skill 集合。

| Skill | 用途 |
| --- | --- |
| [vllm-ascend-model-deployer](skills/vllm-ascend-model-deployer/SKILL.md) | 根据模型对应的官方指南在远程服务器创建容器、对齐源码版本、按需适配并启动推理服务。执行前列出计划供核对，部署后用真实请求验收。 |
| [vllm-ascend-profiler](skills/vllm-ascend-profiler/SKILL.md) | 按确认的测试负载、触发时机和时长采集 NPU profiling，使用 TorchNPU 离线解析，逐个 rank 验证并给出时间线路径。 |
| [vllm-ascend-perf-tester](skills/vllm-ascend-perf-tester/SKILL.md) | 使用 AISBench 做基础稳态压测。纯 D 支持预热共享前缀或单机 D-only 模拟历史 KV，测 TPOT、输出吞吐和达标并发。纯 P 支持按 TTFT 上限和前缀命中率测完成 QPS。返回正式轮的宿主机日志路径。 |
| [vllm-ascend-acc-tester](skills/vllm-ascend-acc-tester/SKILL.md) | 按确认的数据集、生成参数和验收标准运行 AISBench 精度测试，核对样本覆盖，返回官方分数和宿主机日志路径。 |
| [vllm-ascend-opt-viz](skills/vllm-ascend-opt-viz/SKILL.md) | 把对话中的优化方案、PR 差异和已有实验整理成离线交互式 HTML。可从性能对照逐项查看执行路径、源码和 NPU Stream 轨迹。 |
| [vllm-ascend-model-atlas](skills/vllm-ascend-model-atlas/SKILL.md) | 生成交互式架构图谱，按系列和发布时间切换模型，查看张量、公式、权重与实现。支持离线单文件和可选 Atlas 学习助手。 |

## 调用示例

将需要的 skill 目录安装到 Codex 的 `~/.codex/skills/`（自定义 `CODEX_HOME` 时使用其下的 `skills/`）。以下请求使用示例地址和路径，调用时替换为实际值。

### 部署服务 · `vllm-ascend-model-deployer`

```text
$vllm-ascend-model-deployer 帮我在 192.0.2.10 服务器上拉起 DeepSeek-V4.1-Flash 模型服务，权重位于 /mnt/weights/DeepSeek-V4.1-Flash-1017-w4a8。
```

只给一台服务器时，如果对应教程支持单节点共置，skill 会提议该方式，并给出带逐项来源的配置核对表和执行计划。表中列出 SSH 连接信息、镜像和版本、路径、部署拓扑与并行策略，以及各节点实测的 NPU 占用卡数/总卡数和占用容器名。无法查询的项目标为“未核实”。回复“确认”即可执行，也可以直接修正，例如“改为 1P1D，P 节点用 192.0.2.10，D 节点用 192.0.2.11”。需要 TP8PP2 等额外适配时，也可以直接写在请求中。

### 采集时间线 · `vllm-ascend-profiler`

```text
$vllm-ascend-profiler 通过 /srv/model/start_service.sh 拉起模型服务，采集 1s 的 profiling。
```

采集计划默认建议使用 AISBench 的 AIME 2026 负载，在 8 道正式题完成后采样。确认计划或修正负载、触发条件和时长后，skill 执行采集并返回解析路径。

### 测试吞吐和延迟 · `vllm-ascend-perf-tester`

#### 基础性能测试

```text
$vllm-ascend-perf-tester 通过 /srv/model/start_service.sh 拉起模型服务，跑一下性能测试。
```

也可以复用现有服务并指定负载。

```text
$vllm-ascend-perf-tester 复用 http://192.0.2.10:8000 的模型服务，输入 8K、输出 128、并发 8，跑 GSM8K 稳态测试。
```

skill 先列出服务、参数和计划。未指定负载时，建议用工具自带的 GSM8K，输入 128K、输出 1、并发 32，共 128 条。确认或直接修正后执行，完成时给出本轮 `aisbench.log` 的宿主机绝对路径、全程成功数及稳态吞吐和延迟。

#### 纯 D 性能测试

```text
$vllm-ascend-perf-tester 通过 /srv/model/start_service.sh 拉起模型服务，跑一下纯D性能测试。
$vllm-ascend-perf-tester 通过 /srv/model/start_service.sh 拉起模型服务，跑一下卡 50ms TPOT 的纯D性能测试。
```

可以追加“输入 64K、输出 2K、总并发 24”以测试固定负载，也可以指定并发搜索范围。给出 TPOT 上限时，skill 会先列出并发范围和判定口径，确认后搜索达标点并独立复测，返回实测并发、稳态 TPOT（ms/token）、系统输出吞吐（tokens/s）和正式轮 `aisbench.log` 的宿主机绝对路径。[纯 D 测试指南](skills/vllm-ascend-perf-tester/references/pure-decode.md)

#### 用模拟历史 KV 测单机 D-only 性能

```text
$vllm-ascend-perf-tester 通过模拟历史KV的方式，用单机D-only测一下xxx模型的纯D性能
```

可以追加“输入 128K、输出 1024，C16、C24、C32 各测 3 轮，对比 Indexer DCP 开关”。skill 先列出拓扑、KV 容量、负载、计时窗口和日志目录。确认或修正后，先验证主 KV 及模型使用的分片缓存，再发起 AISBench 正式轮。结果按实际并发给出平均和 P90 TPOT、系统输出 tokens/s 及每轮 `aisbench.log` 的宿主机绝对路径，超容量档位单列。[单机 D-only 测试指南](skills/vllm-ascend-perf-tester/references/decode-bench.md)

#### 纯 P 性能测试

```text
$vllm-ascend-perf-tester 通过 /srv/model/start_service.sh 拉起模型服务，跑一下卡 10s TTFT 的纯P性能测试，要求前缀命中率 90%。
```

可以追加输入长度、并发上限、样本数或“按 P90 TTFT 判定”等要求。skill 先列出如何构造和核验命中率，以及不限速基线和限速轮的参数。确认或修正计划后，按实测基线推导发送速率，返回达标情况、实测命中率、同一窗口的 TTFT（s）和完成 QPS（req/s），以及正式轮 `aisbench.log` 的宿主机绝对路径。[纯 P 测试指南](skills/vllm-ascend-perf-tester/references/pure-prefill.md)

### 测试模型精度 · `vllm-ascend-acc-tester`

```text
$vllm-ascend-acc-tester 通过 /srv/model/start_service.sh 拉起模型服务，跑 GPQA-Diamond 全集精度测试，AISBench 输出保存至 /mnt/share/evals/gpqa，要求准确率严格大于 85%。
```

也可以给出现有服务地址，指定其他数据集、子集、采样参数或输出上限。skill 先列出参数、评测命令和计划，收到确认或修正后执行。完成时给出官方分数、样本覆盖、阈值判定和日志路径；若有截断或补测，会说明它们如何计入结果。

### 可视化解读性能优化 · `vllm-ascend-opt-viz`

```text
$vllm-ascend-opt-viz 将刚刚的性能优化方案和实验结果，整理成html的形式可视化
```

可以直接沿用当前对话，也可以给出一个或多个 PR、实验日志或 profiling 文件。报告按优化点组织改前和改后的流程、适用条件、性能对照与证据。提供设备记录时，可按 Stream 和算子检索并定位到时间线。只有方案时，报告会标明待验证的假设。生成的单个 HTML 文件可在本地浏览器中离线打开。

### 可视化模型结构 · `vllm-ascend-model-atlas`

```text
$vllm-ascend-model-atlas 将DeepSeek-V4.1-Flash模型结构可视化呈现
```

默认生成一个离线 HTML，首屏打开指定型号。内置 DeepSeek、Qwen、Kimi、GLM、MiMo、MiniMax、StepFun 七个系列共 14 款模型。点击左上角名称或按 `M` 选择系列，悬停或点选展开按发布时间排序的型号。单击节点查看张量、权重、公式与实现，双击展开模块。也可直接[浏览线上图谱](https://xujiaz2000.github.io/model-atlas/)。

使用 `$vllm-ascend-model-atlas 将 MiniMax M4 模型结构可视化呈现` 可查看 [MSA2 双分支](https://xujiaz2000.github.io/model-atlas/#model=minimax-m4&view=msa2)、[MFlashKV 时序](https://xujiaz2000.github.io/model-atlas/#model=minimax-m4&view=timeline)和[与 M3.1 Flash 的对照](https://xujiaz2000.github.io/model-atlas/#model=minimax-m4&view=compare)。

生成器只需 Python 3.9+ 标准库，无需模型服务或 NPU。可按[接入说明](skills/vllm-ascend-model-atlas/references/extend.md)追加新型号。需要建站时可导出独立静态目录，按需接入[可移除的 Atlas 学习助手](skills/vllm-ascend-model-atlas/references/assistant.md)。助手默认关闭，密钥只在自行配置的服务端保存。
