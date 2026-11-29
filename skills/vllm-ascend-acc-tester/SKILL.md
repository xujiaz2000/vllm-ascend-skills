---
name: vllm-ascend-acc-tester
description: 使用 AISBench 为 vLLM Ascend 在线模型做数据集精度评测。调用者可指定启动脚本或已有端点、数据集、验收要求和输出目录。先给出可修正的参数与计划，确认后执行，交付官方评分、样本覆盖及宿主机日志路径。
---

# vLLM Ascend 精度测试

## 先列出测试参数和计划

只读检查调用者给出的脚本、端点和数据集配置。列一张简表，为每个参数给出拟用值，标明哪些来自调用者、哪些来自配置、哪些是建议。写明以下四项。

| 项目 | 需要核对的内容 |
| --- | --- |
| 被测服务 | 主机、启动脚本及参数或现有端点、模型别名与版本、量化和上下文长度。若验收某项并行特性，列出要验证的实际启动参数。 |
| 评测口径 | AISBench Ubuntu 镜像版本与架构、数据集和子集、官方配置名、模板及 few-shot 设置、样本数、每题采样次数、指标和单位。按调用者原意保留阈值及比较符号；对照组仅在约定时纳入。 |
| 生成参数 | 输出 token 上限、温度、top_p、seed、推理模式、请求并发及超时。优先采用调用者指定的值和模型或数据集推荐设置。推理模型需为思考和最终答案共同预留输出空间。 |
| 执行与交付 | 给出服务启动或复用方式、评测配置改动、拟运行的 AISBench 命令、宿主机输出根目录，以及如何判断全量完成。抽样时注明样本数、选择方式和适用的结论。 |

计划发出后等待调用者确认或给出可执行的修正指令，再启动服务、准备环境和发起评测。收到明确修正就按修正值执行；关键信息仍有歧义时只询问该项。

## 执行已确认的测试

1. **验证服务。** 执行指定脚本或复用约定端点。从评测容器可达的地址核对 `/health`、`/v1/models`，用一条短请求确认对话接口返回预期模型的最终内容。特性验收还需从启动日志或生效配置核实目标并行度。将连通性请求与计分题分开。
2. **准备官方镜像与数据。** 按评测宿主机架构从 Releases 选择 Ubuntu **Base Image**，可复用相同镜像、拉取对应 tag，或下载发布页给出的归档再 `docker load -i`。记录实际镜像 ID 和 AISBench 版本。在独立评测容器中将输出目录映射到指定宿主机路径。通过 HTTP 测在线服务时，评测容器通常只需 CPU。在容器内按官方数据集指南下载、解压或校验已挂载的数据，让配置中的路径能读到正确 split，核对版本、文件和样本数。[镜像部署说明](https://github.com/AISBench/benchmark/blob/master/docker/OVERVIEW.zh.md) · [镜像 Releases](https://github.com/AISBench/benchmark/releases) · [数据集准备指南](https://github.com/AISBench/benchmark/blob/master/docs/source_zh_cn/get_started/datasets.md)
3. **配置并运行。** 对 OpenAI 兼容的对话服务，在评测容器实际加载的 `ais_bench/benchmark/configs/models/vllm_api/vllm_api_general_chat.py` 填写模型别名、服务地址、并发、输出上限及采样参数。按本版配置选 `host_ip`/`host_port` 或 `url`；仅在确有需要时提供容器可读的 tokenizer。保留官方数据集模板、后处理和评分器。用镜像内 `ais_bench --help` 核对参数，运行 `ais_bench --models … --datasets … --mode all --work-dir …`。将实际命令、有效配置（凭据脱敏）、控制台日志和原生输出保存在本轮独立目录，使用 `tee` 时保留 CLI 退出状态。监测至推理、评分和汇总结束。[AISBench 官方 README](https://github.com/AISBench/benchmark) · [对话模型配置](https://github.com/AISBench/benchmark/blob/master/ais_bench/benchmark/configs/models/vllm_api/vllm_api_general_chat.py)
4. **核对覆盖并报告。** 对照数据集配置的题号和采样次数，核对成功预测、失败或重复项和官方评分分母。若中断，先保存故障日志和原预测，在同一配置下用本版支持的断点复用补齐缺项，再对完整预测执行官方评分。有效的错误作答和达到长度上限的作答都留在分母中。对带思考的模型，遇到空最终答案或截断时，区分服务的最终内容与思考字段。写明官方计分情况；若证据足以复核，可补充只按最终答案计算的分数。

最终简报给出被测配置、数据集与 split、**官方指标和分数**、有效覆盖数、是否达到约定阈值，以及宿主机上实际存在的 **AISBench 日志绝对路径** 和评分汇总路径。样本不全时标明已完成数与缺项，避免给出全集达标结论。

运行 GPQA-Diamond 时参考[数据准备、CLI 示例与断点核验](references/gpqa-diamond.md)。对于 v3.1 的单次作答、连续整数题号 JSONL，可用 [check_predictions.py](scripts/check_predictions.py) 检查覆盖。
