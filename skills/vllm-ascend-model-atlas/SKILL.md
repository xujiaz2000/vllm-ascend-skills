---
name: vllm-ascend-model-atlas
description: 按模型名生成或扩展交互式模型架构图谱，支持离线单文件、按系列和发布时间切换型号、逐层核对注意力与 MoE 的张量、权重、公式和推理代码。也适用于维护 Model Atlas 静态站点或接入可移除的 Atlas 学习助手。性能对照、PR 差异和 NPU 时间线分析属于性能优化可视化任务。
---

# vLLM Ascend 模型架构图谱

```text
$vllm-ascend-model-atlas 将DeepSeek-V4.1-Flash模型结构可视化呈现
```

**默认生成可直接打开的中文 HTML，首屏展示指定型号，并给出产物链接。** 沿用图谱的总览、下钻、层级调度、I/O、权重索引、公式、代码、资料链接、搜索与数据流演示。无需连接 NPU、下载模型权重或调用推理服务。

## 按型号生成

将 `<skill>` 替换为本文件所在目录的绝对路径。使用 Python 3.9+ 标准库，在用户指定目录或工作区输出。目录和名称有空格时用引号包裹。

```sh
python "<skill>/scripts/render.py" --model DeepSeek-V4.1-Flash -o "DeepSeek-V4.1-Flash-Atlas.html"
```

- 用 `--list` 查看内置型号。支持大小写、空格、连接号及 `组织/模型名`。默认在同一页面保留所有型号。只有用户要求单型号时加 `--only`。同系列的两个型号可能共用脚本和元数据，单型号模式只注册所选图谱供浏览。
- 省略 `-o` 时文件名为 `<型号>-Atlas.html`。同名文件默认受保护，用户要求更新原产物时才用 `--force`。
- 只需展示内置版本时复用本地资料。若用户指定不同检查点、量化后缀、私有配置、最新实现或新型号，按[接入新模型](references/extend.md)核查资料、编写 JSON 并用 `--add` 加载。可重复传入多个 JSON。给出可复用的数据文件。

## 识别型号和资料边界

| 系列 | 内置型号 | 阅读提示 |
| --- | --- | --- |
| DeepSeek | DeepSeek-V4.1-Flash、DeepSeek-V4-Pro、DeepSeek-V4-Flash | V4.1 的 CED 执行路径与 CSA2 跨层复用可分别展开。V4 的两个型号独立读取各自的压缩配置。 |
| Qwen | Qwen4-35B-A3B、Qwen3.8-Flash-Next | 保留具体检查点名称。Flash-Next 为架构预览。仅提供系列名时先识别目标变体。 |
| Kimi | Kimi K3.1 Pro | 可从调度表对照 KDA、Gated DSA 和专家路径。 |
| GLM | GLM-5.4、GLM-5.3-Flash、GLM-5.3 | 5.4 的 78 个物理层展开为 106 步，缺少完整权重索引。5.3 与 5.3-Flash 有各自的配置和索引。 |
| MiMo | MiMo-V2.6-Flash、MiMo-V2.6-Pro | 分片映射采用首发 RL 版本，区分主干、多词预测与 DFlash 草稿网络。 |
| MiniMax | MiniMax M4、MiniMax-M3.1-Flash | M4 依据技术报告展示 MSA2、分模态路由和 MFlashKV，暂无公开权重索引。M3.1 Flash 可查主模型与 DSpark 权重。 |
| StepFun | Step 5 | 支持 `step5`。正式版沿用 Preview 架构，参数与权重取自公开 Preview。L0–91 为主干，L92–94 为 MTP。L3 可追踪分组稀疏选块。 |

按图谱内各模型的资料版本标注公开实现、参考后端、说明性伪代码和未披露参数。需要昇腾实现时核对目标 vLLM Ascend 版本的实际执行路径，避免把其他后端代码标成 NPU 实现。

### 逐层阅读与选块示例

- 每款内置模型在总览提供三个直达入口。用代表层按钮对照不同注意力、前馈或循环路径。GLM-5.4 用 `step` 区分同一物理层的两次执行。其余型号沿用 `layer`。
- Qwen 的微块索引、GLM-5.3-Flash 的四键池化和 MiniMax M4 的压缩索引使用可见长度 T。MiniMax-M3.1-Flash 与 Step 5 的选块使用从 0 开始的位置。输入后点击「计算」或按回车，检查整块、尾段和每组可见位置数。可用 `example` 保存数值。示例按预算计算可见位置，具体块号取决于模型打分。
- 维护内置图谱时，可在模型定义中使用 `highlights` 指定总览入口、`guide(view,i)` 指定代表层、`examples` 定义可调数值与计算过程。检查入口目标、数值上下界、首块和满预算边界。页面与离线模板应同步，保留各自的图标和文本转义逻辑。

### MiniMax M4 与 M3.1 Flash

运行 `$vllm-ascend-model-atlas 将 MiniMax M4 模型结构可视化呈现`。依据 [MiniMax 官方报告](https://github.com/MiniMax-AI/MiniMax-M4)图 3、图 11 和 §4.2。更新模型时重新核对权重发布状态，避免将其他型号的权重名或本地块数填入 M4。

- 打开 `#model=minimax-m4&view=compare` 并排阅读两代结构。M3.1 Flash 的 4 个组各选最多 16 块，每块 128 个位置。M4 的 128 个查询头共用最多 128 块，每块 16 个位置。每头预算均为 2,048 个位置。
- 在 `#model=minimax-m4&view=ahead&layer=2` 查看第一次前瞻。L0–1 用本层输入，L2 起读取前两层的注意力后残差。L4 起才切换到 MoE。文本按 token 选专家，视觉按连续片段由专家选择位置。
- 在 `#model=minimax-m4&view=kv` 调整历史缺块数，随后用 `view=timeline` 对照读取按时完成、迟到和全部命中。示例按每个 8 位主 KV 块 4 KiB 计算，时序图只表示依赖关系。M4 的实现片段是依据报告整理的伪代码。

- 在内置模型中复用时序图时，给 `graphKit().finish()` 的结果增加 `timeline: true`，使用 `phase` 节点。按时间顺序排列节点，用 `instant` 指定节点范围内的纵坐标。演示游标会同时点亮该高度上的所有阶段。场景切换沿用 `viewControls`，无需修改助手。

### DeepSeek-V4.1-Flash 的 CED 与 CSA2

- 打开 `#model=deepseek-v4.1-flash&view=ced`，用同一条 2,048 token 示例对照有界预填充、单步解码和全量预填充。保留 L19 四路残差及其混合系数到 L20 投影的路径。区分解码器全长 KV 写入与末尾 128 个位置的有界重放，并标明后者是部署时的近似优化。
- 打开 `#model=deepseek-v4.1-flash&view=csa2&layer=25`，追踪主 KV、索引键、候选掩码、Top-K 与当前层局部路径。层间来源由配置推导。对照 L20 首次选位、L24 池内重选和 L25 复用。
- 为其他型号新增执行视图时，在模型定义中声明可选的 `viewControls` 和 `viewDefaults`。每个视图按现有方式提供节点、数据与链接，供搜索、分享、演示和可选助手读取。

## 网站与可选助手

- 用户只想在线查看现有图谱时，可给出[线上图谱](https://xujiaz2000.github.io/model-atlas/)或在地址后加 `#model=<模型ID>` 直达内置型号。指定生成文件时仍交付本地产物。
- 要导出静态站点，将 `-o 文件名` 换为 `--site 输出目录`。该目录包含 `index.html` 和独立的 `plugins/atlas/`，插件默认关闭。启用后由轻量 Agent 按问题选择检索、计算、核验或直接回答。浏览器在已注册图谱上混合关键词与语义检索。新增公开模型沿用注册表，勿在插件中添加针对型号或提问方式的判断。「联网搜索」默认关闭，按需启用。要求接入、测试或停用助手时，按[Atlas 助手与站点](references/assistant.md)操作。离线单文件完全不加载插件。
- 维护已有站点时保留其资源布局与站点配置。生成、修改技能或本地测试均不要求发布。按用户指定的仓库和范围执行同步或部署，避免把模型资料、访问密钥或本机学习记录发送到未经授权的服务。

## 验收与交付

有 Node.js 18+ 时，用随包检查器验证生成的 HTML 或站点的 `index.html`，无需 npm 依赖。

```sh
node "<skill>/scripts/check.mjs" "DeepSeek-V4.1-Flash-Atlas.html" DeepSeek-V4.1-Flash
```

检查器核对首屏、菜单分组和日期排序、模型切换、层级跳转、图形边界、公式与权重。内置 DeepSeek-V4.1-Flash 还会核查 CED 阶段、搜索、跨层来源与候选掩码。新增或修改模型后，在浏览器抽查总览、代表层、公式和实现。可用独立目录的回环预览测试，结束后关闭。交付时说明单击查看详情、双击展开模块，按 M 选择系列与型号。说明资料缺口和未能实际验证的功能。
