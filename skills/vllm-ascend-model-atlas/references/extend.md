# 接入新模型

用于内置版本不匹配，或用户提供了其他模型的配置与实现时。以 [example.json](example.json) 为可运行的结构示例。该文件描述教学网络，数值不能用作真实模型依据。将新 JSON 写在工作区，随 HTML 一起交付，后续可继续用 `--add` 加载。已安装的 skill 目录可以保持只读。

## 从证据到页面

1. 从用户指定的仓库、配置、模型卡、技术报告或本地实现确认完整型号、版本和模态。固定对应文件的提交与行号，记录版本差异。只需要结构时，通常只读配置、权重索引或 safetensors 头部以及相关实现。
2. 顺着一次 forward 拆解整体路径，再分解重复层、注意力、FFN/MoE、输出头等实际存在的模块。有视觉、草稿解码、跨层复用或循环时分别标明数据来源、执行次数和权重是否共享。不要用通用 Transformer 图替代独有路径。
3. 在模块里写清输入、输出、关键算式、参数与来源。核对各分支汇合时的逻辑形状，区分主干与辅助参数、总量与每 token 激活量、逻辑精度与磁盘打包格式。将来自资料的数值与自行推导的上限分开，未知维度保留符号。无完整公开权重时用 `weightNote` 说明可验证范围。
4. 在工作区保存 UTF-8 JSON 后执行下列命令。这里用随包示例展示语法，实际使用时把路径和名称换成目标模型。

```sh
python "<skill>/scripts/render.py" --add "<skill>/references/example.json" --model Gated-MLP-Demo -o "demo.html"
node "<skill>/scripts/check.mjs" "demo.html" Gated-MLP-Demo
```

`--add` 可重复传入多个文件。省略 `--only` 时一起打包内置模型。若出现错误，根据字段名纠正 JSON。检查总览与层级调度、并行分支、下钻返回、公式可读性和来源链接。复用已生成的 JSON 时，使用相同命令重新构建。

## JSON 结构

顶层 `id` 用小写英文、数字、连接号和点。`name` 是页面显示名，`summary` 是选择菜单的一行摘要，`about` 记录资料版本、假设和局限。每个新型号的名称和 ID 都应唯一。

| 字段 | 内容 |
| --- | --- |
| `metrics` | 六组字符串 `[名称, 短值, 说明]`，可用已知的架构特征替代未公开的参数。点开显示详细说明。 |
| `links` | 至少一组 `[来源名, HTTPS 地址]`。前四项在页眉显示，其余在资料面板。以公开来源为准，避免在可分享文件里写入访问凭据。 |
| `config`、`symbols` | 可选。给出嵌套配置对象，以及如 `{"H":[6144,"隐藏维度"]}` 的符号表。维度表达式中的符号会自动展开。 |
| `facts`、`weightNote` | 可选。补充参数对与权重说明。JSON 模式可列出相关权重键、形状、量化格式和官方索引链接，完整可筛选分片表仅在附带索引数据的内置模型中提供。 |
| `bands` | 可选。每段用 `name, count, mode, note` 描述连续执行的层，`color` 可选。按数组顺序从 L0 展开。循环模型需在说明中给出执行步与物理层的映射。若无法确认层数，省略此字段。 |
| `views`、`modules` | 视图和节点字典。键以英文字母开头，后面可用英文字母、数字、下划线或连接号。 |

### 视图

- 视图至少包含 `overview`，有 `bands` 时再提供 `layer`。每个视图有 `title` 和 `rows`，`start` 指定默认选中节点。目录按视图出现次序自动生成。
- `rows` 从上到下列出节点 ID。每行一或两个。同一视图不重复 ID。单节点接两个节点表示分叉，双节点接单节点表示汇合，连续双节点保持左右各自独立。例如 `[["input"],["query","kv"],["attend"],["output"]]`。侧路或回环不适合分行布局时，为其单独建子视图，标清复用来源、返回点与依赖。
- `layer` 自动显示层号选择器。其他随层变化的视图设置 `"layered":true`。用 `variants` 按 `mode` 替换行布局，例如 `"variants":{"MoE":[["attention"],["router"],["routed","shared"],["sum"]]}`。默认与变体布局都要包含同一个 `start`。

### 节点

- `title` 用简短中文，`en` 写英文名或算子名，`desc` 写当前计算如何改变张量。`rows` 为关键参数对，`ins` 和 `outs` 为输入输出对。每对均为两个字符串，例如 `["查询","B S N D"]`。
- `eqs` 为一组或多组 `[LaTeX, 解释]`，不要写数学定界符。注意 JSON 字符串需要双写反斜杠。`code` 填说明性伪代码，`links` 可针对该节点给出对应实现的固定版本链接。内置排版只按纯文本或 KaTeX 解释，不需要脚本和 HTML。
- 可选 `open` 指向子视图，`range` 为首尾都含的层号对，如 `[3,59]`。描述、参数值和伪代码中可用 `{layer}` 和 `{mode}`。用 `note` 标注公式的假设及证据限制。
- `color` 和节点 `tone` 可选 blue、teal、mint、purple、pink、gold。总览图标 `art` 可选 text、vision、fuse、encoder、decoder、loop、out、draft。细节图标 `ic` 可用 layers、grid、graph、chip、cache、wave、vision、bolt、token、input、output、cube、search、sliders、spark 或 square。
