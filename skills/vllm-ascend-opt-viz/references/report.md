# 报告数据与图解

工作 JSON 由生成报告的助手编写，采用 UTF-8。生成器只用 Python 3 标准库。每组事实只写一次，通过 `id` 关联。以下数据完全虚构，仅用于演示结构，请替换为本次材料。

```json
{
  "title": "融合写回缩短了准备阶段，端到端效果待测",
  "summary": "同输入微测中，写回前省去了一次中间复制。当前仅覆盖单卡连续槽位。",
  "tags": ["演示数据", "单卡", "BF16"],
  "path": [{"name":"投影","detail":"4096 行"},{"name":"缓存写回","detail":"本次改动"},{"name":"注意力"}],
  "items": [{
    "id": "write", "group": "写回方案", "phase": "P",
    "title": "将中间结果直接写入目标页",
    "why": "旧路径写临时张量再复制到缓存。槽位连续时可以复用目标地址，离散槽位仍保留旧路径。",
    "before": ["计算", "临时张量", "复制到缓存"],
    "after": ["计算", "直接写缓存"],
    "evidence": "微测与源码",
    "proof": "微测覆盖两种实现的整个准备阶段，未单测复制任务。",
    "sources": ["run"],
    "code": [{"path":"demo.py · write","diff":"- copy(cache, fn(x))\n+ fn(x, out=cache)","mark":"out=cache"}]
  }],
  "results": [{
    "item":"write", "set":"历史单卡微测", "name":"准备耗时",
    "scope":"4096 行 · 连续槽位 · 30 次中位数", "unit":"µs",
    "before":100, "after":80, "direction":"down", "basis":"fixed",
    "note":"只覆盖准备阶段。", "source":"run", "featured":true
  }],
  "sources": [{"id":"run","label":"演示实验 A","detail":"虚构的代码与计时记录，仅示范字段。"}],
  "limits": ["缺少离散槽位回归与同负载服务对照。"]
}
```

## 如何填充

- `title` 提出技术问题或结论，`summary` 给出回答与条件。可选 `tags` 列模型、平台、版本、精度或日期，`path` 按真实数据流列阶段，每步有 `name` 和可选的 `detail`。拓扑并行分支在同一步标出，避免把并行节点串成先后关系。
- 至少一个 `items`。`group` 用 PR 号或方案名，`phase` 用 P、D、P → D 或具体模块，`evidence` 写最直接的证据类型，`proof` 说明观察结果及范围。无源码时可仅使用对话，`evidence` 写“方案假设”，`proof` 写预期信号和核验方法。`before`、`after` 仅填写已知步骤。`code` 可省，`mark` 必须出现在 `diff` 中。可选 `examples` 形如 `[{"label":"4 路分片","text":"4096 行均分，每卡 1024 行。"}]`，用于切换带假设的理论演算。
- 至少一个 `sources` 和一条 `limits`。来源的 `detail` 写清可复核位置，例如 PR 的 base/head、实验实际提交、日志段落、样本数或“本次对话 · 用户给出的第 2 轮数据”。可选 `url` 只用已核实的 HTTP(S) 链接。本地路径写成文本。`items[].sources` 列来源 ID，`results[].source` 和 `traces[].source` 各引用一个来源 ID。各类 ID 分别唯一，用字母、数字、下划线或连字符。不要把整份日志、密钥、用户提示词或无关 diff 放进输入，JSON 会内嵌在 HTML 中。
- `results` 可省。每个指标、条件、统计口径各一行。`set` 区分同口径实测、历史版本、纯 P、纯 D、微测与理论推导等实验组。`scope` 写清输入、负载、计时边界与统计量，`unit` 区分 tok/s、tok/s/卡、ms/token 等。`item` 只关联可归因的优化项，联合实验省略此字段。`before` 和 `after` 用非负数，缺一侧用 `null`，两侧皆缺则写入限制。`direction` 取 `up`、`down` 或 `neutral`。可选 `status` 用简短文字记录验收结果。数值变好和是否达标分别判断。
- `basis` 决定能否显示相对变化。`fixed` 用于条件、统计和必要校验一致的对照，`limit` 用于约束或容量上限下的能力比较，`scale` 仅用于计数或理论规模，须配 `neutral`。省略或填 `none` 时只展示原值。`none`、`limit`、零基线和单侧数据须用 `note` 解释。`featured: true` 从可比行中挑选少量首屏结果，解释重要代价时把它写在该行 `note` 中。没有合适的对照就不设精选。
- 若实验是准确率从 80% 到 82%，可用 `basis: "none"`，在 `note` 直接注明“增加 2 个百分点”及样本分母，避免误读相对百分比。

## 有设备任务时

`traces` 每个窗口对应一次采样中的一个 worker。`label` 标清版本、rank、阶段、负载和截取范围。任选一种数据来源。

```json
{"id":"new","label":"改后 · rank 0 · P 首段","source":"run","csv":"rank0/kernel_details.csv"}
```

CSV 路径相对工作 JSON。默认必需列为 `Start Time(us)`、`Duration(us)`、`Name`、`Stream ID`。列名有差异时先核实时间单位，再用 `"columns":{"start":"Start Time (us)","stream":"Stream Id"}` 覆盖。可选列见生成器的 `COLUMNS`。脚本记录 CSV 的 SHA-256，按起点排序并以最早事件为零。对纳秒时间戳先精确减去公共原点再换算为微秒。trace_view.json 先筛选有起止的设备事件，核对实际 Stream 映射，避免混入 CPU 调度、元数据和重复区间。大文件按目标窗口裁剪并注明筛选范围与原始记录数。

```json
{"id":"new","label":"改后 · rank 0 · P 首段","source":"run","events":[
  {"start":0,"dur":8,"name":"prepare","stream":"7"},
  {"start":8,"dur":12.25,"name":"write_cache","stream":"7","task":"31","input":"4096,128","dtype":"BF16","layer":0}
]}
```

`events` 的 `start`、`dur` 均以 µs 表示，另需 `name`、`stream`。可选 `task`、`input`、`output`、`dtype`、`out_dtype`、`format`、`core`、`layer`、`comm`。只在能对齐任务时附加 HCCL 数据。未记录的字段省略。

在关联的优化项内增加 `"focus":[{"trace":"new","match":"write_cache","stream":"7"}]`。`match` 为忽略大小写的 kernel 名子串，可再用 `stream`、`layer`、`input`、`dtype` 精确限制。零命中会报错，此时核对名称和窗口，若确实未命中则移除定位并保留未命中的事实。多次命中可逐个检查邻居。若有两段以对应事件起点对齐的前后切片，将两者按改前、改后顺序放入 `focus`，加 `"aligned":true` 共用初始时间尺度，并在 `proof` 说明对齐方法。完整运行与局部微测各自保留计时边界。
