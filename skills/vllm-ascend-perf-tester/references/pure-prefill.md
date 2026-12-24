# 纯 P 性能测试

每条请求流式输出 **1 token**，测从实际发出到首个生成 token 到达的时延（TTFT），包含入口链路、排队和 Prefill。省略 TPOT。

- **卡 TTFT** 时，每档独立搜索多轮都达标的**最大实测完成 QPS**。指定发速只测该点。仅测饱和吞吐可停在不限速基线。
- **单机模拟 P** 直连可独立生成首 token 的服务，注明未覆盖路由、跨机 KV 传输和 D 端排队。**真实 PD** 保留代理、D 和 KV 路径，报告端到端 TTFT，结合 P 端计数归因。两种入口分别比较。

## 约定负载与判据

沿用 [SKILL.md](../SKILL.md) 的计划与确认流程。调用者指定值优先，写明每档的入口、数据、缓存模式、到达分布、并发上限、样本数、发速范围与精度、复测轮数和日志目录。

- 建议用 GSM8K 构造定长输入（未指定时可提议 128K），`seed=1024`、`length_std=0`。客户端在途上限 16，限速时无需跑满。每轮从 `4 × 并发上限` 条正式请求起步（例为 64），预热另计。
- “卡 T 秒”默认按**限速轮全部正式请求的平均 TTFT < T**，另报 P90、P99。若指定 P90、≤ 或稳态窗口，按该口径重新搜索。平均值通过不能证明分位数通过。
- 除待测变量外，固定软硬件版本、并行拓扑、启动参数、采样与重试策略。核对上下文能容纳输入加 1，检查 KV 容量、服务端 `max_num_seqs`、分块预填充和实际调度。`max_num_batched_tokens` 是全批预算，128K 输入不保证恰好切成四个 32K 块。

单机关闭前缀缓存的示例，步长单位为 req/s。

| 渲染后输入 → 输出 | 平均 TTFT | 粗调 / 细调 |
|---|---|---|
| 16384 → 1 | < 4 s | 0.5 / 0.05 |
| 131072 → 1 | < 20 s | 0.1 / 0.01 |

## 准备数据与缓存

按服务端 tokenizer、聊天模板及 `add_generation_prompt` 设置逐条校准长度并核对服务端计数。保存正式数据、顺序和摘要，跨发速、跨版本复用。先用独立样本验证连续请求、长输入和并发流式输出。模型预热和前缀预热均不计分。

| 模式 | 每轮准备与核验 |
|---|---|
| 测完整 Prefill | 建议用 `normal` 数据，按计划关闭前缀缓存，核对生效配置并排除其他 KV 复用。缓存开启且目标为 0% 时，让输入在首个缓存块内分叉，跳过共享前缀预热，检查模板带来的命中。 |
| 指定前缀命中率 | 用 `create_multi_prefix_dataset` 分开生成预热和正式 JSONL。部分命中时共享前缀、后缀唯一，检查渲染后的公共 token 数。`repeat_rate=0.9` 仅为 90% 目标的构造起点。100% 可预热并重复完整输入，核对块对齐。 |
| 跨轮隔离 | 有缓存时每轮用不同的 `cache_salt`，同轮预热与正式请求共用，验证全链路透传。不支持时换等长等比例且首块分叉的前缀。用各副本计数增量核实预热覆盖。 |

预热完成后，在正式轮开始前和结束后各读一次 P 端 `/metrics`。按模型汇总独立引擎的计数增量，排查外部流量、计数重置和采集延迟。实测命中率为 `ΣΔprefix_cache_hits_total / ΣΔprefix_cache_queries_total`，D 本地及外部 KV 另列。分母为零或计数不可归因时标记不可测。禁用缓存可凭配置和无复用证据核验。指定命中率按约定容差（如 ±1 个百分点）或单侧下限验收，未验证或超差的点不能计入该目标。

## 执行与搜索达标边界

在独立的[包装工具](https://github.com/rayn-zzz/aisbench_auto_tools_prefix)目录设置每轮输出和 `config.py` 的 `DEFAULT_PERFORMANCE_TEST`。`FORMAL`、`WARM` 为容器内文件，`REQUESTS` 等于正式样本数，`NPU_NUM` 为服务实际卡数。也可由工具自动生成并预热共享前缀，省略 `--dataset`，例如 `--dataset_type prefix_cache --prefix_num 1 --repeat_rate 0.9 --prefix_test --dp "$DP" --seed 1024`。以下示例使用显式数据文件。

```bash
# 可选的共享前缀预热，使用 default_perf。单前缀示例中 DP 为独立副本数。
python3 aisbench_test.py --dataset "$WARM" --output_len 1 --test_type stream \
  --concurrency "$DP" --data_num "$DP" --request_rate 0 --npu_num "$NPU_NUM"
```

确认预热成功后，按下表设置正式轮统计模式和目标发速 `RATE`。无共享前缀时直接执行正式轮。

```bash
python3 aisbench_test.py --dataset "$FORMAL" --input_len "$INPUT_LEN" --output_len 1 \
  --test_type stream --concurrency "$CONCURRENCY" --data_num "$REQUESTS" \
  --request_rate "${RATE:?请设置本轮发速}" --npu_num "$NPU_NUM"
```

| 阶段 | 做法 |
|---|---|
| 不限速基线 | `request_rate=0`、`stable_stage`，按并发上限持续补发。从原生 JSON 取 `stable` 的 `Request Throughput` 作为起点 B。核对实际并发、稳态样本数和时长，样本不足则补测。 |
| 限速搜索 | 默认用 `default_perf` 取 `total`。从 B 附近可表示的正发速开始，达标上探，超线下调。找到通过和失败区间后细调或二分至相邻网格点。如果 TTFT 随发速波动，补测相邻点，避免二分跳过更优点。 |
| 停止条件 | 若在途触顶且提高发速后实发和完成 QPS 均不再增长，报告并发受限。到达约定范围或轮数时列出已测边界，注明未找到通过点或未找到超线点的情况。 |
| 选点 | 对边界点及有竞争力的较低发速各测至少 3 轮。有效轮须全部达标，有超线轮就保留记录并下调验证。按完成 QPS 中位数取最大值，另报最高达标发速，两者可能对应不同点。 |

先核实所用版本的发速语义，勿用并发上限除以 TTFT 推算最大 QPS。部分版本把低于 0.1 req/s 的正值视为不限速，必要时改用支持时间戳的客户端并验证实际间隔。固定节拍时按 `1/RATE` 间隔发出，受并发限制后避免突发补发，记录计划时间与实发时间。若约定随机到达，固定分布和种子。

## 复核与交付

1. **检查有效性。** 逐请求核对唯一 ID、成功、实际长度、首 token 和完成事件。默认关闭重试。漏发、失败、超时、长度或缓存不符、混入其他流量的轮次不计分，留证后排查复测。记录峰值在途、排队、KV 使用和抢占。分轮归档配置、数据摘要、原生报告及明细。仅复用代码、配置、数据与统计口径均匹配的结果。
2. **统一窗口。** 用同一单调时钟记录实际发送、首 token、流结束（如 `[DONE]`）时间。优先识别流式 `choices[].token_ids` 中首个生成 ID，正文可为空。排除角色事件、空 SSE、提示词 ID 和仅含 usage 的事件。无法确认首 token 或统计窗口时标为未验证。核对 JSON、CSV 的阶段、样本数和单位，缺少全程指标时用完整明细重算。

   | 正式全程指标 | 算法 |
   |---|---|
   | 实发 QPS | `(N−1) / (末次发出−首次发出)`，时间以秒计，至少两条且跨度为正 |
   | 完成 QPS | `成功数 / (最晚完成−首次发出)`，含升压与排空 |
   | TTFT | 每条 `首 token 到达−实际发出`，再算整轮均值和分位数 |
   | Input TPS | `实际输入 token 总数 / 全程秒数`，定长时为完成 QPS × 输入长度。含命中部分，另列复用量。 |

3. **检查持续性。** 按发送顺序分段看 TTFT、排队和在途趋势。若整轮达标但时延或队列持续增长，标注为固定样本成绩。要报告持续容量时加长候选轮，核实实发跟上目标、队列不持续积压且稳态窗口达标，必要时降低发速复测。可另列吞吐相近、时延更低的运行点。
4. **对比版本。** 每版独立搜索边界，另在基线最佳发速比较实发、TTFT 和排队。核对相同输入的贪心首 token、预热和动态负载均衡状态。正式轮关闭调试插桩和 Profiling。需归因时另用同负载采集稳态 Profiling，核对实际分块，排除采集启停影响。区分收发等待、搬运和关键路径上未被计算覆盖的时间。
5. **交付。** 按档列出目标发速、实发及完成 QPS、TTFT、样本和窗口、命中率核验、相邻失败点或容量界限，附各轮宿主机 `aisbench.log` 绝对路径。

在技能根目录用 [check_run.py](../scripts/check_run.py) 核对定长原生报告 `REPORT`（如 `gsm8k.json`），`STAGE` 选 `stable` 或 `total`。可用 [prefill_window.py](../scripts/prefill_window.py) 对客户端导出的逐请求 CSV 复算全程和分段指标。字段见脚本说明。

```bash
python3 scripts/check_run.py "$REPORT" --requests "$REQUESTS" --prefill-input "$INPUT_LEN" --stage "$STAGE"
python3 scripts/prefill_window.py requests.csv --requests "$REQUESTS" --input-len "$INPUT_LEN" --concurrency "$CONCURRENCY"
```
