# 纯 D 性能测试

通过正常的 P/D 服务入口反复发送同一段已预热的长前缀，并生成足够多的输出 token。Prefill（P）可以复用大部分提示词的 KV，Decode（D）承担持续解码。要判断 D 是否成为瓶颈，还要看实际命中率、两侧排队和解码耗时。若服务采用混部，按同样的方法构造负载，在结论中注明共置拓扑和可观测的指标。

## 确认负载

把以下项目纳入技能入口要求的参数表。调用者给出的条件优先，明确哪些数值来自日志、哪些是建议值。

| 项目 | 建议值或推导方式 |
|---|---|
| 输入与输出 | 定长输入 131,072 tokens（含聊天模板），输出 1,024 tokens。总上下文预算 132,096。输出至少 2 个 token 才有 TPOT 解码间隔。 |
| 语料 | 工具自带 GSM8K 生成 `dataset_type=prefix_cache`，`prefix_num=1`、`repeat_rate=1`、`seed=1024`。重复率是数据设置，实际命中率由服务计数器计算。 |
| 发送与统计 | 流式对话，`request_rate=0`（不限速），按目标并发持续补发。先预热，正式测 1 轮 `stable_stage`。默认正式样本数为总并发的 4 倍，预热另计。 |
| 拓扑与缓存 | 列出统一入口、P/D 端点和独立的 D DP 副本数。核实 P 已启用前缀缓存，记录 D 本地缓存及 KV 传输配置。需要改服务配置时先列入计划。`--npu_num` 填服务实际用卡总数，另列 D 卡数。`--dp` 按预热所需覆盖的 DP 副本数设置。 |

**推导总并发。** 优先使用调用者指定的总并发。需要按日志打满时，逐个可路由的 D 副本核对当前配置的 `Maximum concurrency for … tokens per request`，校验分母等于目标输入加输出。对每个副本先向下取整，再受该副本 `max_num_seqs` 限制，按路由能分配的份额相加。同一 DP rank 的 TP、PP、EP worker 只计一次。这个值是按完整长序列估算的压测起点，共享前缀会改变实际可承载的并发。

例如，8 个独立 D rank 在目标长度下均报告 6.8x，调度上限允许每个 rank 同时运行 6 条，计划为 **48 总并发、192 条正式样本**。若调用者改为总并发 24，且未另设样本数，则改为 96 条。

需要先用脚本启动服务时，可在计划中列出脚本可核实的拓扑、并发计算规则和待取的日志。调用者确认该规则后再启动，读新日志并列出展开后的数值与命令。缺少匹配长度的容量证据时，说明依据并提出具体候选并发或探测范围供确认。

## 校准、预热和计时

以下为上述 8 个 D rank、整套服务共 48 张卡的命令示例。在独立评测目录按实际版本配置 `config.py`，将请求发往统一入口。工具支持 `POD_INFO` 时填写 P 侧提供指标的端点，另采各 D 副本的数据。[工具参数与预热示例](https://github.com/rayn-zzz/aisbench_auto_tools_prefix)

```bash
python3 aisbench_test.py \
  --input_len 131072 --output_len 1024 --length_mean 131072 --length_std 0 \
  --dataset_type prefix_cache --prefix_num 1 --repeat_rate 1 --seed 1024 \
  --concurrency 48 --data_num 192 --request_rate 0 --npu_num 48 \
  --prefix_test --dp 8
```

1. **核对实际输入。** 用正式请求的 messages、tokenizer、聊天模板和生成提示渲染，或将同一请求体交给支持聊天分词的 `/tokenize`。若生成器按正文 token 截断，在交给 AISBench 前裁剪或补齐共用正文并重新分词。确认预热与正式样本复用相同前缀，条数正确，渲染后输入加输出不超过服务上限。固定输出时核对生成参数，如 `max_tokens` 和 `ignore_eos`，最后以逐请求实际 token 数验收。
2. **核对预热覆盖。** 单前缀可给每个 D 副本预热一条，只生成 1 个 token。经正式入口路由，用成功请求计数增量或角色日志核实相关 P 和各 D rank 均接到预热。生成了 8 条请求并不保证路由到 8 个副本。漏掉的副本可按代理支持的路由补热。预热与正式计时分开保存实验目录，预热单批没有稳态窗口时用逐请求成功明细判定是否预热成功。
3. **采正式轮指标。** 在预热完成、正式首请求发出之前和正式轮结束后，各取一次按模型和引擎区分的 `/metrics`。包装工具自动连续执行时，在阶段切换处采集，或用同一份校准数据分两阶段运行。正式期间在同一采样时刻记录 P 和各 D rank 的 `vllm:num_requests_running`、`vllm:num_requests_waiting`，按时刻汇总 D 的实际并发，并与客户端目标对照。

## 核验与交付

- **缓存命中率。** 对 P 和 D 分别计算 `sum(Δprefix_cache_hits_total) / sum(Δprefix_cache_queries_total)`。只汇总同一正式时间窗内各独立引擎的本地 token 计数，外部 KV 命中可另列。计数器重置、分母为零或混有其他流量时，标明命中率无法可靠归因。
- **瓶颈位置。** 结合每请求新计算的 prompt KV token 数（可用时取 `request_prefill_kv_computed_tokens` 的 `Δsum/Δcount`）、P 排队及 prefill 耗时、D 同时在跑的请求和 decode 耗时判断。缓存块对齐可能留下少量重算，接近 100% 命中也可能伴随短暂 P 排队。若 P 持续排队且 D 并发不足，按高命中的 PD 端到端结果交付，说明影响 D 负载的环节。
- **稳态指标。** 从正式轮的 `Current exp folder` 找到原生 JSON、同名 CSV 和 `*_details.jsonl`。定长负载可在[校验脚本](../scripts/check_run.py)的参数中加入 `--requests 192 --decode-lengths 131072 1024`，按计划替换数值。它核对全程成功数和每条输入输出长度，从 CSV 的 `TPOT` 稳态行取平均和 P90（ms/token），从 JSON 的 `Output Token Throughput` 取稳态系统输出吞吐（tokens/s）。CSV 中的 `OutputTokenThroughput` 是逐请求速率，JSON 的 `Total Token Throughput` 含输入 token。
- **交付。** 先给评测主机及已验证可读的正式轮 `aisbench.log` 绝对路径。列出正式成功/失败数、稳态样本数、实测并发、TPOT、系统输出吞吐和服务健康状态。用实测命中率及 P/D 观测说明是否达到纯 D 目标。并发未达到、路由覆盖无法核实或正式轮未形成稳态时，说明哪一项证据缺失，并保留对应日志。
