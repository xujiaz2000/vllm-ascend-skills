# 纯 P 性能测试

流式请求从调用者指定的服务入口发出，每条只生成 1 个 token，使连续解码的开销降到最低。对长输入，共享前缀可以复用 KV，其余 token 需要 Prefill（P）计算。TTFT 从请求发出计至收到首个输出 token，包含排队、Prefill 和入口链路开销。PD 分离服务使用正常的代理路径，保留原来的 D 和 KV 传输配置。结合 P 的计算量与排队、D 的等待和传输情况说明瓶颈；接近全命中时，剩余 Prefill 计算可能很少。

## 确认负载

在计划中列出启动脚本或端点、模型和拓扑，附上以下参数的实际值和来源。调用者指定的负载、门限及统计口径优先。

| 项目 | 建议值或选择依据 |
|---|---|
| 长度与数据 | 输入 131,072 tokens（含聊天模板），输出 1 token。使用 GSM8K 生成 `prefix_cache` 数据，单前缀、`seed=1024`。确认输入加 1 在上下文限额内。 |
| 缓存 | 将调用者的目标命中率换算成 `repeat_rate` 作为数据构造起点，例如 90% → `0.9`。未指定时可提出 90% 供确认。约定实测允许偏差（例如 ±1 个百分点）、预热副本及覆盖方法。若要求“至少 xx%”，按单侧下限验收。 |
| 负载 | 客户端并发上限 16，正式请求数默认 `4 × 并发`，即 64 条，另计预热。记录发送速率、到达分布及实际峰值并发。 |
| 门限与搜索 | “卡 xx s”默认建议以限速轮全部正式请求的平均 TTFT 严格小于目标值判定，也可指定分位数、允许等于目标或改用稳态窗口。给出不限速基线、速率步长（通常 0.1 req/s）、搜索范围、停止条件、宿主机日志根目录。固定速率任务直接测指定点。 |

## 准备可复用的数据和预热

1. 对 `0 < repeat_rate < 1`，每条正式输入由同一共享前缀和互不重复的后缀组成。用工具的 `create_multi_prefix_dataset` 生成预热、正式两份 GSM8K JSONL，分别保存。用实际 tokenizer、chat template 和 `add_generation_prompt` 校准渲染后的长度与公共 token 前缀。固定输入时逐条核对长度，检查后缀唯一性，保存数据摘要供各速率或配置复用。目标为 0% 时使用从起始处就分叉的输入并跳过共享前缀预热，检查模板自身带来的命中；目标为 100% 时可重复完整输入并预热，核对块对齐后的实际命中。
2. 同一轮的预热和正式请求共享缓存。跨轮复用同一份正式数据时，在独立评测配置中将每轮唯一的 `cache_salt` 静态写入请求参数，先核对客户端、代理和引擎均支持并透传。若链路不支持 salt，可为各轮构造等长、等比例且在首个缓存块分叉的数据，并核对长度、分布和命中率。每轮只预热公共前缀，每个参与缓存的路由副本均应覆盖；用副本计数增量核实。预热成功后再采正式计数起点。
3. 以下示例复用已校准的数据，`WARM` 和 `FORMAL` 是容器内文件路径，`DP` 为本例需预热的独立副本数（单前缀），`NPU_NUM` 是整套服务实际用卡数。每轮在隔离的工具目录设置该轮请求参数及 `OUTPUT_DIR`。显式提供数据文件时，分两次调用，各轮按正式文件行数传 `--data_num`。也可用工具自动生成数据并预热，此时采用 `--dataset_type prefix_cache --prefix_num 1 --repeat_rate 0.9 --seed 1024 --prefix_test --dp "$DP"`，省略 `--dataset`，核对该版本生成器及模板后的实际长度。[包装工具说明](https://github.com/rayn-zzz/aisbench_auto_tools_prefix)

   ```bash
   # 按确认的计划设置参数。将 32K 输入写成 32768，并用相同长度生成 FORMAL。
   INPUT_LEN=131072
   CONCURRENCY=16
   REQUESTS=$((4 * CONCURRENCY))

   # 每轮先预热，config.py 选 default_perf。0% 目标跳过预热。
   python3 aisbench_test.py --dataset "$WARM" --output_len 1 --test_type stream \
     --concurrency "$DP" --data_num "$DP" --request_rate 0 --npu_num "$NPU_NUM"

   # 设置 RATE。基线为 0，在 config.py 选 stable_stage。全程限速轮选 default_perf。
   # 限速值取下节的计算结果。每个正式点用同一份已校准的数据。
   python3 aisbench_test.py --dataset "$FORMAL" --input_len "$INPUT_LEN" --output_len 1 \
     --test_type stream --concurrency "$CONCURRENCY" --data_num "$REQUESTS" \
     --request_rate "${RATE:?请设置本轮发送速率}" --npu_num "$NPU_NUM"
   ```

## 在 TTFT 门限下测 QPS

1. **不限速基线。** 设 `request_rate=0`，按已确认的并发持续补发。检查正式轮成功数、实际每条输出 1 token 以及稳态窗口，从原生 JSON 的 `Request Throughput` 读取稳态完成速率 `B`（req/s）。若未形成稳态，先核查负载与样本量，不能用发送速率代替基线。
2. **测首个限速点。** 将 `B` 按步长向下取整。例如 `B=2.43 req/s`，步长 `0.1`，下一轮设 `request_rate=2.4`。若算出 0，改用可表示的更细正步长，以免再次不限速。按相同的并发上限、样本和预热条件重跑，记录设定速率、实测完成 QPS 和 TTFT。
3. **按判据收敛。** 请求全部成功、长度和实测命中率合规后，再判定 TTFT。首个限速点达标即可结束。TTFT 超过约定上限时降低正的发送速率，找到通过点后可按确认的步长细化或二分。对门限附近的波动复测。调用者要求更大范围内的最大值时，在约定范围内向上探测并确认边界。列出最高实测通过点、邻近超线点（如有）及步长。范围内无达标点时交付试过的速率与指标。

## 判断与交付

- **命中率。** 正式首请求之前和末请求完成之后读取 P `/metrics`，按模型对各独立引擎求和，计算 `sum(Δprefix_cache_hits_total) / sum(Δprefix_cache_queries_total)`。核对正式请求覆盖、计数器重置和其他流量。D 本地命中与外部 KV 可另列。若实际值超出约定容差，检查前缀构造、缓存隔离与副本预热，再校准并独立复测。分母为零或缺少可归因的计数时，标记命中率未验证。
- **TTFT 与 QPS。** 从同一正式轮的 JSON/CSV 读取同一窗口的 `Request Throughput`、TTFT 平均或指定分位数，核实单位。按全程判定时，若报告缺少 `total` 或 TTFT 的样本数 `N`，可用完整的正式请求明细复核。逐条核对成功、长度和时间戳，完成 QPS 为成功数除以首请求发出至末请求完成的秒数，平均 TTFT 为各请求从发出至首 token 的时长均值。明细不足以还原该窗口时，标记该点未验证。可按发出和完成时间重建在途并发。限速轮可能很少达到峰值并发，另列可获得的稳态样本数与 TTFT/QPS。若按稳态判定且样本不足，按计划补样复测。
- **结果。** 给出评测主机与达标正式轮可读的 `aisbench.log` 绝对路径，附不限速基线和最近未通过轮的日志（如有）。逐点列出发送速率、实测完成 QPS（req/s）、TTFT（s）、统计窗口、样本数、成功/失败数、实际 token 长度、P 实测命中率和服务健康状态。

定长输入可用随附的[校验脚本](../scripts/check_run.py)核对原生报告、同名 CSV 和逐请求明细。`REPORT` 指向本轮 `gsm8k.json`，不限速基线取 `STAGE=stable`，按全程判定的限速轮取 `STAGE=total`。脚本打印同一窗口的平均及 P90 TTFT（秒）、完成 QPS 和样本数，命中率另用上述计数器验收。

```bash
python3 /path/to/check_run.py "$REPORT" --requests "$REQUESTS" \
  --prefill-input "$INPUT_LEN" --stage "${STAGE:?请设置本轮统计窗口}"
```
