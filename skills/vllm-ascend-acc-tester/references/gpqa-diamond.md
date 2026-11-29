# GPQA-Diamond 精度评测

## 准备官方配置对应的 198 道题

在评测容器里，从本版工具源码根目录（官方镜像常为 `/benchmark`）按数据集 README 将 GPQA 压缩包解压到 `ais_bench/datasets/`。打开配置确认 `path` 和 `name` 指向 `gpqa/gpqa_diamond.csv`。用 CSV 解析器核实有 198 条数据记录，题干和选项可包含换行。记录文件校验值及配置版本。[GPQA 官方说明](https://github.com/AISBench/benchmark/blob/master/ais_bench/benchmark/configs/datasets/gpqa/README_en.md) · [说明中使用的数据归档](https://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/gpqa.zip)

对 0-shot 对话单次作答，配置名为 `gpqa_gen_0_shot_cot_chat_prompt`，只启用 Diamond。该配置要求答案包含 `Answer: A` 等选项，后处理取最后一个匹配选项。原样使用本版模板和提取器。需要对齐题号时优先使用原生预测 ID；独立重建含花括号的题目可能改变文本。[GPQA 配置](https://github.com/AISBench/benchmark/blob/master/ais_bench/benchmark/configs/datasets/gpqa/gpqa_gen_0_shot_cot_chat_prompt.py) · [评分和选项提取实现](https://github.com/AISBench/benchmark/blob/master/ais_bench/benchmark/datasets/gpqa.py)

## 从 AISBench CLI 执行

以下为 v3.1 示例。先在评测容器内配置 `vllm_api_general_chat.py`，将 `OUT` 设为已映射到宿主机的输出根目录，再执行命令。全量评测省略 `--num-prompts`。如需先试跑，可在另一个运行目录用 `--num-prompts 1` 验证模型名、最终答案及评分文件。

```bash
set -euo pipefail
mkdir -p "${OUT:?请设置已挂载的输出根目录}"
run=$(mktemp -d "$OUT/gpqa-diamond.XXXXXXXX")
ais_bench --models vllm_api_general_chat \
  --datasets gpqa_gen_0_shot_cot_chat_prompt --mode all \
  --num-warmups 0 --dump-eval-details --work-dir "$run/native" \
  2>&1 | tee "$run/aisbench.log"
```

在 `$run/native/<时间戳>/` 下查找 `predictions/`、`results/` 和 `summary/`，以本次实际生成的文件名交付。若调用者要求准确率 **严格大于 85%**，198 道单次作答至少需要答对 **169 道**。若出现截断，检查接口返回的 `finish_reason` 和最终 `message.content`。例如官方评分器从空最终答案的思考文字提取到选项时，分别报告官方分数及把空最终答案计错后的分数，注明各自分母。

## 补齐传输失败的题目

在 v3.1 API 单次作答模式，主预测文件为 `predictions/<模型缩写>/GPQA_diamond.jsonl`。使用随 skill 提供的 `python3 check_predictions.py <预测文件> --expected 198` 核对成功 ID 是否恰好覆盖 0–197。将脚本放在能读取该文件的位置，或使用其绝对路径调用。

对未成功送达或未取得响应的题目，先备份预测和失败清单。确认本版 CLI 的复用语义后，沿用原 `--models`、`--datasets`、`--work-dir` 及采样参数，指定 `--mode infer --reuse <原实验时间戳> --num-warmups 0`。核对仅补缺项、已成功的预测原样保留。覆盖完整后执行 `--mode eval --reuse <同一时间戳> --dump-eval-details`，将续测及最终评分日志分别保留。官方评估可能给缺项填默认预测，仅凭 summary 出现不足以确认 198 题都已作答。
