# 问题规范生成与第二个问题的小规模进化

2026-12-24 完成。目标是跑通此前没有用真实模型运行过的代码，不追求论文规模。模型为 `gpt-5.4-mini`（low），全部通过官方入口运行，仅替换模型客户端。四次运行共 42 次调用，无失败，按公开单价估算约 0.39 美元，实际以账单为准。

## 一、问题规范生成（官方 `scripts/generate_contract.py`）

[启动器](contract_demo.py) 不向模型提供官方评价函数、参考分数或本题自带的 `spec.py`。[对照脚本](contract_check.py) 用随附的 `eval_func` 作为基准，在可行方案和人为修改的方案上比较两者的判定与目标值。

| 运行 | 输入解析 | 工具设计 | 调用 | 可行性判定一致 | 目标值一致 |
|---|---|---|---:|---:|---:|
| [Aircraft，仅官方 DESCRIPTION](../runs/aircraft_landing/contract_openai_20261224T094556_785185Z) | 沿用官方 `load_data` | 一次规划 3 个 | 10 | **356 / 589** | 270 / 270 |
| [Aircraft，补充官方题面](../runs/aircraft_landing/contract_openai_20261224T094934_517884Z) | 沿用官方 `load_data` | 一次规划 3 个 | 10 | **589 / 589** | 270 / 270 |
| [带容量 p-中位](../runs/p_median_capacitated/contract_openai_20261224T094556_785185Z) | 模型生成，修复 3 次 | 迭代，2 个 | 16 | 2,636 / 2,800 | 721 / 721 |

- **第一份 Aircraft 规范有实质错误，但通过了官方验收。** 它对所有飞机检查间隔，没有判断是否同一跑道，因此拒绝了全部 47 个多跑道可行方案。官方验收只用最小文件的第 1 个配置，恰好是单跑道，发现不了这个问题。
- **题面含糊是可能的原因。** 官方 `DESCRIPTION` 写的是不同跑道的间隔要求 "applied accordingly"。补上同一文件 `solve` 说明里"分到同一跑道的两架飞机"这段后，生成的规范与官方完全一致。每种题面只跑了一次，不能排除随机性。
- **p-中位规范比官方严格。** 164 处不一致都是多拒绝：模型自行加了"中位点必须分配给自己"的约束，题面没有这条要求。它的解析函数在全部 20 个实例上与官方结果相同，但靠猜测表头顺序实现，不宜用于其他格式。
- 结论：生成流程可以运行，但通过官方验收不等于规范正确。用于新问题前，需要人工核对约束，并在多种配置上测试。

## 二、第二个问题的小规模进化（官方 `scripts/run_lace.py`）

[运行记录](../runs/p_median_capacitated/level3_openai_20261224T094913_763625Z)：带容量的 p-中位选址，使用仓库随附的规范，3 个算法、进化 1 轮、每次 6 秒、3 个开发实例、2 个测试实例，6 次模型调用。

- 流程完整跑通，测试实例全部可行。目标值为"总成本 / 已知最优"，5 个实例都达到 1.0，即已知最优。
- **初始算法就已达到最优，进化没有可改进的空间。** 这次只证明流程能用于另一类问题（选址、最大化方向），不能证明进化带来收益。进化的收益见 [Aircraft Landing 扩展实验](SCALE.md)。
- 仓库随附的 10 个算法在同样 5 个实例上也都达到 1.0（[对照](../runs/p_median_capacitated/level3_openai_20261224T094913_763625Z/baselines.json)）。这些实例偏简单，无法区分优劣。

## 复跑

前两条命令会产生 API 费用，后两条不会。

```powershell
.\.venv\Scripts\python.exe reproduction\contract_demo.py --problem aircraft_landing --full-statement
.\.venv\Scripts\python.exe reproduction\level3_demo.py --problem p_median_capacitated
.\.venv\Scripts\python.exe reproduction\contract_check.py runs\aircraft_landing\contract_openai_20261224T094934_517884Z
.\.venv\Scripts\python.exe -m pytest -q reproduction\test_contract_demo.py
```

保存的日志和记录已去掉本机仓库路径前缀，其余内容未改。
