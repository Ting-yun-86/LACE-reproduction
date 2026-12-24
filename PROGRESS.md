# 复现进度

本仓库是 [PJ-NTU/LACE](https://github.com/PJ-NTU/LACE) 的个人复现，非官方仓库。基于官方提交 `d772b74690075f641be8077e69748ec482e9febf`，保留了官方提交历史与 MIT 许可证。框架代码、问题定义和实例数据未改动，复现工作集中在 `reproduction/`、`runs/` 和 `results/`。

最近更新：2026-12-24

## 已完成

目标是完整跑通实验代码并用实验验证，不逐项重做论文的消融和测试。除注明外，实验都针对 Aircraft Landing。CPI 是各实例取组合内最低罚分后的平均值，越低越好。

| 阶段 | 结果 | 说明 | 数据 |
|---|---|---|---|
| Phase 0 离线复现 | 1,763 个调度实例可读取，官方组合在 15 个测试实例上全部可行 | [README](reproduction/README.md) | [results/phase0](results/phase0) |
| Level 3 小规模示例（3 个算法，1 轮） | 测试 CPI 1,120 → 845 | [LEVEL3](reproduction/LEVEL3.md) | [运行目录](runs/aircraft_landing/level3_openai_20261222T033430_127037Z) |
| 扩展实验（10 个算法，6 轮） | 测试 CPI 3,002.131 → 2,837.286 | [SCALE](reproduction/SCALE.md) | [运行目录](runs/aircraft_landing/aircraft_10x6_20261222_0540) |
| MILP 选择消融（5 种规则） | 排名 MILP 比平均排名前 10 低 10.32%，收益仅来自 2 个实例 | [ABLATION](reproduction/ABLATION.md) | [运行目录](runs/aircraft_landing/ablation_milp_10x6_20261222) |
| 互补性机制研究 | 32 次父代比较中 17 次领先方因同分处理而反转 | [研究说明](reproduction/research/README.md) | [evidence](reproduction/research/evidence) |
| 问题规范自动生成（2 个问题，3 次） | 流程跑通。补全题面后，Aircraft 规范与官方评价器在 589 个方案上完全一致 | [CONTRACT](reproduction/CONTRACT.md) | [Aircraft](runs/aircraft_landing/contract_openai_20261224T094934_517884Z) · [p-中位](runs/p_median_capacitated/contract_openai_20261224T094556_785185Z) |
| 第二个问题的小规模进化（带容量 p-中位） | 流程跑通，5 个实例均达到已知最优，初始算法即已最优 | [CONTRACT](reproduction/CONTRACT.md) | [运行目录](runs/p_median_capacitated/level3_openai_20261224T094913_763625Z) |

## 结论边界

- 进化收益只在 Aircraft Landing 的一次独立进化中得到验证。第二个问题的实例过于简单，看不出收益。求解种子 43、44 共用同一批候选算法，不算独立重复。
- 现有 15 个测试实例已用于事后分析，不宜再用来选择新方案。
- 使用 GPT-5.4 mini 与 CBC，和论文主实验的模型、求解器不同，数值不能直接对比。

## 状态

**复现已于 2026-12-24 完成，不再安排新实验。**

官方两个阶段的主要代码都已用真实模型跑通：规范生成、初始算法、5 个生成算子、2 个修复算子、MILP 选择和测试评估。未运行的有：可选的远程评估、`comparisons/` 中的 AFL 对比，以及其余 38 个问题的求解。

## 可选研究（不属于复现目标）

- [ ] 父代反馈对照实验，见[研究说明](reproduction/research/README.md)
- [ ] 多次独立进化，估计结果波动

## 目录约定

- `reproduction/`：复现脚本、测试与文档。
- `runs/<problem>/<run-tag>/`：每次实验的原始记录与报告。新实验使用新目录，不覆盖旧记录。
- `results/`：Phase 0 结果与运行日志。
- `.env` 存放 API 密钥，已忽略，不得提交。
