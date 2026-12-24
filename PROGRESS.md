# 复现进度

本仓库是 [PJ-NTU/LACE](https://github.com/PJ-NTU/LACE) 的个人复现，非官方仓库。基于官方提交 `d772b74690075f641be8077e69748ec482e9febf`，保留了官方提交历史与 MIT 许可证。框架代码、问题定义和实例数据未改动，复现工作集中在 `reproduction/`、`runs/` 和 `results/`。

最近更新：2026-12-24

## 已完成

所有实验都针对 Aircraft Landing。CPI 是各实例取组合内最低罚分后的平均值，越低越好。

| 阶段 | 结果 | 说明 | 数据 |
|---|---|---|---|
| Phase 0 离线复现 | 1,763 个调度实例可读取，官方组合在 15 个测试实例上全部可行 | [README](reproduction/README.md) | [results/phase0](results/phase0) |
| Level 3 小规模示例（3 个算法，1 轮） | 测试 CPI 1,120 → 845 | [LEVEL3](reproduction/LEVEL3.md) | [运行目录](runs/aircraft_landing/level3_openai_20261222T033430_127037Z) |
| 扩展实验（10 个算法，6 轮） | 测试 CPI 3,002.131 → 2,837.286 | [SCALE](reproduction/SCALE.md) | [运行目录](runs/aircraft_landing/aircraft_10x6_20261222_0540) |
| MILP 选择消融（5 种规则） | 排名 MILP 比平均排名前 10 低 10.32%，收益仅来自 2 个实例 | [ABLATION](reproduction/ABLATION.md) | [运行目录](runs/aircraft_landing/ablation_milp_10x6_20261222) |
| 互补性机制研究 | 32 次父代比较中 17 次领先方因同分处理而反转 | [研究说明](reproduction/research/README.md) | [evidence](reproduction/research/evidence) |

## 结论边界

- 只有一个问题、一次独立进化。求解种子 43、44 共用同一批候选算法，不算独立重复。
- 现有 15 个测试实例已用于事后分析，不宜再用来选择新方案。
- 使用 GPT-5.4 mini 与 CBC，和论文主实验的模型、求解器不同，数值不能直接对比。

## 待办

- [ ] 写出父代反馈对照实验的方案：对照组、重复次数、判断标准、费用估算
- [ ] 准备未使用过的飞机降落测试实例
- [ ] 实现几种反馈提示，并用模拟响应做离线测试
- [ ] 确认费用后运行付费生成实验

## 目录约定

- `reproduction/`：复现脚本、测试与文档。
- `runs/<problem>/<run-tag>/`：每次实验的原始记录与报告。新实验使用新目录，不覆盖旧记录。
- `results/`：Phase 0 结果与运行日志。
- `.env` 存放 API 密钥，已忽略，不得提交。
