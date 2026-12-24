# LACE 的互补性如何转化为性能收益？

[离线交互页](LACE_research.html) · [七页打印版](LACE_research.pdf) · [选择消融](../ABLATION.md) · [原进化实验](../SCALE.md)

这份研究笔记基于 [LACE 论文与补充说明](https://www.nature.com/articles/s42256-026-01307-8)、[官方代码 d772b74](https://github.com/PJ-NTU/LACE/tree/d772b74690075f641be8077e69748ec482e9febf) 和本地 Aircraft Landing 的一次 10 × 6 进化。只分析已有记录，无需 API Key。研究页自带绘图数据，打开后可离线切换 32 条请求。源码、文献和 CSV 链接需要原项目目录或网络。

## 复算

在项目根目录的 PowerShell 中运行。使用本地已装好依赖的独立环境。四项诊断只读取开发成绩、程序文本、元数据和请求摘要。最后一步才读取先前消融表中的测试汇总，生成笔记。

```powershell
$python = '.\.venv\Scripts\python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$root = 'reproduction/research'
& $python -I -X utf8 "$root/audit.py"
& $python -I -X utf8 "$root/routing_probe.py"
& $python -I -X utf8 "$root/evaluation_bounds.py"
& $python -I -X utf8 "$root/reference_probe.py"
& $python -I -X utf8 "$root/make_report.py"
& $python -I -X utf8 -m pytest -q "$root/test_research.py"
```

- 输入默认位于 [消融结果目录](../../runs/aircraft_landing/ablation_milp_10x6_20261222/)。换目录时可用命令行参数 `--ablation`。脚本面向这次存档，固化了组数、轮次、成员数、损失范围与回归检查，不能直接用于其他问题。
- [请求索引](request_index.json) 只含迭代、请求号、算子、请求摘要、从 0 开始的子代列号与修复标志。原始日志可用时，`audit.py --index-source runs/aircraft_landing/aircraft_10x6_20261222_0540` 可重建它。每轮枚举 O3 的 45 种父代对和 O4 的 90 种有序抽样，调用官方提示构建器，使用本地记录器比对请求摘要。程序仅作文本使用。匹配不依赖模型解释父代身份。
- 可选的 `node reproduction/research/test_report.cjs <预览目录> --pdf` 需要可加载的 Playwright 与 Chrome 或 Edge。省略 `--pdf` 可只核验页面。测试覆盖三种窗口宽度、全部切换、键盘、链接片段、禁用脚本的静态表与离线加载。
- 若生成新的实验结果，应另建目录与请求索引，保留原始记录。不要把旧的 15 个测试实例用于选择新增方案。

## 数据与推断边界

| 文件 | 观测单位与用途 |
|---|---|
| [observed_pairs.csv](evidence/observed_pairs.csv) | 32 次真实 O3、O4 请求。胜场按唯一排名和精确成本各算一次。严格领先方反转不含持平。 |
| [feature_groups.csv](evidence/feature_groups.csv) | 按飞机数、跑道数分别分组。两种划分共享实例，每种划分内的计数和为 34。 |
| [child_improvements.csv](evidence/child_improvements.csv) | 子代最终版本严格改善生成前组合的实例记录。同轮多个子代可能改善同一例，不能把收益直接相加。 |
| [available_pairs.csv](evidence/available_pairs.csv) · [sampling.csv](evidence/sampling.csv) | 六轮各 45 对与抽样权重诊断。候选对跨轮复用。`stable_gain` 使用原始唯一名次，`tied_gain` 使用同分同值、失败为 1 的损失。 |
| [nested_summary.csv](evidence/nested_summary.csv) · [nested_folds.csv](evidence/nested_folds.csv) | 固定每轮的父代。每次留出一个开发原始文件，抽样权重和切换规则用其余文件拟合。内层留出仅用于 `cv_gain` 权重。比较不同策略时看绝对损失和相对各自固定选择的改善。 |
| [pool_coverage.csv](evidence/pool_coverage.csv) | 从原始 20 成员池中枚举能精确保留每例最小罚分的最小子集。未经新测试集验证。 |
| [reference_dependence.csv](evidence/reference_dependence.csv) | 在同一 19 个可选候选上比较按 20 列计算的名次与按 19 列重新计算的名次。被移除者在每行的唯一名次均差于某一成员，在至少一行真实成本更差。`disjoint` 指两种目标不存在共同的最优成员集合，两个入选组合仍可能有重合成员。 |
| [evaluation_bounds.csv](evidence/evaluation_bounds.csv) | 只在非负成本、旧成员优先和固定候选矩阵下计算选择阶段可少评估的单元数。历史 CBC 留存列仅作事后核对。 |
| [summary.json](evidence/summary.json) | 请求计数、抽样诊断、时间状态与最小覆盖汇总。 |

排名是当轮池中的相对值。用于路由诊断和用于参照集敏感性的同分规则略有不同。前者把所有失败记 1，后者是 1 加上严格更优者数量，包含共同失败。原消融用以分为单位的并列平均名次。三者分别回答不同问题。

本次检验按原始文件留出，只隔离了切换规则和权重的拟合数据。父代程序此前已经看过整个开发集。结果用于提出研究问题，不能代替新的独立进化实验或确认性测试。
