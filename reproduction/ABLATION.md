# Aircraft Landing 的 MILP 互补性选择消融

[交互报告](../runs/aircraft_landing/ablation_milp_10x6_20261222/Aircraft_Landing_MILP.html) · [打印版](../runs/aircraft_landing/ablation_milp_10x6_20261222/Aircraft_Landing_MILP.pdf) · [逐轮 CPI 曲线](../runs/aircraft_landing/ablation_milp_10x6_20261222/figures/cpi_rolling.png) · [同池对照](../runs/aircraft_landing/ablation_milp_10x6_20261222/figures/cpi_matched.png)

## 结论

在这一次 10 个成员、6 轮进化的候选序列中，考虑成员之间的互补性，能改善逐轮保留成员的效果。主种子 42 下，排名 MILP 比按单算法平均排名选前 10 的测试 CPI 低 326.445，降幅为 10.32%。把排名 MILP 改成逐步优化同一组合目标的贪心法，末轮组合完全相同。精确求解在这里没有体现出额外的末轮收益。

| 选择规则 | 第 1 至 6 轮测试 CPI 均值 | 第 6 轮测试 CPI | 平均得分 | 99% 达标率 |
|---|---:|---:|---:|---:|
| 官方排名 MILP | 2,830.996 | 2,837.286 | 0.9373 | 66.67% |
| 平均罚分 MILP | 2,839.970 | 2,816.286 | 0.9415 | 66.67% |
| 排名贪心 | 2,877.234 | 2,837.286 | 0.9373 | 66.67% |
| 平均排名前 10 | 3,136.797 | 3,163.731 | 0.8881 | 60.00% |
| 逐轮随机保留的精确期望 | 2,810.803 | 2,740.719 | 0.9548 | 71.71% |

- 主结果使用原始顺序和官方时间判定。两项改善都出现在单跑道上。airland7 的罚分从 3,974 降至 1,550，airland9 从 13,585.76 降至 11,113.09，余下 13 例持平。两例节省的罚分合计除以 15 即为 CPI 的变化。
- 固定第 6 轮的完整候选池时，排名 MILP、排名贪心与平均排名前 10 选中了相同的成员。从平均排名路径出发仅把最后一轮改为 MILP，CPI 只减少 4.915。两组对照分别固定原始 MILP 路径和平均排名路径的历史成员。
- 逐轮随机选择的测试期望更低，但有时未覆盖所有开发实例。第 5 轮的 A54 有 25% 的机会留到随机组的末轮。含有它和不含它的组合期望分别为 2,509.859 和 2,817.673。这个分组还改变了其他成员，无法把差值单独归因于一个算法。严格按日志剔除超过 10 秒的解后，随机组只在 3 个种子中的 1 个优于排名 MILP。
- 固定原始顺序并把并列改成平均名次后，排名 MILP 为 2,857.953，平均排名前 10 为 2,817.953，结果反转。256 组跨批次混排中，排名 MILP 相比平均排名前 10 的 CPI 改进中位数为 3.424，相比排名贪心为 0。对照仅反映当前这批候选，不能据此主张某种选择机制普遍占优。

## 设计与定义

按[论文及补充说明 5.1](https://www.nature.com/articles/s42256-026-01307-8)的选择消融思路，使用[官方仓库固定版本](https://github.com/PJ-NTU/LACE/tree/d772b74690075f641be8077e69748ec482e9febf)中的[排名](../lace/evolution/rank_matrix.py)、[MILP](../lace/evolution/milp_selection.py)与 [CPI](../lace/evolution/cpi.py) 实现。原搜索使用 GPT-5.4 mini、Python 3.10、python-mip 和 CBC。本次消融无需访问模型。额外的同池、顺序、规模、时间和切换试验用于解释本地结果。

1. 固定父实验 `aircraft_10x6_20261222_0540` 接受的初始 10 个算法和 6 批各 10 个新算法。`A01` 至 `A70` 对应矩阵第 0 至 69 列。34 个开发实例用于选择，15 个测试实例仅用于评分。以文件和 case_idx 联合标识实例，两组没有相同标识。两组共享 airland5 的不同跑道配置。剔除该文件的 3 个测试实例后，排名 MILP 与平均排名组的 CPI 分别为 3,475.774 和 3,883.830。
2. `rolling` 让各组继承本组上一轮的 10 个入选成员，再加入相同的 10 个新算法。`matched` 在每轮都从原始 LACE 当轮的 20 个候选中重新选择，检验单次选择。第 0 轮为共用初始组合。替代选择产生的不同父代不会反过来改变新程序。三个求解种子共用一次候选生成记录，六轮及三个种子都不构成独立的进化重复。
3. 对每个开发实例 i 和算法 h 计算成本 F 和从 1 开始的名次 R，同分时官方实现优先保留较靠前的算法。排名 MILP 选择大小为 10 的集合 S，最小化 `mean_i min_{h∈S} R[i,h]`。平均罚分 MILP 保留同样的约束，将 R 替换为 F。排名贪心从空集开始，每步选择能使这个组合排名目标最小的成员，并列时取池中靠前者。补充的 `greedy_cost` 用罚分作贪心目标，末轮主种子 CPI 为 2,838.940。平均排名前 10 对 `mean_i R[i,h]` 单独排序。
4. CPI 为 `mean_i min_{h∈S} F[i,h]`，越低越好。整组无可行解则该实例计 10,000,000,000，未剔除失败。平均得分对每例取实际罚分与参考罚分中较小值除以较大值，两者都为 0 得 1，失败得 0。达标率为得分至少 0.99 的比例。单向阈值和参考罚分另存于表格。每个候选每例的名义预算为 10 秒，主分析沿用代码允许的 1.5 倍时间上限。严格计时是对相同选择结果重新计分。
5. 随机组每轮从 20 个成员中均匀无放回取 10 个。对每例的每个成本阈值，按超几何分布逐轮递推达标成员个数的概率，用最小值的分布计算精确期望。另模拟 50,000 条整组路径估计分位数和胜率，固定种子 60422。固定原始池时每轮完整枚举 184,756 个十成员子集，六轮共 1,108,536 个，校验目标值和随机期望。
6. `older_first` 和 `newer_first` 只改变批次先后，同一批次使用相同的随机优先数。`mixed` 完全混排。`midrank` 在相同混排下给以分为单位相同的成本并列平均名次。四组使用 256 套共同优先数，种子 24513。重排列也可能切换多个最优组合间的求解器选择。未使用测试成绩决定成员或切换轮次。

## 仅用 Python 标准库快速核对

从仓库根目录或解压后的根目录运行 [独立复核脚本](ablation_audit.py)。这一步不需要安装 LACE、CBC 或绘图库，也不执行候选代码。命令末尾可选填本次结果 ZIP 的路径，直接核验压缩包及逐文件校验值。

```powershell
python -I reproduction/ablation_audit.py
```

程序用有理数从末轮反向递推随机组的精确均值。对启发式选择器逐步重选，对两个 MILP 目标检查它们在本次各池中均达到逐例理论下界。正常输出包含 70 个程序、504 个 CPI 数值、3,780 个逐例结果和 60 次确定性选择，其中 84 个 CPI 数值来自随机组。末轮主种子的随机期望应为 2,740.719468169572。

## 完整离线复算

从仓库根目录或已解压的实验包根目录执行。可用项目现有的 `.venv`。在新机器上先用 Python 3.10 x64 创建虚拟环境，按[环境清单](requirements-scale-win-py310.txt)准备依赖。图表使用 Windows 微软雅黑，其他环境可安装 Noto Sans CJK SC。不同 CBC 版本可能选出不同的并列最优组合。

```powershell
$ErrorActionPreference = 'Stop'
$python = '.\.venv\Scripts\python.exe'
$ab = 'runs/aircraft_landing/ablation_milp_10x6_20261222'
$env:PYTHONUTF8 = '1'
$env:PYTHONHASHSEED = '42'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:LACE_NO_TOOLS = '0'
& $python -m pytest -q reproduction/test_ablation.py
if ($LASTEXITCODE -ne 0) {throw 'Tests failed'}
& $python reproduction/ablation_package.py --check
if ($LASTEXITCODE -ne 0) {throw 'Rebuild failed'}
```

`--check` 先用白名单生成归档及校验值，再解出一份仅含输入和代码的临时副本，复算全部选择、统计、图表和 HTML，逐字节比对输出。临时副本不使用主目录的派生结果，不执行候选程序。检查要求与本次 Windows 运行一致的字体、求解器和依赖版本。跨环境可改用下列命令在结果副本上重算，逐表比较数值。

```powershell
foreach ($job in 'ablation_select','ablation_order','ablation_priority','ablation_switch','ablation_stats','ablation_diagnostics','ablation_verify','ablation_repeat','ablation_plots','ablation_report') {
    $flags = @()
    if ($job -eq 'ablation_select') { $flags = @('--sizes') }
    if ($job -in 'ablation_priority','ablation_switch') { $flags = @('--select') }
    & $python -u "reproduction/$job.py" $ab @flags
    if ($LASTEXITCODE -ne 0) {throw "Failed at $job"}
}
```

如只需重算图表和报告，可直接执行最后两项。附带的 `test_ablation_report.cjs` 使用 Node.js、Playwright 和本机 Chrome 或 Edge 核对交互状态，并导出静态 PDF。PDF 含打印时间等元数据，独立重算只比对 HTML 与图表。`ablation_collect.py` 是从父实验整理原始矩阵的采集入口，需要原始父实验目录。归档已经包含完整矩阵。`ablation_verify.py` 和 `ablation_repeat.py` 默认仅对保存的时刻表复核，传入 `--run` 才会实际求解。不同机器的时限波动可能改变新求解结果。

## 证据索引

| 想核对的问题 | 数据和脚本 |
|---|---|
| 候选与输入从哪里来 | [配置、分割和哈希](../runs/aircraft_landing/ablation_milp_10x6_20261222/data/meta.json) · [程序原文](../runs/aircraft_landing/ablation_milp_10x6_20261222/data/candidate_code.json) · [开发矩阵](../runs/aircraft_landing/ablation_milp_10x6_20261222/data/development.json) · [主测试矩阵](../runs/aircraft_landing/ablation_milp_10x6_20261222/data/test_42.json) · [测试 43](../runs/aircraft_landing/ablation_milp_10x6_20261222/data/test_43.json) · [测试 44](../runs/aircraft_landing/ablation_milp_10x6_20261222/data/test_44.json) |
| 组合和成员如何变化 | [选择记录](../runs/aircraft_landing/ablation_milp_10x6_20261222/data/choices.json) · [开发目标与最优性](../runs/aircraft_landing/ablation_milp_10x6_20261222/tables/selection_audit.csv) · [各轮 CPI](../runs/aircraft_landing/ablation_milp_10x6_20261222/tables/curves.csv) · [六轮均值](../runs/aircraft_landing/ablation_milp_10x6_20261222/tables/six_round_mean.csv) |
| 哪些实例产生了差距 | [逐例结果](../runs/aircraft_landing/ablation_milp_10x6_20261222/tables/test_cases.csv) · [末轮差异](../runs/aircraft_landing/ablation_milp_10x6_20261222/tables/differences.csv) · [参考罚分](../runs/aircraft_landing/ablation_milp_10x6_20261222/tables/references.csv) · [逐文件剔除](../runs/aircraft_landing/ablation_milp_10x6_20261222/tables/sensitivity.csv) |
| 早期选择贡献多少 | [64 条切换路径](../runs/aircraft_landing/ablation_milp_10x6_20261222/tables/switch_paths.csv) · [逐轮贡献分解](../runs/aircraft_landing/ablation_milp_10x6_20261222/tables/switch_contribution.csv) · [按例分解](../runs/aircraft_landing/ablation_milp_10x6_20261222/tables/switch_by_case.csv) |
| 排序和成员数影响多大 | [配对图](../runs/aircraft_landing/ablation_milp_10x6_20261222/figures/batch_priority.png) · [胜平负](../runs/aircraft_landing/ablation_milp_10x6_20261222/tables/priority_pairs.csv) · [成员更替](../runs/aircraft_landing/ablation_milp_10x6_20261222/tables/priority_groups.csv) · [平均名次](../runs/aircraft_landing/ablation_milp_10x6_20261222/tables/midrank.csv) · [规模试验](../runs/aircraft_landing/ablation_milp_10x6_20261222/tables/size_audit.csv) |
| 随机基线如何计算 | [分布和胜率](../runs/aircraft_landing/ablation_milp_10x6_20261222/tables/random_distribution.csv) · [条件期望](../runs/aircraft_landing/ablation_milp_10x6_20261222/tables/conditional_random.csv) · [不同口径](../runs/aircraft_landing/ablation_milp_10x6_20261222/tables/scenario_summary.csv) · [精确递推代码](ablation_stats.py) |
| 再次求解是否稳定 | [26 份时刻表复核](../runs/aircraft_landing/ablation_milp_10x6_20261222/tables/witness.csv) · [同种子重复](../runs/aircraft_landing/ablation_milp_10x6_20261222/tables/fixed_seed_repeats.csv) · [耗时](../runs/aircraft_landing/ablation_milp_10x6_20261222/tables/effort.csv) |

26 份时刻表均通过官方和独立约束检查。25 份精确重现历史罚分，A52 在 airland8 单跑道的重建结果由 2,985 变为 1,950。另对 A52 和 A54 分别做了 10 次同种子复测，A54 在 airland9 单跑道上只有 1 次在 10 秒内返回。主结果始终使用原始记录。
