# Aircraft Landing 扩展实验复现记录

本次完成了 [官方 Level 3](../REPRODUCE.md) 的生成、进化与测试。按本次要求，保留 10 个算法，进化 6 轮。指南的完整规模命令示例使用 8 轮。此前的 [3 × 1 小样例](LEVEL3.md) 保持独立。

- [打开可离线交互的实验报告](../runs/aircraft_landing/aircraft_10x6_20261222_0540/analysis/Aircraft_Landing.html)
- [查看含原始表格链接的研究记录](../runs/aircraft_landing/aircraft_10x6_20261222_0540/analysis/REPORT.md)
- [查看 CPI 曲线](../runs/aircraft_landing/aircraft_10x6_20261222_0540/analysis/cpi_convergence.png) 和 [互补性热图](../runs/aircraft_landing/aircraft_10x6_20261222_0540/analysis/complementarity.png)

## 本次设置

项目基于 PJ-NTU/LACE 提交 `d772b74690075f641be8077e69748ec482e9febf`。使用项目的 Python 3.10 虚拟环境。具体版本保存在 [依赖清单](requirements-scale-win-py310.txt)。根目录的官方代码保持原样。

[启动脚本](scale_aircraft.py) 调用官方 `scripts/run_lace.py`。生成逻辑、提示词、O1 至 O7、原始罚分评价、CPI 与 MILP 选择逻辑来自仓库。为适配本机，启动器做了以下工作。

- 通过 [本地 API 适配器](openai_client.py) 使用 OpenAI 官方服务。模型为 `gpt-5.4-mini`，推理强度为 `low`。密钥来自用户已有的环境配置。
- 按 `instances.json` 中的划分和原始文件内索引拼接路径。先给出 34 个 train，再给出 15 个 test。每个实例由文件名和 `case_idx` 共同确定。
- 固定主随机种子 42，用 7 个并行槽调度官方单实例工作进程。每成员每实例名义求解时间为 10 秒。子进程启动时移除常见密钥变量，另外限制数值库为单线程。默认开启题目提供的工具。
- 记录每次有效响应、候选、评价、池选择和迭代快照。中断恢复会核对请求摘要、实例清单与已有分数，复用已完成部分。
- 结果存放在 `runs/aircraft_landing/aircraft_10x6_20261222_0540`，与小规模样例隔离。

## 从已有数据离线重建

在 LACE 根目录运行以下 PowerShell 命令。无需 API Key，不会执行候选程序或调用模型。它们会更新派生指标、图表和交互页面，保留原始评价记录。图中汉字优先使用 Windows 微软雅黑。

```powershell
$py = '.\.venv\Scripts\python.exe'
$run = 'runs/aircraft_landing/aircraft_10x6_20261222_0540'
$env:PYTHONUTF8 = '1'
$env:PYTHONHASHSEED = '42'
foreach ($name in 'scale_trace','scale_metrics','scale_budget','scale_verify','scale_figures','scale_report') {
    & $py "reproduction/$name.py" $run
    if ($LASTEXITCODE -ne 0) { throw "Failed $name" }
}
```

| 脚本 | 目的 |
|---|---|
| [scale_trace.py](scale_trace.py) | 对照批次记录检查候选、开发集和主测试的分数，按 10 秒硬阈值再计分 |
| [scale_metrics.py](scale_metrics.py) | 检查 6 次选择、7 个组合、1,023 个非空子集、逐对与逐个移除的结果 |
| [scale_budget.py](scale_budget.py) | 从已保存的结果重建每成员 10 秒和每实例共 10 秒两种对照 |
| [scale_verify.py](scale_verify.py) | 读取保存的降落时刻表，以原始 `eval_func` 重算约束和罚分，并核对仓库随附组合 |
| [scale_figures.py](scale_figures.py) | 从 CSV 生成 PNG 与 SVG 图 |
| [scale_report.py](scale_report.py) | 由静态模板和数据生成本次运行专用的单文件 HTML。数值校验防止混用其他实验结果 |

交互报告无需安装 Node。可选校验脚本 [test_scale_report.cjs](test_scale_report.cjs) 使用本地 Playwright 和 Chromium 验证全部子集及浏览器交互。运行方式为 `node reproduction/test_scale_report.cjs $run`。离线归档脚本 [scale_package.py](scale_package.py) 通过文件白名单收集报告、原始数据、相关源码和校验信息。运行方式为 `& $py reproduction/scale_package.py $run`。归档可直接解压浏览，重新运行 Python 脚本还需要上述版本的官方仓库与依赖。

## 重新求解与新的进化实验

以下操作会执行本机保存的算法程序。仅对可信运行目录使用。重建报告不需要这些操作。

- [scale_posthoc.py](scale_posthoc.py) 在主测试完成后补测历轮组合。初始种子优先复用最终正式测试分数，同一程序只计算一次。额外种子 43、44 只重测末轮成员。只有缺失分数才启动求解。
- [scale_budget.py](scale_budget.py) 的 `--run` 会在主实验以外执行等名义总预算的对照。单算法直接复用已有 10 秒记录。
- [scale_verify.py](scale_verify.py) 的 `--run` 会重建与主测试目标值相符的可行方案，并在相同评估条件下测试仓库随附算法。已保存的结果可直接复用。
- [scale_verify.py](scale_verify.py) 的 `--diagnose-import` 只对随附算法 08 中缺失 `math` 导入的失败项做内存诊断，另存数据，不覆盖官方对照。

如确需从头生成新的算法，下面是本轮参数的启动方式。**此命令会产生新的 OpenAI API 费用**，其中 `--max-calls` 是调用数上限，不能用作金额上限。请使用新目录名。新生成的程序和计时可能不同。

```powershell
& $py reproduction/scale_aircraft.py --tag aircraft_10x6_new --workers 7 --max-calls 140 --live
```

仅对未完成的同一运行使用相同参数并加 `--resume`。保持仓库版本、清单、运行路径、参数和密钥来源一致。本次已完成的实验不需要重启。新的独立进化重复还应当变更搜索种子，现有启动器固定为 42。
