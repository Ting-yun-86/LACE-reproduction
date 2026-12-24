# LACE 离线复现 · Phase 0

后续实验可直接查看 [Level 3 小规模示例](LEVEL3.md)、[Aircraft Landing 10 × 6 扩展实验](SCALE.md) 和 [扩展实验交互报告](../runs/aircraft_landing/aircraft_10x6_20261222_0540/analysis/Aircraft_Landing.html)。

最新的 [MILP 互补性选择消融说明](ABLATION.md) 和 [五种方法的交互对照](../runs/aircraft_landing/ablation_milp_10x6_20261222/Aircraft_Landing_MILP.html) 使用同一批 70 个算法，支持离线复算。

[互补性研究笔记](research/LACE_research.html) 将论文、源码与 32 次实际父代比较逐条对照，讨论选择稳定性、计算预算与下一步实验。[打印版](research/LACE_research.pdf) 和 [离线复算说明](research/README.md) 随附。

本轮只核验调度类数据，并评估作者发布的 Aircraft Landing 算法组合。不生成新算法，不使用 API。官方源码和数据保持不变。

## 本机环境

- 仓库 [PJ-NTU/LACE](https://github.com/PJ-NTU/LACE/tree/d772b74690075f641be8077e69748ec482e9febf)，提交 `d772b74690075f641be8077e69748ec482e9febf`。
- Windows x64，AMD Ryzen 7 9800X3D，Python 3.10.22。求解器使用 python-mip 1.15.0 随附的 CBC。论文采用 Gurobi 11.0。
- 虚拟环境位于 `.venv`，它依赖本项目的 `.local-tools/python`，请保留这两个目录。IDE 中选用 `.venv\Scripts\python.exe`。已安装依赖记录在 [requirements-win-py310.txt](requirements-win-py310.txt)。
- 环境与缓存不纳入 Git，`runs/` 和 `results/` 中的实验记录随仓库保存。要迁移到其他电脑，请在目标主机用 Python 3.10 创建新环境，执行 `python -m pip install -r reproduction/requirements-win-py310.txt`，另行复制需要的结果。

## PowerShell 复跑

以下命令从仓库根目录执行，无需激活环境。前两条 Python 脚本分别执行数据校验和作者的示例。

```powershell
Set-Location 'D:\Users\User\Desktop\Primary\LACE'
$python = '.\.venv\Scripts\python.exe'
$env:PYTHONUTF8 = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:LACE_NO_TOOLS = '0'
& $python -m pip check
& $python reproduction/verify_scheduling.py
& $python scripts/evaluate_portfolio.py --problem aircraft_landing --n-instances 3 --T-max 5
```

以下命令运行清单中标为 `test` 的 15 个实例，输出到新的目录。若目录已存在，脚本会停止以保护之前的结果。可将 `--workers` 改为 1 以串行运行。

```powershell
$out = "results/phase0/repeat_$(Get-Date -Format yyyyMMdd_HHmmss)"
& $python reproduction/aircraft_test.py --workers 5 --budget 10 --seed 42 --out $out
if ($LASTEXITCODE -eq 0) { & $python reproduction/check_aircraft.py $out }
```

只复核本次保存的方案时，执行 `& $python reproduction/check_aircraft.py`。此过程只调用原始评价函数，不重新求解。

## 数据与指标

- 校验按仓库 README 的 Scheduling 行选定 7 个问题。每个文件用对应的 `_cfg.load_data` 读取一次，再检查清单中每个 `case_idx` 的范围。通过校验表示能读取和定位数据，不代表每个问题均已求解。
- 官方示例按文件大小选 3 个文件，各取索引 0。本次是 `airland1.txt`、`airland2.txt`、`airland4.txt`，均标为 `train`。该脚本没有固定随机种子。
- 扩展实验按 `instances.json` 选择 Aircraft Landing 的 15 个 `test` 条目，保留原始索引。每个实例依次运行 10 个算法，最多同时跑 5 个实例。每次调用的 Python 和 NumPy 种子为 42 加上从 0 开始的运行序号。按墙钟时间停止搜索，重复运行的结果可能不同。
- `runs.csv` 记录每次求解的罚分、可行性、错误信息和用时。`over_budget` 标记实测时间超过 10 秒的运行。和官方示例相同，时间预算传给算法自行控制，不强制终止进程。
- `summary.csv` 中的 `best_penalty` 为可行解最小罚分，越小越好。`first_best` 为按编号最先达到该值的算法。`config_score` 使用仓库 `config.py` 的 `norm_score`，通常为参考罚分除以实际罚分。参考罚分为零时使用 1 / (1 + 实际罚分)。无可行解时本脚本记 0。
- `in_config_dev` 标出同时出现在 `config.py::get_dev()` 列表中的 6 个实例。仓库的两种划分有重叠，无法据此确认作者进化时实际使用的数据。本次结果只用于离线验证，不能直接与论文 36 问题的 Fig. 2 综合成绩比较。
- `solutions.json` 保存每个实例的一份最佳方案。复核脚本从磁盘读取这些方案，恢复整数飞机编号，用原始 `eval_func` 验证时间窗、跑道编号、间隔和总罚分，并与 10 次运行的最低可行罚分核对。

## 本次结果

调度类 82 个文件的 1,763 个实例全部通过校验。官方示例的 3 个实例均有可行解，最低罚分依次为 700、1,480、2,520。详见[校验日志](../results/phase0/scheduling.log)和[示例日志](../results/phase0/aircraft_demo.log)。

清单测试组的 15 个实例全部有可行解，保存的 15 份方案都通过了原始评价函数复核。150 次调用中 140 次返回可行解，10 次抛出异常，没有超过 10 秒预算的调用。8 个实例的罚分等于配置参考值，1 个低于参考值，6 个高于参考值。见[逐实例汇总](../results/phase0/aircraft_test/summary.csv)、[逐算法记录](../results/phase0/aircraft_test/runs.csv)和[降落方案](../results/phase0/aircraft_test/solutions.json)。

本组平均 `config_score` 为 0.872664。特别注意，`airland9.txt::1` 的实际罚分 514.41 低于配置参考值 573.25，仓库单向比值为 1.11438，超过了 1。它与论文 Fig. 2 的双向归一化口径不同。

### 第 8 个算法的异常复跑

原版 [heuristic_08.py 第 79 行](../problems/aircraft_landing/portfolio/heuristic_08.py#L79) 使用了未导入的 `math.exp`。10 次异常均来自这行代码。[诊断脚本](diagnose_08.py) 只给重新加载的函数在内存中补入 `math`，以相同种子和预算重跑 10 个失败项。10 次均得到可行解，没有降低原组合的最低罚分。结果[单独保存](../results/phase0/aircraft_test_diagnosis_08/reruns.csv)，未替换原始分数。

若要诊断另一次实验，请在完成上面的复跑后执行 `& $python reproduction/diagnose_08.py $out`。该脚本会为相应的实验目录建立带 `_diagnosis_08` 后缀的同级目录。
