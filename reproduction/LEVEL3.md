# Aircraft Landing · 官方 Level 3 小规模实验

对应 [REPRODUCE.md](../REPRODUCE.md) 的 Level 3 small demo。沿用问题合约，重新生成 3 个算法，进化 1 轮，每次求解预算 6 秒，3 个开发实例、2 个测试实例。当前默认直连 OpenAI 官方 API，模型调用会计费。

## 启动

在项目根目录的 `.env` 中找到 `OPENAI_API_KEY=`，将 OpenAI 官方密钥填在等号右侧并保存。保留 `OPENROUTER_API_KEY` 原样。系统环境中的同名变量优先。密钥文件已由 Git 忽略，请勿分享此文件。账户需要有可用的 API 额度以及模型调用权限。

在 LACE 根目录下的 PowerShell 中检查配置。此命令不调用模型，只检查密钥格式，不验证余额或权限。

```powershell
.\.venv\Scripts\python.exe reproduction\level3_demo.py --check
```

运行一次正式实验的命令如下，重跑会再次产生费用。

```powershell
.\.venv\Scripts\python.exe reproduction\level3_demo.py
```

[启动器](level3_demo.py) 读取本地配置后调用官方 [run_lace.py](../scripts/run_lace.py) 的 main 函数。[直连适配器](openai_client.py) 仅请求 `https://api.openai.com/v1/chat/completions`，不会向 OpenRouter 发送 OpenAI 密钥。没有修改仓库的提示词、算子、评估器和 MILP 选择逻辑。核心参数如下。

```text
--problem aircraft_landing --N 3 --I-iter 1 --T-max 6 --n-train 3 --n-test 2
```

[OpenAI 停用公告](https://developers.openai.com/api/docs/deprecations) 列出的 `o3-mini` 停用日期为 2026-10-23。因此此次使用 [GPT-5.4 mini](https://developers.openai.com/api/docs/models/gpt-5.4-mini)，每次最多 8192 个生成 token，未传入 temperature。首次使用 medium 时连续三次在返回正文前用完额度，当前默认推理强度改为 low。若再次出现无正文的长度截断，后续请求会切到 none，再次出现则终止。成功运行全程使用 low。该实验用于复现流程，模型不同于论文主实验和官方指南默认示例。为避免持续付费重试，直连示例默认上限为 20 次逻辑调用，SDK 对暂时性故障可额外重试两次。调用上限不等于固定费用上限。

## 本次实测与离线复核

见 [Level 3 实测报告](../runs/aircraft_landing/level3_openai_20261222T033430_127037Z/analysis/REPORT.md)。本次成功运行使用 `--provider openai --effort low --max-calls 16`，实际调用 8 次。下列命令读取已有结果，不发送模型请求。

```powershell
$run = 'runs/aircraft_landing/level3_openai_20261222T033430_127037Z'
.\.venv\Scripts\python.exe reproduction/audit_level3.py $run
```

追加 `--compare-initial` 可在尚未补测时将初始组合放到同一测试集上独立评估。若存在补测记录则直接使用。单独运行 `reproduction/check_level3_tool.py $run` 会重测本次最终组合中的第 3 个算法，覆盖补充对照记录，不改动主实验结果。

每次使用独立的 `runs/aircraft_landing/level3_openai_<UTC时间>/` 目录，避免重跑覆盖。除官方初始组合、迭代记录、最终组合和 history.json 外，启动器额外保存不含密钥的参数文件 demo_args.json、模型用量 usage.json 和原始测试返回值 test_results.json。后者包含两行三列的测试罚分矩阵、各次状态与测试 CPI，无需二次评估。

如需恢复指南的 OpenRouter 示例，需另外配置该平台密钥，并显式传入 `--provider openrouter`，使用官方默认模型或 `LACE_MODEL`。不进行自动切换。

## 直连接口离线测试

执行 `.\.venv\Scripts\python.exe -m pytest reproduction/test_level3_openai.py -q`。测试用模拟 HTTP 响应检查接口请求和用量统计、认证失败时停止和日志脱敏、密钥类型隔离。端到端测试用固定的简单候选代码调用原始算法流程，使用临时目录。测试通过不代表实际 API 账户已认证，也不代表使用真实模型完成了实验。

## 离线预检结果

以下数据只检查运行环境。使用仓库预置的前 6 个算法作为候选，不涉及模型生成、修复或进化。运行 `.\.venv\Scripts\python.exe reproduction\level3_preflight.py` 可复查。

| 检查项 | 本次结果 |
|---|---|
| 合约单元测试 | 16 项通过，排除需要联网的集成测试 |
| 官方评估子进程 | 18 次开发评估和 6 次测试评估全部成功 |
| 互补选择 | 从 6 个算法中选出 01、03、04，枚举全部 20 种组合核对了目标值 |
| 开发实例 | airland1.txt 的索引 0、1、2，最低罚分 700、90、0 |
| 测试实例 | airland2.txt 的索引 0、1，最低罚分 1480、210，均可行 |
| CPI | 开发集 263.3333，测试集 845，表示逐实例最低罚分的算术平均值 |

官方示例按文件优先级、大小、名称和实例索引顺序取前 5 个实例，前三个用于开发、后两个用于测试。这 5 个实例在 instances.json 中均标为 train。因此不能将这两个测试实例与 Phase 0 的 15 个 test 条目混同，也不能把离线预检当作 Level 3 的生成结果。

查看[预检数据](../results/level3/offline_preflight.json)、[合约测试日志](../results/level3/contract_tests.log)和[客户端检查日志](../results/level3/client_check.log)。
