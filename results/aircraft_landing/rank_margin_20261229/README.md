# LACE · Aircraft Landing 六组 MILP 选择对照

本目录只收录 2026 年 12 月 29 至 30 日完成的 R0、C4、R6、M1、M2、M3 实验。它是对 LACE 的独立复现和机制研究。官方选择器对应 [PJ-NTU/LACE 的 d772b74](https://github.com/PJ-NTU/LACE/tree/d772b74690075f641be8077e69748ec482e9febf)。

[阅读全文](REPORT.md) · [PDF 报告](RankMargin.pdf) · [下载交互报告](RankMargin.html) · [下载离线证据包](RankMargin_evidence.zip) · [校验清单](SHA256SUMS)

下载 HTML 后在本地打开，可选择候选池、切换外测集和计时规则，也可导出逐例成本。所有数据均在该文件内。

## 主要结论

三条新生成的官方进化轨迹 D、E、F 各有 10 个初始程序和 6 轮、每轮 10 个子代。六种规则共享相同的候选、输入、评分和每例时限。单子代为 180 次 11 选 10，整轮为 18 次 20 选 10。主分析 P34 每个程序使用官方 34 行开发数据，分别需要 374 和 680 条求解记录，选择本身的耗时另计。

盲测使用 36 张新时刻表，每张测试 3 种跑道配置。CPI 越低越好。大额退化以同一轮原组合为参照，统计单位为选择决策与案例的配对。

| 规则 | 单子代 CPI | 整轮 CPI | 整轮大额退化 / 1,944 |
| --- | ---: | ---: | ---: |
| R0 官方排名 MILP | **3,417.13** | **2,858.64** | 17 |
| C4 最优成员代价 | 3,431.00 | 3,029.04 | 25 |
| R6 前三名代价 | 3,433.39 | 2,957.93 | 25 |
| M1 名次和容差 1 点 | 3,418.71 | 2,863.39 | 8 |
| M2 名次和容差 2 点 | 3,420.06 | 2,865.04 | 9 |
| M3 容差 1 点并保护校准行 | 3,418.71 | 2,863.39 | 8 |

M1 比单子代 R6 低 14.68，比整轮 C4 低 165.66。分别去掉贡献最大的一个候选池、仍对三条轨迹等权时，差值缩小到 −0.20 和 +0.31。M3 在 198 个主候选池中与 M1 的名单一致。两者与 R0 的平均差很小，不能据此确认稳定优势。

![八个预设的配对比较及置信区间](figures/primary.png)

本实验固定了每轮官方父代。改进组的名单不传递给下一轮。统计区间只描述给定这三条轨迹时，重抽时刻表引起的波动。各外测集分别报告。

## 核查数据

| 要核查的内容 | 相关文件 |
| --- | --- |
| 主盲测及六组原始指标 | [8 个预设比较](tables/primary.csv) · [逐组指标](tables/arms.csv) · [逐轮曲线](figures/curves.png) |
| 不同计时规则、规模和分布 | [配对差值](tables/contrasts.csv) · [500 架案例](tables/stress_cases.csv) · [共同可行成本](tables/stress_arms.csv) |
| 退化保护与并列裁决 | [触发计数](tables/risk_in_band.csv) · [并列名单](tables/tie_summary.csv) · [退化明细](tables/risk_witness.csv) |
| 预算、求解与独立核验 | [输入预算](tables/input_budgets.csv) · [选择证书](tables/certificates.csv) · [运行状态](tables/bank_quality.csv) · [核验记录](validation.json) |

## 从冻结评分复算

下载 [证据包](RankMargin_evidence.zip) 和 [SHA-256 文件](RankMargin_evidence.zip.sha256)。证据包包含独立的目录结构和复算脚本。以下命令适用于 PowerShell，使用 CPython 3.10.22 和 NumPy 1.24.4 已通过验证。

```powershell
$expected = (Get-Content -LiteralPath .\RankMargin_evidence.zip.sha256 -Raw).Split(' ')[0]
$actual = (Get-FileHash -Algorithm SHA256 -LiteralPath .\RankMargin_evidence.zip).Hash
if ($actual -ne $expected) { throw "Archive checksum mismatch" }
Expand-Archive -LiteralPath .\RankMargin_evidence.zip -DestinationPath .\rank_margin_check
Set-Location -LiteralPath .\rank_margin_check
python -I -X utf8 -u reproduction/rank_margin/rebuild.py
```

复算覆盖 78,330 次统一求解记录、16,632 份名单（含历史缓存复算）、194,040 项决策级 CPI 及 8 项主比较。复算不需要联网、模型密钥或执行生成的算法。证据包不含生成的程序正文、原始提示和模型回复。生成辅助文件变动与断点恢复的记录见报告末页。
