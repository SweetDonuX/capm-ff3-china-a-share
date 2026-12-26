# 中国 A 股 CAPM / Fama-MacBeth / 三因子复现

392 只 A 股、2021-11 ~ 2026-11 共 61 个月的月度数据；OLS、Newey-West 标准误、Fama-MacBeth 两步全部手写，不依赖 statsmodels，每个系数都能被核对。

[![CI](https://github.com/SweetDonuX/capm-ff3-china-a-share/actions/workflows/ci.yml/badge.svg)](https://github.com/SweetDonuX/capm-ff3-china-a-share/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)

## 核心结果

| 模块 | 关键数字 |
|---|---|
| 实验二 Fama-MacBeth | γ₁ = 0.31%/月（t = 0.41），与市场溢价的差异 t = −0.43 → 风险价格与零无异，CAPM 被拒绝 |
| 实验三 最优组合 | α = 1.41%/月（t = 2.36），β = 0.30，年化 21.36%、波动 12.2%、夏普 1.567，夏普差异 z = 1.541（p = 0.123） |
| 实验四 三因子 | SMB −1.34%（t = −2.76）、HML −2.49%（t = −2.95），平均 R² 由 0.08 升至 0.21，单加 HML 即达 0.19 → HML 最有效 |
| 附 正态性 | 8 只中 3 只拒绝正态；中文在线因 2026-06 极端值 JB = 169 |

## 快速开始

```bash
pip install -r requirements.txt
python make_sample_data.py   # 可选：无原始数据时生成合成数据
python run_all.py            # 跑四个实验，打印系数表并写出 xlsx / png / svg
```

## 文件

- `common.py`：数据读取、OLS、Newey-West 标准误、JB / White / BG 检验、嵌套 F 检验
- `exp2_capm_fm.py`、`exp3_portfolio.py`、`exp4_ff3.py`、`exp5_normality.py`：四个实验
- `run_all.py`：一键复现；`make_sample_data.py`：生成合成数据
- `docs/figures/`：结果图（SVG）；`docs/reports/`：实验报告说明

## 数据

原始行情与财务数据来自 CSMAR / Wind，因版权限制不入库。个股、市场组合、无风险利率、所有者权益四张表的字段口径见 `data/README.md`。

## 已知差异

实验二报告表 1 的「平均超额收益」列，在已扣除无风险利率的组合收益上又减了一次 rf，五组各低估约 0.09 个百分点；本仓库输出正确口径，标准差、Jensen α 与 R² 不变，结论不变。

---

MIT License · 课程：证券投资模拟交易实验
