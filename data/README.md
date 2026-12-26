# 数据目录

原始数据来自 CSMAR / Wind，因版权原因不入库（`.gitignore` 已屏蔽 `data/*.xlsx`）。把下面四个文件放进本目录，即可 `python run_all.py` 跑出与报告一致的数值。

| 文件名 | 必需字段 | 说明 |
|---|---|---|
| `个股_合并.xlsx` | `Stkcd, Trdmnt, Msmvosd, Mretwd` | 个股月度面板，一行一只股票一个月 |
| `实验2市场.xlsx` | `Markettype, Trdmnt, Mretwd` | 只取 `Markettype=5`（综合 A 股，流通市值加权） |
| `实验2无风险利率.xlsx` | `NRIcode, Clsdt, NRI01` | 月度化利率（%），脚本按月日均值 / 100 转小数 |
| `实验4所有者权益.xlsx` | `Stkcd, Accper, Typrep, A002000000` | 只取 `Typrep=A`（合并报表），单位元 → 千元 |

原始文件的统一格式：前 3 行分别是英文变量名、中文变量名、单位，第 4 行起才是数据；`common._read()` 用 `header=None, skiprows=3` 读取，请保持该表头结构。

口径要点：

- BM = 所有者权益合计（千元）/ 当月流通市值（千元）
- 账面价值滞后 3 个月取最新一期可得报表
- BM 做 1% / 99% 分位缩尾

## 没有数据也想跑

```bash
python make_sample_data.py     # 生成合成数据到本目录
python run_all.py              # 能跑通，但数值无实证含义
```
