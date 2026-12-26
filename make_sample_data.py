# -*- coding: utf-8 -*-
"""生成一套**合成**的模拟数据，让仓库在没有原始行情文件时也能跑通全流程。

注意：这里的数据是按因子结构人为模拟的，只用于验证代码可运行，
        不能用于任何实证结论。真实数据请按 data/README.md 说明自行准备。

用法：python make_sample_data.py [输出目录，默认 ./data]
"""
import os
import sys
import numpy as np
import pandas as pd

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
os.makedirs(OUT, exist_ok=True)

rng = np.random.default_rng(20261226)
months = pd.period_range('2021-11', '2026-11', freq='M').astype(str).tolist()
T = len(months)
N = 40

# ---- 市场因子：年化约 4%、波动 18% ----
rm = rng.normal(0.003, 0.052, T)
rm = np.clip(rm, -0.20, 0.20)

# ---- 无风险利率：月度 0.11% 左右 ----
rf_dec = rng.normal(0.0011, 0.0002, T).clip(0.0002, 0.003)

# ---- 个股：ret = a + b*rm + s*SMB + h*HML + e ----
smb = rng.normal(-0.006, 0.030, T)
hml = rng.normal(-0.010, 0.028, T)

rows = []
codes = [f'{i:06d}' for i in range(1, N + 1)]
bm = rng.uniform(0.15, 1.20, N)          # 账面市值比，决定 HML 暴露
size = rng.uniform(4.5e6, 8.0e7, N)      # 流通市值（千元）
for j, code in enumerate(codes):
    b = rng.uniform(0.6, 1.5)
    s = -0.6 if size[j] < np.median(size) else 0.5
    h = 0.7 if bm[j] > 0.7 else (-0.5 if bm[j] < 0.35 else 0.05)
    for t, m in enumerate(months):
        r = 0.002 + b * rm[t] + s * smb[t] + h * hml[t] + rng.normal(0, 0.055)
        rows.append([code, m, round(size[j] * np.exp(rng.normal(0, 0.08)), 2), round(r, 6)])
stk = pd.DataFrame(rows, columns=['stkcd', 'Trdmnt', 'Msmvosd', 'Mretwd'])

# ---- 市场组合：3 条记录（type=1/5/10），只用 5=综合A股 ----
mkt = pd.concat([
    pd.DataFrame({'Markettype': 1, 'Trdmnt': months, 'Mretwd': rm * 0.9}),
    pd.DataFrame({'Markettype': 5, 'Trdmnt': months, 'Mretwd': rm}),
    pd.DataFrame({'Markettype': 10, 'Trdmnt': months, 'Mretwd': rm * 1.1}),
], ignore_index=True)

# ---- 无风险利率：按月给出日频记录 ----
rf = pd.DataFrame({
    'NRIcode': 'NRI01',
    'Clsdt': [f'{m}-15' for m in months],
    'NRI01': np.round(rf_dec * 100, 4),
})

# ---- 所有者权益：每季一报，Typrep=A 为合并报表 ----
q = pd.period_range('2021-09', '2026-09', freq='Q')
accper = [p.end_time.strftime('%Y-%m-%d') for p in q]
eq_rows = []
for j, code in enumerate(codes):
    for a in accper:
        eq_rows.append([code, f'公司{code}', a, 'A',
                        round(bm[j] * size[j] * 1000 * rng.normal(1, 0.02), 2)])
equity = pd.DataFrame(eq_rows, columns=['Stkcd', 'ShortName', 'Accper', 'Typrep', 'A002000000'])


def dump(df, fname, cn_header):
    """按原始格式落盘：前 3 行为变量名 / 中文名 / 单位，第 4 行起是数据。"""
    k = len(df.columns)
    hdr = pd.DataFrame([[cn_header] * k, ['-'] * k], columns=df.columns)
    out = pd.concat([hdr, df], ignore_index=True)
    out.to_excel(os.path.join(OUT, fname), index=False, header=True)
    print('写出', fname, df.shape)


dump(stk, '个股_合并.xlsx', ['证券代码', '交易月份', '流通市值(千元)', '月收益率'])
dump(mkt, '实验2市场.xlsx', ['市场类型', '交易月份', '月收益率'])
dump(rf, '实验2无风险利率.xlsx', ['利率代码', '日期', '月度化利率(%)'])
dump(equity, '实验4所有者权益.xlsx', ['证券代码', '证券简称', '会计期间', '报表类型', '所有者权益合计(元)'])
print('\n合成数据已生成于', OUT)
