# -*- coding: utf-8 -*-
"""实验五（附）：月度收益率的描述统计与正态性检验（JB）。

说明：报告中的 8 只股票（002384、300308、300394、300502、300750、600519、
688256、688498）只有 300308 在本次上传的个股文件里。脚本会自动检测，
不足 4 只时退化为“现有数据中 8 只示例股票”，并在输出中标注。
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

from common import save, load_all, panel, jb_test, OUT

plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

REPORT_TICKERS = {2384: '东山精密', 300308: '中际旭创', 300394: '天孚通信', 300502: '新易盛',
                  300750: '宁德时代', 600519: '贵州茅台', 688256: '寒武纪', 688498: '源杰科技'}
FALLBACK = {601988: '中国银行', 601088: '中国神华', 600026: '中远海能', 300308: '中际旭创',
            300364: '中文在线', 600750: '江中药业', 601328: '交通银行', 601288: '农业银行'}
START, END = '2023-01', '2026-11'


def main():
    stk, rm, rf, eq, months = load_all()
    R, MV = panel(stk)
    avail = {k: v for k, v in REPORT_TICKERS.items() if k in R.columns}
    if len(avail) >= 4:
        tickers = avail
    else:
        fb = {k: v for k, v in FALLBACK.items() if k in R.columns}
        pool = [c for c in R.columns if c not in fb]
        for c in pool[:max(0, 8 - len(fb))]:
            fb[c] = str(c).zfill(6)
        tickers = dict(list(fb.items())[:8])
    note = '报告原始8只' if len(avail) >= 4 else '示例8只（原始8只中仅300308在数据内）'
    R = R.loc[[m for m in months if START <= m <= END]]
    R = R[[c for c in tickers if c in R.columns]].dropna()

    port = R.mean(axis=1)
    rows, series = [], {}
    for c in list(R.columns) + ['PORT']:
        x = port.values if c == 'PORT' else R[c].values
        name = '等权组合' if c == 'PORT' else tickers[c]
        jb, p, sk, ku = jb_test(x)
        rows.append([name, round(x.mean() * 100, 2), round(x.std(ddof=1) * 100, 2),
                     round(x.var(ddof=1) * 1e4, 2), round(sk, 2), round(ku, 2),
                     round(jb, 2), round(p, 4), '拒绝' if p < 0.05 else '不拒绝'])
        series[name] = x
    tab = pd.DataFrame(rows, columns=['证券', '均值(%)', '标准差(%)', '方差(%²)', '偏度', '超额峰度', 'JB', 'p值', '正态性'])
    tab.to_excel(f'{OUT}/实验5_描述统计与JB检验.xlsx', index=False)

    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    names = list(series)[:8]
    for ax in axes.ravel()[len(names):]:
        ax.axis('off')
    for ax, nm in zip(axes.ravel(), names):
        x = series[nm] * 100
        ax.hist(x, bins=12, density=True, color='#9dbcd4', edgecolor='w')
        xs = np.linspace(x.min(), x.max(), 200)
        ax.plot(xs, stats.norm.pdf(xs, x.mean(), x.std(ddof=1)), color='#c00000', lw=1.4)
        ax.set_title(f'{nm}（JB p={jb_test(series[nm])[1]:.2f}）', fontsize=9)
        ax.tick_params(labelsize=8)
    fig.suptitle(f'月度收益率分布与正态密度（{START}~{END}，{note}）', fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save(fig, '实验5_收益率分布')
    plt.close(fig)

    print(tab.to_string(index=False))
    print('样本：', note, 'T =', len(R))


if __name__ == '__main__':
    main()
