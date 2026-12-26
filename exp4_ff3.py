# -*- coding: utf-8 -*-
"""实验四：三因子模型检验（2×3 分组构造 SMB/HML，六只股票回归）。"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

from common import save, load_all, panel, ols, nw_se, jb_test, white_test, bg_test, f_nested, stars, OUT

plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

SIX = {601988: '中国银行', 601088: '中国神华', 600026: '中远海能',
       300308: '中际旭创', 300364: '中文在线', 600750: '江中药业'}
LAG_M = 3          # 账面价值滞后月数


def build_bm(stk, eq, months):
    """每月取滞后 3 个月可得的最新一期合并所有者权益，BM = 权益 / 流通市值。"""
    out = {}
    for mm in months:
        cut = pd.Timestamp(year=int(mm[:4]), month=int(mm[5:]), day=1) + pd.offsets.MonthEnd(0) - pd.DateOffset(months=LAG_M)
        out[mm] = eq[eq.accper <= cut].sort_values('accper').groupby('stkcd').tail(1).set_index('stkcd').equity
    rows = []
    for mm in months:
        s = stk[stk.m == mm]
        tmp = pd.DataFrame({'stkcd': s.stkcd.values, 'ret': s.ret.values, 'mv': s.mv.values})
        tmp['equity'] = tmp.stkcd.map(out[mm])
        tmp = tmp.dropna()
        if tmp.empty:
            continue
        tmp['bm'] = tmp.equity / tmp.mv
        lo, hi = tmp.bm.quantile([0.01, 0.99])
        tmp['bm'] = tmp.bm.clip(lo, hi)
        rows.append(tmp.assign(m=mm))
    pan = pd.concat(rows)
    return pan[pan.bm > 0]


def build_factors(pan, rmex):
    def fac(g):
        sz = g.mv.median()
        q30, q70 = g.bm.quantile([0.3, 0.7])
        S = np.where(g.mv <= sz, 'S', 'B')
        V = np.where(g.bm >= q70, 'H', np.where(g.bm <= q30, 'L', 'N'))
        o = {}
        for k, a, b in [('SH', 'S', 'H'), ('SN', 'S', 'N'), ('SL', 'S', 'L'),
                        ('BH', 'B', 'H'), ('BN', 'B', 'N'), ('BL', 'B', 'L')]:
            o[k] = g.ret[(S == a) & (V == b)].mean()
        return pd.Series(o)
    F = pan.groupby('m').apply(fac)
    F['MKT'] = rmex.loc[F.index].values
    F['SMB'] = (F.SH + F.SN + F.SL) / 3 - (F.BH + F.BN + F.BL) / 3
    F['HML'] = (F.SH + F.BH) / 2 - (F.SL + F.BL) / 2
    return F


def main():
    stk, rm, rf, eq, months = load_all()
    rmex = (rm - rf).loc[months]
    pan = build_bm(stk, eq, months)
    ms = sorted(pan.m.unique())
    F = build_factors(pan, rmex).loc[ms]

    R = stk.pivot_table(index='m', columns='stkcd', values='ret').loc[ms]
    ex = R.sub(rf.loc[ms], axis=0)

    # 若原始六只未全部提供（例如换成合成数据做 CI），自动改用现有样本中市值最大的股票补齐
    six = {k: v for k, v in SIX.items() if k in R.columns}
    n0 = len(six)
    if n0 < 6:
        rank = R.notna().sum().sort_values(ascending=False)
        pool = [c for c in rank.index if c not in six and c in R.columns]
        for c in pool[:6 - len(six)]:
            six[c] = str(c).zfill(6) + '(替代)'
        print(f'[提示] 原始六只仅 {n0} 只可得，已用 {6-n0} 只替代股票补齐')
    SIX.clear(); SIX.update(six)

    def tstat(x):
        return x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))

    fstat = pd.DataFrame({
        '因子': ['MKT', 'SMB', 'HML'],
        '月均收益(%)': [round(F[f].mean() * 100, 3) for f in ['MKT', 'SMB', 'HML']],
        '标准差(%)': [round(F[f].std() * 100, 2) for f in ['MKT', 'SMB', 'HML']],
        't值': [round(tstat(F[f]), 2) for f in ['MKT', 'SMB', 'HML']],
        't值(NW)': [round(F[f].mean() / nw_se(F[f].values, np.zeros((len(F), 0)), 3)[0], 2)
                    for f in ['MKT', 'SMB', 'HML']],
        '年化收益(%)': [round(((1 + F[f]).prod() ** (12 / len(F)) - 1) * 100, 2) for f in ['MKT', 'SMB', 'HML']],
        '偏度': [round(stats.skew(F[f]), 2) for f in ['MKT', 'SMB', 'HML']],
        'JB_p': [round(jb_test(F[f])[1], 3) for f in ['MKT', 'SMB', 'HML']]})

    # ---------- 六只股票回归 ----------
    rows, coefs = [], []
    for c, nm in SIX.items():
        y = ex.loc[ms, c].values
        r3 = ols(y, np.column_stack([F.MKT.values, F.SMB.values, F.HML.values]), ['MKT', 'SMB', 'HML'])
        r1 = ols(y, F.MKT.values, ['MKT'])
        nw = nw_se(y, np.column_stack([F.MKT.values, F.SMB.values, F.HML.values]), 3)
        jb, jbp, sk, ku = jb_test(r3['resid'])
        lm_w, p_w = white_test(r3['resid'], np.column_stack([F.MKT.values, F.SMB.values, F.HML.values]))
        lm_b, p_b = bg_test(r3['resid'], np.column_stack([F.MKT.values, F.SMB.values, F.HML.values]), 1)
        Fst, pF = f_nested(r1['r2'], r3['r2'], 2, r3['T'], r3['K'])
        rows.append([nm, int(c), round(r3['b'][1], 2), stars(r3['p'][1]), round(r3['b'][2], 2), stars(r3['p'][2]),
                     round(r3['b'][3], 2), stars(r3['p'][3]),
                     round(r3['b'][0] * 100, 2), round(r3['t'][0], 2), stars(r3['p'][0]),
                     round(r1['r2'], 2), round(r3['r2'], 2), round(Fst, 2), round(pF, 4)])
        for i, lab in enumerate(r3['labels']):
            coefs.append([nm, lab, round(r3['b'][i] * (100 if i == 0 else 1), 4),
                          round(r3['se'][i] * (100 if i == 0 else 1), 4),
                          round(r3['t'][i], 2), round(r3['p'][i], 4), stars(r3['p'][i]),
                          round(nw[i] * (100 if i == 0 else 1), 4),
                          round(r3['b'][i] / nw[i], 2)])
    tab = pd.DataFrame(rows, columns=['股票', '代码', 'b', '显著性b', 's', '显著性s', 'h', '显著性h',
                                      'α(%)', 't(α)', '显著性α', 'R²(CAPM)', 'R²(FF3)', 'F(s=h=0)', 'p_F'])
    coef_tab = pd.DataFrame(coefs, columns=['股票', '变量', '系数', '标准误', 't值', 'p值', '显著性',
                                            'NW标准误', 'NW_t值'])

    # 增量解释力：MKT / MKT+SMB / MKT+HML / FF3
    inc = []
    for c, nm in SIX.items():
        y = ex.loc[ms, c].values
        r = [ols(y, F.MKT.values)['r2'],
             ols(y, np.column_stack([F.MKT.values, F.SMB.values]))['r2'],
             ols(y, np.column_stack([F.MKT.values, F.HML.values]))['r2'],
             ols(y, np.column_stack([F.MKT.values, F.SMB.values, F.HML.values]))['r2']]
        inc.append([nm] + [round(x, 3) for x in r] + [round(r[2] - r[0], 3), round(r[1] - r[0], 3)])
    inc_tab = pd.DataFrame(inc, columns=['股票', 'R²(MKT)', 'R²(MKT+SMB)', 'R²(MKT+HML)', 'R²(FF3)',
                                         'ΔR²(HML)', 'ΔR²(SMB)'])

    sig = {'b': (tab['显著性b'] != '').sum(), 's': (tab['显著性s'] != '').sum(), 'h': (tab['显著性h'] != '').sum()}
    summary = pd.DataFrame({'项目': ['股票数', '月数', '区间', '平均R²(CAPM)', '平均R²(FF3)',
                                    'b显著只数', 's显著只数', 'h显著只数',
                                    '单加HML平均R²', '单加SMB平均R²',
                                    'HML月均(%)/t', 'SMB月均(%)/t', 'MKT月均(%)/t'],
                            '数值': [pan.stkcd.nunique(), len(ms), f'{ms[0]}~{ms[-1]}',
                                     round(tab['R²(CAPM)'].mean(), 3), round(tab['R²(FF3)'].mean(), 3),
                                     sig['b'], sig['s'], sig['h'],
                                     round(inc_tab['R²(MKT+HML)'].mean(), 3),
                                     round(inc_tab['R²(MKT+SMB)'].mean(), 3),
                                     f"{F.HML.mean()*100:.2f} / {tstat(F.HML):.2f}",
                                     f"{F.SMB.mean()*100:.2f} / {tstat(F.SMB):.2f}",
                                     f"{F.MKT.mean()*100:.2f} / {tstat(F.MKT):.2f}"]})

    with pd.ExcelWriter(f'{OUT}/实验4_三因子系数表.xlsx') as w_:
        summary.to_excel(w_, '00_概览', index=False)
        fstat.to_excel(w_, '01_因子收益', index=False)
        tab.to_excel(w_, '02_六股回归汇总', index=False)
        coef_tab.to_excel(w_, '03_系数明细', index=False)
        inc_tab.to_excel(w_, '04_增量解释力', index=False)

    # ---------- 因子累计收益图 ----------
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for f, c in [('MKT', '#1f4e79'), ('SMB', '#c00000'), ('HML', '#2e7d32')]:
        ax.plot(range(len(F)), (1 + F[f]).cumprod() * 100, lw=1.8, color=c,
                label=f'{f}（月均{F[f].mean()*100:.2f}%，t={tstat(F[f]):.2f}）')
    ax.set_xticks(range(0, len(F), 6))
    ax.set_xticklabels(F.index[::6], rotation=45, fontsize=8)
    ax.axhline(100, color='k', lw=.8)
    ax.set_ylabel('累计净值（期初=100）'); ax.set_title('三因子累计收益：HML 单边下行最明显')
    ax.legend(fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout(); save(fig, '实验4_因子累计收益'); plt.close(fig)

    # ---------- 残差图 ----------
    fig, axes = plt.subplots(2, 6, figsize=(17, 6))
    for j, (c, nm) in enumerate(SIX.items()):
        y = ex.loc[ms, c].values
        r3 = ols(y, np.column_stack([F.MKT.values, F.SMB.values, F.HML.values]), ['MKT', 'SMB', 'HML'])
        axes[0, j].scatter(r3['fitted'] * 100, r3['resid'] * 100, s=18, c='#3b6ea5', alpha=.75)
        axes[0, j].axhline(0, color='k', lw=.8)
        axes[0, j].set_title(nm, fontsize=9); axes[0, j].set_xlabel('拟合值(%)', fontsize=8)
        axes[0, j].set_ylabel('残差(%)', fontsize=8)
        stats.probplot(r3['resid'], dist='norm', plot=axes[1, j])
        axes[1, j].set_title(f'Q-Q（JB p={jb_test(r3["resid"])[1]:.2f}）', fontsize=9)
        axes[1, j].set_xlabel('理论分位数', fontsize=8); axes[1, j].set_ylabel('样本分位数', fontsize=8)
    fig.suptitle('实验四 六只股票三因子回归的残差诊断（上：残差 vs 拟合值；下：Q-Q）', fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94]); save(fig, '实验4_残差诊断'); plt.close(fig)

    print(tab.to_string(index=False))
    print(fstat.to_string(index=False))
    print(inc_tab.to_string(index=False))


if __name__ == '__main__':
    main()
