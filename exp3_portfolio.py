# -*- coding: utf-8 -*-
"""实验三：20 只股票的最大夏普组合、有效前沿与 CAPM 检验。"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
from scipy.optimize import minimize

from common import save, load_all, panel, ols, nw_se, jb_test, white_test, bg_test, stars, OUT

plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

N_FORM = 30
TOP_N = 20
W_MIN, W_MAX = 0.01, 0.10


def max_sharpe(mu, S, rf_m, bounds, w0=None):
    n = len(mu)
    w0 = np.ones(n) / n if w0 is None else w0
    f = lambda w: -(w @ mu - rf_m) / np.sqrt(w @ S @ w)
    res = minimize(f, w0, bounds=bounds, method='SLSQP',
                   constraints=[{'type': 'eq', 'fun': lambda w: w.sum() - 1}],
                   options={'maxiter': 800, 'ftol': 1e-12})
    return res.x


def min_var_at(mu, S, target, bounds):
    n = len(mu)
    f = lambda w: w @ S @ w
    cons = [{'type': 'eq', 'fun': lambda w: w.sum() - 1},
            {'type': 'eq', 'fun': lambda w: w @ mu - target}]
    res = minimize(f, np.ones(n) / n, bounds=bounds, constraints=cons, method='SLSQP',
                   options={'maxiter': 800, 'ftol': 1e-14})
    return res.x if res.success else None


def jk_test(r1, r2):
    """Jobson-Korkie(Memmel 修正) 夏普比率差异检验。"""
    r1, r2 = np.asarray(r1), np.asarray(r2)
    T = len(r1)
    sr1, sr2 = r1.mean() / r1.std(ddof=1), r2.mean() / r2.std(ddof=1)
    rho = np.corrcoef(r1, r2)[0, 1]
    v = (2 * (1 - rho) + 0.5 * (sr1 ** 2 + sr2 ** 2 - 2 * sr1 * sr2 * rho ** 2)) / T
    z = (sr1 - sr2) / np.sqrt(v)
    return sr1, sr2, z, 2 * stats.norm.sf(abs(z))


def main():
    stk, rm, rf, eq, months = load_all()
    R, MV = panel(stk)
    R = R.loc[months].dropna(axis=1)
    rmex = (rm - rf).loc[months]
    form, test = months[:N_FORM], months[N_FORM:]
    rf_f, rf_t = rf.loc[form].mean(), rf.loc[test].mean()

    # ---------- 选股：估计期夏普前 20 ----------
    mu_f, sd_f = R.loc[form].mean(), R.loc[form].std()
    sharpe = (mu_f - rf_f) / sd_f
    codes = list(sharpe.sort_values(ascending=False).head(TOP_N).index)

    Xf = R.loc[form, codes].values
    mu_v, S = Xf.mean(axis=0), np.cov(Xf.T)
    w = max_sharpe(mu_v, S, rf_f, [(W_MIN, W_MAX)] * TOP_N)

    port = pd.Series(R.loc[months, codes].values @ w, index=months)
    ex_p = port - rf.loc[months]

    # ---------- 有效前沿（20 只，long-only） ----------
    n = TOP_N
    m_all = R.loc[months, codes].mean().values
    S_all = np.cov(R.loc[months, codes].values.T)
    lo = min_var_at(m_all, S_all, m_all.min() * 0.999, [(0, 1)] * n)
    front = []
    for tgt in np.linspace(m_all.min(), m_all.max(), 45):
        x = min_var_at(m_all, S_all, tgt, [(0, 1)] * n)
        if x is not None:
            front.append([tgt * 12, np.sqrt(x @ S_all @ x) * np.sqrt(12)])
    front = np.array(front)

    w_tan = max_sharpe(m_all, S_all, rf.loc[months].mean(), [(0, 1)] * n)
    rng = np.random.default_rng(2024)
    rnd = rng.dirichlet(np.ones(n), 3000)
    rnd_m = rnd @ m_all * 12
    rnd_s = np.sqrt(np.einsum('ij,jk,ik->i', rnd, S_all, rnd)) * np.sqrt(12)

    # ---------- CAPM 检验 ----------
    reg = ols(ex_p.loc[test].values, rmex.loc[test].values, ['MKT'])
    nw = nw_se(ex_p.loc[test].values, rmex.loc[test].values, 3)
    jb, jbp, sk, ku = jb_test(reg['resid'])
    lm_w, p_w = white_test(reg['resid'], rmex.loc[test].values)
    lm_b, p_b = bg_test(reg['resid'], rmex.loc[test].values, 1)

    coef = pd.DataFrame({'变量': ['α(%)', 'β'],
                         '系数': [round(reg['b'][0] * 100, 4), round(reg['b'][1], 3)],
                         '标准误(OLS)': [round(reg['se'][0] * 100, 4), round(reg['se'][1], 3)],
                         't值': [round(reg['t'][0], 2), round(reg['t'][1], 2)],
                         'p值': [round(reg['p'][0], 4), round(reg['p'][1], 4)],
                         '显著性': [stars(reg['p'][0]), stars(reg['p'][1])],
                         '标准误(NW)': [round(nw[0] * 100, 4), round(nw[1], 3)],
                         't值(NW)': [round(reg['b'][0] / nw[0], 2), round(reg['b'][1] / nw[1], 2)]})

    sr_p, sr_m, z, z_p = jk_test(port.loc[test].values - rf_t, rmex.loc[test].values)
    stats_tab = pd.DataFrame({
        '指标': ['月均收益(%)', '年化收益(%)', '年化波动(%)', '夏普(年化)', 'β(检验期)', 'R²',
                 '实际月均超额(%)', 'CAPM隐含超额(%)', 'α(%/月)', 't(α)', 'JB_p', 'White_p', 'BG_p',
                 '夏普差异z', '夏普差异p'],
        '数值': [round(port.loc[test].mean() * 100, 3),
                 round(((1 + port.loc[test]).prod() ** (12 / len(test)) - 1) * 100, 2),
                 round(port.loc[test].std() * np.sqrt(12) * 100, 2),
                 round((port.loc[test].mean() - rf_t) / port.loc[test].std() * np.sqrt(12), 3),
                 round(reg['b'][1], 3), round(reg['r2'], 4),
                 round(ex_p.loc[test].mean() * 100, 3),
                 round(reg['b'][1] * rmex.loc[test].mean() * 100, 3),
                 round(reg['b'][0] * 100, 3), round(reg['t'][0], 2),
                 round(jbp, 3), round(p_w, 3), round(p_b, 3), round(z, 3), round(z_p, 3)]})

    wt = pd.DataFrame({'代码': [str(c).zfill(6) for c in codes], '权重': np.round(w, 4),
                       '估计期夏普': np.round(sharpe[codes].values, 3)}).sort_values('权重', ascending=False)

    with pd.ExcelWriter(f'{OUT}/实验3_组合与回归系数表.xlsx') as w_:
        wt.to_excel(w_, '01_权重', index=False)
        coef.to_excel(w_, '02_回归系数', index=False)
        stats_tab.to_excel(w_, '03_组合与检验统计', index=False)

    # ---------- 有效前沿图 ----------
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(rnd_s * 100, rnd_m * 100, s=6, c='#c9d6e3', alpha=.6, label='随机权重组合')
    ax.plot(front[:, 1] * 100, front[:, 0] * 100, color='#1f4e79', lw=2.2, label='有效前沿(20只,long-only)')
    ax.scatter(R.loc[months, codes].std().values * np.sqrt(12) * 100,
               R.loc[months, codes].mean().values * 12 * 100, s=26, c='#7f7f7f', label='个股')

    s_tan = np.sqrt(w_tan @ S_all @ w_tan) * np.sqrt(12)
    m_tan = w_tan @ m_all * 12
    ax.scatter(s_tan * 100, m_tan * 100, marker='*', s=260, c='#c00000', zorder=5, label='切点组合(最高夏普)')
    rf_ann = rf.loc[months].mean() * 12
    slope = (m_tan - rf_ann) / s_tan
    xs = np.linspace(0, 0.22, 50)
    ax.plot(xs * 100, (rf_ann + slope * xs) * 100, '--', color='#c00000', lw=1.2, label='资本市场线')

    ax.scatter(port.loc[months].std() * np.sqrt(12) * 100,
               port.loc[months].mean() * 12 * 100, marker='D', s=90, c='#2e7d32', zorder=5,
               label='本文组合(1%~10%约束)')
    ax.scatter(rm.loc[months].std() * np.sqrt(12) * 100, rm.loc[months].mean() * 12 * 100,
               marker='s', s=80, c='#ed7d31', zorder=5, label='市场组合(综合A股)')
    ax.set_xlabel('年化波动率(%)'); ax.set_ylabel('年化收益率(%)')
    ax.set_xlim(0, 30); ax.set_ylim(0, 45)
    ax.set_title('20 只股票的有效前沿、资本市场线与组合位置')
    ax.legend(fontsize=8, loc='upper left'); ax.grid(alpha=.3)
    fig.tight_layout(); save(fig, '实验3_有效前沿'); plt.close(fig)

    # ---------- 残差图 ----------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    axes[0].scatter(reg['fitted'] * 100, reg['resid'] * 100, s=26, c='#3b6ea5')
    axes[0].axhline(0, color='k', lw=.8)
    axes[0].set_title('残差 vs 拟合值'); axes[0].set_xlabel('拟合值(%)'); axes[0].set_ylabel('残差(%)')
    stats.probplot(reg['resid'], dist='norm', plot=axes[1])
    axes[1].set_title(f'Q-Q 图（JB p={jbp:.2f}）')
    axes[1].set_xlabel('理论分位数'); axes[1].set_ylabel('样本分位数')
    axes[2].plot(pd.to_datetime([t + '-01' for t in test]), reg['resid'] * 100, marker='o', ms=4, lw=1)
    axes[2].axhline(0, color='k', lw=.8); axes[2].set_title('残差时间序列')
    axes[2].tick_params(axis='x', rotation=45, labelsize=8)
    fig.suptitle('实验三 组合 CAPM 回归的残差诊断', fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94]); save(fig, '实验3_残差诊断'); plt.close(fig)

    print(wt.head(8).to_string(index=False))
    print(coef.to_string(index=False))
    print(stats_tab.to_string(index=False))


if __name__ == '__main__':
    main()
