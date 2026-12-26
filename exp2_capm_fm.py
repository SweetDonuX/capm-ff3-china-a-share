# -*- coding: utf-8 -*-
"""实验二：Fama-MacBeth 两阶段 CAPM 检验。

第一步 时间序列回归估计个股 β，按 β 分五组构建等权组合；
第二步 逐月横截面回归 (Rp-Rf) = γ0 + γ1·βp，对 γ 序列做 t 检验。
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

from common import save, load_all, panel, ols, nw_se, jb_test, white_test, bg_test, stars, OUT

plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

N_FORM = 30          # 估计期月数
N_GROUP = 5


def main():
    stk, rm, rf, eq, months = load_all()
    R, MV = panel(stk)
    R = R.loc[months].dropna(axis=1)                  # 61 个月完整样本
    rmex = (rm - rf).loc[months]
    form, test = months[:N_FORM], months[N_FORM:]
    ex = R.sub(rf.loc[R.index], axis=0)               # 个股超额收益

    # ---------- 第一步：个股 β ----------
    beta = pd.Series({c: ols(ex.loc[form, c], rmex.loc[form])['b'][1] for c in ex.columns})
    r2_1st = pd.Series({c: ols(ex.loc[form, c], rmex.loc[form])['r2'] for c in ex.columns})

    beta_all = pd.Series({c: ols(ex[c], rmex)['b'][1] for c in ex.columns})
    r2_all = pd.Series({c: ols(ex[c], rmex)['r2'] for c in ex.columns})
    alpha_all = pd.Series({c: ols(ex[c], rmex)['b'][0] for c in ex.columns})

    # ---------- 分组与组合收益 ----------
    lab = pd.qcut(beta.rank(method='first'), N_GROUP, labels=[f'G{i}' for i in range(1, N_GROUP + 1)]).astype(str)
    port = ex.T.groupby(lab.values).mean().T
    gbeta = beta.groupby(lab.values).mean()

    rows, diag = [], []
    for g in port.columns:
        y = port.loc[test, g].values
        r = ols(y, rmex.loc[test].values, ['MKT'])
        jb, jbp, sw, ku = jb_test(r['resid'])
        lm_w, p_w = white_test(r['resid'], rmex.loc[test].values)
        lm_b, p_b = bg_test(r['resid'], rmex.loc[test].values, 1)
        rows.append([g, int((lab == g).sum()), round(gbeta[g], 3),
                     round(port.loc[test, g].mean() * 100, 3), round(port.loc[test, g].std() * 100, 2),
                     round(r['b'][0] * 100, 3), round(r['t'][0], 2), stars(r['p'][0]),
                     round(r['b'][1], 3), round(r['t'][1], 2), round(r['r2'], 3)])
        diag.append([g, round(jb, 2), round(jbp, 3), round(sw, 2), round(ku, 2),
                     round(lm_w, 2), round(p_w, 3), round(lm_b, 2), round(p_b, 3)])
    tab1 = pd.DataFrame(rows, columns=['组合', 'N', 'β(估计期)', '平均超额收益(%)', '标准差(%)',
                                       'Jensen α(%)', 't(α)', '显著性', 'β(检验期)', 't(β)', 'R²'])
    tab_diag = pd.DataFrame(diag, columns=['组合', 'JB', 'JB_p', '偏度', '超额峰度',
                                           'White_LM', 'White_p', 'BG_LM', 'BG_p'])

    # ---------- 第二步：横截面回归 ----------
    g0, g1, g2 = [], [], []
    for t in test:
        r = ols(port.loc[t].values, gbeta.loc[port.columns].values, ['β'])
        g0.append(r['b'][0]); g1.append(r['b'][1]); g2.append(r['r2'])
    g0, g1 = np.array(g0), np.array(g1)

    def summ(x, name):
        se = x.std(ddof=1) / np.sqrt(len(x))
        return [name, round(x.mean() * 100 if 'α' in name or 'γ0' in name else x.mean(), 4),
                round(se * 100 if 'α' in name or 'γ0' in name else se, 4),
                round(x.mean() / se, 2), round(2 * stats.t.sf(abs(x.mean() / se), len(x) - 1), 3)]

    diff = g1 - rmex.loc[test].values
    tab2 = pd.DataFrame([summ(g0, 'γ0(截距,%)'), summ(g1, 'γ1(每单位β,小数)'),
                         summ(rmex.loc[test].values, '市场超额收益(对照,小数)')],
                        columns=['参数', '均值', '标准误', 't值', 'p值'])
    se_d = diff.std(ddof=1) / np.sqrt(len(diff))
    tab2.loc[len(tab2)] = ['γ1−市场超额收益(小数)', round(diff.mean(), 4), round(se_d, 4),
                           round(diff.mean() / se_d, 2), round(2 * stats.t.sf(abs(diff.mean() / se_d), len(diff) - 1), 3)]

    # 全样本复算
    g1_all = []
    port_all = ex.T.groupby(lab.values).mean().T
    for t in months:
        g1_all.append(ols(port_all.loc[t].values, gbeta.loc[port_all.columns].values)['b'][1])
    g1_all = np.array(g1_all)

    tab3 = pd.DataFrame({'月份': test, 'γ0': np.round(g0, 6), 'γ1': np.round(g1, 6),
                         '横截面R²': np.round(g2, 4), '市场超额收益': np.round(rmex.loc[test].values, 6)})

    summary = pd.DataFrame({
        '指标': ['股票数', '月数', '估计期', '检验期', '个股β均值', 'β>1占比', '首阶段平均R²',
                 '全样本γ1均值', '全样本γ1_t', 'γ1>0月份占比', '横截面R²均值'],
        '数值': [R.shape[1], len(months), f'{form[0]}~{form[-1]}', f'{test[0]}~{test[-1]}',
                 round(beta_all.mean(), 3), round((beta_all > 1).mean(), 3), round(r2_all.mean(), 3),
                 round(g1_all.mean(), 4), round(g1_all.mean() / (g1_all.std(ddof=1) / np.sqrt(len(g1_all))), 2),
                 round((g1 > 0).mean(), 2), round(np.mean(g2), 3)]})

    with pd.ExcelWriter(f'{OUT}/实验2_回归系数表.xlsx') as w:
        summary.to_excel(w, '00_样本概览', index=False)
        tab1.to_excel(w, '01_分组与组合回归', index=False)
        tab2.to_excel(w, '02_横截面回归摘要', index=False)
        tab3.to_excel(w, '03_逐月γ序列', index=False)
        tab_diag.to_excel(w, '04_残差诊断', index=False)

    # ---------- 残差图 ----------
    fig, axes = plt.subplots(2, N_GROUP, figsize=(15, 6))
    for j, g in enumerate(port.columns):
        y = port.loc[test, g].values
        r = ols(y, rmex.loc[test].values, ['MKT'])
        axes[0, j].scatter(r['fitted'] * 100, r['resid'] * 100, s=22, alpha=.75, color='#3b6ea5')
        axes[0, j].axhline(0, color='k', lw=.8)
        axes[0, j].set_title(f'{g}：残差 vs 拟合值', fontsize=10)
        axes[0, j].set_xlabel('拟合值(%)', fontsize=9); axes[0, j].set_ylabel('残差(%)', fontsize=9)
        stats.probplot(r['resid'], dist='norm', plot=axes[1, j])
        axes[1, j].set_title(f'{g}：Q-Q（JB p={jb_test(r["resid"])[1]:.2f}）', fontsize=10)
        axes[1, j].set_xlabel('理论分位数', fontsize=9); axes[1, j].set_ylabel('样本分位数', fontsize=9)
    fig.suptitle('实验二 五组组合 CAPM 回归残差诊断（检验期 31 个月）', fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save(fig, '实验2_残差诊断')
    plt.close(fig)

    print(tab1.to_string(index=False))
    print(tab2.to_string(index=False))
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
