# -*- coding: utf-8 -*-
"""公共模块：数据读取、OLS、稳健标准误与残差诊断。

数据目录默认 ./data，可用环境变量 REPRO_DATA 覆盖。
四份 Excel 的原始格式：前 3 行是变量名、中文名、单位，第 4 行起为数据。
"""
import os
import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get('REPRO_DATA', os.path.join(HERE, 'data'))
OUT = os.environ.get('REPRO_OUT', os.path.join(HERE, 'outputs'))
os.makedirs(OUT, exist_ok=True)


def _read(fname, names):
    df = pd.read_excel(os.path.join(DATA, fname), header=None, skiprows=3)
    df.columns = names
    return df


def load_all():
    """返回 (个股面板, 市场月收益, 无风险利率, 所有者权益, 月份列表)。"""
    stock_file = '个股_合并.xlsx' if os.path.exists(os.path.join(DATA, '个股_合并.xlsx')) else '实验2个股.xlsx'
    stk = _read(stock_file, ['stkcd', 'm', 'mv', 'ret'])
    stk['m'] = stk.m.astype(str)

    mkt = _read('实验2市场.xlsx', ['type', 'm', 'ret'])
    mkt['m'] = mkt.m.astype(str)
    rm = mkt[mkt.type == 5].set_index('m').ret.rename('rm')      # 5 = 综合A股

    rf = _read('实验2无风险利率.xlsx', ['code', 'date', 'rf'])
    rf['m'] = pd.to_datetime(rf.date).dt.strftime('%Y-%m')
    rf = (rf.groupby('m').rf.mean() / 100).rename('rf')          # 月度化利率(%) -> 小数

    eq = None
    p = os.path.join(DATA, '实验4所有者权益.xlsx')
    if os.path.exists(p):
        eq = _read('实验4所有者权益.xlsx', ['stkcd', 'name', 'accper', 'typrep', 'equity'])
        eq = eq[eq.typrep == 'A'].copy()                         # A = 合并报表
        eq['accper'] = pd.to_datetime(eq.accper)
        eq['equity'] = eq.equity / 1000.0                        # 元 -> 千元（与流通市值同单位）

    months = sorted(stk.m.unique())
    return stk, rm, rf, eq, months


def panel(stk):
    R = stk.pivot_table(index='m', columns='stkcd', values='ret')
    MV = stk.pivot_table(index='m', columns='stkcd', values='mv')
    return R, MV


def ols(y, X, names=None):
    """带截距 OLS。X 为一维或二维数组。"""
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    T, k = X.shape
    A = np.column_stack([np.ones(T), X])
    b = np.linalg.lstsq(A, y, rcond=None)[0]
    e = y - A @ b
    s2 = e @ e / (T - k - 1)
    cov = s2 * np.linalg.inv(A.T @ A)
    se = np.sqrt(np.diag(cov))
    t = b / se
    p = 2 * stats.t.sf(np.abs(t), T - k - 1)
    r2 = 1 - e @ e / ((y - y.mean()) @ (y - y.mean()))
    r2a = 1 - (1 - r2) * (T - 1) / (T - k - 1)
    lab = ['α'] + list(names or [f'x{i}' for i in range(1, k + 1)])
    return dict(b=b, se=se, t=t, p=p, r2=r2, r2adj=r2a, resid=e, fitted=A @ b,
                cov=cov, T=T, K=k + 1, labels=lab)


def nw_se(y, X, lags=3):
    """Newey-West(HAC) 标准误，用于月度收益率的序列相关修正。"""
    y = np.asarray(y, float); X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    T = len(y)
    A = np.column_stack([np.ones(T), X])
    b = np.linalg.lstsq(A, y, rcond=None)[0]
    e = y - A @ b
    Ainv = np.linalg.inv(A.T @ A)
    S = (A * e[:, None]).T @ (A * e[:, None])
    for L in range(1, lags + 1):
        w = 1 - L / (lags + 1)
        Ga = (A[L:] * e[L:, None]).T @ (A[:-L] * e[:-L, None])
        S += w * (Ga + Ga.T)
    cov = Ainv @ S @ Ainv
    return np.sqrt(np.diag(cov))


def jb_test(x):
    x = np.asarray(x, float)
    n = len(x)
    s = stats.skew(x, bias=False)
    k = stats.kurtosis(x, bias=False)          # 超额峰度
    jb = n / 6 * (s ** 2 + k ** 2 / 4)
    return float(jb), float(stats.chi2.sf(jb, 2)), float(s), float(k)


def white_test(resid, X):
    """White 异方差检验：辅助回归 e² ~ 1 + x + x²，LM = n·R² ~ χ²(k)。"""
    e2 = np.asarray(resid, float) ** 2
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    A = np.column_stack([np.ones(len(e2)), X, X ** 2])
    b = np.linalg.lstsq(A, e2, rcond=None)[0]
    fit = A @ b
    r2 = 1 - ((e2 - fit) @ (e2 - fit)) / ((e2 - e2.mean()) @ (e2 - e2.mean()))
    lm = len(e2) * r2
    return float(lm), float(stats.chi2.sf(lm, A.shape[1] - 1))


def bg_test(resid, X, order=1):
    """Breusch-Godfrey 序列相关检验（order 阶）。"""
    e = np.asarray(resid, float)
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    T = len(e)
    lags = np.column_stack([e[order - i - 1:T - i - 1] for i in range(order)])
    A = np.column_stack([np.ones(T - order), X[order:], lags])
    y = e[order:]
    b = np.linalg.lstsq(A, y, rcond=None)[0]
    fit = A @ b
    r2 = 1 - ((y - fit) @ (y - fit)) / ((y - y.mean()) @ (y - y.mean()))
    lm = (T - order) * r2
    return float(lm), float(stats.chi2.sf(lm, order))


def f_nested(r2_r, r2_u, q, T, K_u):
    """嵌套模型 F 检验：H0 为 q 个新增变量联合为零。"""
    F = ((r2_u - r2_r) / q) / ((1 - r2_u) / (T - K_u))
    return float(F), float(stats.f.sf(F, q, T - K_u))


def save(fig, name):
    """同时输出 png（放进报告）与 svg（README 里矢量引用）。"""
    fig.savefig(os.path.join(OUT, name + '.png'), dpi=160)
    fig.savefig(os.path.join(OUT, name + '.svg'))


def stars(p):
    return '**' if p < 0.01 else '*' if p < 0.05 else '†' if p < 0.10 else ''


def coef_table(res, digits=3, pct=()):
    """把 ols() 结果整理成系数表；pct 中列出需要按百分数展示的系数下标。"""
    rows = []
    for i, lab in enumerate(res['labels']):
        v = res['b'][i] * (100 if i in pct else 1)
        se = res['se'][i] * (100 if i in pct else 1)
        rows.append([lab, round(v, digits), round(se, digits), round(res['t'][i], 2),
                     round(res['p'][i], 4), stars(res['p'][i])])
    return pd.DataFrame(rows, columns=['变量', '系数', '标准误', 't值', 'p值', '显著性'])


def add_constant_free_fit(y, X):
    """无截距回归（用于某些横截面设定，备用）。"""
    y = np.asarray(y, float); X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    return b, e


if __name__ == '__main__':
    # 自检：单独运行本文件时只做一次体检，不产生 figures
    import warnings; warnings.filterwarnings('ignore')
    print('数据目录:', DATA)
    stk, rm, rf, eq, months = load_all()
    print(f'个股面板   : {len(stk)} 行, {stk.stkcd.nunique()} 只, {len(months)} 个月 '
          f'({months[0]} ~ {months[-1]})')
    print(f'综合A股收益: {len(rm)} 个月 | 无风险利率: {len(rf)} 个月 '
          f'(均值 {rf.mean()*100:.3f}%/月)')
    print(f'所有者权益 : {0 if eq is None else len(eq)} 行')

    R, MV = panel(stk)
    code = R.notna().sum().idxmax()
    d = pd.concat([R[code].rename('ret'), rm.rename('rm'), rf.rename('rf')], axis=1).dropna()
    res = ols(d.ret - d.rf, d.rm - d.rf, names=['Rm-Rf'])
    print(f'\n[示例] {str(code).zfill(6)} 的 CAPM 回归（{res["T"]} 个月，α 为百分数）')
    print(coef_table(res, pct=(0,)).to_string(index=False))
    print(f'R² = {res["r2"]:.3f}')
    print('\n说明：本文件是公共模块，不自带流程；完整结果请运行 python run_all.py')
