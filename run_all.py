# -*- coding: utf-8 -*-
"""一键复现四个实验的核心运算。"""
import importlib
import traceback

for mod in ['exp2_capm_fm', 'exp3_portfolio', 'exp4_ff3', 'exp5_normality']:
    print('=' * 60)
    print('运行', mod)
    try:
        importlib.import_module(mod).main()
    except Exception:
        traceback.print_exc()
