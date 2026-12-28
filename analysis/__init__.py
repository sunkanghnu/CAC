# -*- coding: utf-8 -*-
"""analysis package: result statistics (no plotting).
- stability.py       MC/RC/DC ranking agreement (across models / FSR / datasets)
- separation.py      supervised/unsupervised separation P and mean difference
- vardecomp.py       2-way / 4-way variance decomposition
- overview.py        fig1 method-level Mean CAC / Mean ACC table
- rbp.py             fig5 RBP distribution stats
- fsr_sensitivity.py fig4 CAC across all FSR levels
- synthetic.py       fig6 synthetic-data GT agreement + Mean CAC
Single track: PRIMARY (FSR<=50%, first 5 levels) drives all stats/tables (standard filenames, no suffix);
FULLFSR (10%-90%, nine levels) only for the fig4 CAC/TA trend (*_fullfsr suffix).
Each statistic is one CSV with one build_* function; rerun via ``python -m analysis.rebuild <key>``.
"""
