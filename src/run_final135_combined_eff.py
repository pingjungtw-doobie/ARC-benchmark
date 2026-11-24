"""
FINAL N=135 -- combined efficiency model:  WAB-AQ ~ global_eff + language_eff.

Tests, per modality, which efficiency scope retains a unique (partial) effect on
WAB-AQ when both are entered together.  Standardised so the two betas are directly
comparable.  Also reports the global<->language collinearity (r, VIF) so the
partial effects can be read correctly.

Efficiency read from $ARC_OUT/_efficiency_cache_N135.csv.  Outputs -> $ARC_OUT (default ./results/)
"""
import os
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests

from posthoc_common import load_all

OUT = os.environ.get('ARC_OUT', 'results')
DATA = os.environ.get('ARC_DATA', 'data')
os.makedirs(OUT, exist_ok=True)
EXCLUDE = ['sub-M2016', 'sub-M2082', 'sub-M2208', 'sub-M2221', 'sub-M2298']
MODALITIES = ['DTI_count', 'DTI_fa', 'rsfMRI', 'LQT']
DISPLAY = {'DTI_count': 'SL-count', 'DTI_fa': 'FA', 'rsfMRI': 'rs-fMRI', 'LQT': 'LQT'}
CACHE = f'{OUT}/_efficiency_cache_N135.csv'


def star(p):
    return '*' if p < .05 else 'ns'


D = load_all(DATA, exclude=EXCLUDE)
d135 = D['d140'].copy()
_c = pd.read_csv(CACHE)
assert list(_c['raw_id']) == list(d135['raw_id']), 'cache/subject mismatch'
for mod in MODALITIES:
    d135[f'langeff_{mod}'] = _c[f'langeff_{mod}'].values
    d135[f'globeff_{mod}'] = _c[f'globeff_{mod}'].values
N = len(d135)
print(f'N = {N}\n')

rows = []
for mod in MODALITIES:
    df = pd.DataFrame({'WAB_AQ': d135['wab_aq'].values,
                       'glob': d135[f'globeff_{mod}'].values,
                       'lang': d135[f'langeff_{mod}'].values}).dropna()
    z = (df - df.mean()) / df.std()

    # single-predictor standardised betas (== Pearson r) for reference
    b_g_only = sm.OLS(z['WAB_AQ'], sm.add_constant(z['glob'])).fit()
    b_l_only = sm.OLS(z['WAB_AQ'], sm.add_constant(z['lang'])).fit()

    # combined standardised model
    m = sm.OLS(z['WAB_AQ'], sm.add_constant(z[['glob', 'lang']])).fit()
    ci_g = m.conf_int().loc['glob']; ci_l = m.conf_int().loc['lang']

    r_gl = stats.pearsonr(df['glob'], df['lang'])[0]
    vif = 1.0 / (1.0 - r_gl ** 2)   # 2-predictor VIF (same for both)

    rows.append({
        'Modality': DISPLAY[mod], 'n': int(len(df)),
        'r(glob,lang)': r_gl, 'VIF': vif,
        'beta_glob_alone': b_g_only.params['glob'],
        'beta_lang_alone': b_l_only.params['lang'],
        'beta_glob': m.params['glob'], 'glob_CI_lo': ci_g[0], 'glob_CI_hi': ci_g[1],
        'p_glob': m.pvalues['glob'],
        'beta_lang': m.params['lang'], 'lang_CI_lo': ci_l[0], 'lang_CI_hi': ci_l[1],
        'p_lang': m.pvalues['lang'],
        'R2_combined': m.rsquared, 'residual_SE': np.sqrt(m.mse_resid)})

t = pd.DataFrame(rows)
t['p_glob_FDR'] = multipletests(t['p_glob'], method='fdr_bh')[1]
t['p_lang_FDR'] = multipletests(t['p_lang'], method='fdr_bh')[1]
t['retains'] = ['language' if pl < .05 and pg >= .05 else
                'global' if pg < .05 and pl >= .05 else
                'both' if pg < .05 and pl < .05 else 'neither'
                for pg, pl in zip(t['p_glob_FDR'], t['p_lang_FDR'])]

t.to_csv(f'{OUT}/analysis2c_combined_efficiency.csv', index=False)
with pd.ExcelWriter(f'{OUT}/analysis2c_combined_efficiency.xlsx') as xw:
    t.to_excel(xw, sheet_name='combined', index=False)


def f(v):
    return f'{v:.3g}' if abs(v) < 1e-3 else f'{v:.3f}'


print('COMBINED MODEL  (standardised):  WAB-AQ ~ global_eff + language_eff')
print('betas are directly comparable; p_*_FDR = Benjamini-Hochberg across 4 modalities.\n')
for _, r in t.iterrows():
    print(f"--- {r['Modality']}  (n={r['n']}, R2={f(r['R2_combined'])}, "
          f"r(glob,lang)={f(r['r(glob,lang)'])}, VIF={f(r['VIF'])}) ---")
    print(f"    alone:    global beta={f(r['beta_glob_alone'])}   "
          f"language beta={f(r['beta_lang_alone'])}")
    print(f"    together: global beta={f(r['beta_glob'])} "
          f"[{f(r['glob_CI_lo'])}, {f(r['glob_CI_hi'])}]  "
          f"p_FDR={f(r['p_glob_FDR'])} ({star(r['p_glob_FDR'])})")
    print(f"              lang   beta={f(r['beta_lang'])} "
          f"[{f(r['lang_CI_lo'])}, {f(r['lang_CI_hi'])}]  "
          f"p_FDR={f(r['p_lang_FDR'])} ({star(r['p_lang_FDR'])})")
    print(f"    => retains unique effect: {r['retains'].upper()}\n")

print(f'Saved -> {OUT}/analysis2c_combined_efficiency.(csv|xlsx)')
