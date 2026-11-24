"""
FINAL N=135 -- reporting tables for ANALYSIS 2 and ANALYSIS 3.

For each regression reports:  beta, 95% CI, residual standard error, R^2,
raw p, and FDR (Benjamini-Hochberg) corrected p.

Efficiency is read from the cached file written by run_final135_regressions.py
($ARC_OUT/_efficiency_cache_N135.csv), so no Floyd-Warshall recompute is needed.

Outputs -> $ARC_OUT (default ./results/)
  analysis2_beta_table.csv / .xlsx
  analysis3_beta_table.csv / .xlsx
"""
import warnings
warnings.filterwarnings('ignore')
import os
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.anova import anova_lm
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


# ----- load behaviour (N=135) + cached efficiency ------------------------------
print('Loading behaviour (N=135) and cached efficiency ...')
D = load_all(DATA, exclude=EXCLUDE)
d135 = D['d140'].copy()
_c = pd.read_csv(CACHE)
assert list(_c['raw_id']) == list(d135['raw_id']), 'cache/subject mismatch'
for mod in MODALITIES:
    d135[f'langeff_{mod}'] = _c[f'langeff_{mod}'].values
    d135[f'globeff_{mod}'] = _c[f'globeff_{mod}'].values
N = len(d135)
print(f'  N = {N}')


# ==========================================================================
#  ANALYSIS 2 : simple linear regression  WAB-AQ ~ efficiency
# ==========================================================================
rows2 = []
for mod in MODALITIES:
    for key, scope in [('globeff', 'Global efficiency'),
                       ('langeff', 'Language-network efficiency')]:
        df = pd.DataFrame({'eff': d135[f'{key}_{mod}'].values,
                           'WAB_AQ': d135['wab_aq'].values}).dropna()
        x, y = df['eff'].values, df['WAB_AQ'].values
        m = sm.OLS(y, sm.add_constant(x)).fit()   # WAB_AQ ~ const + eff
        beta = m.params[1]                         # unstandardised slope
        ci_lo, ci_hi = m.conf_int(alpha=0.05)[1]   # 95% CI of slope
        std_beta = np.sign(beta) * np.sqrt(m.rsquared)   # == Pearson r
        rows2.append({
            'Modality': DISPLAY[mod], 'Scope': scope, 'n': int(len(x)),
            'beta': beta, 'CI95_low': ci_lo, 'CI95_high': ci_hi,
            'std_beta': std_beta,
            'residual_SE': np.sqrt(m.mse_resid),
            'R2': m.rsquared, 'p_value': m.pvalues[1]})

t2 = pd.DataFrame(rows2)
t2['p_FDR'] = multipletests(t2['p_value'], method='fdr_bh')[1]
t2['sig_FDR'] = [star(p) for p in t2['p_FDR']]


# ==========================================================================
#  ANALYSIS 3 : hierarchical lesion control (language efficiency)
#  block1 = lesion covariate(s);  block2 adds LangEff.  Beta = std beta of LangEff.
# ==========================================================================
rows3 = []
for mod in MODALITIES:
    df3 = pd.DataFrame({'WAB_AQ': d135['wab_aq'].values,
                        'LangEff': d135[f'langeff_{mod}'].values,
                        'LesionVolume': d135['lesion_volume'].values,
                        'fROI_Lesion': d135['froi_lesion_load'].values}).dropna()
    z = (df3 - df3.mean()) / df3.std()
    for block1, name in [(['LesionVolume'], 'TotalLesionVolume'),
                         (['fROI_Lesion'], 'fROI_Lesion'),
                         (['LesionVolume', 'fROI_Lesion'], 'Total+fROI')]:
        X1 = sm.add_constant(df3[block1]); m1 = sm.OLS(df3['WAB_AQ'], X1).fit()
        X2 = sm.add_constant(df3[block1 + ['LangEff']]); m2 = sm.OLS(df3['WAB_AQ'], X2).fit()
        aov = anova_lm(m1, m2)
        p_change = aov['Pr(>F)'].iloc[1]
        # standardised block-2 model -> std beta of LangEff + its 95% CI
        m2z = sm.OLS(z['WAB_AQ'], sm.add_constant(z[block1 + ['LangEff']])).fit()
        ci = m2z.conf_int(alpha=0.05).loc['LangEff']
        rows3.append({
            'Modality': DISPLAY[mod], 'Control block': name,
            'beta_std_LangEff': m2z.params['LangEff'],
            'CI95_low': ci[0], 'CI95_high': ci[1],
            'SE_beta': m2z.bse['LangEff'],
            'residual_SE': np.sqrt(m2.mse_resid),   # WAB-AQ units, block-2 model
            'R2_block1': m1.rsquared, 'R2_block2': m2.rsquared,
            'delta_R2': m2.rsquared - m1.rsquared,
            'F_change': aov['F'].iloc[1], 'p_change': p_change})

t3 = pd.DataFrame(rows3)
t3['p_FDR'] = multipletests(t3['p_change'], method='fdr_bh')[1]
t3['sig_FDR'] = [star(p) for p in t3['p_FDR']]


# ----- save --------------------------------------------------------------------
t2.to_csv(f'{OUT}/analysis2_beta_table.csv', index=False)
t3.to_csv(f'{OUT}/analysis3_beta_table.csv', index=False)
with pd.ExcelWriter(f'{OUT}/analysis2_beta_table.xlsx') as xw:
    t2.to_excel(xw, sheet_name='analysis2', index=False)
with pd.ExcelWriter(f'{OUT}/analysis3_beta_table.xlsx') as xw:
    t3.to_excel(xw, sheet_name='analysis3', index=False)


def show(df, cols, floats):
    d = df.copy()
    for c in floats:
        d[c] = d[c].map(lambda v: f'{v:.3g}' if abs(v) < 1e-3 or abs(v) >= 1e4
                        else f'{v:.3f}')
    return d[cols].to_string(index=False)


print('\n================ ANALYSIS 2  (WAB-AQ ~ efficiency) ================')
print('FDR (Benjamini-Hochberg) correction across the 8 regressions in the table.')
print(show(t2, ['Modality', 'Scope', 'n', 'beta', 'CI95_low', 'CI95_high',
                'residual_SE', 'R2', 'p_value', 'p_FDR', 'sig_FDR'],
          ['beta', 'CI95_low', 'CI95_high', 'residual_SE', 'R2', 'p_value', 'p_FDR']))

print('\n============ ANALYSIS 3  (hierarchical: +LangEff over lesion) ============')
print('beta = standardised beta of language efficiency in the block-2 model.')
print('FDR (Benjamini-Hochberg) correction across the 12 delta-R^2 tests.')
print(show(t3, ['Modality', 'Control block', 'beta_std_LangEff', 'CI95_low',
                'CI95_high', 'residual_SE', 'R2_block2', 'delta_R2',
                'p_change', 'p_FDR', 'sig_FDR'],
          ['beta_std_LangEff', 'CI95_low', 'CI95_high', 'residual_SE',
           'R2_block2', 'delta_R2', 'p_change', 'p_FDR']))

print(f'\nSaved -> {OUT}/analysis2_beta_table.(csv|xlsx), {OUT}/analysis3_beta_table.(csv|xlsx)')
