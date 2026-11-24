"""
FINAL N=135 -- Analysis 5: formal test that the LQT-WAB-AQ association is
stronger than that of every other modality.

Each modality's efficiency is measured on the SAME 135 subjects and correlated
with the SAME outcome (WAB-AQ), so r(WAB, LQT) and r(WAB, X) are *dependent,
overlapping* correlations.  Independent-sample tests (Fisher z between groups)
are invalid here; the tests below account for the dependence via r(LQT, X).

For each scope (language-network, global efficiency) and each competitor
X in {SL-count, FA, rs-fMRI}, H1: |rho(WAB, LQT)| > |rho(WAB, X)|  (one-sided).

  A. Williams' t (Steiger, 1980, recommended form)  -- dependent overlapping r
  B. Zou (2007) 95% CI for r(WAB,LQT) - r(WAB,X)    -- dependent overlapping r
  C. Paired subject bootstrap (BCa, 10 000 resamples) of the same difference
     (distribution-free; does not assume bivariate normality)
  D. Nested incremental-R2 F tests (asymmetric dominance):
       D1  WAB ~ X + LQT  vs  WAB ~ X     -> does LQT add over X?
       D2  WAB ~ LQT + X  vs  WAB ~ LQT   -> does X add over LQT?
     LQT dominates X if D1 is significant and D2 is not.
  E. Vuong (1989) non-nested likelihood-ratio test  WAB~LQT  vs  WAB~X,
     plus AIC difference / Akaike weight for LQT.

Competitor correlations are sign-aligned (|r|), so a negative r(WAB, X) is not
counted as a "win" for LQT just because of its sign.

Multiplicity: Holm across the 3 competitors within each scope and test.  The
global claim "LQT > ALL others" is an intersection-union test: it holds at
alpha only if each of the 3 pairwise tests rejects at alpha, so Holm is
conservative here (Berger, 1982).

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
TARGET = 'LQT'
COMPETITORS = ['DTI_count', 'DTI_fa', 'rsfMRI']
DISPLAY = {'DTI_count': 'SL-count', 'DTI_fa': 'FA', 'rsfMRI': 'rs-fMRI', 'LQT': 'LQT'}
SCOPES = {'language': ('langeff', 'Language-network efficiency'),
          'global': ('globeff', 'Global efficiency')}
CACHE = f'{OUT}/_efficiency_cache_N135.csv'
N_BOOT = 10_000
SEED = 20260710


# ---------------------------------------------------------------------------
# Dependent overlapping correlations: r12 = r(y, a), r13 = r(y, b), r23 = r(a, b)
# ---------------------------------------------------------------------------
def williams_t(r12, r13, r23, n):
    """Williams' t (Steiger 1980, eq. 7); df = n - 3.  One-sided p for r12 > r13."""
    detR = 1 - r12**2 - r13**2 - r23**2 + 2 * r12 * r13 * r23
    rbar = (r12 + r13) / 2
    t = (r12 - r13) * np.sqrt(((n - 1) * (1 + r23)) /
                              (2 * ((n - 1) / (n - 3)) * detR + rbar**2 * (1 - r23)**3))
    return t, stats.t.sf(t, n - 3)


def fisher_ci(r, n, alpha=0.05):
    z, se = np.arctanh(r), 1 / np.sqrt(n - 3)
    q = stats.norm.ppf(1 - alpha / 2)
    return np.tanh(z - q * se), np.tanh(z + q * se)


def zou_ci(r12, r13, r23, n, alpha=0.05):
    """Zou (2007) CI for r12 - r13 with overlapping, dependent correlations."""
    l1, u1 = fisher_ci(r12, n, alpha)
    l2, u2 = fisher_ci(r13, n, alpha)
    c = (((r23 - 0.5 * r12 * r13) * (1 - r12**2 - r13**2 - r23**2) + r23**3) /
         ((1 - r12**2) * (1 - r13**2)))
    d = r12 - r13
    lo = d - np.sqrt((r12 - l1)**2 + (u2 - r13)**2 - 2 * c * (r12 - l1) * (u2 - r13))
    hi = d + np.sqrt((u1 - r12)**2 + (r13 - l2)**2 - 2 * c * (u1 - r12) * (r13 - l2))
    return lo, hi


# ---------------------------------------------------------------------------
# Regression-based comparisons
# ---------------------------------------------------------------------------
def ols(y, X):
    return sm.OLS(y, sm.add_constant(X)).fit()


def pointwise_loglik(m):
    """Gaussian per-observation log-likelihood at the MLE of sigma^2."""
    s2 = np.mean(m.resid**2)
    return -0.5 * np.log(2 * np.pi * s2) - m.resid**2 / (2 * s2)


def vuong(m1, m2):
    """Vuong non-nested test (equal #params -> no correction).  One-sided p: m1 better."""
    d = pointwise_loglik(m1) - pointwise_loglik(m2)
    z = d.sum() / (np.sqrt(len(d)) * d.std(ddof=1))
    return z, stats.norm.sf(z)


def star(p):
    return '*' if p < .05 else 'ns'


# ---------------------------------------------------------------------------
D = load_all(DATA, exclude=EXCLUDE)
d135 = D['d140'].copy()
_c = pd.read_csv(CACHE)
assert list(_c['raw_id']) == list(d135['raw_id']), 'cache/subject mismatch'
rng = np.random.default_rng(SEED)

rows = []
for scope, (prefix, scope_label) in SCOPES.items():
    df = pd.DataFrame({'y': d135['wab_aq'].values,
                       **{m: _c[f'{prefix}_{m}'].values for m in [TARGET] + COMPETITORS}}
                      ).dropna()
    n = len(df)
    z = (df - df.mean()) / df.std()
    m_T = ols(z['y'], z[[TARGET]])
    r_T = stats.pearsonr(df['y'], df[TARGET])[0]

    for X in COMPETITORS:
        r_X_raw = stats.pearsonr(df['y'], df[X])[0]
        sgn = np.sign(r_X_raw) if r_X_raw != 0 else 1.0
        xs = sgn * df[X]                         # sign-aligned competitor
        r_X = abs(r_X_raw)
        r_TX = stats.pearsonr(df[TARGET], xs)[0]

        # A + B
        t_w, p_w = williams_t(r_T, r_X, r_TX, n)
        z_lo, z_hi = zou_ci(r_T, r_X, r_TX, n)

        # C: paired bootstrap (subjects resampled jointly)
        yv, tv, xv = df['y'].values, df[TARGET].values, xs.values

        def diff(idx):
            idx = idx.astype(int)
            return (np.corrcoef(yv[idx], tv[idx])[0, 1] -
                    np.corrcoef(yv[idx], xv[idx])[0, 1])
        bres = stats.bootstrap((np.arange(n),), diff, n_resamples=N_BOOT,
                               method='BCa', vectorized=False, random_state=rng)
        boot = bres.bootstrap_distribution
        p_boot = (np.sum(boot <= 0) + 1) / (len(boot) + 1)

        # D: nested incremental R2
        m_X = ols(z['y'], z[[X]])
        m_both = ols(z['y'], z[[TARGET, X]])
        F1, pF1, _ = m_both.compare_f_test(m_X)   # LQT over X
        F2, pF2, _ = m_both.compare_f_test(m_T)   # X over LQT

        # E: non-nested
        v_z, v_p = vuong(m_T, m_X)
        dAIC = m_X.aic - m_T.aic
        w_T = 1 / (1 + np.exp(-dAIC / 2))

        rows.append({
            'Scope': scope_label, 'Competitor': DISPLAY[X], 'n': n,
            'r_LQT': r_T, 'r_comp': r_X_raw, 'r_comp_abs': r_X, 'r(LQT,comp)': r_TX,
            'diff_r': r_T - r_X,
            'Williams_t': t_w, 'df': n - 3, 'p_Williams': p_w,
            'Zou_CI_lo': z_lo, 'Zou_CI_hi': z_hi,
            'boot_CI_lo': bres.confidence_interval.low,
            'boot_CI_hi': bres.confidence_interval.high, 'p_boot': p_boot,
            'R2_LQT': m_T.rsquared, 'R2_comp': m_X.rsquared, 'R2_both': m_both.rsquared,
            'dR2_LQT_over_comp': m_both.rsquared - m_X.rsquared, 'F_LQT_over_comp': F1,
            'p_LQT_over_comp': pF1,
            'dR2_comp_over_LQT': m_both.rsquared - m_T.rsquared, 'F_comp_over_LQT': F2,
            'p_comp_over_LQT': pF2,
            'Vuong_z': v_z, 'p_Vuong': v_p, 'dAIC(comp-LQT)': dAIC, 'Akaike_w_LQT': w_T,
        })

t = pd.DataFrame(rows)
for col in ['p_Williams', 'p_boot', 'p_LQT_over_comp', 'p_comp_over_LQT', 'p_Vuong']:
    t[col + '_Holm'] = t.groupby('Scope')[col].transform(
        lambda p: multipletests(p, method='holm')[1])
t['LQT_dominates'] = (t['p_LQT_over_comp_Holm'] < .05) & (t['p_comp_over_LQT_Holm'] >= .05)

summary = []
for scope_label, g in t.groupby('Scope', sort=False):
    summary.append({
        'Scope': scope_label,
        'max_p_Williams_Holm': g['p_Williams_Holm'].max(),
        'max_p_boot_Holm': g['p_boot_Holm'].max(),
        'max_p_Vuong_Holm': g['p_Vuong_Holm'].max(),
        'all_Zou_CI_exclude_0': bool((g['Zou_CI_lo'] > 0).all()),
        'all_boot_CI_exclude_0': bool((g['boot_CI_lo'] > 0).all()),
        'LQT_dominates_all': bool(g['LQT_dominates'].all()),
    })
s = pd.DataFrame(summary)
s['LQT_stronger_than_all'] = ((s['max_p_Williams_Holm'] < .05) &
                              (s['max_p_boot_Holm'] < .05) & s['all_Zou_CI_exclude_0'])

t.to_csv(f'{OUT}/analysis5_lqt_superiority.csv', index=False)
s.to_csv(f'{OUT}/analysis5_lqt_superiority_summary.csv', index=False)
with pd.ExcelWriter(f'{OUT}/analysis5_lqt_superiority.xlsx') as xw:
    t.to_excel(xw, sheet_name='pairwise', index=False)
    s.to_excel(xw, sheet_name='summary', index=False)


# ---------------------------------------------------------------------------
def f(v):
    return f'{v:.3g}' if abs(v) < 1e-3 else f'{v:.3f}'


print(f'ANALYSIS 5 -- is LQT-WAB-AQ association stronger than every other modality? '
      f'(N={t["n"].iloc[0]})')
print('One-sided H1: |r(WAB,LQT)| > |r(WAB,X)|.  p = Holm across 3 competitors.\n')
for scope_label, g in t.groupby('Scope', sort=False):
    print(f'=== {scope_label}   r(WAB,LQT) = {f(g["r_LQT"].iloc[0])} ===')
    for _, r in g.iterrows():
        print(f"  vs {r['Competitor']:<8} r={f(r['r_comp'])}  r(LQT,X)={f(r['r(LQT,comp)'])}  "
              f"diff={f(r['diff_r'])}")
        print(f"     Williams t({r['df']})={f(r['Williams_t'])}  p={f(r['p_Williams_Holm'])} "
              f"({star(r['p_Williams_Holm'])})   Zou 95% CI [{f(r['Zou_CI_lo'])}, "
              f"{f(r['Zou_CI_hi'])}]")
        print(f"     bootstrap BCa 95% CI [{f(r['boot_CI_lo'])}, {f(r['boot_CI_hi'])}]  "
              f"p={f(r['p_boot_Holm'])} ({star(r['p_boot_Holm'])})")
        print(f"     LQT over X: dR2={f(r['dR2_LQT_over_comp'])} p={f(r['p_LQT_over_comp_Holm'])}"
              f"   X over LQT: dR2={f(r['dR2_comp_over_LQT'])} "
              f"p={f(r['p_comp_over_LQT_Holm'])}   -> dominates: {r['LQT_dominates']}")
        print(f"     Vuong z={f(r['Vuong_z'])} p={f(r['p_Vuong_Holm'])}  "
              f"dAIC={f(r['dAIC(comp-LQT)'])}  Akaike w(LQT)={f(r['Akaike_w_LQT'])}")
    print()
print(s.to_string(index=False))
print(f'\nSaved -> {OUT}/analysis5_lqt_superiority(.csv|.xlsx|_summary.csv)')
