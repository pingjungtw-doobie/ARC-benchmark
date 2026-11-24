"""
FINAL N=135 -- demographic/WAB-AQ table + Items 2, 3, 4.

Sample: 140-file minus M2016, M2082, M2208, M2221, M2298  (M2110-M2114 are not in
the 140-file) -> N=135.

  0. Final demographic & WAB-AQ descriptive table (single N=135 sample).
  2. Linear regression: GLOBAL efficiency vs WAB-AQ and LANGUAGE-network
     efficiency vs WAB-AQ (per modality), reporting R^2, slope SE, p.
  3. Hierarchical regression: language efficiency -> WAB-AQ adding total lesion
     volume OR Language-fROI lesion load (block-2 delta-R^2).
  4. Covariate regression: language efficiency -> WAB-AQ controlling age,
     post-stroke interval, and Language-fROI lesion load.

Efficiency (single definition throughout) = min-max SCALED connectivity (per-edge
min-max over subjects) -> Floyd-Warshall efficiency over the language nodes
(language) or all 116 nodes (global).  Matches the heatmap 'Scale' transform.

Modality display labels: SL-count, FA, rs-fMRI, LQT.
High resolution (dpi 300) and enlarged in-figure value fonts.

Outputs -> $ARC_OUT (default ./results/)
"""
import warnings
warnings.filterwarnings('ignore')
import os
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.anova import anova_lm
import networkx as nx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from posthoc_common import (load_all, compute_language_efficiency_auc,
                            MD_nodes, N_NODES)

OUT = os.environ.get('ARC_OUT', 'results')
DATA = os.environ.get('ARC_DATA', 'data')
EXCLUDE = ['sub-M2016', 'sub-M2082', 'sub-M2208', 'sub-M2221', 'sub-M2298']
os.makedirs(OUT, exist_ok=True)

MODALITIES = ['DTI_count', 'DTI_fa', 'rsfMRI', 'LQT']
DISPLAY = {'DTI_count': 'SL-count', 'DTI_fa': 'FA', 'rsfMRI': 'rs-fMRI', 'LQT': 'LQT'}
ALL_NODES = list(range(N_NODES))

MOD_COLOR = {'DTI_count': '#0072B2', 'DTI_fa': '#009E73',
             'rsfMRI': '#CC79A7', 'LQT': '#E69F00'}
C_FIT = '#D55E00'
C_INK = '#333333'
plt.rcParams.update({
    'figure.dpi': 120, 'savefig.dpi': 600, 'font.size': 13,
    'axes.edgecolor': '#888888', 'axes.linewidth': 0.9,
    'axes.grid': True, 'grid.color': '#DDDDDD', 'grid.linewidth': 0.6,
    'axes.axisbelow': True, 'axes.titleweight': 'bold',
})
DPI = 600
VAL = 14        # in-figure stat text size
TITLE = 15

# --- enlarged fonts for the 2x4 "reference layout" panel figures (items 2 & 3) --
PF_TITLE = 23   # panel title
PF_VAL = 20     # in-panel stat box
PF_TICK = 18    # tick labels
PF_LABEL = 21   # axis label
PF_LETTER = 40  # A / B panel letter


def star(p):
    return '*' if p < .05 else 'ns'


def pfmt(p):
    return '<.001' if p < .001 else f'{p:.3f}'


def partial_resid(x, y, covars):
    Z = sm.add_constant(covars)
    rx = sm.OLS(x, Z).fit().resid
    ry = sm.OLS(y, Z).fit().resid
    return rx, ry


# --- min-max SCALED language-network efficiency (matches the heatmap 'Scale'
#     transform, 'Language' scope): per-edge min-max over subjects, then
#     Floyd-Warshall efficiency over the language nodes. ------------------------
_N = 116
_tri = np.triu_indices(_N, 1)
LANGUAGE_NODES = [0, 1, 10, 11, 12, 13, 14, 15, 50, 51, 62, 64, 65, 80, 81, 82,
                  83, 84, 85, 86, 87]


def _vec_to_mat(vec):
    m = np.zeros((_N, _N)); m[_tri] = vec; return m + m.T


def _lang_eff_fw(W, nodes):
    """Language-network efficiency (notebook language_efficiency_fw)."""
    lnN = len(nodes); sub = W[np.ix_(nodes, nodes)]
    with np.errstate(divide='ignore'):
        L = np.where(sub > 0, 1.0 / sub, np.inf)
    np.fill_diagonal(L, 0.0)
    Dm = np.asarray(nx.floyd_warshall_numpy(nx.from_numpy_array(L)))
    invD = np.where(np.isfinite(Dm) & (Dm > 0), 1.0 / Dm, 0.0)
    return (invD.sum() - np.trace(invD)) / (lnN * (lnN - 1))


def _eff_fw(mat):
    """Global efficiency (notebook eff_fw): mean of 1/dist over FINITE pairs."""
    with np.errstate(divide='ignore'):
        length = np.where(mat > 0, 1.0 / mat, np.inf)
    np.fill_diagonal(length, 0.0)
    dist = np.asarray(nx.floyd_warshall_numpy(nx.from_numpy_array(length)))
    mask = np.isfinite(dist) & ~np.eye(_N, dtype=bool)
    invd = np.zeros_like(dist); invd[mask] = 1.0 / dist[mask]
    return invd[mask].mean()


def scaled_efficiency(arr, is_rsfmri=False, scope='language'):
    """arr: (116,116,nsubj) raw matrices -> min-max SCALED efficiency.
    scope='global' uses eff_fw (all nodes); 'language' uses language_efficiency_fw
    over the 21 language nodes.  Reproduces the notebook 'Scale' transform."""
    nsub = arr.shape[2]
    V = np.empty((nsub, len(_tri[0])))
    for s in range(nsub):
        m = (arr[:, :, s] + arr[:, :, s].T) / 2
        np.fill_diagonal(m, 0)
        if is_rsfmri:
            m = np.where(m > 0, m, 0)
        V[s] = m[_tri]
    lo, hi = V.min(axis=0), V.max(axis=0)
    denom = np.where(hi - lo == 0, 1, hi - lo)
    Vs = (V - lo) / denom
    eff = np.zeros(nsub)
    for s in range(nsub):
        W = _vec_to_mat(Vs[s])
        eff[s] = _eff_fw(W) if scope == 'global' else _lang_eff_fw(W, LANGUAGE_NODES)
    return eff


# ==========================================================================
#  LOAD + PER-MODALITY EFFICIENCY  (global AUC + language AUC)
# ==========================================================================
print('Loading data (N=135) and computing efficiency for all modalities...')
D = load_all(DATA, exclude=EXCLUDE)
d135, behav_all, froi = D['d140'].copy(), D['behav_all'], D['froi']
print(f'  n_subjects = {len(d135)}')

# Single efficiency definition throughout: min-max SCALED connectivity (per-edge
# min-max over subjects) -> Floyd-Warshall efficiency over the language nodes
# (language) or all 116 nodes (global).  Matches the heatmap 'Scale' transform
# and figure 2b.
# Efficiency is deterministic given the matrices, so cache it keyed by raw_id --
# re-runs that only touch the figures then skip the Floyd-Warshall pass.
CACHE = f'{OUT}/_efficiency_cache_N135.csv'
_cache = None
if os.path.exists(CACHE):
    _c = pd.read_csv(CACHE)
    if list(_c['raw_id']) == list(d135['raw_id']):
        _cache = _c
        print(f'  using cached efficiency ({CACHE})')

lang_eff, glob_eff = {}, {}
for mod in MODALITIES:
    if _cache is not None:
        lang_eff[mod] = _cache[f'langeff_{mod}'].values
        glob_eff[mod] = _cache[f'globeff_{mod}'].values
    else:
        print(f'  {mod} ...', flush=True)
        is_rs = (mod == 'rsfMRI')
        lang_eff[mod] = scaled_efficiency(D['matrices'][mod], is_rsfmri=is_rs, scope='language')
        glob_eff[mod] = scaled_efficiency(D['matrices'][mod], is_rsfmri=is_rs, scope='global')
    d135[f'langeff_{mod}'] = lang_eff[mod]
    d135[f'globeff_{mod}'] = glob_eff[mod]

if _cache is None:
    cols = ['raw_id'] + [f'{p}_{m}' for m in MODALITIES for p in ('langeff', 'globeff')]
    d135[cols].to_csv(CACHE, index=False)
    print(f'  efficiency cached -> {CACHE}')


# ==========================================================================
#  ANALYSIS 0 : FINAL DEMOGRAPHIC / WAB-AQ DESCRIPTIVE TABLE (N=135)
# ==========================================================================
print('\n=== ANALYSIS 0: final demographic & WAB-AQ descriptive table (N=135) ===')
N = len(d135)
cont_rows = []
for var, label in [('age_at_stroke', 'Age at stroke (yr)'),
                   ('wab_days', 'Post-stroke interval (days)'),
                   ('lesion_volume', 'Total lesion volume'),
                   ('froi_lesion_load', 'Language-fROI lesion load'),
                   ('wab_aq', 'WAB-AQ')]:
    v = pd.to_numeric(d135[var], errors='coerce').dropna().values
    cont_rows.append({'Variable': label, 'N': len(v),
                      'Mean': v.mean(), 'SD': v.std(ddof=1),
                      'Median': np.median(v),
                      'IQR': f'{np.percentile(v,25):.2f}-{np.percentile(v,75):.2f}',
                      'Min': v.min(), 'Max': v.max()})
demo_cont = pd.DataFrame(cont_rows)

cat_rows = []
for var, label in [('sex', 'Sex'), ('wab_type', 'WAB aphasia type')]:
    vc = d135[var].fillna('Unknown').value_counts()
    for lvl, cnt in vc.items():
        cat_rows.append({'Variable': label, 'Level': lvl, 'N': int(cnt),
                         'Percent': 100.0 * cnt / N})
demo_cat = pd.DataFrame(cat_rows)

demo_cont.to_csv(f'{OUT}/final_demographics_continuous.csv', index=False)
demo_cat.to_csv(f'{OUT}/final_demographics_categorical.csv', index=False)
with pd.ExcelWriter(f'{OUT}/final_demographics_N135.xlsx') as xw:
    demo_cont.to_excel(xw, sheet_name='continuous', index=False)
    demo_cat.to_excel(xw, sheet_name='categorical', index=False)
print(f'  N = {N}')
print(demo_cont.to_string(index=False))
print(demo_cat.to_string(index=False))

# render the table as a figure too
fig, (axc, axk) = plt.subplots(2, 1, figsize=(12, 8),
                               gridspec_kw={'height_ratios': [3, 3]})
for ax in (axc, axk):
    ax.axis('off'); ax.grid(False)
cont_widths = [0.26, 0.07, 0.14, 0.14, 0.13, 0.16, 0.10, 0.10]
tc = axc.table(cellText=[[f'{x:.2f}' if isinstance(x, float) else str(x) for x in row]
                         for row in demo_cont.values],
               colLabels=demo_cont.columns, cellLoc='center', loc='center',
               colWidths=cont_widths)
tc.auto_set_font_size(False); tc.set_fontsize(12); tc.scale(1, 1.6)
axc.set_title(f'Final demographic & WAB-AQ descriptive statistics (N={N})',
              fontweight='bold', fontsize=TITLE, pad=12)
tk = axk.table(cellText=[[str(x) if not isinstance(x, float) else f'{x:.1f}' for x in row]
                         for row in demo_cat.values],
               colLabels=demo_cat.columns, cellLoc='center', loc='center')
tk.auto_set_font_size(False); tk.set_fontsize(12); tk.scale(1, 1.5)
axk.set_title('Categorical variables', fontweight='bold', fontsize=13, pad=8)
fig.tight_layout()
fig.savefig(f'{OUT}/final_demographics_table.png', bbox_inches='tight', dpi=DPI); plt.close(fig)
print('  table figure -> final_demographics_table.png')


# ==========================================================================
#  ANALYSIS 2 : LINEAR REGRESSION efficiency vs WAB-AQ (global & language)
# ==========================================================================
print('\n=== ANALYSIS 2: linear regression efficiency vs WAB-AQ (R^2, SE, p) ===')
reg_rows = []
# Reference layout: row A = global efficiency, row B = language-network
# efficiency, one column per modality.
fig, axes = plt.subplots(2, len(MODALITIES), figsize=(33, 12))
for c, mod in enumerate(MODALITIES):
    for r, (key, scope_label, effdict) in enumerate(
            [('globeff', 'Global efficiency', glob_eff),
             ('langeff', 'Language-network efficiency', lang_eff)]):
        df = pd.DataFrame({'eff': effdict[mod], 'WAB_AQ': d135['wab_aq'].values}).dropna()
        x = df['eff'].values; y = df['WAB_AQ'].values
        # OLS WAB_AQ ~ efficiency
        lr = stats.linregress(x, y)             # notebook measure: SE = lr.stderr (slope SE)
        slope = lr.slope; slope_se = lr.stderr; intercept = lr.intercept
        r2 = lr.rvalue ** 2; pval = lr.pvalue; rr = lr.rvalue
        m = sm.OLS(y, sm.add_constant(x)).fit()  # for the 95% CI band
        se_est = np.sqrt(m.mse_resid)            # residual SE (kept in CSV only)
        reg_rows.append({'Modality': DISPLAY[mod], 'Scope': scope_label,
                         'n': int(len(x)), 'slope': slope, 'SE(slope)': slope_se,
                         'SE_estimate': se_est, 'intercept': intercept,
                         'Pearson_r': rr, 'R2': r2, 'p_value': pval, 'sig': star(pval)})
        ax = axes[r, c]
        ax.scatter(x, y, s=40, color=MOD_COLOR[mod], alpha=0.6, edgecolors='none')
        xs = np.linspace(x.min(), x.max(), 100)
        pred = m.get_prediction(sm.add_constant(xs)).summary_frame(alpha=0.05)
        ax.plot(xs, slope * xs + intercept, color=C_FIT, lw=3.0)
        ax.fill_between(xs, pred['mean_ci_lower'], pred['mean_ci_upper'],
                        color=C_FIT, alpha=0.12, linewidth=0)
        ax.set_title(f'{DISPLAY[mod]} — {scope_label}', fontweight='bold',
                     fontsize=PF_TITLE, pad=12)
        ax.tick_params(labelsize=PF_TICK)
        ax.set_ylabel('WAB-AQ', fontsize=PF_LABEL)
        txt = (f'$R^2$ = {r2:.3f}\n'
               f'SE = {slope_se:.2f}\n'
               f'p = {pfmt(pval)} ({star(pval)})')
        ax.text(0.04, 0.96, txt, transform=ax.transAxes, va='top', ha='left',
                fontsize=PF_VAL, bbox=dict(boxstyle='round', facecolor='white',
                                           edgecolor='#999999', alpha=0.85))
reg_tbl = pd.DataFrame(reg_rows)
reg_tbl.to_csv(f'{OUT}/analysis2_linear_regression_eff_vs_wabaq.csv', index=False)
with pd.ExcelWriter(f'{OUT}/analysis2_linear_regression_eff_vs_wabaq.xlsx') as xw:
    reg_tbl.to_excel(xw, sheet_name='regressions', index=False)
fig.tight_layout(rect=[0.035, 0, 1, 1], h_pad=4.0, w_pad=2.5)
for r, letter in enumerate('AB'):
    ax0 = axes[r, 0]
    fig.text(0.006, ax0.get_position().y1, letter, fontsize=PF_LETTER,
             fontweight='bold', va='top', ha='left')
fig.savefig(f'{OUT}/analysis2_linear_regression.png', bbox_inches='tight', dpi=300); plt.close(fig)
print(reg_tbl.to_string(index=False))
print('  figure -> analysis2_linear_regression.png')

# ---- focused: four modalities, SCALED LANGUAGE-network efficiency (R^2, SE, p) ----
print('\n=== ANALYSIS 2b: scaled language-network efficiency vs WAB-AQ, 4 modalities ===')
fig, axes = plt.subplots(2, 2, figsize=(14, 12))
axes = axes.flatten()
lang_rows = []
for k, mod in enumerate(MODALITIES):
    df = pd.DataFrame({'eff': lang_eff[mod], 'WAB_AQ': d135['wab_aq'].values}).dropna()
    x = df['eff'].values; y = df['WAB_AQ'].values
    lr = stats.linregress(x, y)                  # notebook measure: SE = lr.stderr (slope SE)
    r2 = lr.rvalue ** 2; pval = lr.pvalue; slope_se = lr.stderr
    m = sm.OLS(y, sm.add_constant(x)).fit()      # for the 95% CI band
    lang_rows.append({'Modality': DISPLAY[mod], 'n': int(len(x)), 'R2': r2,
                      'SE': slope_se, 'p_value': pval, 'sig': star(pval)})
    ax = axes[k]
    ax.scatter(x, y, s=36, color=MOD_COLOR[mod], alpha=0.6, edgecolors='none')
    xs = np.linspace(x.min(), x.max(), 100)
    pred = m.get_prediction(sm.add_constant(xs)).summary_frame(alpha=0.05)
    ax.plot(xs, lr.intercept + lr.slope * xs, color=C_FIT, lw=2.6)
    ax.fill_between(xs, pred['mean_ci_lower'], pred['mean_ci_upper'],
                    color=C_FIT, alpha=0.12, linewidth=0)
    ax.set_title(f'{DISPLAY[mod]}', fontweight='bold', fontsize=TITLE, pad=10)
    ax.set_xlabel('Language-network efficiency (min-max scaled)')
    ax.set_ylabel('WAB-AQ')
    txt = (f'$R^2$ = {r2:.3f}\n'
           f'SE = {slope_se:.2f}\n'
           f'p = {pfmt(pval)} ({star(pval)})')
    ax.text(0.04, 0.96, txt, transform=ax.transAxes, va='top', ha='left',
            fontsize=VAL, bbox=dict(boxstyle='round', facecolor='white',
                                    edgecolor='#999999', alpha=0.85))
lang_tbl = pd.DataFrame(lang_rows)
lang_tbl.to_csv(f'{OUT}/analysis2_language_efficiency_regression.csv', index=False)
fig.tight_layout(rect=[0, 0, 1, 0.93], h_pad=3.0, w_pad=2.5)
fig.suptitle(f'Language-network efficiency vs WAB-AQ  (N={N})',
             fontsize=18, fontweight='bold', y=0.985)
fig.savefig(f'{OUT}/analysis2_language_efficiency_regression.png', bbox_inches='tight', dpi=DPI); plt.close(fig)
print(lang_tbl.to_string(index=False))
print('  figure -> analysis2_language_efficiency_regression.png')


# ==========================================================================
#  ANALYSIS 3 : HIERARCHICAL lesion control (language efficiency)
# ==========================================================================
print('\n=== ANALYSIS 3: hierarchical lesion control (language efficiency) ===')
a3_rows = []
# Reference layout: row A = total-lesion-volume control, row B = Language-fROI
# lesion control, one column per modality.
fig3, axes3 = plt.subplots(2, len(MODALITIES), figsize=(33, 12), sharex=False)
for k, mod in enumerate(MODALITIES):
    df3 = pd.DataFrame({'WAB_AQ': d135['wab_aq'].values,
                        'LangEff': d135[f'langeff_{mod}'].values,
                        'LesionVolume': d135['lesion_volume'].values,
                        'fROI_Lesion': d135['froi_lesion_load'].values}).dropna()

    def hierarchical(block1_cols):
        X1 = sm.add_constant(df3[block1_cols]); m1 = sm.OLS(df3['WAB_AQ'], X1).fit()
        X2 = sm.add_constant(df3[block1_cols + ['LangEff']]); m2 = sm.OLS(df3['WAB_AQ'], X2).fit()
        aov = anova_lm(m1, m2)
        z = (df3 - df3.mean()) / df3.std()
        m2z = sm.OLS(z['WAB_AQ'], sm.add_constant(z[block1_cols + ['LangEff']])).fit()
        return {'R2_block1': m1.rsquared, 'R2_block2': m2.rsquared,
                'delta_R2': m2.rsquared - m1.rsquared, 'F_change': aov['F'].iloc[1],
                'p_change': aov['Pr(>F)'].iloc[1], 'std_beta_LangEff': m2z.params['LangEff'],
                'SE_beta_LangEff': m2z.bse['LangEff'],
                'p_LangEff': m2.pvalues['LangEff'], 'sig': star(aov['Pr(>F)'].iloc[1])}

    for ctrl, ctrl_name in [(['LesionVolume'], 'TotalLesionVolume'),
                            (['fROI_Lesion'], 'fROI_Lesion'),
                            (['LesionVolume', 'fROI_Lesion'], 'Total+fROI')]:
        res = hierarchical(ctrl)
        a3_rows.append({'Modality': DISPLAY[mod], 'Control block': ctrl_name, **res})

    for j, (ctrl, ttl) in enumerate([(['LesionVolume'], 'ctrl: TOTAL lesion volume'),
                                     (['fROI_Lesion'], 'ctrl: Language-fROI lesion')]):
        ax = axes3[j, k]
        rx, ry = partial_resid(df3['LangEff'].values, df3['WAB_AQ'].values, df3[ctrl].values)
        ax.scatter(rx, ry, s=40, color=MOD_COLOR[mod], alpha=0.6, edgecolors='none')
        sl, ic, *_ = stats.linregress(rx, ry)
        xs = np.linspace(rx.min(), rx.max(), 50)
        ax.plot(xs, sl * xs + ic, color=C_FIT, lw=3.0)
        row = [r for r in a3_rows if r['Modality'] == DISPLAY[mod] and
               r['Control block'] == ('TotalLesionVolume' if j == 0 else 'fROI_Lesion')][0]
        ax.set_title(f'{DISPLAY[mod]} — {ttl}', fontweight='bold',
                     fontsize=PF_TITLE, pad=12)
        ax.tick_params(labelsize=PF_TICK)
        txt = (f'$\\Delta R^2$ = {row["delta_R2"]:.3f}\n'
               f'β = {row["std_beta_LangEff"]:.3f} ± {row["SE_beta_LangEff"]:.3f}\n'
               f'p = {pfmt(row["p_change"])} ({row["sig"]})')
        ax.text(0.04, 0.96, txt, transform=ax.transAxes, va='top', ha='left',
                fontsize=PF_VAL, bbox=dict(boxstyle='round', facecolor='white',
                                           edgecolor='#999999', alpha=0.85))
        if k == 0:
            ax.set_ylabel('WAB-AQ (residualised)', fontsize=PF_LABEL)

a3 = pd.DataFrame(a3_rows)
df_l = pd.DataFrame({'LesionVolume': d135['lesion_volume'], 'fROI_Lesion': d135['froi_lesion_load'],
                     'WAB_AQ': d135['wab_aq']}).dropna()
r_ll, p_ll = stats.pearsonr(df_l['LesionVolume'], df_l['fROI_Lesion'])
extra = []
for col in ['LesionVolume', 'fROI_Lesion']:
    r_w, p_w = stats.pearsonr(df_l[col], df_l['WAB_AQ'])
    extra.append({'lesion_measure': col, 'r_with_WAB_AQ': r_w, 'p_WAB_AQ': p_w})
for mod in MODALITIES:
    tmp = pd.DataFrame({'e': d135[f'langeff_{mod}'], 'LesionVolume': d135['lesion_volume'],
                        'fROI_Lesion': d135['froi_lesion_load']}).dropna()
    for col in ['LesionVolume', 'fROI_Lesion']:
        r_e, p_e = stats.pearsonr(tmp[col], tmp['e'])
        extra.append({'lesion_measure': f'{col} vs langeff_{DISPLAY[mod]}', 'r_with_WAB_AQ': r_e, 'p_WAB_AQ': p_e})
extra_df = pd.DataFrame(extra)

a3.to_csv(f'{OUT}/analysis3_hierarchical.csv', index=False)
extra_df.to_csv(f'{OUT}/analysis3_lesion_correlations.csv', index=False)
with pd.ExcelWriter(f'{OUT}/analysis3_hierarchical.xlsx') as xw:
    a3.to_excel(xw, sheet_name='hierarchical', index=False)
    extra_df.to_excel(xw, sheet_name='lesion_corr', index=False)
print(a3.to_string(index=False))
print(f'  LesionVolume vs fROI_Lesion: r={r_ll:.3f}, p={p_ll:.4g}')
fig3.tight_layout(rect=[0.035, 0, 1, 1], h_pad=4.0, w_pad=2.5)
for r, letter in enumerate('AB'):
    ax0 = axes3[r, 0]
    fig3.text(0.006, ax0.get_position().y1, letter, fontsize=PF_LETTER,
              fontweight='bold', va='top', ha='left')
fig3.savefig(f'{OUT}/analysis3_hierarchical.png', bbox_inches='tight', dpi=300); plt.close(fig3)
print('  figure -> analysis3_hierarchical.png')


# ==========================================================================
#  ANALYSIS 4 : COVARIATE regression (age + post-stroke + fROI lesion)
# ==========================================================================
print('\n=== ANALYSIS 4: covariate regression (age + post-stroke + fROI lesion) ===')
COVARS = ['Age', 'PostStrokeDays', 'fROI_Lesion']
rows = []; summaries = []
fig4, axes4 = plt.subplots(2, 2, figsize=(15, 13))
axes4 = axes4.flatten()
for k, mod in enumerate(MODALITIES):
    df = pd.DataFrame({
        'WAB_AQ': d135['wab_aq'].values,
        'LangEff': d135[f'langeff_{mod}'].values,
        'Age': d135['age_at_stroke'].values,
        'PostStrokeDays': d135['wab_days'].values,
        'fROI_Lesion': d135['froi_lesion_load'].values}).dropna()
    r0, p0 = stats.pearsonr(df['LangEff'], df['WAB_AQ'])
    zf = (df - df.mean()) / df.std()
    m_cov = sm.OLS(zf['WAB_AQ'], sm.add_constant(zf[COVARS])).fit()
    m_full = sm.OLS(zf['WAB_AQ'], sm.add_constant(zf[COVARS + ['LangEff']])).fit()
    aov = anova_lm(m_cov, m_full)
    dR2 = m_full.rsquared - m_cov.rsquared
    Fchg, p_chg = aov['F'].iloc[1], aov['Pr(>F)'].iloc[1]
    Z = sm.add_constant(df[COVARS].values)
    rx = sm.OLS(df['LangEff'].values, Z).fit().resid
    ry = sm.OLS(df['WAB_AQ'].values, Z).fit().resid
    rp, pp = stats.pearsonr(rx, ry)
    m_raw = sm.OLS(df['WAB_AQ'], sm.add_constant(df[['LangEff'] + COVARS])).fit()
    rows.append({'Modality': DISPLAY[mod],
        'r_bivariate': r0, 'p_bivariate': p0,
        'r_partial(ctrl Age+Days+fROI)': rp, 'p_partial': pp, 'sig_partial': star(pp),
        'R2_covariates(Age+Days+fROI)': m_cov.rsquared, 'R2_full': m_full.rsquared,
        'deltaR2_LangEff': dR2, 'F_change': Fchg, 'p_change': p_chg, 'sig_change': star(p_chg),
        'std_beta_LangEff': m_full.params['LangEff'], 'SE_beta_LangEff': m_full.bse['LangEff'],
        'p_LangEff': m_full.pvalues['LangEff'],
        'std_beta_Age': m_full.params['Age'], 'p_Age': m_full.pvalues['Age'],
        'std_beta_PostStroke': m_full.params['PostStrokeDays'], 'p_PostStroke': m_full.pvalues['PostStrokeDays'],
        'std_beta_fROI': m_full.params['fROI_Lesion'], 'p_fROI': m_full.pvalues['fROI_Lesion']})
    summaries.append(f'\n{"="*70}\nMODALITY: {DISPLAY[mod]}\n{"="*70}\n'
                     f'RAW-SCALE full model  WAB_AQ ~ LangEff + Age + PostStrokeDays + fROI_Lesion\n'
                     + str(m_raw.summary()) + '\n\nSTANDARDISED full model:\n' + str(m_full.summary()))
    ax = axes4[k]
    ax.scatter(rx, ry, s=34, color=MOD_COLOR[mod], alpha=0.6, edgecolors='none')
    sl, ic, *_ = stats.linregress(rx, ry)
    xs = np.linspace(rx.min(), rx.max(), 50)
    ax.plot(xs, sl * xs + ic, color=C_FIT, lw=2.4)
    ax.set_title(f'{DISPLAY[mod]}', fontweight='bold', fontsize=TITLE)
    txt = (f'bivar r = {r0:.3f} ({star(p0)})\n'
           f'partial r = {rp:.3f} ({star(pp)})\n'
           f'β = {m_full.params["LangEff"]:.3f} ± {m_full.bse["LangEff"]:.3f}\n'
           f'$\\Delta R^2$ = {dR2:.3f}, p = {pfmt(p_chg)} ({star(p_chg)})')
    ax.text(0.04, 0.96, txt, transform=ax.transAxes, va='top', ha='left',
            fontsize=VAL, bbox=dict(boxstyle='round', facecolor='white',
                                    edgecolor='#999999', alpha=0.85))
    ax.set_xlabel('Language efficiency | Age+PostStroke+fROI (resid)')
    ax.set_ylabel('WAB-AQ | Age+PostStroke+fROI (resid)')

tbl = pd.DataFrame(rows)
tbl.to_csv(f'{OUT}/analysis4_covariate_models.csv', index=False)
with pd.ExcelWriter(f'{OUT}/analysis4_covariate_models.xlsx') as xw:
    tbl.to_excel(xw, sheet_name='covariate_models', index=False)
with open(f'{OUT}/analysis4_full_model_summaries.txt', 'w') as f:
    f.write('Language efficiency -> WAB-AQ controlling Age, post-stroke interval, fROI lesion (N=135)\n')
    f.write('\n'.join(summaries))
fig4.tight_layout(rect=[0, 0, 1, 0.93], h_pad=3.0, w_pad=2.5)
fig4.suptitle(f'Covariate regression — language efficiency->WAB-AQ | Age + post-stroke + Language-fROI lesion (N={N})',
              fontsize=16, fontweight='bold', y=0.985)
fig4.savefig(f'{OUT}/analysis4_covariate_regression.png', bbox_inches='tight', dpi=DPI); plt.close(fig4)
print(tbl[['Modality', 'r_bivariate', 'r_partial(ctrl Age+Days+fROI)', 'p_partial',
           'deltaR2_LangEff', 'p_change', 'std_beta_LangEff', 'std_beta_fROI']].to_string(index=False))
print('  figure -> analysis4_covariate_regression.png')

print(f'\nAll regression outputs written to ./{OUT}/')
