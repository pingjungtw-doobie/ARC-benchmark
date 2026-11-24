"""
Supplementary test: are the demographic / WAB-AQ characteristics of the full
N=140 sample significantly different from the N=135 analysis subset?

N=135 = 140-file minus the 5 excluded ids (M2016, M2082, M2208, M2221, M2298).
Because 135 subset of 140, block A (140 vs 135) is a NON-independent sensitivity
check (it reflects the leverage of the 5 removed cases and is conservative).
Block B (5 excluded vs 135 retained) is the statistically clean independent test
of whether the removed participants differ from those kept.

Variables: age at stroke, post-stroke interval (wab_days), total lesion volume,
Language-fROI lesion load, WAB-AQ (continuous); sex, WAB aphasia type (categorical).

Outputs -> $ARC_OUT (default ./results/)  (compare_140vs135_*)
"""
import os
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = os.environ.get('ARC_OUT', 'results')
DATA = os.environ.get('ARC_DATA', 'data')
os.makedirs(OUT, exist_ok=True)
EXCLUDED_5 = ['sub-M2016', 'sub-M2082', 'sub-M2208', 'sub-M2221', 'sub-M2298']
C_A = '#0072B2'   # blue   -> N=140
C_B = '#E69F00'   # orange -> N=135
C_INK = '#333333'
plt.rcParams.update({
    'figure.dpi': 120, 'savefig.dpi': 600, 'font.size': 12,
    'axes.edgecolor': '#888888', 'axes.linewidth': 0.9,
    'axes.grid': True, 'grid.color': '#DDDDDD', 'grid.linewidth': 0.6,
    'axes.axisbelow': True, 'axes.titleweight': 'bold',
})
CONT = [('age_at_stroke', 'Age at stroke (yr)'),
        ('wab_days', 'Post-stroke interval (days)'),
        ('lesion_volume', 'Total lesion volume'),
        ('froi_lesion_load', 'Language-fROI lesion load'),
        ('wab_aq', 'WAB-AQ')]


def star(p):
    return '*' if p < .05 else 'ns'


def cohens_d(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    a = a[~np.isnan(a)]; b = b[~np.isnan(b)]
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return (a.mean() - b.mean()) / sp if sp > 0 else np.nan


# --- data -------------------------------------------------------------------
d140 = pd.read_csv(f'{DATA}/arc_behavior_data_140subjects.csv').rename(columns={' Participant': 'Participant'})
xl = pd.ExcelFile(f'{DATA}/participants_behav_all.xlsx')
froi = xl.parse('228 participants', header=None); froi.columns = ['participant_id', 'froi_lesion_load']
froi_map = dict(zip(froi['participant_id'], froi['froi_lesion_load']))
d140['froi_lesion_load'] = d140['raw_id'].map(froi_map)

g140 = d140.copy()
g135 = d140[~d140['raw_id'].isin(EXCLUDED_5)].copy()
g5 = d140[d140['raw_id'].isin(EXCLUDED_5)].copy()
assert len(g140) == 140 and len(g135) == 135 and len(g5) == 5, (len(g140), len(g135), len(g5))


def continuous_tests(gA, gB, la, lb):
    rows = []
    for var, label in CONT:
        a = pd.to_numeric(gA[var], errors='coerce').dropna().values
        b = pd.to_numeric(gB[var], errors='coerce').dropna().values
        t, pt = stats.ttest_ind(a, b, equal_var=False)              # Welch
        u, pu = stats.mannwhitneyu(a, b, alternative='two-sided')
        rows.append({'Variable': label,
            f'N_{la}': len(a), f'Mean_{la}': a.mean(), f'SD_{la}': a.std(ddof=1), f'Median_{la}': np.median(a),
            f'N_{lb}': len(b), f'Mean_{lb}': b.mean(), f'SD_{lb}': b.std(ddof=1), f'Median_{lb}': np.median(b),
            'Welch_t': t, 'p_ttest': pt, 'MWU_U': u, 'p_MWU': pu,
            'Cohen_d': cohens_d(a, b), 'sig(MWU)': star(pu)})
    return pd.DataFrame(rows)


def categorical_tests(gA, gB, la, lb):
    rows = []
    # Sex : 2x2
    sex_ct = pd.crosstab(pd.concat([gA['sex'].rename('v'), gB['sex'].rename('v')]),
                         [la] * len(gA) + [lb] * len(gB))
    _, p_fisher = stats.fisher_exact(sex_ct.values) if sex_ct.shape == (2, 2) else (None, np.nan)
    chi2_s, pchi_s, dof_s, _ = stats.chi2_contingency(sex_ct)
    rows.append({'Variable': 'Sex', 'test': 'Fisher exact (2x2)', 'stat': f'chi2={chi2_s:.2f}',
                 'dof': dof_s, 'p_value': p_fisher, 'sig': star(p_fisher)})
    # WAB aphasia type : RxC chi-square + Monte-Carlo permutation
    type_ct = pd.crosstab(pd.concat([gA['wab_type'].rename('v'), gB['wab_type'].rename('v')]),
                          [la] * len(gA) + [lb] * len(gB)).dropna()
    chi2_t, pchi_t, dof_t, exp_t = stats.chi2_contingency(type_ct)
    rng = np.random.default_rng(0)
    a_types = gA['wab_type'].dropna().values; b_types = gB['wab_type'].dropna().values
    labels = np.array([la] * len(a_types) + [lb] * len(b_types))
    types = np.concatenate([a_types, b_types])
    nperm = 20000; count = 0
    for _ in range(nperm):
        perm = rng.permutation(labels)
        c, _, _, _ = stats.chi2_contingency(pd.crosstab(types, perm))
        if c >= chi2_t - 1e-9:
            count += 1
    p_mc = (count + 1) / (nperm + 1)
    rows.append({'Variable': 'WAB aphasia type', 'test': 'chi2 + Monte-Carlo perm',
                 'stat': f'chi2={chi2_t:.2f}', 'dof': dof_t, 'p_value': p_mc, 'sig': star(p_mc),
                 'note': f'asymptotic chi2 p={pchi_t:.3f}; min expected={exp_t.min():.2f}'})
    return pd.DataFrame(rows), sex_ct, type_ct


# ==========================================================================
#  BLOCK A : 140 vs 135  (overlapping / sensitivity)
# ==========================================================================
print('=== BLOCK A: N=140 vs N=135 (non-independent sensitivity check) ===')
A_cont = continuous_tests(g140, g135, '140', '135')
A_cat, A_sex, A_type = categorical_tests(g140, g135, '140', '135')
print(A_cont.to_string(index=False))
print(A_cat.to_string(index=False))

# ==========================================================================
#  BLOCK B : 5 excluded vs 135 retained  (independent)
# ==========================================================================
print('\n=== BLOCK B: 5 excluded vs 135 retained (independent test) ===')
B_cont = continuous_tests(g5, g135, 'excl5', '135')
B_cat, B_sex, B_type = categorical_tests(g5, g135, 'excl5', '135')
print(B_cont.to_string(index=False))
print(B_cat.to_string(index=False))

# listing of the 5 excluded
g5_out = g5[['raw_id', 'age_at_stroke', 'wab_days', 'lesion_volume',
             'froi_lesion_load', 'wab_aq', 'wab_type', 'sex']].sort_values('raw_id')
g5_out.to_csv(f'{OUT}/compare_140vs135_the5_excluded.csv', index=False)

A_cont.to_csv(f'{OUT}/compare_140vs135_continuous.csv', index=False)
A_cat.to_csv(f'{OUT}/compare_140vs135_categorical.csv', index=False)
with pd.ExcelWriter(f'{OUT}/compare_140vs135_results.xlsx') as xw:
    A_cont.to_excel(xw, sheet_name='A_140vs135_cont', index=False)
    A_cat.to_excel(xw, sheet_name='A_140vs135_cat', index=False)
    B_cont.to_excel(xw, sheet_name='B_excl5vs135_cont', index=False)
    B_cat.to_excel(xw, sheet_name='B_excl5vs135_cat', index=False)
    g5_out.to_excel(xw, sheet_name='the_5_excluded', index=False)

# ==========================================================================
#  FIGURE (Block A: 140 vs 135)
# ==========================================================================
fig, axes = plt.subplots(1, len(CONT) + 2, figsize=(3.1 * (len(CONT) + 2), 4.6))
box_kw = dict(widths=0.6, patch_artist=True, showmeans=True,
              medianprops=dict(color=C_INK, lw=1.5),
              meanprops=dict(marker='D', markerfacecolor='white', markeredgecolor=C_INK, markersize=6))
for ax, (var, label) in zip(axes[:len(CONT)], CONT):
    a = pd.to_numeric(g140[var], errors='coerce').dropna().values
    b = pd.to_numeric(g135[var], errors='coerce').dropna().values
    bp = ax.boxplot([a, b], labels=['N=140', 'N=135'], **box_kw)
    for patch, c in zip(bp['boxes'], [C_A, C_B]):
        patch.set_facecolor(c); patch.set_alpha(0.55); patch.set_edgecolor(c)
    for i, (vals, c) in enumerate(zip([a, b], [C_A, C_B]), start=1):
        ax.scatter(np.random.normal(i, 0.05, len(vals)), vals, s=10, color=c, alpha=0.5, zorder=3, edgecolors='none')
    p = A_cont.loc[A_cont['Variable'] == label, 'p_MWU'].values[0]
    ax.set_title(f'{label}\nMWU p={p:.3f} ({star(p)})', fontsize=11)
    ax.tick_params(axis='x', labelsize=10)
for ax, ct, label, prow in [(axes[len(CONT)], A_sex, 'Sex', 'Sex'),
                            (axes[len(CONT) + 1], A_type, 'WAB type', 'WAB aphasia type')]:
    pct = (ct / ct.sum(axis=0) * 100)
    pct.T.plot(kind='bar', stacked=True, ax=ax, colormap='tab20', edgecolor='white', linewidth=0.5, width=0.7)
    ax.set_ylabel('% of group'); ax.set_xlabel('')
    ax.set_xticklabels(['N=140', 'N=135'], rotation=0)
    p = A_cat.loc[A_cat['Variable'] == prow, 'p_value'].values[0]
    ax.set_title(f'{label}\np={p:.3f} ({star(p)})', fontsize=11)
    ax.legend(fontsize=6, ncol=1, bbox_to_anchor=(1.0, 1.0))
fig.tight_layout(rect=[0, 0, 1, 0.9], w_pad=2.0)
fig.suptitle('Demographic / WAB-AQ comparison — full N=140 vs analysis N=135 (star = p<.05)',
             fontsize=15, fontweight='bold', y=0.99)
fig.savefig(f'{OUT}/compare_140vs135_group_comparison.png', bbox_inches='tight', dpi=600); plt.close(fig)
print('\n  figure -> compare_140vs135_group_comparison.png')
print('  tables -> compare_140vs135_*.csv / .xlsx ; listing -> compare_140vs135_the5_excluded.csv')
