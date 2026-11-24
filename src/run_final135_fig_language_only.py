"""
FINAL N=135 -- single publication figure: language-network efficiency vs WAB-AQ
for the four modalities (2x2 small multiples).  Only R^2 is annotated in each
panel; large fonts for publication.

Efficiency read from $ARC_OUT/_efficiency_cache_N135.csv.
Output -> $ARC_OUT/analysis2_language_only_regression.(png|pdf)
"""
import os
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from posthoc_common import load_all

OUT = os.environ.get('ARC_OUT', 'results')
DATA = os.environ.get('ARC_DATA', 'data')
os.makedirs(OUT, exist_ok=True)
EXCLUDE = ['sub-M2016', 'sub-M2082', 'sub-M2208', 'sub-M2221', 'sub-M2298']
MODALITIES = ['DTI_count', 'DTI_fa', 'rsfMRI', 'LQT']
DISPLAY = {'DTI_count': 'SL-count', 'DTI_fa': 'FA', 'rsfMRI': 'rs-fMRI', 'LQT': 'LQT'}
# Okabe-Ito colourblind-safe palette (one hue per modality panel)
MOD_COLOR = {'DTI_count': '#0072B2', 'DTI_fa': '#009E73',
             'rsfMRI': '#CC79A7', 'LQT': '#E69F00'}
C_FIT = '#D55E00'
C_DOT = '#4D4D4D'   # uniform gray for all scatter points (publication)
CACHE = f'{OUT}/_efficiency_cache_N135.csv'

# ---- large publication fonts --------------------------------------------------
F_SUP = 32     # suptitle
F_TITLE = 28   # panel title
F_LABEL = 26   # axis labels
F_TICK = 21    # tick labels
F_R2 = 27      # in-panel R^2 box

plt.rcParams.update({
    'font.size': F_TICK, 'axes.edgecolor': '#888888', 'axes.linewidth': 1.1,
    'axes.grid': True, 'grid.color': '#DDDDDD', 'grid.linewidth': 0.7,
    'axes.axisbelow': True, 'axes.titleweight': 'bold',
})

# ---- data ---------------------------------------------------------------------
D = load_all(DATA, exclude=EXCLUDE)
d135 = D['d140'].copy()
_c = pd.read_csv(CACHE)
assert list(_c['raw_id']) == list(d135['raw_id']), 'cache/subject mismatch'
for mod in MODALITIES:
    d135[f'langeff_{mod}'] = _c[f'langeff_{mod}'].values
N = len(d135)

# ---- figure -------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(15, 13))
axes = axes.flatten()
for k, mod in enumerate(MODALITIES):
    df = pd.DataFrame({'eff': d135[f'langeff_{mod}'].values,
                       'WAB_AQ': d135['wab_aq'].values}).dropna()
    x, y = df['eff'].values, df['WAB_AQ'].values
    m = sm.OLS(y, sm.add_constant(x)).fit()
    r2 = m.rsquared
    slope, intercept = m.params[1], m.params[0]

    ax = axes[k]
    ax.scatter(x, y, s=52, color=C_DOT, alpha=0.55, edgecolors='none')
    xs = np.linspace(x.min(), x.max(), 100)
    pred = m.get_prediction(sm.add_constant(xs)).summary_frame(alpha=0.05)
    ax.plot(xs, slope * xs + intercept, color=C_FIT, lw=3.4)
    ax.fill_between(xs, pred['mean_ci_lower'], pred['mean_ci_upper'],
                    color=C_FIT, alpha=0.13, linewidth=0)

    ax.set_title(DISPLAY[mod], fontsize=F_TITLE, pad=12)
    ax.set_xlabel('Language-network efficiency', fontsize=F_LABEL)
    ax.set_ylabel('WAB-AQ', fontsize=F_LABEL)
    ax.tick_params(labelsize=F_TICK)
    ax.text(0.05, 0.95, f'$R^2$ = {r2:.3f}', transform=ax.transAxes,
            va='top', ha='left', fontsize=F_R2,
            bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                      edgecolor='#999999', alpha=0.9))

fig.suptitle(f'Language-network efficiency vs WAB-AQ  (N={N})',
             fontsize=F_SUP, fontweight='bold', y=0.985)
fig.tight_layout(rect=[0, 0, 1, 0.94], h_pad=3.2, w_pad=3.0)
fig.savefig(f'{OUT}/analysis2_language_only_regression.png', bbox_inches='tight', dpi=600)
fig.savefig(f'{OUT}/analysis2_language_only_regression.pdf', bbox_inches='tight')
plt.close(fig)
print(f'Saved -> {OUT}/analysis2_language_only_regression.(png|pdf)')
