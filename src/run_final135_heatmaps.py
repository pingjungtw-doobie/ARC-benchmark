"""
FINAL N=135 -- Item 1: RSA and language-network-efficiency correlation heatmaps.

Port of run_rsa_efficiency.py for the N=135 analysis sample (excluding
M2016, M2082, M2208, M2221, M2298; M2110-M2114 are not in the 140-file).

Changes for the final figures:
  * modality display labels: SL-count, FA, rs-fMRI, LQT
  * high resolution (savefig dpi 300) and larger annotation/value fonts
  * FDR (BH, primary -> stars) + Bonferroni correction, as before

Outputs -> $ARC_OUT (default ./results/)
"""
import warnings
warnings.filterwarnings('ignore')
import os
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
import networkx as nx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from posthoc_common import load_all

OUT = os.environ.get('ARC_OUT', 'results')
DATA = os.environ.get('ARC_DATA', 'data')
EXCLUDE = ['sub-M2016', 'sub-M2082', 'sub-M2208', 'sub-M2221', 'sub-M2298']
os.makedirs(OUT, exist_ok=True)

MODALITIES = ['DTI_count', 'DTI_fa', 'rsfMRI', 'LQT']
DISPLAY = {'DTI_count': 'SL-count', 'DTI_fa': 'FA', 'rsfMRI': 'rs-fMRI', 'LQT': 'LQT'}

N = 116
tri = np.triu_indices(N, 1)
n_edges = len(tri[0])
language_nodes = [0, 1, 10, 11, 12, 13, 14, 15, 50, 51, 62, 64, 65, 80, 81, 82,
                  83, 84, 85, 86, 87]

# high-resolution / large-font defaults
plt.rcParams.update({
    'figure.dpi': 120, 'savefig.dpi': 600,
    'font.size': 13, 'axes.titleweight': 'bold',
})
DPI = 600
ANNOT = 18            # value font inside heatmap cells
TICK = 15             # modality tick labels
TITLE = 17
SUP = 20


def disp(df):
    """Relabel a modality-indexed square DataFrame with display names."""
    return df.rename(index=DISPLAY, columns=DISPLAY)


def stars(p):
    return '*' if p < .05 else ''


def correct_symmetric(p_df):
    mods = list(p_df.index)
    iu = np.triu_indices(len(mods), 1)
    raw = p_df.values[iu]
    _, fdr, _, _ = multipletests(raw, method='fdr_bh')
    _, bonf, _, _ = multipletests(raw, method='bonferroni')
    fdr_arr = np.ones((len(mods), len(mods))); bonf_arr = np.ones((len(mods), len(mods)))
    np.fill_diagonal(fdr_arr, 0.0); np.fill_diagonal(bonf_arr, 0.0)
    p_fdr = pd.DataFrame(fdr_arr, index=mods, columns=mods)
    p_bonf = pd.DataFrame(bonf_arr, index=mods, columns=mods)
    records = []
    for k, (i, j) in enumerate(zip(*iu)):
        p_fdr.iloc[i, j] = p_fdr.iloc[j, i] = fdr[k]
        p_bonf.iloc[i, j] = p_bonf.iloc[j, i] = bonf[k]
        records.append({'modality_1': DISPLAY[mods[i]], 'modality_2': DISPLAY[mods[j]],
                        'p_raw': raw[k], 'p_FDR_BH': fdr[k], 'p_Bonferroni': bonf[k]})
    return p_fdr, p_bonf, records


def annot_matrix(rho_df, p_sig_df):
    a = rho_df.copy().astype(object)
    for i in range(rho_df.shape[0]):
        for j in range(rho_df.shape[1]):
            s = '' if i == j else stars(p_sig_df.iloc[i, j])
            a.iloc[i, j] = f'{rho_df.iloc[i, j]:.2f}\n{s}' if s else f'{rho_df.iloc[i, j]:.2f}'
    return a


def style_ax(ax):
    ax.tick_params(axis='x', rotation=30, labelsize=TICK)
    ax.tick_params(axis='y', rotation=0, labelsize=TICK)


# ==========================================================================
#  LOAD + BUILD EDGE VECTORS + TRANSFORMS
# ==========================================================================
print('Loading matrices (N=135) and building transforms...')
D = load_all(DATA, exclude=EXCLUDE)
d135 = D['d140']
raw_matrices = {m: D['matrices'][m] for m in MODALITIES}
n_subjects = d135.shape[0]
wab_aq = d135['wab_aq'].values
print(f'  n_subjects = {n_subjects}')

vecs = {}
for mod, arr in raw_matrices.items():
    v = np.empty((n_subjects, n_edges))
    for s in range(n_subjects):
        m = (arr[:, :, s] + arr[:, :, s].T) / 2
        np.fill_diagonal(m, 0)
        if mod == 'rsfMRI':
            m = np.where(m > 0, m, 0)
        v[s] = m[tri]
    vecs[mod] = v

minmaxscaled_vecs = {}
for mod, v in vecs.items():
    lo, hi = v.min(axis=0), v.max(axis=0)
    denom = np.where(hi - lo == 0, 1, hi - lo)
    minmaxscaled_vecs[mod] = (v - lo) / denom

C_vectors = {}
for mod in MODALITIES:
    ev = vecs[mod]
    if mod == 'rsfMRI':
        C_vectors[mod] = ev.copy(); continue
    gmean, gstd = ev.mean(axis=0), ev.std(axis=0)
    gstd[gstd == 0] = 1
    z = (ev - gmean) / gstd
    z = z - z.min(axis=1, keepdims=True)
    C_vectors[mod] = z
scaled_vecs = {}
for mod, v in C_vectors.items():
    lo, hi = v.min(axis=0), v.max(axis=0)
    denom = np.where(hi - lo == 0, 1, hi - lo)
    scaled_vecs[mod] = (v - lo) / denom

E_vectors = {}
for mod in MODALITIES:
    v_all = vecs[mod]
    ranks = np.argsort(np.argsort(v_all, axis=0), axis=0)
    sc = ranks / float(n_subjects - 1)
    if mod == 'rsfMRI':
        sc = np.where(v_all > 0, sc, 0.0)
    E_vectors[mod] = sc

TRANSFORMS = {'Zscore': scaled_vecs, 'Rank': E_vectors, 'Scale': minmaxscaled_vecs,
              'Raw': vecs}


# ==========================================================================
#  ANALYSIS A : RSA (FDR / Bonferroni corrected)
# ==========================================================================
print('\n=== RSA: inter-modality representational similarity ===')

def compute_rsa_with_pvalues(vectors_dict):
    mods = list(vectors_dict.keys())
    nm = len(mods)
    rsa = np.zeros((nm, nm)); pmat = np.zeros((nm, nm))
    rdms = {}
    for mod in mods:
        rdm = 1 - np.corrcoef(vectors_dict[mod]); np.fill_diagonal(rdm, 0); rdms[mod] = rdm
    lt = np.tril_indices(n_subjects, -1)
    for i, m1 in enumerate(mods):
        for j, m2 in enumerate(mods):
            if i <= j:
                rho, p = stats.spearmanr(rdms[m1][lt], rdms[m2][lt])
                rsa[i, j] = rsa[j, i] = rho
                pmat[i, j] = pmat[j, i] = p
    return (pd.DataFrame(rsa, index=mods, columns=mods),
            pd.DataFrame(pmat, index=mods, columns=mods))


rsa_transforms = [('Zscore', 'Z-score'), ('Rank', 'Percentile rank'), ('Scale', 'Min-max scaled')]
rsa_store, rsa_long = {}, []
fig, axes = plt.subplots(1, 3, figsize=(24, 7.4))
for ax, (tkey, tlabel) in zip(axes, rsa_transforms):
    rho_df, p_df = compute_rsa_with_pvalues(TRANSFORMS[tkey])
    p_fdr, p_bonf, recs = correct_symmetric(p_df)
    rsa_store[tkey] = (rho_df, p_df, p_fdr, p_bonf)
    sns.heatmap(disp(rho_df), annot=disp(annot_matrix(rho_df, p_fdr)).values, fmt='',
                cmap='RdBu_r', center=0, vmin=-1, vmax=1, square=True, ax=ax,
                linewidths=1, linecolor='white',
                cbar_kws={'label': 'RSA Spearman ρ'}, annot_kws={'size': ANNOT})
    ax.set_title(f'RSA — {tlabel}', fontweight='bold', fontsize=TITLE)
    style_ax(ax)
    for r in recs:
        r.update({'transform': tlabel,
                  'rho': rho_df.loc[[k for k, v in DISPLAY.items() if v == r['modality_1']][0],
                                    [k for k, v in DISPLAY.items() if v == r['modality_2']][0]],
                  'sig_raw': stars(r['p_raw']) or 'ns', 'sig_FDR': stars(r['p_FDR_BH']) or 'ns'})
        rsa_long.append(r)

fig.tight_layout(rect=[0, 0, 1, 0.88], w_pad=2.5)
fig.suptitle('Inter-modality RSA — star = FDR-significant (* q<.05)',
             fontsize=SUP, fontweight='bold', y=0.99)
fig.savefig(f'{OUT}/rsa_heatmaps.png', bbox_inches='tight', dpi=DPI); plt.close(fig)

rsa_ptable = pd.DataFrame(rsa_long)[['transform', 'modality_1', 'modality_2', 'rho',
                                     'p_raw', 'p_FDR_BH', 'p_Bonferroni', 'sig_raw', 'sig_FDR']]
rsa_ptable.to_csv(f'{OUT}/rsa_pvalues.csv', index=False)
with pd.ExcelWriter(f'{OUT}/rsa_results.xlsx') as xw:
    for tkey, tlabel in rsa_transforms:
        rho_df, p_df, p_fdr, p_bonf = rsa_store[tkey]
        disp(rho_df).to_excel(xw, sheet_name=f'{tlabel[:18]}_rho')
        disp(p_df).to_excel(xw, sheet_name=f'{tlabel[:16]}_praw')
        disp(p_fdr).to_excel(xw, sheet_name=f'{tlabel[:16]}_qFDR')
    rsa_ptable.to_excel(xw, sheet_name='pvalues_long', index=False)
print('  figure -> rsa_heatmaps.png ; tables -> rsa_pvalues.csv / rsa_results.xlsx')


# ==========================================================================
#  EFFICIENCY COMPUTATION (per transform, global + language scope)
# ==========================================================================
print('\nComputing global & language efficiency for all transforms...')

def vector_to_matrix(vec):
    mat = np.zeros((N, N)); mat[tri] = vec; return mat + mat.T

def eff_fw(mat):
    with np.errstate(divide='ignore'):
        length = np.where(mat > 0, 1.0 / mat, np.inf)
    np.fill_diagonal(length, 0.0)
    dist = np.asarray(nx.floyd_warshall_numpy(nx.from_numpy_array(length)))
    mask = np.isfinite(dist) & ~np.eye(N, dtype=bool)
    invd = np.zeros_like(dist); invd[mask] = 1.0 / dist[mask]
    return invd[mask].mean()

def language_efficiency_fw(W, nodes):
    lnN = len(nodes); sub = W[np.ix_(nodes, nodes)]
    with np.errstate(divide='ignore'):
        L = np.where(sub > 0, 1.0 / sub, np.inf)
    np.fill_diagonal(L, 0.0)
    Dm = np.asarray(nx.floyd_warshall_numpy(nx.from_numpy_array(L)))
    invD = np.where(np.isfinite(Dm) & (Dm > 0), 1.0 / Dm, 0.0)
    return (invD.sum() - np.trace(invD)) / (lnN * (lnN - 1))

efficiency_results = {}
for tname, vectors in TRANSFORMS.items():
    print(f'  transform {tname} ...', flush=True)
    res = {'global': {m: np.zeros(n_subjects) for m in MODALITIES},
           'language': {m: np.zeros(n_subjects) for m in MODALITIES}}
    for mod in MODALITIES:
        for s in range(n_subjects):
            W = vector_to_matrix(vectors[mod][s])
            res['global'][mod][s] = eff_fw(W)
            res['language'][mod][s] = language_efficiency_fw(W, language_nodes)
    efficiency_results[tname] = res


# ==========================================================================
#  ANALYSIS B : inter-modality efficiency correlations (FDR / Bonferroni)
# ==========================================================================
print('\n=== Inter-modality efficiency correlations ===')

def eff_corr(eff_dict, scope):
    nm = len(MODALITIES)
    cm = np.zeros((nm, nm)); pm = np.zeros((nm, nm))
    for i, m1 in enumerate(MODALITIES):
        for j, m2 in enumerate(MODALITIES):
            if i <= j:
                rho, p = stats.spearmanr(eff_dict[scope][m1], eff_dict[scope][m2])
                cm[i, j] = cm[j, i] = rho
                pm[i, j] = pm[j, i] = p
    return (pd.DataFrame(cm, index=MODALITIES, columns=MODALITIES),
            pd.DataFrame(pm, index=MODALITIES, columns=MODALITIES))

eff_corr_transforms = [('Scale', 'Min-max scaled'), ('Rank', 'Percentile rank')]
scopes = ['global', 'language']
fig, axes = plt.subplots(len(eff_corr_transforms), len(scopes), figsize=(16, 14))
eff_long, eff_store = [], {}
for r, (tkey, tlabel) in enumerate(eff_corr_transforms):
    for c, scope in enumerate(scopes):
        rho_df, p_df = eff_corr(efficiency_results[tkey], scope)
        p_fdr, p_bonf, recs = correct_symmetric(p_df)
        eff_store[(tkey, scope)] = (rho_df, p_df, p_fdr, p_bonf)
        ax = axes[r, c]
        sns.heatmap(disp(rho_df), annot=disp(annot_matrix(rho_df, p_fdr)).values, fmt='',
                    cmap='RdBu_r', center=0, vmin=-1, vmax=1, square=True, ax=ax,
                    linewidths=1, linecolor='white',
                    cbar_kws={'label': 'Spearman ρ'}, annot_kws={'size': ANNOT})
        scope_lab = 'Language' if scope == 'language' else 'Global'
        ax.set_title(f'{scope_lab} · {tlabel}', fontweight='bold', fontsize=14, pad=10)
        style_ax(ax)
        for rec in recs:
            rec.update({'transform': tlabel, 'scope': scope,
                        'sig_raw': stars(rec['p_raw']) or 'ns', 'sig_FDR': stars(rec['p_FDR_BH']) or 'ns'})
            eff_long.append(rec)

fig.tight_layout(rect=[0, 0, 1, 0.93], h_pad=3.5, w_pad=2.5)
fig.suptitle('Inter-modality efficiency correlations — star = FDR-significant (* q<.05)',
             fontsize=SUP, fontweight='bold', y=0.995)
fig.savefig(f'{OUT}/efficiency_correlation_heatmaps.png', bbox_inches='tight', dpi=DPI); plt.close(fig)

eff_ptable = pd.DataFrame(eff_long)[['transform', 'scope', 'modality_1', 'modality_2',
                                     'p_raw', 'p_FDR_BH', 'p_Bonferroni', 'sig_raw', 'sig_FDR']]
eff_ptable.to_csv(f'{OUT}/efficiency_correlation_pvalues.csv', index=False)
with pd.ExcelWriter(f'{OUT}/efficiency_correlation_results.xlsx') as xw:
    for (tkey, scope), (rho_df, p_df, p_fdr, p_bonf) in eff_store.items():
        disp(rho_df).to_excel(xw, sheet_name=f'{tkey}_{scope}_rho'[:31])
        disp(p_fdr).to_excel(xw, sheet_name=f'{tkey}_{scope}_qFDR'[:31])
    eff_ptable.to_excel(xw, sheet_name='pvalues_long', index=False)
print('  figure -> efficiency_correlation_heatmaps.png')


# ==========================================================================
#  LANGUAGE-network efficiency correlation heatmap (stand-alone, emphasised)
# ==========================================================================
print('\n=== Stand-alone LANGUAGE-network efficiency correlation heatmap ===')
fig, axes = plt.subplots(1, len(eff_corr_transforms), figsize=(15, 6.8))
for ax, (tkey, tlabel) in zip(axes, eff_corr_transforms):
    rho_df, p_df, p_fdr, p_bonf = eff_store[(tkey, 'language')]
    sns.heatmap(disp(rho_df), annot=disp(annot_matrix(rho_df, p_fdr)).values, fmt='',
                cmap='RdBu_r', center=0, vmin=-1, vmax=1, square=True, ax=ax,
                linewidths=1, linecolor='white',
                cbar_kws={'label': 'Spearman ρ'}, annot_kws={'size': ANNOT})
    ax.set_title(f'{tlabel}', fontweight='bold', fontsize=15, pad=10)
    style_ax(ax)
fig.tight_layout(rect=[0, 0, 1, 0.89], w_pad=2.5)
fig.suptitle('Inter-modality LANGUAGE-network efficiency correlation — star = FDR-significant (* q<.05)',
             fontsize=SUP, fontweight='bold', y=0.99)
fig.savefig(f'{OUT}/language_efficiency_correlation_heatmap.png', bbox_inches='tight', dpi=DPI); plt.close(fig)
print('  figure -> language_efficiency_correlation_heatmap.png')


# ==========================================================================
#  COMPANION : efficiency <-> WAB-AQ (FDR corrected per transform x scope)
# ==========================================================================
print('\n=== Efficiency <-> WAB-AQ correlations ===')
rows = []
for tname in ['Rank', 'Scale', 'Raw']:
    for scope in scopes:
        grp = []
        for mod in MODALITIES:
            rho, p = stats.spearmanr(wab_aq, efficiency_results[tname][scope][mod])
            grp.append({'Transform': tname, 'Scope': scope, 'Modality': DISPLAY[mod], 'rho': rho, 'p_raw': p})
        praw = [g['p_raw'] for g in grp]
        _, fdr, _, _ = multipletests(praw, method='fdr_bh')
        _, bonf, _, _ = multipletests(praw, method='bonferroni')
        for g, q, b in zip(grp, fdr, bonf):
            g.update({'p_FDR_BH': q, 'p_Bonferroni': b,
                      'sig_raw': stars(g['p_raw']) or 'ns', 'sig_FDR': stars(q) or 'ns'})
            rows.append(g)
wab_tbl = pd.DataFrame(rows)
wab_tbl.to_csv(f'{OUT}/efficiency_wabaq_correlations.csv', index=False)

piv_r = wab_tbl.pivot_table(values='rho', index=['Transform', 'Scope'], columns='Modality').reindex(columns=[DISPLAY[m] for m in MODALITIES])
piv_q = wab_tbl.pivot_table(values='p_FDR_BH', index=['Transform', 'Scope'], columns='Modality').reindex(columns=[DISPLAY[m] for m in MODALITIES])
annot = piv_r.copy().astype(object)
for i in range(piv_r.shape[0]):
    for j in range(piv_r.shape[1]):
        s = stars(piv_q.iloc[i, j])
        annot.iloc[i, j] = f'{piv_r.iloc[i, j]:.2f}\n{s}' if s else f'{piv_r.iloc[i, j]:.2f}'
fig, ax = plt.subplots(figsize=(11, 7.5))
sns.heatmap(piv_r, annot=annot, fmt='', cmap='RdBu_r', center=0, vmin=-1, vmax=1,
            square=True, ax=ax, linewidths=1, linecolor='white',
            cbar_kws={'label': 'Spearman ρ (efficiency vs WAB-AQ)'}, annot_kws={'size': 15})
ax.set_title('Efficiency ↔ WAB-AQ — star = FDR-significant (* q<.05)',
             fontweight='bold', fontsize=TITLE, pad=14)
ax.tick_params(axis='x', rotation=30, labelsize=TICK); ax.tick_params(axis='y', rotation=0, labelsize=TICK)
fig.tight_layout()
fig.savefig(f'{OUT}/efficiency_wabaq_heatmap.png', bbox_inches='tight', dpi=DPI); plt.close(fig)
print(wab_tbl[['Transform', 'Scope', 'Modality', 'rho', 'p_raw', 'p_FDR_BH', 'sig_FDR']].to_string(index=False))
print(f'\nAll Item-1 outputs written to ./{OUT}/')
