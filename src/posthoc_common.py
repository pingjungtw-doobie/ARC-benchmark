"""
Common data-loading and language-network-efficiency utilities for the ARC
post-hoc analyses.  Reproduces the efficiency pipeline from
`ARC_dataset_multi_comparison.ipynb` (rsfMRI, proportional thresholding over a
range of densities, Floyd-Warshall efficiency on the language / MD nodes, then
AUC across densities per subject).
"""
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy import stats
import networkx as nx

# ---------------------------------------------------------------------------
# Node definition (identical to the notebook, cell 32 -> used as the "language"
# / multiple-demand ROI that feeds `language_efficiency_fw`).
# ---------------------------------------------------------------------------
MD_nodes = [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 18, 19, 22, 28, 29, 30,
            31, 32, 33, 45, 48, 49, 50, 51, 56, 57, 58, 59, 60, 61, 62, 63, 64,
            65, 66, 67]

N_NODES = 116
DENSITIES = np.arange(0.05, 0.35, 0.05)   # 0.05 .. 0.30, notebook default


# ---------------------------------------------------------------------------
# Efficiency machinery (verbatim logic from the notebook)
# ---------------------------------------------------------------------------
def proportional_threshold(W, density):
    """Keep top `density` fraction of edges by weight; zero the rest."""
    W = W.copy()
    np.fill_diagonal(W, 0.0)
    triu_idx = np.triu_indices(W.shape[0], k=1)
    triu_vals = W[triu_idx]
    k = int(np.floor(density * len(triu_vals)))
    if k <= 0:
        return np.zeros_like(W)
    thresh = np.partition(triu_vals, -k)[-k]
    W[W < thresh] = 0.0
    return W


def language_efficiency_fw(W, nodes):
    """Floyd-Warshall global efficiency restricted to `nodes` (weighted)."""
    lnN = len(nodes)
    sub = W[np.ix_(nodes, nodes)]
    with np.errstate(divide='ignore'):
        L = np.where(sub > 0, 1.0 / sub, np.inf)
    np.fill_diagonal(L, 0.0)
    D = nx.floyd_warshall_numpy(nx.from_numpy_array(L))
    D = np.asarray(D)
    invD = np.where(np.isfinite(D) & (D > 0), 1.0 / D, 0.0)
    tot = invD.sum() - np.trace(invD)
    cnt = lnN * (lnN - 1)
    return tot / cnt


def compute_language_efficiency_auc(R_all, nodes=MD_nodes, densities=DENSITIES):
    """
    R_all : (n_nodes, n_nodes, n_subj) raw connectivity matrices.
    Returns (ge_by_density dict, auc_per_subj array).
    Mirrors `ge_language_density_analysis` from the notebook.
    """
    R_all = np.moveaxis(R_all, -1, 0)          # -> (n_subj, n, n)
    n_subj = R_all.shape[0]
    ge_by_density = {d: np.zeros(n_subj) for d in densities}
    for s in range(n_subj):
        R = np.maximum(R_all[s], 0)            # positive-only
        for d in densities:
            W_thr = proportional_threshold(R, d)
            ge_by_density[d][s] = language_efficiency_fw(W_thr, nodes)
    ge_matrix = np.column_stack([ge_by_density[d] for d in densities])
    _trapz = getattr(np, 'trapezoid', getattr(np, 'trapz', None))
    auc_per_subj = _trapz(ge_matrix, x=densities, axis=1)
    return ge_by_density, auc_per_subj


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_all(base='.', exclude=None):
    """Load the 140-subject behavioural table, the full behavioural table, the
    228-participant Language-fROI lesion loads, and the connectivity matrices.

    Returns a dict with aligned frames.  The 140-row behaviour table is assumed
    to be in the same subject order as the .mat 3rd dimension (as in the
    notebook, which reads them together).

    `exclude` : optional iterable of raw_ids to drop from the analysis sample
    (with or without the 'sub-' prefix, e.g. 'M2016' or 'sub-M2016').  Both the
    behaviour table and every matrix's 3rd dimension are filtered together, so
    subject alignment is preserved.  Excluded subjects therefore also move into
    the 'not-analysed' comparison group (228 - N)."""
    d140 = pd.read_csv(f'{base}/arc_behavior_data_140subjects.csv')
    d140 = d140.rename(columns={' Participant': 'Participant'})

    xl = pd.ExcelFile(f'{base}/participants_behav_all.xlsx')
    behav_all = xl.parse('participants_behav_all')
    froi = xl.parse('228 participants', header=None)
    froi.columns = ['participant_id', 'froi_lesion_load']

    # Connectivity matrices for all four modalities
    mat_files = {
        'DTI_count': 'combined_countNew.mat',
        'DTI_fa': 'combined_fa.mat',
        'rsfMRI': 'combined_matrix_rsfMRI.mat',
        'LQT': 'combined_matrix_LQT.mat',
    }
    matrices = {}
    for mod, fn in mat_files.items():
        mat = sio.loadmat(f'{base}/{fn}')
        arrs = [v for k, v in mat.items()
                if not k.startswith('__') and isinstance(v, np.ndarray)]
        matrices[mod] = arrs[0].astype(float)  # (116,116,140)
        assert matrices[mod].shape[2] == len(d140), \
            f"{mod} matrix / behaviour subject mismatch"
    rsfmri = matrices['rsfMRI']                 # kept for backward compatibility

    # Attach Language-fROI lesion load to the analysis table (by raw_id)
    froi_map = dict(zip(froi['participant_id'], froi['froi_lesion_load']))
    d140['froi_lesion_load'] = d140['raw_id'].map(froi_map)

    # Optional subject exclusion -- filter behaviour rows and matrix slices
    # together (both are in identical subject order).
    if exclude:
        norm = {e.strip() if e.strip().startswith('sub-') else 'sub-' + e.strip()
                for e in exclude}
        found = norm & set(d140['raw_id'])
        missing = norm - found
        if missing:
            print(f'  [load_all] WARNING: exclusion ids not in sample: {sorted(missing)}')
        mask = ~d140['raw_id'].isin(norm)               # positional over original order
        print(f'  [load_all] excluding {int((~mask).sum())} subjects '
              f'({sorted(found)}); N {len(d140)} -> {int(mask.sum())}')
        for mod in matrices:
            matrices[mod] = matrices[mod][:, :, mask.values]
        d140 = d140[mask].reset_index(drop=True)
        rsfmri = matrices['rsfMRI']

    return dict(d140=d140, behav_all=behav_all, froi=froi,
                rsfmri=rsfmri, matrices=matrices)
