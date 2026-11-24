#!/usr/bin/env bash
# Reproduce all final N=135 results (tables + figures) into $ARC_OUT (default: results/).
# Input files are read from $ARC_DATA (default: data/) — see data/README.md.
set -euo pipefail
cd "$(dirname "$0")"
export ARC_DATA="${ARC_DATA:-data}" ARC_OUT="${ARC_OUT:-results}"
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg

# 1. Demographics, efficiency computation (+ cache), Analyses 2-4  -> must run first
python3 src/run_final135_regressions.py
# 2. Cross-modality correlation heatmaps (Figure 3)
python3 src/run_final135_heatmaps.py
# 3. Scripts below read $ARC_OUT/_efficiency_cache_N135.csv written in step 1
python3 src/run_final135_beta_tables.py        # Tables 2 & 5
python3 src/run_final135_lqt_superiority.py    # Table 3
python3 src/run_final135_fig_language_only.py  # Figure 4
python3 src/run_final135_combined_eff.py       # Table 4
# 4. Supplementary: N=140 vs N=135 sample comparison
python3 src/run_final135_compare_140vs135.py
