"""Step 7: Fit MinMaxScaler on TRAINING SET ONLY for SM and 1M.

Feature columns are all columns except {percent(t) is included in fit — it's
the target and scaler will inverse-transform predictions}, site, date, split.

Actually: matching training convention, scaler is fit on the FULL feature
matrix INCLUDING percent(t), so scaler.min_[0] / scale_[0] can be used later
to inverse-transform predictions.

Save:
  trained_model/retrain_2026_SM_scaler.pkl
  trained_model/retrain_2026_1M_scaler.pkl

Signposts:
  Scaler data_min_[0] (percent(t)): expected 15-30. STOP if <5 or >60.
  Scaler data_max_[0]: expected 250-350. STOP if <150 or >500.
  Any feature with data_min_ == data_max_: STOP (constant column).
  NIR data_max_: 4000-8000 expected. Flag if >15000.
"""
import os
import sys
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

PROJ = '/oak/stanford/groups/konings/projects/rao_2020'
SM_PKL = f'{PROJ}/code/lfmc_from_sar/input_data/retrain_2026_SM_features.pkl'
M1_PKL = f'{PROJ}/code/lfmc_from_sar/input_data/retrain_2026_1M_features.pkl'
SM_OUT = f'{PROJ}/code/lfmc_from_sar/trained_model/retrain_2026_SM_scaler.pkl'
M1_OUT = f'{PROJ}/code/lfmc_from_sar/trained_model/retrain_2026_1M_scaler.pkl'
REPORT = f'{PROJ}/code/lfmc_from_sar/scripts/retrain_2026_diagnostics/retrain_report.md'


def log(msg):
    print(msg)
    with open(REPORT, 'a') as f:
        f.write(msg + '\n')


def fit_one(name, df, out_path):
    meta = {'date', 'site', 'split'}
    # 'percent(t)' stays INCLUDED per convention so inverse_transform works
    feat_cols = [c for c in df.columns if c not in meta]
    # Reorder so percent(t) is column 0
    if 'percent(t)' not in feat_cols:
        raise ValueError('percent(t) missing from features')
    feat_cols = ['percent(t)'] + [c for c in feat_cols if c != 'percent(t)']

    train = df[df['split'] == 'train']
    X_train = train[feat_cols].astype(np.float64).values
    log(f'\n{name}: fitting on train rows={len(train)}, features={len(feat_cols)}')
    sc = MinMaxScaler(feature_range=(0, 1))
    sc.fit(X_train)

    # signposts
    pct_min, pct_max = float(sc.data_min_[0]), float(sc.data_max_[0])
    log(f'  data_min_[0] (percent(t)): {pct_min:.2f} (expect 15-30, STOP if <5 or >60)')
    log(f'  data_max_[0] (percent(t)): {pct_max:.2f} (expect 250-350, STOP if <150 or >500)')
    if pct_min < 5 or pct_min > 60:
        log(f'  STOP: percent(t) data_min out of range'); sys.exit(1)
    if pct_max < 150 or pct_max > 500:
        log(f'  STOP: percent(t) data_max out of range'); sys.exit(1)

    # check for constant columns
    const_cols = []
    for i, c in enumerate(feat_cols):
        if sc.data_min_[i] == sc.data_max_[i]:
            const_cols.append(c)
    if const_cols:
        log(f'  STOP: constant columns found: {const_cols[:10]}')
        sys.exit(1)
    log(f'  no constant columns')

    # NIR check
    nir_cols = [c for c in feat_cols if c.startswith('nir(')]
    if nir_cols:
        nir_max = max(sc.data_max_[feat_cols.index(c)] for c in nir_cols)
        log(f'  NIR max (DN): {nir_max:.0f} (expect 4000-8000)')

    # Save scaler + feat_cols ordering (needed for inference)
    payload = {'scaler': sc, 'feat_cols': feat_cols}
    with open(out_path, 'wb') as f:
        pickle.dump(payload, f)
    log(f'  wrote {out_path}')


def main():
    with open(REPORT, 'a') as f:
        f.write('\n## Step 7 — fit scaler on train only\n')
    os.makedirs(os.path.dirname(SM_OUT), exist_ok=True)
    sm = pd.read_pickle(SM_PKL)
    m1 = pd.read_pickle(M1_PKL)
    fit_one('SM', sm, SM_OUT)
    fit_one('1M', m1, M1_OUT)


if __name__ == '__main__':
    main()
