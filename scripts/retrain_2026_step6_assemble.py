"""Step 6: Assemble 7-lag SM and 4-lag 1M feature matrices.

For each (site_name, target_bin_date) in the binned NFMD labels:
  - SM: walk back 6 steps from target_bin_date -> 7 timesteps (t, t-1, ..., t-6)
  - 1M: walk back 3 steps -> 4 timesteps
  - Extract dynamic features from aggregated pkl at those bin dates
  - Join with static features (same value repeated at every lag, per training convention)
  - Drop row if any dynamic lag NaN

Column ordering: percent(t), date, site first, then feature(t-k) for k in [6..0]
matching the training pickle exactly.

Signposts:
  N SM train rows: 12k-25k. STOP if <5k.
  N SM test rows: 5k-11k. STOP if <2k.
  N 1M train rows: 5k-12k. STOP if <2.5k.
  N 1M test rows: 2k-5k. STOP if <1k.
  Column count SM: matches training pickle (241 = 239 features + percent + date + site).
"""
import os
import sys
import numpy as np
import pandas as pd

PROJ = '/oak/stanford/groups/konings/projects/rao_2020'
MANIFEST = f'{PROJ}/code/lfmc_from_sar/input_data/retrain_2026_manifest.csv'
STATIC = f'{PROJ}/code/lfmc_from_sar/input_data/retrain_2026_static.csv'
BINNED_SM = f'{PROJ}/code/lfmc_from_sar/input_data/nfmd_binned_SM_2026.csv'
BINNED_1M = f'{PROJ}/code/lfmc_from_sar/input_data/nfmd_binned_1M_2026.csv'
DYN_SM = f'{PROJ}/code/lfmc_from_sar/input_data/retrain_2026_SM_features_dynamic.pkl'
DYN_1M = f'{PROJ}/code/lfmc_from_sar/input_data/retrain_2026_1M_features_dynamic.pkl'
OUT_SM = f'{PROJ}/code/lfmc_from_sar/input_data/retrain_2026_SM_features.pkl'
OUT_1M = f'{PROJ}/code/lfmc_from_sar/input_data/retrain_2026_1M_features.pkl'
REPORT = f'{PROJ}/code/lfmc_from_sar/scripts/retrain_2026_diagnostics/retrain_report.md'

# 27 dynamic features (raw + derived + ratios)
MICROWAVE = ['vv', 'vh']
OPTICAL = ['red', 'green', 'blue', 'swir', 'nir', 'ndvi', 'ndwi', 'nirv']
MIXED = [f'{n}_{d}' for n in MICROWAVE for d in OPTICAL] + ['vh_vv']
DYNAMIC = MICROWAVE + OPTICAL + MIXED  # 27
STATIC_COLS = ['slope', 'elevation', 'canopy_height', 'forest_cover',
               'silt', 'sand', 'clay']  # 7


def log(msg):
    print(msg)
    with open(REPORT, 'a') as f:
        f.write(msg + '\n')


def build_matrix(binned, dyn_df, static_df, split_map, n_lags, step_days):
    """binned rows: site_name, date, lfmc_mean.
    dyn_df has one row per (site, bin_date) with 27 dyn features.
    Walk back n_lags positions in the sorted per-site bin dates (semi-monthly
    /monthly resample bin dates aren't uniformly spaced by day count, so use
    positional lookup instead of days=15*k arithmetic).
    """
    dyn_df = dyn_df.copy()
    dyn_df['date'] = pd.to_datetime(dyn_df['date']).dt.normalize()

    # Per-site: sort by date, build (date_array, feature_matrix, date->pos map)
    # Use pd.Timestamp as dict key to avoid numpy datetime64 unit mismatch (ns vs us).
    site_arrays = {}
    for site, grp in dyn_df.groupby('site_name'):
        grp = grp.sort_values('date').reset_index(drop=True)
        date_list = [pd.Timestamp(d) for d in grp['date'].values]
        site_arrays[site] = {
            'dates': date_list,
            'date_to_pos': {d: i for i, d in enumerate(date_list)},
            'feat': grp[DYNAMIC].values,
        }

    static_df = static_df.set_index('site_name')

    out_rows = []
    binned = binned.copy()
    binned['date'] = pd.to_datetime(binned['date']).dt.normalize()

    LAG_STEPS = list(range(n_lags, -1, -1))  # e.g. [6,5,4,3,2,1,0]

    skipped_no_static = 0
    skipped_no_site_dyn = 0
    skipped_no_target = 0
    skipped_early = 0
    skipped_nan = 0

    for r in binned.itertuples(index=False):
        site = r.site_name
        tgt = pd.Timestamp(r.date)
        pct = r.lfmc_mean
        if site not in static_df.index:
            skipped_no_static += 1; continue
        if site not in site_arrays:
            skipped_no_site_dyn += 1; continue
        sa = site_arrays[site]
        pos = sa['date_to_pos'].get(tgt)
        if pos is None:
            skipped_no_target += 1; continue
        if pos < n_lags:
            skipped_early += 1; continue
        window = sa['feat'][pos - n_lags: pos + 1]
        if np.isnan(window).any():
            skipped_nan += 1; continue

        stat_row = static_df.loc[site]
        row = {'percent(t)': float(pct),
               'date': tgt,
               'site': site,
               'split': split_map.get(site, 'unknown')}
        for f in STATIC_COLS:
            v = float(stat_row[f])
            for k in LAG_STEPS:
                col = f'{f}(t)' if k == 0 else f'{f}(t-{k})'
                row[col] = v
        for fi, f in enumerate(DYNAMIC):
            for k in LAG_STEPS:
                col = f'{f}(t)' if k == 0 else f'{f}(t-{k})'
                idx_in_window = n_lags - k
                row[col] = float(window[idx_in_window, fi])
        out_rows.append(row)

    print(f'    skipped: no_static={skipped_no_static}, no_site_dyn={skipped_no_site_dyn}, '
          f'no_target={skipped_no_target}, early={skipped_early}, nan={skipped_nan}')
    return pd.DataFrame(out_rows)


def encode_forest_cover(df):
    """Load encoder, transform forest_cover columns."""
    import pickle
    import sklearn.preprocessing._data, sklearn.preprocessing._label
    sys.modules['sklearn.preprocessing.data'] = sklearn.preprocessing._data
    sys.modules['sklearn.preprocessing.label'] = sklearn.preprocessing._label
    with open(f'{PROJ}/data/static/encoder.pkl', 'rb') as f:
        enc = pickle.load(f)
    for c in df.columns:
        if c.startswith('forest_cover('):
            df[c] = enc.transform(df[c].astype(int).values)
    return df


def main():
    with open(REPORT, 'a') as f:
        f.write('\n## Step 6 — assemble feature matrix\n\n')

    manifest = pd.read_csv(MANIFEST)
    split_map = dict(zip(manifest['site_name'], manifest['split']))
    static_df = pd.read_csv(STATIC)
    log(f'- Static sites: {len(static_df)}')

    binned_sm = pd.read_csv(BINNED_SM)
    binned_1m = pd.read_csv(BINNED_1M)
    log(f'- Binned SM labels: {len(binned_sm)}, 1M: {len(binned_1m)}')

    dyn_sm = pd.read_pickle(DYN_SM)
    dyn_1m = pd.read_pickle(DYN_1M)
    log(f'- Dynamic SM rows: {len(dyn_sm)}, 1M: {len(dyn_1m)}')

    log('- Building SM feature matrix (7 lags, 15-day step)...')
    sm = build_matrix(binned_sm, dyn_sm, static_df, split_map,
                      n_lags=6, step_days=15)
    log(f'  SM assembled rows: {len(sm)}')

    log('- Building 1M feature matrix (4 lags, 30-day step)...')
    m1 = build_matrix(binned_1m, dyn_1m, static_df, split_map,
                      n_lags=3, step_days=30)
    log(f'  1M assembled rows: {len(m1)}')

    if not len(sm) or not len(m1):
        print('STOP: no rows produced'); sys.exit(1)

    # sanitize inf and drop rows with any NaN across features
    meta_cols = {'percent(t)', 'date', 'site', 'split'}
    feat_sm = [c for c in sm.columns if c not in meta_cols]
    feat_1m = [c for c in m1.columns if c not in meta_cols]
    sm[feat_sm] = sm[feat_sm].astype(np.float64).replace(
        [np.inf, -np.inf], [1e5, -1e5])
    m1[feat_1m] = m1[feat_1m].astype(np.float64).replace(
        [np.inf, -np.inf], [1e5, -1e5])
    before_sm, before_1m = len(sm), len(m1)
    sm = sm.dropna(subset=feat_sm).reset_index(drop=True)
    m1 = m1.dropna(subset=feat_1m).reset_index(drop=True)
    log(f'  after NaN drop: SM {len(sm)} (was {before_sm}), '
        f'1M {len(m1)} (was {before_1m})')

    # encode forest_cover
    sm = encode_forest_cover(sm)
    m1 = encode_forest_cover(m1)

    # per-split counts
    n_sm_train = (sm['split'] == 'train').sum()
    n_sm_test = (sm['split'] == 'test').sum()
    n_1m_train = (m1['split'] == 'train').sum()
    n_1m_test = (m1['split'] == 'test').sum()
    log(f'\n- SM train/test rows: {n_sm_train}/{n_sm_test}')
    log(f'- 1M train/test rows: {n_1m_train}/{n_1m_test}')
    log(f'- SM column count: {len(sm.columns)} (expect 243: 239 features + percent + date + site + split)')
    log(f'- 1M column count: {len(m1.columns)} (expect 141: 137 features + percent + date + site + split)')

    # STOP conditions
    fatal = False
    if n_sm_train < 5000:
        log(f'STOP: SM train rows {n_sm_train} < 5000'); fatal = True
    if n_sm_test < 2000:
        log(f'STOP: SM test rows {n_sm_test} < 2000'); fatal = True
    if n_1m_train < 2500:
        log(f'STOP: 1M train rows {n_1m_train} < 2500'); fatal = True
    if n_1m_test < 1000:
        log(f'STOP: 1M test rows {n_1m_test} < 1000'); fatal = True
    if fatal:
        sys.exit(1)

    sm.to_pickle(OUT_SM)
    m1.to_pickle(OUT_1M)
    log(f'\n- Wrote {OUT_SM} ({os.path.getsize(OUT_SM)/1e6:.1f} MB)')
    log(f'- Wrote {OUT_1M} ({os.path.getsize(OUT_1M)/1e6:.1f} MB)')


if __name__ == '__main__':
    main()
