"""Step 2: 70/30 site-level split with seed=0.

Sites with >=5 SM bins qualify. Split deterministically. Save manifest.

Signposts:
  N train sites: 250-350 expected. STOP if <150.
  N test sites: 100-150 expected. STOP if <50.
  Landcover balance: every landcover class present in both splits.
"""
import sys
import pandas as pd
import numpy as np

PROJ = '/oak/stanford/groups/konings/projects/rao_2020'
SM_CSV = f'{PROJ}/code/lfmc_from_sar/input_data/nfmd_binned_SM_2026.csv'
M1_CSV = f'{PROJ}/code/lfmc_from_sar/input_data/nfmd_binned_1M_2026.csv'
MANIFEST = f'{PROJ}/code/lfmc_from_sar/input_data/retrain_2026_manifest.csv'
REPORT = f'{PROJ}/code/lfmc_from_sar/scripts/retrain_2026_diagnostics/retrain_report.md'


def log(msg):
    print(msg)
    with open(REPORT, 'a') as f:
        f.write(msg + '\n')


def stop(msg):
    log(f'STOP: {msg}')
    sys.exit(1)


def main():
    with open(REPORT, 'a') as f:
        f.write('\n## Step 2 — site split\n\n')

    sm = pd.read_csv(SM_CSV, parse_dates=['date'])
    m1 = pd.read_csv(M1_CSV, parse_dates=['date'])

    sm_counts = sm.groupby('site_name').size().rename('n_obs_SM')
    m1_counts = m1.groupby('site_name').size().rename('n_obs_1M')

    # sites eligible: >=5 SM bins
    eligible = sm_counts[sm_counts >= 5].index.tolist()
    log(f'- Eligible sites (>=5 SM bins): {len(eligible)}')

    # site metadata (lat, lon, landcover) - use first occurrence in SM binned
    meta = (sm[sm['site_name'].isin(eligible)]
            .drop_duplicates('site_name')
            .set_index('site_name')[['latitude', 'longitude', 'landcover']])

    rng = np.random.RandomState(0)
    sites_sorted = sorted(eligible)
    sites_shuf = rng.permutation(sites_sorted)
    n_train = int(0.7 * len(sites_shuf))
    train_sites = set(sites_shuf[:n_train])
    test_sites = set(sites_shuf[n_train:])

    log(f'- N train sites: {len(train_sites)}')
    log(f'- N test sites: {len(test_sites)}')

    if len(train_sites) < 150:
        stop(f'train sites {len(train_sites)} < 150')
    if len(test_sites) < 50:
        stop(f'test sites {len(test_sites)} < 50')

    manifest = meta.copy()
    manifest['n_obs_SM'] = sm_counts.reindex(meta.index).fillna(0).astype(int)
    manifest['n_obs_1M'] = m1_counts.reindex(meta.index).fillna(0).astype(int)
    manifest['split'] = manifest.index.to_series().map(
        lambda s: 'train' if s in train_sites else 'test')
    manifest = manifest.reset_index()[
        ['site_name', 'latitude', 'longitude', 'landcover',
         'split', 'n_obs_SM', 'n_obs_1M']]

    lc_train = manifest[manifest['split'] == 'train']['landcover'].value_counts()
    lc_test = manifest[manifest['split'] == 'test']['landcover'].value_counts()
    log(f'\n- Landcover in train:\n{lc_train.to_string()}')
    log(f'\n- Landcover in test:\n{lc_test.to_string()}')

    all_lcs = set(manifest['landcover'].unique())
    for lc in all_lcs:
        if lc not in lc_train.index or lc not in lc_test.index:
            stop(f'landcover {lc} missing from one split')

    manifest.to_csv(MANIFEST, index=False)
    log(f'\n- Wrote {MANIFEST}')


if __name__ == '__main__':
    main()
