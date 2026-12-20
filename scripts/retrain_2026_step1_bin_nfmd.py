"""Step 1: Bin NFMD labels into SM (15-day) and 1M bins per site.

Filters:
  - 2015-06-01 <= date <= 2024-12-31
  - LFMC <= 400
  - landcover != 'crop'
  - CONUS bounds: -125 <= lon <= -100, 32 <= lat <= 49

Bin per (site_name, fuel_type) with resample('SME'/'ME', label='left').
Then average across fuel_types per (site, bin_date) to match paper convention.

Writes:
  input_data/nfmd_binned_SM_2026.csv
  input_data/nfmd_binned_1M_2026.csv

Signposts (from RETRAINING_PLAN.md sec 5b):
  Rows retained after filter (SM): expected 30k-60k, STOP if <10k or >120k
  Sites with >=5 SM bins: expected 350-500, STOP if <200
  Date range: 2015-06 to 2024-12
  Mean LFMC across all bins: expected 90-140%, STOP if <50 or >200
"""
import sys
import pandas as pd
import numpy as np

PROJ = '/oak/stanford/groups/konings/projects/rao_2020'
NFMD_CSV = f'{PROJ}/data/new_sites/nfmd_processed.csv'
OUT_SM = f'{PROJ}/code/lfmc_from_sar/input_data/nfmd_binned_SM_2026.csv'
OUT_1M = f'{PROJ}/code/lfmc_from_sar/input_data/nfmd_binned_1M_2026.csv'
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
        f.write('\n## Step 1 — NFMD label binning\n\n')

    df = pd.read_csv(NFMD_CSV, parse_dates=['date'])
    df['date'] = df['date'].dt.tz_localize(None)
    log(f'- Loaded {len(df):,} raw rows from nfmd_processed.csv')

    n0 = len(df)
    df = df[(df['date'] >= '2015-06-01') & (df['date'] <= '2024-12-31')]
    log(f'- After date filter [2015-06-01, 2024-12-31]: {len(df):,} ({100*len(df)/n0:.1f}%)')
    df = df[(df['lfmc'] >= 10) & (df['lfmc'] <= 400)]
    log(f'- After 10<=LFMC<=400: {len(df):,}')
    df = df[df['landcover'] != 'crop']
    log(f'- After landcover != crop: {len(df):,}')
    df = df[(df['longitude'] >= -125) & (df['longitude'] <= -100) &
            (df['latitude'] >= 32) & (df['latitude'] <= 49)]
    log(f'- After CONUS bounds: {len(df):,}')

    if len(df) < 10_000:
        stop(f'Rows after filter = {len(df)} < 10,000')

    log(f'- Unique site_name after filter: {df["site_name"].nunique():,}')
    log(f'- Landcover breakdown:\n' + df['landcover'].value_counts().to_string())
    log(f'- Fuel type count: {df["fuel_type"].nunique()}')

    def bin_labels(freq):
        # per (site, fuel) resample, mean; then average across fuel per (site, bin_date).
        d = df.set_index('date')[['site_name', 'fuel_type', 'lfmc', 'latitude',
                                   'longitude', 'landcover']].copy()
        binned = (d.groupby(['site_name', 'fuel_type'])
                    .resample(freq, label='left')['lfmc']
                    .mean()
                    .dropna()
                    .reset_index())
        # collapse fuel_type -> mean lfmc per (site, date)
        site_meta = df.drop_duplicates('site_name').set_index('site_name')[
            ['latitude', 'longitude', 'landcover']]
        out = (binned.groupby(['site_name', 'date'])['lfmc']
                     .mean()
                     .reset_index()
                     .rename(columns={'lfmc': 'lfmc_mean'}))
        out = out.merge(site_meta, left_on='site_name', right_index=True, how='left')
        return out

    sm = bin_labels('SME')
    m1 = bin_labels('ME')

    log(f'\n- SM binned rows: {len(sm):,}')
    log(f'- 1M binned rows: {len(m1):,}')
    log(f'- SM date range: {sm["date"].min()} to {sm["date"].max()}')
    log(f'- 1M date range: {m1["date"].min()} to {m1["date"].max()}')
    log(f'- SM mean LFMC: {sm["lfmc_mean"].mean():.1f}, median: {sm["lfmc_mean"].median():.1f}')
    log(f'- 1M mean LFMC: {m1["lfmc_mean"].mean():.1f}, median: {m1["lfmc_mean"].median():.1f}')

    if len(sm) < 10_000 or len(sm) > 120_000:
        stop(f'SM rows {len(sm)} outside [10k, 120k]')
    if sm['lfmc_mean'].mean() < 50 or sm['lfmc_mean'].mean() > 200:
        stop(f'SM mean LFMC {sm["lfmc_mean"].mean():.1f} outside [50, 200]')

    counts = sm.groupby('site_name').size()
    good_sm = (counts >= 5).sum()
    log(f'- Sites with >=5 SM bins: {good_sm} (of {len(counts)})')
    if good_sm < 200:
        stop(f'Sites with >=5 SM bins = {good_sm} < 200')

    sm.to_csv(OUT_SM, index=False)
    m1.to_csv(OUT_1M, index=False)
    log(f'\n- Wrote {OUT_SM}')
    log(f'- Wrote {OUT_1M}')


if __name__ == '__main__':
    main()
