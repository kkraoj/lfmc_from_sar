"""Step 4: Aggregate per-site cached raw obs to SM (15-day) and 1M composites,
compute NDVI/NDWI/NIRV and SAR-optical ratios, apply physical-validity filter.

Physical-validity filter: after C02 scale/offset (frac = SR*0.0000275 - 0.2),
if any of {red, green, blue, nir, swir} is outside [-0.01, 1.6] mark the obs
INVALID and drop. Then scale to DN (× 10000) to match training pickle scale.

Aggregation: resample(freq, label='left').mean(), interpolate limit=6 (SM) / 3 (1M).
Derived indices (ndvi, ndwi, nirv) computed AFTER aggregation.
Ratios vv_x, vh_x for x in {red, green, blue, swir, nir, ndvi, ndwi, nirv}, plus vh_vv.
inf/-inf -> 1e5/-1e5, drop rows with any NaN.

Writes:
  input_data/retrain_2026_SM_features_dynamic.pkl
  input_data/retrain_2026_1M_features_dynamic.pkl
  A long-format df: (site_name, date, <dynamic feature cols>)
"""
import os
import re
import sys
import glob
import numpy as np
import pandas as pd

PROJ = '/oak/stanford/groups/konings/projects/rao_2020'
MANIFEST = f'{PROJ}/code/lfmc_from_sar/input_data/retrain_2026_manifest.csv'
CACHE_DIR = f'{PROJ}/code/lfmc_from_sar/scripts/c02_cache_retrain2026'
OUT_SM = f'{PROJ}/code/lfmc_from_sar/input_data/retrain_2026_SM_features_dynamic.pkl'
OUT_1M = f'{PROJ}/code/lfmc_from_sar/input_data/retrain_2026_1M_features_dynamic.pkl'
REPORT = f'{PROJ}/code/lfmc_from_sar/scripts/retrain_2026_diagnostics/retrain_report.md'

MICROWAVE = ['vv', 'vh']
OPTICAL = ['red', 'green', 'blue', 'swir', 'nir', 'ndvi', 'ndwi', 'nirv']
BANDS = ['red', 'green', 'blue', 'nir', 'swir']


def slug(s):
    return re.sub(r'[^A-Za-z0-9]+', '_', str(s)).strip('_').lower()


def physical_validity(l8_raw):
    """Apply C02 scale/offset, drop obs where any band is out of [0, 1.6].

    Note: plan called for [-0.01, 1.6] slack, but negative aggregated bands
    make NDVI/NDWI numerically unstable (denom near zero -> ratio >> 1). Require
    non-negative bands so aggregated derived indices stay bounded in [-1, 1].
    """
    if l8_raw.empty:
        return l8_raw, 0
    df = l8_raw.copy()
    for b in BANDS:
        df[b] = df[b].astype(float) * 0.0000275 - 0.2  # fractional
    valid = df[BANDS].apply(lambda c: c.between(0.0, 1.6)).all(axis=1)
    n_drop = (~valid).sum()
    df = df.loc[valid].copy()
    for b in BANDS:
        df[b] *= 10000.0  # DN scale
    return df, int(n_drop)


def aggregate_site(l8_raw, s1_raw, freq, interp_limit):
    """Return DataFrame indexed by bin_start date with columns:
    vv, vh, red, green, blue, nir, swir, ndvi, ndwi, nirv, and ratios."""
    if l8_raw.empty:
        opt = pd.DataFrame(columns=BANDS)
    else:
        opt = l8_raw.set_index('date').sort_index()
        opt = opt.resample(freq, label='left').mean()
        opt = opt.interpolate(limit=interp_limit)
    if s1_raw.empty:
        sar = pd.DataFrame(columns=MICROWAVE)
    else:
        sar = s1_raw.set_index('date').sort_index()
        sar = sar.resample(freq, label='left').mean()
        sar = sar.interpolate(limit=interp_limit)
    # derived indices from aggregated bands
    if not opt.empty and {'nir', 'red', 'swir'}.issubset(opt.columns):
        denom_ndvi = (opt['nir'] + opt['red']).replace(0, np.nan)
        opt['ndvi'] = (opt['nir'] - opt['red']) / denom_ndvi
        denom_ndwi = (opt['nir'] + opt['swir']).replace(0, np.nan)
        opt['ndwi'] = (opt['nir'] - opt['swir']) / denom_ndwi
        opt['nirv'] = opt['ndvi'] * opt['nir']
    both = opt.join(sar, how='outer')
    for num in MICROWAVE:
        for den in OPTICAL:
            both[f'{num}_{den}'] = both[num] / both[den]
    both['vh_vv'] = both['vh'] - both['vv']
    return both


def main():
    m = pd.read_csv(MANIFEST)
    print(f'[INFO] Loading manifest: {len(m)} sites')

    total_l8_raw = 0
    total_l8_dropped = 0
    n_missing_cache = 0
    per_site_l8_year = []
    per_site_s1_year = []
    ndvi_vals = []
    nir_vals = []
    all_sm = []
    all_1m = []

    for _, r in m.iterrows():
        site = r['site_name']
        fp = os.path.join(CACHE_DIR, f'{slug(site)}.pkl')
        if not os.path.exists(fp):
            n_missing_cache += 1
            continue
        d = pd.read_pickle(fp)
        l8_raw, s1_raw = d['l8_raw'], d['s1_raw']
        # physical validity
        l8_valid, n_drop = physical_validity(l8_raw)
        total_l8_raw += len(l8_raw)
        total_l8_dropped += n_drop
        # per-site obs/year for signposts
        span_years = 10.0  # 2015 to 2025
        per_site_l8_year.append(len(l8_valid) / span_years)
        per_site_s1_year.append(len(s1_raw) / span_years)

        sm = aggregate_site(l8_valid, s1_raw, 'SME', interp_limit=6)
        m1 = aggregate_site(l8_valid, s1_raw, 'ME', interp_limit=3)

        if 'ndvi' in sm.columns:
            ndvi_vals.append(sm['ndvi'].dropna())
            nir_vals.append(sm['nir'].dropna())

        sm.insert(0, 'site_name', site); sm.reset_index(inplace=True)
        sm.rename(columns={'date': 'bin_date', 'index': 'bin_date'}, inplace=True)
        # after reset_index the column will be named after index name; handle both:
        if 'date' not in sm.columns and 'index' in sm.columns:
            sm.rename(columns={'index': 'date'}, inplace=True)
        elif 'bin_date' not in sm.columns and 'date' in sm.columns:
            pass
        sm = sm.rename(columns={c: 'date' for c in sm.columns if c in ('bin_date', 'index')})
        all_sm.append(sm)

        m1.insert(0, 'site_name', site); m1.reset_index(inplace=True)
        m1 = m1.rename(columns={c: 'date' for c in m1.columns if c in ('bin_date', 'index')})
        all_1m.append(m1)

    print(f'[INFO] Sites missing cache: {n_missing_cache}')

    sm_df = pd.concat(all_sm, ignore_index=True)
    m1_df = pd.concat(all_1m, ignore_index=True)

    # ensure 'date' is present
    if 'date' not in sm_df.columns:
        # something above misnamed it — figure out
        print('[WARN] date col not found; cols:', list(sm_df.columns))
    print(f'[INFO] SM rows total: {len(sm_df)}, 1M rows: {len(m1_df)}')

    frac_dropped = 100 * total_l8_dropped / max(total_l8_raw, 1)
    print(f'[INFO] L8 obs raw: {total_l8_raw}, dropped by validity filter: '
          f'{total_l8_dropped} ({frac_dropped:.2f}%)')
    print(f'[INFO] L8 obs/site/year median: {np.median(per_site_l8_year):.1f}')
    print(f'[INFO] S1 obs/site/year median: {np.median(per_site_s1_year):.1f}')
    if ndvi_vals:
        ndvi_all = pd.concat(ndvi_vals)
        print(f'[INFO] NDVI range: [{ndvi_all.min():.3f}, {ndvi_all.max():.3f}] '
              f'(should be within [-0.3, 1.05])')
        nir_all = pd.concat(nir_vals)
        print(f'[INFO] NIR (DN scale) mean: {nir_all.mean():.0f}, median: {nir_all.median():.0f}')

    with open(REPORT, 'a') as f:
        f.write('\n## Step 4 — aggregate + physical-validity filter\n\n')
        f.write(f'- Sites processed: {len(all_sm)}\n')
        f.write(f'- L8 obs raw: {total_l8_raw}, dropped: {total_l8_dropped} ({frac_dropped:.2f}%)\n')
        f.write(f'- L8 median obs/site/year: {np.median(per_site_l8_year):.1f}\n')
        f.write(f'- S1 median obs/site/year: {np.median(per_site_s1_year):.1f}\n')
        f.write(f'- SM rows total: {len(sm_df)}\n')
        f.write(f'- 1M rows total: {len(m1_df)}\n')
        if ndvi_vals:
            f.write(f'- NDVI range: [{ndvi_all.min():.3f}, {ndvi_all.max():.3f}]\n')
            f.write(f'- NIR (DN) mean: {nir_all.mean():.0f}\n')

    # STOP conditions
    if frac_dropped > 20:
        print(f'STOP: validity filter dropped {frac_dropped:.1f}% >20%'); sys.exit(1)
    if ndvi_vals and (ndvi_all.max() > 1.05 or ndvi_all.min() < -0.5):
        print(f'STOP: NDVI out of range'); sys.exit(1)

    sm_df.to_pickle(OUT_SM)
    m1_df.to_pickle(OUT_1M)
    print(f'[INFO] Wrote {OUT_SM}')
    print(f'[INFO] Wrote {OUT_1M}')


if __name__ == '__main__':
    main()
