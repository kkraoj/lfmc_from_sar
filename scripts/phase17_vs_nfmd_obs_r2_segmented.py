"""Segmented R2 of phase17 LFMC maps against NFMD field observations.

Four segments:
  1. Overall across all (site, date) pairs.
  2. Overall excluding the last 12 months of NFMD obs.
  3. Only the last 12 months of NFMD obs.
  4. Grouped by forest_cover class (from static_features file at each
     site's nearest pixel).

Ground truth: .../input_data/nfmd_binned_SM_2026.csv
Predictions:  .../data/lfmc_maps/lfmc_map_<YYYY-MM-DD>_phase17.npy
              (indexed by rows of map_lat_lon_p36_250m_latlon_float32)

Follows the same nearest-pixel KDTree pattern used in
compare_phase17_vs_nfmd_obs.py.
"""
import os
import glob
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

PROJ = '/oak/stanford/groups/konings/projects/rao_2020'
OUT_DIR = f'{PROJ}/code/lfmc_from_sar/scripts'

# ESA-ish class labels used elsewhere in the repo (plot_functions.py).
LC_LABELS = {
    14: 'crop',
    20: 'crop',
    30: 'crop',
    50: 'Closed broadleaf deciduous',
    70: 'Closed needleleaf evergreen',
    90: 'Mixed forest',
    100: 'Mixed forest',
    110: 'Shrub/grassland',
    120: 'grassland/shrubland',
    130: 'Shrubland',
    140: 'Grassland',
    150: 'Sparse vegetation',
    160: 'Regularly flooded forest',
}


def summary(label, obs, pred):
    o = np.asarray(obs, dtype=np.float64)
    p = np.asarray(pred, dtype=np.float64)
    n = len(o)
    if n == 0:
        return {'segment': label, 'n': 0, 'mean_abs_d': None,
                'corr': None, 'r2': None}
    d = p - o
    mean_abs = float(np.abs(d).mean())
    if n > 1 and o.std() > 0:
        r2 = 1.0 - ((o - p) ** 2).sum() / ((o - o.mean()) ** 2).sum()
        corr = float(np.corrcoef(o, p)[0, 1])
    else:
        r2 = float('nan')
        corr = float('nan')
    return {'segment': label, 'n': int(n), 'mean_abs_d': mean_abs,
            'corr': corr if np.isfinite(corr) else None,
            'r2': float(r2) if np.isfinite(r2) else None}


def main():
    print('Loading NFMD SM-binned observations...', flush=True)
    nfmd = pd.read_csv(f'{PROJ}/code/lfmc_from_sar/input_data/nfmd_binned_SM_2026.csv')
    nfmd['date'] = pd.to_datetime(nfmd['date'])
    print(f'  {len(nfmd)} obs across {nfmd.date.nunique()} dates and '
          f'{nfmd.site_name.nunique()} sites', flush=True)

    manifest = pd.read_csv(f'{PROJ}/code/lfmc_from_sar/input_data/retrain_2026_manifest.csv')
    site_latlon = {r['site_name']: (r['latitude'], r['longitude'])
                   for _, r in manifest.iterrows()}
    print(f'  manifest has {len(site_latlon)} sites', flush=True)

    print('Loading map_lat_lon pickle and building KDTree...', flush=True)
    latlon = pd.read_pickle(f'{PROJ}/data/static/map_lat_lon_p36_250m_latlon_float32')
    tree = cKDTree(np.column_stack([
        latlon['latitude'].values.astype(np.float64),
        latlon['longitude'].values.astype(np.float64),
    ]))
    print(f'  KDTree built over {len(latlon):,} pixels', flush=True)

    print('Loading static_features (for forest_cover lookup)...', flush=True)
    static_grid = pd.read_pickle(
        f'{PROJ}/data/static/static_features_p36_250m_latlon_float32')
    # Column name convention used by the diag scripts.
    fc_col = 'forest_cover(t)' if 'forest_cover(t)' in static_grid.columns else (
        'forest_cover' if 'forest_cover' in static_grid.columns else None)
    if fc_col is None:
        raise RuntimeError(
            f"forest_cover column not found in static_grid columns: "
            f"{[c for c in static_grid.columns if 'forest' in c.lower()][:5]}")
    print(f'  static_grid rows={len(static_grid):,}; forest_cover col={fc_col}',
          flush=True)

    # Precompute nearest-pixel idx, forest_cover for each manifest site.
    site_idx = {}
    site_fc = {}
    for s, (lat, lon) in site_latlon.items():
        _, idx = tree.query([lat, lon])
        idx = int(idx)
        site_idx[s] = idx
        try:
            site_fc[s] = int(static_grid[fc_col].iloc[idx])
        except Exception:
            site_fc[s] = None

    npys = sorted(glob.glob(f'{PROJ}/data/lfmc_maps/lfmc_map_*_phase17.npy'))
    print(f'Found {len(npys)} phase17 .npy files.', flush=True)

    # Walk every (map, obs) pair and record per-row (date, site, obs, pred, fc).
    print(f'{"date":<12s} {"n":>5s} {"mean|d|":>8s} {"corr":>6s} {"R2":>7s}',
          flush=True)

    rows = []
    per_date = []
    skipped_site = 0
    skipped_nan = 0
    skipped_no_obs = 0

    nfmd_by_date = {d.strftime('%Y-%m-%d'): grp
                    for d, grp in nfmd.groupby('date')}

    for npy in npys:
        date = os.path.basename(npy).replace('lfmc_map_', '').replace(
            '_phase17.npy', '')
        obs_grp = nfmd_by_date.get(date)
        if obs_grp is None or obs_grp.empty:
            skipped_no_obs += 1
            continue
        preds = np.load(npy)
        olist, plist = [], []
        for _, row in obs_grp.iterrows():
            site = row['site_name']
            if site not in site_idx:
                skipped_site += 1
                continue
            v = float(preds[site_idx[site]])
            if not np.isfinite(v):
                skipped_nan += 1
                continue
            o = float(row['lfmc_mean'])
            olist.append(o)
            plist.append(v)
            rows.append({
                'date': date,
                'site_name': site,
                'latitude': site_latlon[site][0],
                'longitude': site_latlon[site][1],
                'lfmc_obs': o,
                'lfmc_pred': v,
                'forest_cover': site_fc.get(site),
            })
        if not olist:
            continue
        o_arr = np.array(olist)
        p_arr = np.array(plist)
        d = p_arr - o_arr
        if len(o_arr) > 1 and o_arr.std() > 0:
            r2 = 1 - ((o_arr - p_arr) ** 2).sum() / (
                (o_arr - o_arr.mean()) ** 2).sum()
            corr = np.corrcoef(o_arr, p_arr)[0, 1]
        else:
            r2 = float('nan')
            corr = float('nan')
        print(f'{date:<12s} {len(o_arr):>5d} {np.abs(d).mean():>8.2f} '
              f'{corr:>6.3f} {r2:>+7.3f}', flush=True)
        per_date.append({'date': date, 'n': len(o_arr),
                         'mean_abs_d': float(np.abs(d).mean()),
                         'corr': float(corr) if np.isfinite(corr) else None,
                         'r2': float(r2) if np.isfinite(r2) else None})

    print(f'\nskipped: sites_not_in_manifest={skipped_site} '
          f'nan_pred={skipped_nan} map_dates_no_obs={skipped_no_obs}',
          flush=True)

    if not rows:
        print('No overlapping (date, site) pairs found; aborting.', flush=True)
        return

    pairs = pd.DataFrame(rows)
    pairs['date'] = pd.to_datetime(pairs['date'])

    # Save per-pair and per-date breakdowns.
    pairs_csv = f'{OUT_DIR}/phase17_vs_nfmd_obs_pairs_segmented.csv'
    perdate_csv = f'{OUT_DIR}/phase17_vs_nfmd_obs_r2_segmented_per_date.csv'
    pairs.to_csv(pairs_csv, index=False)
    pd.DataFrame(per_date).to_csv(perdate_csv, index=False)
    print(f'\nWrote per-pair CSV:   {pairs_csv}', flush=True)
    print(f'Wrote per-date CSV:   {perdate_csv}', flush=True)

    # Segment splits.
    max_date = pairs['date'].max()
    cutoff = max_date - pd.DateOffset(years=1)
    print(f'\nmax obs date in retained pairs: {max_date.date()}', flush=True)
    print(f'last-year cutoff (inclusive of last 12 months): > {cutoff.date()}',
          flush=True)

    seg_rows = []
    seg_rows.append(summary('overall', pairs['lfmc_obs'], pairs['lfmc_pred']))

    older = pairs[pairs['date'] <= cutoff]
    newer = pairs[pairs['date'] > cutoff]
    seg_rows.append(summary('overall_excl_last_12mo', older['lfmc_obs'],
                            older['lfmc_pred']))
    seg_rows.append(summary('last_12mo_only', newer['lfmc_obs'],
                            newer['lfmc_pred']))

    # Per-landcover.
    by_lc_rows = []
    lc_series = pairs['forest_cover']
    for lc in sorted(pd.Series(lc_series.dropna().unique()).astype(int)):
        sub = pairs[pairs['forest_cover'] == lc]
        s = summary(f'landcover_{lc}', sub['lfmc_obs'], sub['lfmc_pred'])
        s['landcover'] = int(lc)
        s['landcover_label'] = LC_LABELS.get(int(lc), f'unknown_{int(lc)}')
        s['n_sites'] = int(sub['site_name'].nunique())
        by_lc_rows.append(s)

    # Any NFMD sites with unknown forest_cover.
    unk = pairs[pairs['forest_cover'].isna()]
    if len(unk):
        s = summary('landcover_unknown', unk['lfmc_obs'], unk['lfmc_pred'])
        s['landcover'] = None
        s['landcover_label'] = 'unknown'
        s['n_sites'] = int(unk['site_name'].nunique())
        by_lc_rows.append(s)

    # Pretty-print segment summary.
    print('\n=== segment summary ===', flush=True)
    fmt = lambda v, p: ('None' if v is None else f'{v:{p}}')
    print(f'{"segment":<35s} {"n":>7s} {"mean|d|":>9s} {"corr":>7s} {"R2":>8s}',
          flush=True)
    for s in seg_rows:
        print(f'{s["segment"]:<35s} {s["n"]:>7d} '
              f'{fmt(s["mean_abs_d"], "9.3f"):>9s} '
              f'{fmt(s["corr"], "7.3f"):>7s} '
              f'{fmt(s["r2"], "+8.3f"):>8s}', flush=True)

    print('\n=== by landcover ===', flush=True)
    print(f'{"lc":>4s} {"label":<32s} {"n":>7s} {"n_sites":>7s} '
          f'{"mean|d|":>9s} {"corr":>7s} {"R2":>8s}', flush=True)
    for s in by_lc_rows:
        lc_str = ('None' if s['landcover'] is None else f'{s["landcover"]:d}')
        print(f'{lc_str:>4s} {s["landcover_label"][:32]:<32s} '
              f'{s["n"]:>7d} {s["n_sites"]:>7d} '
              f'{fmt(s["mean_abs_d"], "9.3f"):>9s} '
              f'{fmt(s["corr"], "7.3f"):>7s} '
              f'{fmt(s["r2"], "+8.3f"):>8s}', flush=True)

    # Save segment CSVs.
    seg_csv = f'{OUT_DIR}/phase17_vs_nfmd_obs_r2_segments.csv'
    lc_csv = f'{OUT_DIR}/phase17_vs_nfmd_obs_r2_by_landcover.csv'
    pd.DataFrame(seg_rows).to_csv(seg_csv, index=False)
    pd.DataFrame(by_lc_rows).to_csv(lc_csv, index=False)
    print(f'\nWrote segments CSV:   {seg_csv}', flush=True)
    print(f'Wrote landcover CSV:  {lc_csv}', flush=True)


if __name__ == '__main__':
    main()
