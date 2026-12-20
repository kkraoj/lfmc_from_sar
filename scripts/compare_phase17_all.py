"""Aggregate accuracy test across all completed phase17 maps vs cache_pred at NFMD sites."""
import os, glob, numpy as np, pandas as pd
from scipy.spatial import cKDTree

PROJ = '/oak/stanford/groups/konings/projects/rao_2020'
RUN = f'{PROJ}/code/lfmc_from_sar/scripts/retrain_2026_diagnostics/phase17_runs/saved_k5fuel_s10_f0'

sp = pd.read_csv(f'{RUN}/spatial_val.csv')
sp['date'] = pd.to_datetime(sp['date']).dt.strftime('%Y-%m-%d')
manifest = pd.read_csv(f'{PROJ}/code/lfmc_from_sar/input_data/retrain_2026_manifest.csv')
site_latlon = {r['site_name']: (r['latitude'], r['longitude']) for _, r in manifest.iterrows()}
latlon = pd.read_pickle(f'{PROJ}/data/static/map_lat_lon_p36_250m_latlon_float32')
tree = cKDTree(np.column_stack([latlon['latitude'].values.astype(np.float64),
                                 latlon['longitude'].values.astype(np.float64)]))

npys = sorted(glob.glob(f'{PROJ}/data/lfmc_maps/lfmc_map_*_phase17.npy'))
print(f'Found {len(npys)} phase17 .npy files.')
print(f'{"date":<12s} {"n":>4s} {"mean|d|":>8s} {"max|d|":>8s} {"corr":>6s} {"R2":>7s}')

all_cp, all_vp = [], []
for npy in npys:
    date = os.path.basename(npy).replace('lfmc_map_', '').replace('_phase17.npy', '')
    cases = sp[sp.date == date]
    if cases.empty:
        print(f'{date:<12s}  no cache_pred entries')
        continue
    preds = np.load(npy)
    cp, vp = [], []
    for _, row in cases.iterrows():
        if row.site not in site_latlon:
            continue
        _, idx = tree.query([site_latlon[row.site][0], site_latlon[row.site][1]])
        v = float(preds[idx])
        if np.isnan(v):
            continue
        cp.append(float(row.pred)); vp.append(v)
    if not cp:
        print(f'{date:<12s}  no valid site predictions')
        continue
    cp_a = np.array(cp); vp_a = np.array(vp)
    d = vp_a - cp_a
    if len(cp_a) > 1 and cp_a.std() > 0:
        r2 = 1 - ((cp_a - vp_a) ** 2).sum() / ((cp_a - cp_a.mean()) ** 2).sum()
        corr = np.corrcoef(cp_a, vp_a)[0, 1]
    else:
        r2 = float('nan'); corr = float('nan')
    print(f'{date:<12s} {len(cp_a):>4d} {np.abs(d).mean():>8.2f} {np.abs(d).max():>8.2f} {corr:>6.3f} {r2:>+7.3f}')
    all_cp.extend(cp); all_vp.extend(vp)

if all_cp:
    cp_a = np.array(all_cp); vp_a = np.array(all_vp)
    d = vp_a - cp_a
    r2 = 1 - ((cp_a - vp_a) ** 2).sum() / ((cp_a - cp_a.mean()) ** 2).sum()
    corr = np.corrcoef(cp_a, vp_a)[0, 1]
    print()
    print(f'{"ALL":<12s} {len(cp_a):>4d} {np.abs(d).mean():>8.2f} {np.abs(d).max():>8.2f} {corr:>6.3f} {r2:>+7.3f}')
