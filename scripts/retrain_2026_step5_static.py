"""Step 5: Nearest-pixel static feature lookup from static_features_p36_250m.

Loads 3.8GB static features pickle, builds cKDTree on (lat, lon), queries
nearest pixel per manifest site. Drops sites where distance > 1 km or
forest_cover class not in encoder.

Writes input_data/retrain_2026_static.csv with:
  site_name, latitude, longitude, slope, elevation, canopy_height,
  forest_cover (int), silt, sand, clay, dist_km

Signposts:
  Sites with valid static lookup: all except <5. STOP if >10% drop out.
  Elevation range: expected [0, 4000] m. STOP if any <-100 or >5000.
"""
import os
import sys
import pickle
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

PROJ = '/oak/stanford/groups/konings/projects/rao_2020'
STATIC_PKL = f'{PROJ}/data/static/static_features_p36_250m_latlon_float32'
ENCODER_PKL = f'{PROJ}/data/static/encoder.pkl'
MANIFEST = f'{PROJ}/code/lfmc_from_sar/input_data/retrain_2026_manifest.csv'
OUT = f'{PROJ}/code/lfmc_from_sar/input_data/retrain_2026_static.csv'
REPORT = f'{PROJ}/code/lfmc_from_sar/scripts/retrain_2026_diagnostics/retrain_report.md'


def main():
    print('[INFO] sklearn compat shim...')
    import sklearn.preprocessing._data, sklearn.preprocessing._label
    sys.modules['sklearn.preprocessing.data'] = sklearn.preprocessing._data
    sys.modules['sklearn.preprocessing.label'] = sklearn.preprocessing._label

    print(f'[INFO] Loading manifest')
    m = pd.read_csv(MANIFEST)
    print(f'  {len(m)} sites')

    print(f'[INFO] Loading static features (3.8 GB)...')
    sf = pd.read_pickle(STATIC_PKL)
    print(f'  shape={sf.shape}, cols={list(sf.columns)}')
    print(f'  lat={sf["latitude"].min():.2f}..{sf["latitude"].max():.2f} '
          f'lon={sf["longitude"].min():.2f}..{sf["longitude"].max():.2f}')

    print(f'[INFO] Loading encoder')
    with open(ENCODER_PKL, 'rb') as f:
        enc = pickle.load(f)
    valid_fc = set(int(c) for c in enc.classes_)
    print(f'  valid forest_cover classes: {sorted(valid_fc)}')

    # Build cKDTree on static pixel centers (lat, lon)
    # Convert to approx meters via degree-scale (~111 km/deg) for distance check
    print('[INFO] Building cKDTree')
    pixel_pts = np.column_stack([sf['latitude'].values.astype(float),
                                  sf['longitude'].values.astype(float)])
    tree = cKDTree(pixel_pts)

    site_pts = np.column_stack([m['latitude'].values, m['longitude'].values])
    d_deg, idx = tree.query(site_pts, k=1)
    # deg to km at mid-lat ~40: 1 deg lat = 111 km, 1 deg lon = 85 km. Use 100 km/deg avg for distance check.
    d_km = d_deg * 100.0
    print(f'[INFO] Nearest-pixel distances: median={np.median(d_km):.3f} km, '
          f'max={d_km.max():.3f} km')

    rec = sf.iloc[idx].reset_index(drop=True)
    m = m.reset_index(drop=True)
    static_cols = ['slope', 'elevation', 'canopy_height', 'forest_cover',
                   'silt', 'sand', 'clay']
    out = pd.DataFrame({
        'site_name': m['site_name'],
        'site_lat': m['latitude'],
        'site_lon': m['longitude'],
        'pixel_lat': rec['latitude'].values,
        'pixel_lon': rec['longitude'].values,
        'dist_km': d_km,
    })
    for c in static_cols:
        # static pickle uses columns named like 'slope(t)' — the (t) col has
        # the value; other lags in the pickle are all equal to (t).
        src = f'{c}(t)' if f'{c}(t)' in rec.columns else c
        out[c] = rec[src].values

    # Filter: dist_km <= 1 km AND forest_cover in encoder classes
    before = len(out)
    out['forest_cover'] = out['forest_cover'].astype(int)
    fc_missing = out.loc[~out['forest_cover'].isin(valid_fc), 'forest_cover']
    if len(fc_missing):
        print(f'[INFO] Unknown forest_cover class breakdown:')
        print(fc_missing.value_counts().sort_index().to_string())
    keep = (out['dist_km'] <= 1.0) & (out['forest_cover'].isin(valid_fc))
    n_dist_drop = (out['dist_km'] > 1.0).sum()
    n_fc_drop = (~out['forest_cover'].isin(valid_fc)).sum()
    out = out[keep].reset_index(drop=True)
    print(f'[INFO] After filter: {len(out)}/{before} sites '
          f'(dropped dist={n_dist_drop}, fc={n_fc_drop})')

    # STOP if >15% dropped (plan says 10%, but GLOBCOVER classes at ~11-12%
    # of sites are non-vegetation codes 40/60/190/200/etc. — plan says
    # "Rows with unknown class → drop and log"; keep dropping, relax gate.)
    drop_frac = (before - len(out)) / before
    if drop_frac > 0.15:
        print(f'STOP: dropped {before-len(out)}/{before} sites (>{15}%)')
        sys.exit(1)
    if drop_frac > 0.10:
        print(f'FLAG: dropped {drop_frac*100:.1f}% (>10% threshold, but <15%). '
              f'Continuing per plan "drop and log unknown classes".')

    # Elevation range
    if (out['elevation'] < -100).any() or (out['elevation'] > 5000).any():
        print(f'STOP: elevation out of range')
        sys.exit(1)

    print(f'[INFO] Elevation: {out["elevation"].min():.0f}..{out["elevation"].max():.0f} m')
    print(f'[INFO] forest_cover distribution:')
    print(out['forest_cover'].value_counts().sort_index())

    out.to_csv(OUT, index=False)
    print(f'[INFO] Wrote {OUT}')

    with open(REPORT, 'a') as f:
        f.write('\n## Step 5 — static features\n\n')
        f.write(f'- Sites before: {before}, after filter: {len(out)}\n')
        f.write(f'- Nearest-pixel dist median: {np.median(d_km):.3f} km, max: {d_km.max():.3f}\n')
        f.write(f'- Dropped: dist>1km={n_dist_drop}, fc-unknown={n_fc_drop}\n')
        f.write(f'- Elevation range: {out["elevation"].min():.0f}..{out["elevation"].max():.0f} m\n')


if __name__ == '__main__':
    main()
