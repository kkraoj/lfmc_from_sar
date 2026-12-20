"""Step 3: Query L8 C02 + S1 per site, cache per-site raw DataFrames.

Reads manifest, queries GEE, saves c02_cache_retrain2026/{slug}.pkl containing:
  {site_name, lat, lon, l8_raw, s1_raw}

l8_raw is a DataFrame with per-observation surface reflectance rows (QA_PIXEL
cloud mask already applied). Bands stored as raw SR (integers) so Step 4 can
apply scale/offset + physical-validity filter cleanly.

Resumable — skips sites whose cache file already exists and is non-empty.

Signposts:
  Fraction of sites successfully queried: expected >=95%. STOP if <85%.
  L8 obs per site per year (median): 20-40; flag if <10.
  S1 obs per site per year (median): 30-60; flag if <15.
"""
import os
import re
import sys
import time
import argparse
import warnings
import numpy as np
import pandas as pd
import ee

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

PROJ = '/oak/stanford/groups/konings/projects/rao_2020'
MANIFEST = f'{PROJ}/code/lfmc_from_sar/input_data/retrain_2026_manifest.csv'
CACHE_DIR = f'{PROJ}/code/lfmc_from_sar/scripts/c02_cache_retrain2026'
REPORT = f'{PROJ}/code/lfmc_from_sar/scripts/retrain_2026_diagnostics/retrain_report.md'

GEE_KEY = f'{PROJ}/code/env/gcp_service_account.json'
GEE_SVC = 'lfmc-103@project-3af726f4-b7ec-4b39-ae4.iam.gserviceaccount.com'
GEE_PROJECT = 'project-3af726f4-b7ec-4b39-ae4'

os.makedirs(CACHE_DIR, exist_ok=True)


def slug(s):
    return re.sub(r'[^A-Za-z0-9]+', '_', str(s)).strip('_').lower()


_INIT = False
def ensure_gee():
    global _INIT
    if _INIT:
        return
    creds = ee.ServiceAccountCredentials(GEE_SVC, GEE_KEY)
    ee.Initialize(creds, project=GEE_PROJECT)
    _INIT = True


def fetch_l8_raw(lat, lon, start, end, scale=500, max_retries=3, backoff=8):
    """Return DataFrame of raw per-obs SR (with cloud mask applied).
    Columns: date, blue, green, red, nir, swir (raw SR ints)."""
    pt = ee.Geometry.Point([lon, lat])
    col = (ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
           .filterDate(start, end)
           .filterBounds(pt)
           .select(['SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B6', 'QA_PIXEL']))
    for attempt in range(max_retries):
        try:
            r = col.getRegion(pt, int(scale)).getInfo()
            break
        except Exception as e:
            if attempt == max_retries - 1:
                print(f'    [ERR] L8 getRegion after {max_retries}: {e}')
                return pd.DataFrame()
            time.sleep(backoff * (attempt + 1))
    if len(r) < 2:
        return pd.DataFrame()
    hdr = r[0]
    df = pd.DataFrame(r[1:], columns=hdr)
    df['date'] = pd.to_datetime(df['time'] / 1000, unit='s').dt.normalize()
    df.rename(columns={'SR_B2': 'blue', 'SR_B3': 'green', 'SR_B4': 'red',
                       'SR_B5': 'nir',  'SR_B6': 'swir'}, inplace=True)
    qa = df['QA_PIXEL'].astype('Int64')
    mask = pd.Series(True, index=df.index)
    for bit in (1, 3, 4, 5):
        mask &= ((qa & (1 << bit)) == 0)
    df = df.loc[mask].copy()
    df = df.dropna(subset=['blue', 'green', 'red', 'nir', 'swir'])
    return df[['date', 'blue', 'green', 'red', 'nir', 'swir']].reset_index(drop=True)


def fetch_s1_raw(lat, lon, start, end, scale=500, max_retries=3, backoff=8):
    """Return DataFrame per-obs VV, VH (dB) ASCENDING IW."""
    pt = ee.Geometry.Point([lon, lat])
    col = (ee.ImageCollection('COPERNICUS/S1_GRD')
           .filterDate(start, end)
           .filterBounds(pt)
           .filter(ee.Filter.eq('orbitProperties_pass', 'ASCENDING'))
           .filter(ee.Filter.eq('instrumentMode', 'IW'))
           .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
           .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
           .select(['VV', 'VH']))
    for attempt in range(max_retries):
        try:
            r = col.getRegion(pt, int(scale)).getInfo()
            break
        except Exception as e:
            if attempt == max_retries - 1:
                print(f'    [ERR] S1 getRegion after {max_retries}: {e}')
                return pd.DataFrame()
            time.sleep(backoff * (attempt + 1))
    if len(r) < 2:
        return pd.DataFrame()
    hdr = r[0]
    df = pd.DataFrame(r[1:], columns=hdr)
    df['date'] = pd.to_datetime(df['time'] / 1000, unit='s').dt.normalize()
    df.rename(columns={'VV': 'vv', 'VH': 'vh'}, inplace=True)
    df = df.dropna(subset=['vv', 'vh'])
    return df[['date', 'vv', 'vh']].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--start', default='2015-01-01')
    ap.add_argument('--end', default='2025-01-01')
    ap.add_argument('--limit', type=int, default=0, help='0=all')
    ap.add_argument('--start-idx', type=int, default=0)
    args = ap.parse_args()

    m = pd.read_csv(MANIFEST)
    print(f'[INFO] {len(m)} sites in manifest')
    if args.limit:
        m = m.iloc[args.start_idx:args.start_idx + args.limit]
    else:
        m = m.iloc[args.start_idx:]
    print(f'[INFO] querying {len(m)} sites (indices {args.start_idx}:{args.start_idx + len(m)})')

    ensure_gee()

    n_done, n_fail, n_skip = 0, 0, 0
    stats = []
    for i, r in enumerate(m.itertuples(index=False)):
        site = r.site_name
        lat, lon = float(r.latitude), float(r.longitude)
        fp = os.path.join(CACHE_DIR, f'{slug(site)}.pkl')
        if os.path.exists(fp):
            try:
                d = pd.read_pickle(fp)
                if isinstance(d, dict) and 'l8_raw' in d and 's1_raw' in d:
                    n_skip += 1
                    stats.append({'site': site, 'l8_n': len(d['l8_raw']),
                                  's1_n': len(d['s1_raw']), 'status': 'cached'})
                    if (i + 1) % 25 == 0:
                        print(f'  [{i+1}/{len(m)}] cached {site!r}')
                    continue
            except Exception:
                pass
        t0 = time.time()
        try:
            l8 = fetch_l8_raw(lat, lon, args.start, args.end)
            s1 = fetch_s1_raw(lat, lon, args.start, args.end)
        except Exception as e:
            print(f'  [{i+1}/{len(m)}] ERR {site!r}: {e}')
            n_fail += 1
            stats.append({'site': site, 'l8_n': 0, 's1_n': 0,
                          'status': f'err: {e}'})
            continue
        payload = {'site_name': site, 'lat': lat, 'lon': lon,
                   'start': args.start, 'end': args.end,
                   'l8_raw': l8, 's1_raw': s1}
        pd.to_pickle(payload, fp)
        dt = time.time() - t0
        n_done += 1
        stats.append({'site': site, 'l8_n': len(l8), 's1_n': len(s1),
                      'status': 'ok'})
        print(f'  [{i+1}/{len(m)}] {site!r} L8={len(l8)} S1={len(s1)} ({dt:.1f}s)')

    print(f'\n[INFO] done={n_done} cached={n_skip} failed={n_fail}')
    st = pd.DataFrame(stats)
    st_fp = os.path.join(CACHE_DIR, '_query_stats.csv')
    st.to_csv(st_fp, index=False)
    print(f'[INFO] Stats: {st_fp}')

    with open(REPORT, 'a') as f:
        f.write(f'\n## Step 3 — GEE query\n\n')
        f.write(f'- Sites queried: {len(m)}\n')
        f.write(f'- Newly done: {n_done}, cached-skip: {n_skip}, failed: {n_fail}\n')
        if len(st):
            ok = st[st['status'].isin(['ok', 'cached'])]
            f.write(f'- L8 median obs/site (10y): {ok["l8_n"].median():.0f}\n')
            f.write(f'- S1 median obs/site (10y): {ok["s1_n"].median():.0f}\n')


if __name__ == '__main__':
    main()
