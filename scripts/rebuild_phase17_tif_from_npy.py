"""Re-rasterize a phase17 LFMC prediction .npy into a .tif using np.round() for
pixel assignment, fixing the one-pixel-stripe aliasing caused by floor().

Usage:
  python rebuild_phase17_tif_from_npy.py --date 2023-07-15
  python rebuild_phase17_tif_from_npy.py --all
"""
import argparse, glob, os, re, numpy as np, pandas as pd, rasterio

PROJ   = '/oak/stanford/groups/konings/projects/rao_2020'
MAPDIR = f'{PROJ}/data/lfmc_maps'
TIFDIR = f'{PROJ}/data/inputs_250m_c02_match'


def find_l8_template(date_str):
    pat = re.compile(f'^{date_str}_cloudsnowfree_l8.*\\.tif$')
    for f in sorted(os.listdir(TIFDIR)):
        if pat.match(f):
            return os.path.join(TIFDIR, f)
    return None


def rebuild(date, LATS, LONS):
    npy = f'{MAPDIR}/lfmc_map_{date}_phase17.npy'
    tif_out = f'{MAPDIR}/lfmc_map_{date}_phase17.tif'
    if not os.path.exists(npy):
        print(f'[SKIP] {date}: no npy'); return False

    template = find_l8_template(date)
    if template is None:
        print(f'[SKIP] {date}: no L8 template'); return False

    with rasterio.open(template) as r0:
        H, W = r0.shape
        transform, crs = r0.transform, r0.crs

    preds = np.load(npy)
    out = np.full((H, W), np.nan, dtype=np.float32)
    inv_t = ~transform
    for s in range(0, len(preds), 1_000_000):
        e = min(s + 1_000_000, len(preds))
        cols_f, rows_f = inv_t * (LONS[s:e], LATS[s:e])
        rows = np.round(rows_f).astype(int)
        cols = np.round(cols_f).astype(int)
        inside = (rows >= 0) & (rows < H) & (cols >= 0) & (cols < W)
        out[rows[inside], cols[inside]] = preds[s:e][inside]

    with rasterio.open(tif_out, 'w', driver='GTiff', height=H, width=W, count=1,
                       dtype='float32', crs=crs, transform=transform, nodata=np.nan,
                       compress='lzw') as dst:
        dst.write(out, 1)
    finite = np.isfinite(out).sum()
    print(f'[OK] {date}: wrote {tif_out}, finite={finite:,}/{H*W:,} ({finite/(H*W)*100:.1f}%)')
    return True


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--date')
    g.add_argument('--all', action='store_true')
    args = ap.parse_args()

    # Load static latlon once (big)
    latlon = pd.read_pickle(f'{PROJ}/data/static/map_lat_lon_p36_250m_latlon_float32')
    LATS = latlon['latitude'].values.astype(np.float64)
    LONS = latlon['longitude'].values.astype(np.float64)

    if args.date:
        rebuild(args.date, LATS, LONS)
    else:
        npys = sorted(glob.glob(f'{MAPDIR}/lfmc_map_*_phase17.npy'))
        for npy in npys:
            date = os.path.basename(npy).replace('lfmc_map_', '').replace('_phase17.npy', '')
            rebuild(date, LATS, LONS)


if __name__ == '__main__':
    main()
