"""Faster full-grid LFMC map. Pre-loads all TIF arrays once, then vectorized pixel indexing.
Expects ~120 GB memory. Writes geotiff + sidecar .npy."""
import os, sys, pickle, warnings, numpy as np, pandas as pd, rasterio, re, gc, time
warnings.filterwarnings("ignore", category=FutureWarning)
sys.modules['sklearn.preprocessing.data'] = __import__('sklearn.preprocessing._data', fromlist=['_'])
sys.modules['sklearn.preprocessing.label'] = __import__('sklearn.preprocessing._label', fromlist=['_'])
sys.path.insert(0, '/oak/stanford/groups/konings/projects/rao_2020/code/lfmc_from_sar/scripts')

PROJ = '/oak/stanford/groups/konings/projects/rao_2020'
STATIC_PKL = f'{PROJ}/data/static/static_features_p36_250m_latlon_float32'
LATLON_PKL = f'{PROJ}/data/static/map_lat_lon_p36_250m_latlon_float32'
TIF_DIR    = f'{PROJ}/data/inputs_250m_c02_match'
ERA5_ROLL  = f'{PROJ}/data/era5_rolling'
ERA5_CLIMO = f'{PROJ}/data/era5_climatology/clim_2015_2023.tif'
RUN        = f'{PROJ}/code/lfmc_from_sar/scripts/retrain_2026_diagnostics/phase17_runs/saved_k5fuel_s10_f0'
OUT_DIR    = f'{PROJ}/data/lfmc_maps'
os.makedirs(OUT_DIR, exist_ok=True)

def sm_bins_ending(target, n=24):
    out = [pd.Timestamp(target)]
    while len(out) < n:
        c = out[-1]
        if c.day == 15: out.append(c.replace(day=1) - pd.Timedelta(days=1))
        else:           out.append(c.replace(day=15))
    return list(reversed(out))

def find_l8_tiles(date_str):
    pat = re.compile(f'^{date_str}_cloudsnowfree_l8.*\\.tif$')
    return sorted(os.path.join(TIF_DIR, f) for f in os.listdir(TIF_DIR) if pat.match(f))

class RasterStack:
    """Reference raster(s) sharing CRS/bounds; sample at (row, col) arrays."""
    def __init__(self, paths, n_bands=None):
        self.readers = []
        for p in paths:
            r = rasterio.open(p)
            nb = n_bands or r.count
            # Load full bands into memory
            arr = np.stack([r.read(b) for b in range(1, nb+1)]).astype(np.float32)
            self.readers.append({'bounds': r.bounds, 'shape': r.shape,
                                  'transform': r.transform, 'arr': arr})
            r.close()
    def sample(self, lats, lons):
        """Return (N, n_bands) float32 by sampling the rasters at lat/lon.
        Uses rasterio's inverse affine transform (matches r.index(lon, lat))
        instead of a manual fraction formula — this was the v4 bug."""
        N = len(lats)
        nb = self.readers[0]['arr'].shape[0]
        out = np.full((N, nb), np.nan, dtype=np.float32)
        for rd in self.readers:
            b = rd['bounds']
            inside = ((lons >= b.left) & (lons <= b.right) &
                      (lats >= b.bottom) & (lats <= b.top))
            if not inside.any(): continue
            H, W = rd['shape']
            inv_t = ~rd['transform']
            cols_f, rows_f = inv_t * (lons[inside], lats[inside])
            rows = np.floor(rows_f).astype(int)
            cols = np.floor(cols_f).astype(int)
            rows = np.clip(rows, 0, H-1); cols = np.clip(cols, 0, W-1)
            vals = rd['arr'][:, rows, cols].T  # (n_inside, nb)
            out[inside] = vals
        return out

def main(target='2023-07-15', chunk=250000):
    t0 = time.time()
    import tf_keras as keras
    d = pickle.load(open(f'{RUN}/scaler.pkl','rb'))
    sc = d['scaler']; feat_cols = d['feat_cols']; n_lags = d['n_lags']; n_dyn = d['n_dyn']
    m = keras.models.load_model(f'{RUN}/model.hdf5', compile=False)
    print(f'[{time.time()-t0:.0f}s] Model + scaler loaded', flush=True)

    lag_strs = [d_.strftime('%Y-%m-%d') for d_ in sm_bins_ending(target, 24)]

    # Check inputs
    missing = []
    for ds in lag_strs:
        if not find_l8_tiles(ds): missing.append(f'L8:{ds}')
        if not os.path.exists(f'{TIF_DIR}/{ds}_sar.tif'): missing.append(f'SAR:{ds}')
        if not os.path.exists(f'{ERA5_ROLL}/{ds}.tif'): missing.append(f'ERA5R:{ds}')
    if not os.path.exists(ERA5_CLIMO): missing.append('ERA5_CLIMO')
    if missing:
        for x in missing: print(f'[FATAL] missing {x}')
        return

    # Preload everything
    print(f'[{time.time()-t0:.0f}s] Preloading TIFs...', flush=True)
    l8_stacks = {ds: RasterStack(find_l8_tiles(ds), n_bands=5) for ds in lag_strs}
    print(f'[{time.time()-t0:.0f}s]   L8 stacks ready', flush=True)
    sar_stacks = {ds: RasterStack([f'{TIF_DIR}/{ds}_sar.tif'], n_bands=2) for ds in lag_strs}
    print(f'[{time.time()-t0:.0f}s]   SAR stacks ready', flush=True)
    era5_stacks = {ds: RasterStack([f'{ERA5_ROLL}/{ds}.tif'], n_bands=10) for ds in lag_strs}
    climo_stack = RasterStack([ERA5_CLIMO], n_bands=10)
    print(f'[{time.time()-t0:.0f}s] All preloaded', flush=True)

    print(f'[{time.time()-t0:.0f}s] Loading static + latlon...', flush=True)
    static = pd.read_pickle(STATIC_PKL)
    latlon = pd.read_pickle(LATLON_PKL)
    N = len(latlon)
    print(f'[{time.time()-t0:.0f}s] N = {N:,}', flush=True)

    with open(f'{PROJ}/data/static/encoder.pkl','rb') as f: enc = pickle.load(f)
    known_fc = set(int(c) for c in enc.classes_)
    print(f'[{time.time()-t0:.0f}s] Known forest_cover classes: {sorted(known_fc)}', flush=True)

    STATIC_BASE = ['slope','elevation','canopy_height','forest_cover','silt','sand','clay']
    STATIC_CLIMO = ['clim_prcp_annual','clim_prcp_summer','clim_prcp_cov','clim_vpd_mean',
                    'clim_vpd_max','clim_vpd_summer','clim_swvl1_mean','clim_swvl_rz_mean',
                    'clim_swvl_rz_summer','clim_t2m_mean']
    STATIC_ALL = STATIC_BASE + STATIC_CLIMO
    MICRO = ['vv','vh']; OPT = ['red','green','blue','swir','nir','ndvi','ndwi','nirv']
    DYN_BASE = MICRO + OPT + [f'{n}_{d}' for n in MICRO for d in OPT] + ['vh_vv']
    DYN_CLIM = ['p30','p90','p180','vpd15','vpd30','t2m15','swvl1_15','swvl1_30','swvl_rz_15','swvl_rz_30']
    DOY = ['sin_doy','cos_doy']

    preds = np.full(N, np.nan, dtype=np.float32)
    LATS = latlon['latitude'].values.astype(np.float64)
    LONS = latlon['longitude'].values.astype(np.float64)
    # Static arrays (once)
    SBASE = np.stack([static[f'{f}(t)'].values.astype(np.float32) for f in STATIC_BASE], axis=1)  # (N, 7)
    # Encode forest_cover; unknown → NaN
    fc_vals = SBASE[:, 3].astype(int)
    fc_ok = np.isin(fc_vals, list(known_fc))
    fc_enc = np.full(N, np.nan, dtype=np.float32)
    fc_enc[fc_ok] = enc.transform(fc_vals[fc_ok]).astype(np.float32)
    SBASE[:, 3] = fc_enc
    # Climatology at each pixel (once)
    print(f'[{time.time()-t0:.0f}s] Sampling climatology at all pixels...', flush=True)
    CLIMO = climo_stack.sample(LATS, LONS)  # (N, 10)

    # Precompute DOY per lag
    DOY_VALS = np.stack([
        np.array([np.sin(2*np.pi*pd.Timestamp(ds).dayofyear/365.25),
                   np.cos(2*np.pi*pd.Timestamp(ds).dayofyear/365.25)])
        for ds in lag_strs], axis=0)  # (24, 2)

    print(f'[{time.time()-t0:.0f}s] Starting pixel chunks...', flush=True)
    for start in range(0, N, chunk):
        end = min(start + chunk, N)
        K = end - start
        if (start // chunk) % 10 == 0:
            print(f'[{time.time()-t0:.0f}s] chunk {start:>9d}:{end:<9d} ({100*start/N:.1f}%)', flush=True)
        lats = LATS[start:end]; lons = LONS[start:end]

        # Build dyn tensor (K, 24, 39)
        dyn = np.full((K, 24, 39), np.nan, dtype=np.float32)
        for ti, ds in enumerate(lag_strs):
            l8_raw = l8_stacks[ds].sample(lats, lons)  # (K, 5)
            scaled = np.clip(l8_raw * 0.0000275 - 0.2, 0, 1.6) * 10000
            blue, green, red, nir, swir = scaled.T
            with np.errstate(divide='ignore', invalid='ignore'):
                ndvi = (nir - red) / np.where((nir + red) > 0, nir + red, np.nan)
                ndwi = (nir - swir) / np.where((nir + swir) > 0, nir + swir, np.nan)
                nirv = ndvi * nir
            sar = sar_stacks[ds].sample(lats, lons)  # (K, 2)
            vv, vh = sar.T
            # DYN_BASE order: vv, vh, red, green, blue, swir, nir, ndvi, ndwi, nirv + 16 ratios + vh_vv
            dyn[:, ti, 0] = vv; dyn[:, ti, 1] = vh
            for oi, arr in enumerate([red, green, blue, swir, nir, ndvi, ndwi, nirv]):
                dyn[:, ti, 2+oi] = arr
            # 16 ratios
            opt_arrs = [red, green, blue, swir, nir, ndvi, ndwi, nirv]
            for mi, mvar in enumerate([vv, vh]):
                for oi, oarr in enumerate(opt_arrs):
                    with np.errstate(divide='ignore', invalid='ignore'):
                        dyn[:, ti, 10 + mi*8 + oi] = np.where(oarr != 0, mvar / oarr, np.nan)
            dyn[:, ti, 26] = vh - vv
            # ERA5 rolling
            clim = era5_stacks[ds].sample(lats, lons)  # (K, 10)
            dyn[:, ti, 27:37] = clim
            # DOY (broadcast)
            dyn[:, ti, 37:39] = DOY_VALS[ti]

        # Vectorized LINEAR interpolation along time axis per (pixel, feature)
        # Matches pandas DataFrame.interpolate(limit_direction='both') behavior.
        def _linear_interp(arr):  # (K, T)
            K, T = arr.shape
            mask = ~np.isnan(arr)
            idx_fwd = np.where(mask, np.arange(T)[None, :], 0)
            np.maximum.accumulate(idx_fwd, axis=1, out=idx_fwd)
            rev_mask = mask[:, ::-1]
            idx_rev = np.where(rev_mask, np.arange(T)[None, :], 0)
            np.maximum.accumulate(idx_rev, axis=1, out=idx_rev)
            idx_bwd = (T - 1) - idx_rev[:, ::-1]
            any_known = mask.any(axis=1)
            K_idx = np.arange(K)[:, None]
            v_fwd = arr[K_idx, idx_fwd]
            v_bwd = arr[K_idx, idx_bwd]
            t_pos = np.arange(T)[None, :]
            denom = (idx_bwd - idx_fwd).astype(np.float32)
            denom_safe = np.where(denom == 0, 1.0, denom)
            frac = (t_pos - idx_fwd).astype(np.float32) / denom_safe
            out = v_fwd + (v_bwd - v_fwd) * frac
            out = np.where(np.isnan(out), v_fwd, out)
            out = np.where(np.isnan(out), v_bwd, out)
            out[~any_known, :] = np.nan
            return out
        for fi in range(39):
            dyn[:, :, fi] = _linear_interp(dyn[:, :, fi])
        # Pixels still having any NaN → skip (mark NaN pred)
        valid_dyn = ~np.isnan(dyn).any(axis=(1, 2))
        # Skip pixels with unknown forest_cover (climo OK)
        s_base = SBASE[start:end]  # (K, 7)
        valid_fc = ~np.isnan(s_base[:, 3])
        valid_climo = ~np.isnan(CLIMO[start:end]).any(axis=1)
        valid = valid_dyn & valid_fc & valid_climo
        if not valid.any():
            continue

        # Build feature row for valid pixels in feat_cols order
        # feat_cols = ['percent(t)', static(t-k) for all k, dyn(t-k) for all k]
        n_valid = int(valid.sum())
        feat_mat = np.full((n_valid, len(feat_cols)), np.nan, dtype=np.float32)
        feat_mat[:, 0] = 0  # percent(t) placeholder
        col_idx = 1
        # STATIC_ALL (base 7 + climo 10 = 17), each replicated across 24 lags
        for fi, f in enumerate(STATIC_ALL):
            if fi < 7: static_vec = s_base[valid, fi]  # (n_valid,)
            else:      static_vec = CLIMO[start:end][valid, fi - 7]
            for k in range(n_lags + 1):
                feat_mat[:, col_idx] = static_vec
                col_idx += 1
        # DYN_ALL (39), each with 24 lags in feat_cols order: (t-23), (t-22), ..., (t-0)
        # i.e., OLDEST-first. dyn[:, ti, fi] has ti=0=oldest, ti=23=newest.
        # So we must write ti in increasing order 0→23, NOT reversed.
        for fi in range(39):
            for ti in range(n_lags + 1):
                feat_mat[:, col_idx] = dyn[valid, ti, fi]
                col_idx += 1

        # Scale + predict
        Xs = sc.transform(feat_mat.astype(np.float64))
        Xs = np.clip(Xs, -10, 10)
        Xf = Xs[:, 1:].reshape(-1, n_dyn, n_lags+1).transpose(0, 2, 1)
        yhat = m.predict(Xf, verbose=0, batch_size=8192).flatten()
        pad = np.concatenate([yhat.reshape(-1,1), np.zeros((len(yhat), Xs.shape[1]-1))], axis=1)
        inv = sc.inverse_transform(pad)[:, 0]
        preds[start:end][valid] = inv.astype(np.float32)

    print(f'[{time.time()-t0:.0f}s] Predictions done. Rasterizing...', flush=True)
    template = find_l8_tiles(lag_strs[-1])[0]
    with rasterio.open(template) as r0:
        H, W = r0.shape
        transform, crs = r0.transform, r0.crs
    out_arr = np.full((H, W), np.nan, dtype=np.float32)
    inv_t = ~transform
    for start in range(0, N, 1_000_000):
        end = min(start + 1_000_000, N)
        cols, rows = inv_t * (LONS[start:end], LATS[start:end])
        rows = np.round(rows).astype(int); cols = np.round(cols).astype(int)
        inside = (rows >= 0) & (rows < H) & (cols >= 0) & (cols < W)
        out_arr[rows[inside], cols[inside]] = preds[start:end][inside]

    out_tif = f'{OUT_DIR}/lfmc_map_{target}_phase17.tif'
    with rasterio.open(out_tif, 'w', driver='GTiff', height=H, width=W, count=1,
                       dtype='float32', crs=crs, transform=transform, nodata=np.nan,
                       compress='lzw') as dst:
        dst.write(out_arr, 1)
    np.save(f'{OUT_DIR}/lfmc_map_{target}_phase17.npy', preds)
    print(f'[{time.time()-t0:.0f}s] DONE. saved {out_tif}, finite={np.isfinite(preds).sum():,}/{N:,}')

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--date', default='2023-07-15')
    ap.add_argument('--chunk', type=int, default=250000)
    args = ap.parse_args()
    main(args.date, args.chunk)
