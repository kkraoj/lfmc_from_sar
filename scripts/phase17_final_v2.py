"""Phase 17 FINAL v2: phase17_final + ERA5 CLIMATOLOGY as static site features.

Hypothesis: evergreen forest spatial R² = -0.0 because features can't distinguish
forest sites' baseline LFMC. Adding per-site climatology (2015-2023 means from
ERA5) gives the model climate-regime info to differentiate forest sites.

NEW static features (10) computed per site from ERA5 2015-2023:
  clim_prcp_annual     mean annual precipitation (mm)
  clim_prcp_summer     mean Jun-Aug precipitation
  clim_prcp_cov        coefficient of variation of monthly precip (seasonality)
  clim_vpd_mean        mean daily VPD (kPa)
  clim_vpd_max         max daily VPD across year
  clim_vpd_summer      mean Jun-Aug VPD
  clim_swvl1_mean      mean surface soil water
  clim_swvl_rz_mean    mean root-zone soil water
  clim_swvl_rz_summer  mean Jun-Aug root-zone soil water (dry-season baseline)
  clim_t2m_mean        mean annual temperature

Config: same as phase17_final.py, plus:
  "data.use_climatology": true  (default true)
"""
import os
import sys
import re
import json
import pickle
import warnings
import numpy as np
import pandas as pd

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
warnings.filterwarnings("ignore", category=FutureWarning)

PROJ = '/oak/stanford/groups/konings/projects/rao_2020'
RUN_ROOT = f'{PROJ}/code/lfmc_from_sar/scripts/retrain_2026_diagnostics/phase17_runs'
MANIFEST = f'{PROJ}/code/lfmc_from_sar/input_data/retrain_2026_manifest.csv'
CACHE_DIR = f'{PROJ}/code/lfmc_from_sar/scripts/c02_cache_retrain2026'
STATIC = f'{PROJ}/code/lfmc_from_sar/input_data/retrain_2026_static.csv'
BINNED_SM = f'{PROJ}/code/lfmc_from_sar/input_data/nfmd_binned_SM_2026.csv'
ERA5_CACHE = f'{PROJ}/code/lfmc_from_sar/scripts/era5_cache_2026'
MATRIX_CACHE_DIR = f'{PROJ}/code/lfmc_from_sar/scripts/retrain_2026_diagnostics'

MICROWAVE = ['vv', 'vh']
OPTICAL = ['red', 'green', 'blue', 'swir', 'nir', 'ndvi', 'ndwi', 'nirv']
DYNAMIC_BASE = MICROWAVE + OPTICAL + [f'{n}_{d}' for n in MICROWAVE for d in OPTICAL] + ['vh_vv']
DYNAMIC_CLIMATE = [
    'p30', 'p90', 'p180', 'vpd15', 'vpd30', 't2m15',
    'swvl1_15', 'swvl1_30', 'swvl_rz_15', 'swvl_rz_30',
]
DOY_COLS = ['sin_doy', 'cos_doy']
STATIC_BASE = ['slope', 'elevation', 'canopy_height', 'forest_cover',
               'silt', 'sand', 'clay']
STATIC_CLIMATOLOGY = [
    'clim_prcp_annual', 'clim_prcp_summer', 'clim_prcp_cov',
    'clim_vpd_mean', 'clim_vpd_max', 'clim_vpd_summer',
    'clim_swvl1_mean', 'clim_swvl_rz_mean', 'clim_swvl_rz_summer',
    'clim_t2m_mean',
]
BANDS = ['red', 'green', 'blue', 'nir', 'swir']


def matrix_cache_path(n_lags, use_doy, use_climate, use_climatology,
                       clim_subset=None, climo_subset=None):
    tag = (f'nlags{n_lags}_doy{int(bool(use_doy))}_clim{int(bool(use_climate))}'
           f'_climatology{int(bool(use_climatology))}')
    import hashlib
    if clim_subset is not None:
        tag += f'_cs{hashlib.md5("|".join(sorted(clim_subset)).encode()).hexdigest()[:6]}'
    if climo_subset is not None:
        tag += f'_ms{hashlib.md5("|".join(sorted(climo_subset)).encode()).hexdigest()[:6]}'
    return os.path.join(MATRIX_CACHE_DIR, f'phase17_final_v2_matrix_{tag}.pkl')


def r2(yt, yp):
    yt, yp = np.asarray(yt), np.asarray(yp)
    ss_res = ((yt - yp) ** 2).sum()
    ss_tot = ((yt - yt.mean()) ** 2).sum()
    return 1 - ss_res / ss_tot if ss_tot > 0 else float('nan')


def slug(s):
    return re.sub(r'[^A-Za-z0-9]+', '_', str(s)).strip('_').lower()


def physical_validity(l8_raw):
    if l8_raw.empty: return l8_raw
    df = l8_raw.copy()
    for b in BANDS:
        df[b] = df[b].astype(float) * 0.0000275 - 0.2
    valid = df[BANDS].apply(lambda c: c.between(0.0, 1.6)).all(axis=1)
    df = df.loc[valid].copy()
    for b in BANDS:
        df[b] *= 10000.0
    return df


def aggregate_site(l8_raw, s1_raw, freq='SME', interp_limit=6):
    if l8_raw.empty:
        opt = pd.DataFrame(columns=BANDS)
    else:
        opt = l8_raw.set_index('date').sort_index()
        opt = opt.resample(freq, label='left').mean().interpolate(limit=interp_limit)
    if s1_raw.empty:
        sar = pd.DataFrame(columns=['vv', 'vh'])
    else:
        sar = s1_raw.set_index('date').sort_index()
        sar = sar.resample(freq, label='left').mean().interpolate(limit=interp_limit)
    if not opt.empty and {'nir', 'red', 'swir'}.issubset(opt.columns):
        d1 = (opt['nir'] + opt['red']).replace(0, np.nan)
        opt['ndvi'] = (opt['nir'] - opt['red']) / d1
        d2 = (opt['nir'] + opt['swir']).replace(0, np.nan)
        opt['ndwi'] = (opt['nir'] - opt['swir']) / d2
        opt['nirv'] = opt['ndvi'] * opt['nir']
    both = opt.join(sar, how='outer')
    for num in ('vv', 'vh'):
        for den in OPTICAL:
            both[f'{num}_{den}'] = both[num] / both[den]
    both['vh_vv'] = both['vh'] - both['vv']
    return both


def build_climate_daily(era5_df):
    if era5_df.empty: return None
    c = era5_df.set_index('date').sort_index()
    full_idx = pd.date_range(c.index.min(), c.index.max(), freq='D')
    c = c.reindex(full_idx)
    for col in ['t2m', 'prcp', 'dew', 'vpd', 'swvl1', 'swvl_rz']:
        if col in c.columns:
            c[col] = c[col].interpolate(limit=10)
    out = pd.DataFrame(index=c.index)
    out['p30'] = c['prcp'].rolling(30, min_periods=20).sum()
    out['p90'] = c['prcp'].rolling(90, min_periods=60).sum()
    out['p180'] = c['prcp'].rolling(180, min_periods=120).sum()
    out['vpd15'] = c['vpd'].rolling(15, min_periods=10).mean()
    out['vpd30'] = c['vpd'].rolling(30, min_periods=20).mean()
    out['t2m15'] = c['t2m'].rolling(15, min_periods=10).mean()
    out['swvl1_15'] = c['swvl1'].rolling(15, min_periods=10).mean()
    out['swvl1_30'] = c['swvl1'].rolling(30, min_periods=20).mean()
    out['swvl_rz_15'] = c['swvl_rz'].rolling(15, min_periods=10).mean()
    out['swvl_rz_30'] = c['swvl_rz'].rolling(30, min_periods=20).mean()
    out.index.name = 'date'
    return out


def build_climatology(era5_df, climatology_end='2023-12-31'):
    """Per-site long-term summary stats from 2015 → climatology_end (training-ish period)."""
    if era5_df.empty: return None
    c = era5_df.copy()
    c['date'] = pd.to_datetime(c['date'])
    c = c[c['date'] <= pd.Timestamp(climatology_end)].sort_values('date').set_index('date')
    for col in ['t2m', 'prcp', 'vpd', 'swvl1', 'swvl_rz']:
        if col in c.columns:
            c[col] = c[col].interpolate(limit=10)
    c['month'] = c.index.month
    summer = c[c.month.isin([6, 7, 8])]
    # Annual precip: total precip / years
    years = (c.index.max() - c.index.min()).days / 365.25
    prcp_annual = c['prcp'].sum() / max(years, 1.0)
    prcp_summer = summer['prcp'].sum() / max(years, 1.0) * (365.25 / 92)  # norm by season length
    # Monthly precip CoV
    monthly_prcp = c['prcp'].resample('MS').sum()
    prcp_cov = monthly_prcp.std() / max(monthly_prcp.mean(), 1e-6)
    return {
        'clim_prcp_annual': float(prcp_annual),
        'clim_prcp_summer': float(summer['prcp'].sum() / max(years, 1.0)),
        'clim_prcp_cov': float(prcp_cov),
        'clim_vpd_mean': float(c['vpd'].mean()),
        'clim_vpd_max': float(c['vpd'].quantile(0.99)),
        'clim_vpd_summer': float(summer['vpd'].mean()),
        'clim_swvl1_mean': float(c['swvl1'].mean()),
        'clim_swvl_rz_mean': float(c['swvl_rz'].mean()),
        'clim_swvl_rz_summer': float(summer['swvl_rz'].mean()),
        'clim_t2m_mean': float(c['t2m'].mean()),
    }


def build_global_matrix(n_lags, use_doy, use_climate, use_climatology, force=False,
                         clim_subset=None, climo_subset=None):
    """clim_subset / climo_subset: optional lists of feature names to filter
    DYNAMIC_CLIMATE / STATIC_CLIMATOLOGY. None = use all."""
    active_clim = [f for f in DYNAMIC_CLIMATE if (clim_subset is None or f in clim_subset)] if use_climate else []
    active_climo = [f for f in STATIC_CLIMATOLOGY if (climo_subset is None or f in climo_subset)] if use_climatology else []
    cache = matrix_cache_path(n_lags, use_doy, use_climate, use_climatology,
                               clim_subset, climo_subset)
    if os.path.exists(cache) and not force:
        print(f'  loading cached matrix: {cache}', flush=True)
        return pd.read_pickle(cache)

    dynamic_cols = list(DYNAMIC_BASE)
    if use_climate: dynamic_cols = dynamic_cols + active_clim
    if use_doy: dynamic_cols = dynamic_cols + list(DOY_COLS)
    static_cols = list(STATIC_BASE) + (active_climo if use_climatology else [])
    LAG_STEPS = list(range(n_lags, -1, -1))

    binned = pd.read_csv(BINNED_SM, parse_dates=['date'])
    manifest = pd.read_csv(MANIFEST)
    static = pd.read_csv(STATIC).set_index('site_name')
    site_lc = dict(zip(manifest['site_name'], manifest['landcover']))
    site_latlon = {r['site_name']: (r['latitude'], r['longitude'])
                   for _, r in manifest.iterrows()}

    missing_climate = []
    site_arrays = {}
    site_climatology = {}
    for _, r in manifest.iterrows():
        site = r['site_name']
        s = slug(site)
        cf = os.path.join(CACHE_DIR, f'{s}.pkl')
        if not os.path.exists(cf): continue
        d = pd.read_pickle(cf)
        l8 = physical_validity(d['l8_raw'])
        s1 = d['s1_raw']
        comp = aggregate_site(l8, s1)
        if comp.empty: continue

        if use_climate or use_climatology:
            clim_fp = os.path.join(ERA5_CACHE, f'{s}.pkl')
            if not os.path.exists(clim_fp):
                missing_climate.append(site); continue
            era5_pkl = pd.read_pickle(clim_fp)
            era5_df = era5_pkl.get('data') if isinstance(era5_pkl, dict) else era5_pkl
            if era5_df is None or (isinstance(era5_df, pd.DataFrame) and era5_df.empty):
                missing_climate.append(site); continue

            if use_climate:
                clim_daily = build_climate_daily(era5_df)
                comp_dates = pd.DatetimeIndex(comp.index)
                clim_at = clim_daily.reindex(comp_dates, method='pad')
                for col in active_clim:
                    comp[col] = clim_at[col].values

            if use_climatology:
                climo = build_climatology(era5_df)
                if climo is not None:
                    site_climatology[site] = climo

        if use_doy:
            doy = pd.DatetimeIndex(comp.index).dayofyear
            comp['sin_doy'] = np.sin(2 * np.pi * doy / 365.25)
            comp['cos_doy'] = np.cos(2 * np.pi * doy / 365.25)

        comp = comp.reset_index().rename(columns={'index': 'date'})
        comp['date'] = pd.to_datetime(comp['date'])
        comp = comp.sort_values('date').reset_index(drop=True)
        date_list = [pd.Timestamp(dd) for dd in comp['date'].values]
        for c in dynamic_cols:
            if c not in comp.columns:
                comp[c] = np.nan
        site_arrays[site] = {
            'date_to_pos': {dd: i for i, dd in enumerate(date_list)},
            'feat': comp[dynamic_cols].values,
        }
    print(f'  sites with cache: {len(site_arrays)}; climatology ok: {len(site_climatology)}; '
          f'missing climate: {len(missing_climate)}', flush=True)

    rows = []
    for r in binned.itertuples(index=False):
        site = r.site_name
        tgt = pd.Timestamp(r.date)
        pct = r.lfmc_mean
        if site not in static.index: continue
        if site not in site_arrays: continue
        if use_climatology and site not in site_climatology: continue
        sa = site_arrays[site]
        pos = sa['date_to_pos'].get(tgt)
        if pos is None or pos < n_lags: continue
        window = sa['feat'][pos - n_lags: pos + 1]
        if np.isnan(window).any(): continue
        lat, lon = site_latlon.get(site, (np.nan, np.nan))
        row = {'percent(t)': float(pct), 'date': tgt, 'site': site,
               'landcover': site_lc.get(site, 'unknown'),
               'latitude': lat, 'longitude': lon}
        # STATIC_BASE: from retrain_2026_static.csv
        for f in STATIC_BASE:
            v = float(static.loc[site, f])
            for k in LAG_STEPS:
                col = f'{f}(t)' if k == 0 else f'{f}(t-{k})'
                row[col] = v
        # STATIC_CLIMATOLOGY: from site_climatology (filtered to active_climo)
        if use_climatology:
            climo = site_climatology[site]
            for f in active_climo:
                v = float(climo[f])
                for k in LAG_STEPS:
                    col = f'{f}(t)' if k == 0 else f'{f}(t-{k})'
                    row[col] = v
        # DYNAMIC columns
        for fi, f in enumerate(dynamic_cols):
            for k in LAG_STEPS:
                col = f'{f}(t)' if k == 0 else f'{f}(t-{k})'
                row[col] = float(window[n_lags - k, fi])
        rows.append(row)
    df = pd.DataFrame(rows)

    sys.modules['sklearn.preprocessing.data'] = __import__('sklearn.preprocessing._data', fromlist=['_'])
    sys.modules['sklearn.preprocessing.label'] = __import__('sklearn.preprocessing._label', fromlist=['_'])
    with open(f'{PROJ}/data/static/encoder.pkl', 'rb') as f:
        enc = pickle.load(f)
    for c in df.columns:
        if c.startswith('forest_cover('):
            df[c] = enc.transform(df[c].astype(int).values)

    meta = {'date', 'site', 'landcover', 'latitude', 'longitude'}
    fcols = [c for c in df.columns if c not in meta]
    df[fcols] = df[fcols].astype(np.float64).replace([np.inf, -np.inf], [1e5, -1e5])
    df.dropna(subset=fcols, inplace=True)
    df.reset_index(drop=True, inplace=True)
    os.makedirs(MATRIX_CACHE_DIR, exist_ok=True)
    df.to_pickle(cache)
    print(f'  cached matrix: {cache} ({len(df)} rows, {df["site"].nunique()} sites, '
          f'n_lags={n_lags}, use_doy={use_doy}, use_climate={use_climate}, '
          f'use_climatology={use_climatology})', flush=True)
    return df


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1 = np.radians(lat1); p2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1); dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlam / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def kfold_sites_stratified(sites_by_lc, k, seed):
    rng = np.random.RandomState(seed)
    folds = [set() for _ in range(k)]
    for lc, sites in sites_by_lc.items():
        perm = rng.permutation(sorted(sites))
        for i, s in enumerate(perm):
            folds[i % k].add(s)
    return folds


def build_model(cfg_model, T, F):
    import tf_keras as keras
    from tf_keras.layers import LSTM, Dense, Dropout, Input, Bidirectional
    from tf_keras.models import Sequential
    layers = [Input(shape=(T, F))]
    w = cfg_model.get('lstm_width', 64)
    n_lstm = cfg_model.get('n_lstm_layers', 2)
    drop = cfg_model.get('dropout', 0.15)
    for i in range(n_lstm):
        return_seq = (i < n_lstm - 1)
        layers.append(Bidirectional(LSTM(w, return_sequences=return_seq, dropout=drop)))
    dense_widths = cfg_model.get('dense_widths', [128, 64])
    dense_drop = cfg_model.get('dense_dropout', 0.10)
    for i, dw in enumerate(dense_widths):
        layers.append(Dense(dw, activation='relu'))
        layers.append(Dropout(dense_drop if i == len(dense_widths) - 1 else drop))
    layers.append(Dense(1, activation='linear'))
    return Sequential(layers)


def make_scaler(cfg_tr):
    from sklearn.preprocessing import RobustScaler, MinMaxScaler, StandardScaler
    kind = cfg_tr.get('scaler', 'robust')
    if kind == 'robust':
        q = cfg_tr.get('robust_q', [5, 95])
        return RobustScaler(quantile_range=tuple(q))
    if kind == 'minmax': return MinMaxScaler()
    if kind == 'standard': return StandardScaler()
    raise ValueError(f'unknown scaler {kind}')


def make_loss(cfg_tr):
    import tf_keras as keras
    kind = cfg_tr.get('loss', 'huber')
    if kind == 'huber': return keras.losses.Huber(delta=cfg_tr.get('huber_delta', 1.0))
    if kind == 'mse': return keras.losses.MeanSquaredError()
    if kind == 'mae': return keras.losses.MeanAbsoluteError()
    raise ValueError(f'unknown loss {kind}')


def run(cfg):
    import tf_keras as keras
    from tf_keras.callbacks import EarlyStopping, ReduceLROnPlateau
    import tensorflow as tf

    run_name = cfg['run_name']
    out_dir = os.path.join(RUN_ROOT, run_name)
    os.makedirs(out_dir, exist_ok=True)
    print(f'=== phase17 FINAL v2 run: {run_name} ===', flush=True)

    cfg_data = cfg.get('data', {})
    cfg_folds = cfg.get('folds', {})
    cfg_model = cfg.get('model', {})
    cfg_tr = cfg.get('training', {})

    seed = int(cfg_folds.get('seed', 0))
    init_seed = int(cfg_tr.get('init_seed', seed))
    tf.random.set_seed(init_seed); np.random.seed(init_seed)

    n_lags = int(cfg_data.get('n_lags', 23))
    use_doy = bool(cfg_data.get('use_doy', True))
    use_climate = bool(cfg_data.get('use_climate', True))
    use_climatology = bool(cfg_data.get('use_climatology', True))
    clim_subset = cfg_data.get('clim_subset')  # optional subset of DYNAMIC_CLIMATE
    climo_subset = cfg_data.get('climo_subset')  # optional subset of STATIC_CLIMATOLOGY
    print(f'  n_lags={n_lags}, use_doy={use_doy}, use_climate={use_climate}, '
          f'use_climatology={use_climatology}, clim_subset={clim_subset}, '
          f'climo_subset={climo_subset}, fold_seed={seed}, init_seed={init_seed}', flush=True)

    df = build_global_matrix(n_lags, use_doy, use_climate, use_climatology,
                              clim_subset=clim_subset, climo_subset=climo_subset)

    min_obs = int(cfg_data.get('min_obs_per_site', 0))
    if min_obs > 0:
        counts = df.groupby('site').size()
        keep = set(counts[counts >= min_obs].index)
        df = df[df['site'].isin(keep)].reset_index(drop=True)
    print(f'  after filter: {len(df)} rows, {df["site"].nunique()} sites', flush=True)

    hold_year = int(cfg_data.get('temporal_holdout_year', 2024))
    df['year'] = df['date'].dt.year
    pre_df = df[df['year'] != hold_year].reset_index(drop=True)
    temp_df = df[df['year'] == hold_year].reset_index(drop=True)

    sites_pre = sorted(pre_df['site'].unique())
    stratify_by = cfg_folds.get('stratify_by', 'landcover')
    sites_by_strat = {}
    if stratify_by == 'fuel':
        proc = pd.read_csv('/oak/stanford/groups/konings/projects/rao_2020/data/new_sites/nfmd_processed.csv')
        def _cls(ft):
            if pd.isna(ft): return 'unknown'
            f = str(ft).lower()
            if 'sagebrush' in f: return 'sagebrush'
            if 'chamise' in f or 'manzanita' in f or 'ceanothus' in f: return 'chaparral'
            if 'pinyon' in f or 'juniper' in f: return 'pinyon_juniper'
            if 'douglas' in f or 'spruce' in f or 'fir' in f or 'hemlock' in f: return 'conifer_true'
            if 'pine' in f: return 'pine'
            if 'oak' in f: return 'oak'
            if 'mesquite' in f: return 'mesquite'
            if any(k_ in f for k_ in ['grass','bluestem','wheatgrass','fescue','bluegrass','brome','buffelgrass','beargrass','cheat','needlegrass','pinegrass','johnson','sedge']): return 'grass'
            return 'other'
        site_fuel = proc.groupby('site_name').fuel_type.agg(lambda x: x.mode().iloc[0]).apply(_cls)
        for s in sites_pre:
            cat = site_fuel.get(s, 'other')
            sites_by_strat.setdefault(cat, []).append(s)
    elif stratify_by == 'climate_cluster':
        # Cluster sites by climatology features (precip, VPD, SWC) with KMeans
        from sklearn.cluster import KMeans
        from sklearn.preprocessing import StandardScaler
        # Pull per-site climatology from the matrix (already there via STATIC_CLIMATOLOGY)
        clim_cols_t0 = [f'{f}(t)' for f in STATIC_CLIMATOLOGY if f'{f}(t)' in pre_df.columns]
        site_clim = pre_df.groupby('site')[clim_cols_t0].first()
        n_clusters = int(cfg_folds.get('n_clusters', 8))
        Xc = StandardScaler().fit_transform(site_clim.values)
        km = KMeans(n_clusters=n_clusters, random_state=0, n_init=10).fit(Xc)
        cl_map = dict(zip(site_clim.index, km.labels_))
        for s in sites_pre:
            cat = f'cl{cl_map.get(s, -1)}'
            sites_by_strat.setdefault(cat, []).append(s)
    elif stratify_by == 'random':
        # no stratification, pure random
        sites_by_strat['all'] = list(sites_pre)
    else:  # landcover (default)
        for s in sites_pre:
            lc = pre_df[pre_df['site'] == s]['landcover'].iloc[0]
            sites_by_strat.setdefault(lc, []).append(s)
    print(f'  stratify_by={stratify_by}, groups: { {k: len(v) for k,v in sites_by_strat.items()} }', flush=True)
    k = int(cfg_folds.get('n_folds', 8))
    fold_idx = int(cfg_folds.get('fold_index', 0))
    folds = kfold_sites_stratified(sites_by_strat, k=k, seed=seed)
    val_sites = folds[fold_idx]
    train_sites = set().union(*[folds[j] for j in range(k) if j != fold_idx])
    print(f'  fold {fold_idx}/{k}: {len(train_sites)} train, {len(val_sites)} val sites', flush=True)

    meta = {'date', 'site', 'landcover', 'latitude', 'longitude', 'year'}
    feat_cols = [c for c in pre_df.columns if c not in meta]
    feat_cols = ['percent(t)'] + [c for c in feat_cols if c != 'percent(t)']

    is_tr = pre_df['site'].isin(train_sites).values
    is_sp_val = pre_df['site'].isin(val_sites).values

    sc = make_scaler(cfg_tr)
    sc.fit(pre_df.loc[is_tr, feat_cols].astype(np.float64).values)

    def transform(ddf):
        X = sc.transform(ddf[feat_cols].astype(np.float64).values)
        return np.clip(X, -10, 10)

    Xpre = transform(pre_df)
    Xtemp = transform(temp_df)
    y_pre = Xpre[:, 0]; y_temp = Xtemp[:, 0]
    Xpre_feat = Xpre[:, 1:]; Xtemp_feat = Xtemp[:, 1:]
    n_dyn = (Xpre_feat.shape[1]) // (n_lags + 1)
    Xpre_seq = Xpre_feat.reshape(-1, n_dyn, n_lags + 1).transpose(0, 2, 1)
    Xtemp_seq = Xtemp_feat.reshape(-1, n_dyn, n_lags + 1).transpose(0, 2, 1)
    T = Xpre_seq.shape[1]; F = Xpre_seq.shape[2]
    print(f'  tensor T={T} F={F}', flush=True)

    m = build_model(cfg_model, T, F)
    m.compile(optimizer=keras.optimizers.Adam(learning_rate=float(cfg_tr.get('learning_rate', 1e-3))),
              loss=make_loss(cfg_tr), metrics=['mae'])
    cbs = [EarlyStopping(monitor='val_loss', patience=int(cfg_tr.get('patience', 20)),
                         restore_best_weights=True),
           ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                             patience=max(3, int(cfg_tr.get('patience', 20)) // 3),
                             min_lr=1e-5)]

    sample_weight_evergreen = cfg_tr.get('sample_weight_evergreen', 1.0)
    if sample_weight_evergreen != 1.0:
        is_tr_pre = pre_df[is_tr]
        is_tr_ever = (is_tr_pre['landcover'] == 'evergreen_forest').values.astype(float)
        sw = np.where(is_tr_ever == 1, sample_weight_evergreen, 1.0)
        print(f'  evergreen sample weight = {sample_weight_evergreen}  ({is_tr_ever.sum():.0f}/{len(is_tr_ever)} evergreen train obs)', flush=True)
        hist = m.fit(Xpre_seq[is_tr], y_pre[is_tr], sample_weight=sw,
                     batch_size=int(cfg_tr.get('batch_size', 32)),
                     epochs=int(cfg_tr.get('epochs', 200)),
                     validation_data=(Xpre_seq[is_sp_val], y_pre[is_sp_val]),
                     callbacks=cbs, verbose=0)
    else:
        hist = m.fit(Xpre_seq[is_tr], y_pre[is_tr],
                     batch_size=int(cfg_tr.get('batch_size', 32)),
                     epochs=int(cfg_tr.get('epochs', 200)),
                     validation_data=(Xpre_seq[is_sp_val], y_pre[is_sp_val]),
                     callbacks=cbs, verbose=0)
    print(f'  trained: {len(hist.history["loss"])} epochs', flush=True)

    yhat_pre = m.predict(Xpre_seq, verbose=0).flatten()
    yhat_temp = m.predict(Xtemp_seq, verbose=0).flatten()

    def inv(scaled_vec):
        return sc.inverse_transform(np.concatenate(
            [scaled_vec.reshape(-1, 1), np.zeros((len(scaled_vec), Xpre.shape[1] - 1))],
            axis=1))[:, 0]

    obs_pre = inv(y_pre); pred_pre = inv(yhat_pre)
    obs_temp = inv(y_temp); pred_temp = inv(yhat_temp)

    train_r2 = r2(obs_pre[is_tr], pred_pre[is_tr])
    spatial_val_r2 = r2(obs_pre[is_sp_val], pred_pre[is_sp_val])
    temp_r2 = r2(obs_temp, pred_temp)

    sp_df = pre_df[is_sp_val].copy()
    sp_df['obs'] = obs_pre[is_sp_val]; sp_df['pred'] = pred_pre[is_sp_val]
    per_lc_sp = {str(lc): float(r2(g['obs'], g['pred']))
                 for lc, g in sp_df.groupby('landcover') if len(g) >= 20}
    tv_df = temp_df.copy()
    tv_df['obs'] = obs_temp; tv_df['pred'] = pred_temp
    per_lc_tv = {str(lc): float(r2(g['obs'], g['pred']))
                 for lc, g in tv_df.groupby('landcover') if len(g) >= 20}

    print(f'  train R² = {train_r2:.3f}  sp R² = {spatial_val_r2:.3f}  tv R² = {temp_r2:.3f}', flush=True)
    print(f'  per-lc sp: {per_lc_sp}', flush=True)
    print(f'  per-lc tv: {per_lc_tv}', flush=True)

    sp_df[['site','date','obs','pred','landcover']].to_csv(os.path.join(out_dir, 'spatial_val.csv'), index=False)
    tv_df[['site','date','obs','pred','landcover']].to_csv(os.path.join(out_dir, 'temporal_val.csv'), index=False)

    if bool(cfg_tr.get('save_model', False)):
        m.save(os.path.join(out_dir, 'model.hdf5'))
        with open(os.path.join(out_dir, 'scaler.pkl'), 'wb') as f:
            pickle.dump({'scaler': sc, 'feat_cols': feat_cols, 'n_lags': n_lags,
                         'n_dyn': int(n_dyn), 'use_doy': use_doy,
                         'use_climate': use_climate, 'use_climatology': use_climatology,
                         'clim_subset': clim_subset, 'climo_subset': climo_subset}, f)
        print(f'  saved model + scaler to {out_dir}', flush=True)

    metrics = {
        'run_name': run_name, 'config': cfg,
        'variant': 'phase17_final_v2',
        'n_pre_rows': int(len(pre_df)), 'n_pre_sites': int(pre_df['site'].nunique()),
        'n_spatial_val_sites': int(len(val_sites)),
        'n_temporal_val_rows': int(len(temp_df)),
        'n_temporal_val_sites': int(temp_df['site'].nunique()),
        'train_r2': float(train_r2),
        'spatial_val_r2': float(spatial_val_r2),
        'spatial_val_rmse': float(np.sqrt(((obs_pre[is_sp_val] - pred_pre[is_sp_val]) ** 2).mean())),
        'temporal_val_r2': float(temp_r2),
        'temporal_val_rmse': float(np.sqrt(((obs_temp - pred_temp) ** 2).mean())),
        'per_landcover_spatial_r2': per_lc_sp,
        'per_landcover_temporal_r2': per_lc_tv,
        'n_epochs_trained': len(hist.history['loss']),
        'pass_bar': bool(spatial_val_r2 >= 0.55 and temp_r2 >= 0.55),
    }
    with open(os.path.join(out_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f'  PASS BAR: {"HIT" if metrics["pass_bar"] else "MISS"}', flush=True)
    return metrics


if __name__ == '__main__':
    if len(sys.argv) != 2:
        print('Usage: phase17_final_v2.py <config.json>', file=sys.stderr); sys.exit(2)
    with open(sys.argv[1]) as f: cfg = json.load(f)
    run(cfg)
