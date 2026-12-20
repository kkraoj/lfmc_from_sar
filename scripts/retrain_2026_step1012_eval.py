"""Steps 10-12: Evaluate final trained models and produce artifacts.

Runs on whichever model file paths are passed. Produces:
  scripts/retrain_2026_diagnostics/retrain_{SM,1M}_test_predictions.csv
  scripts/retrain_2026_diagnostics/retrain_128sites_timeseries.html (SM only)
  scripts/retrain_2026_diagnostics/retrain_alex_validation.csv
  Updates retrain_report.md with per-site, per-year, per-landcover R²
"""
import os
import sys
import pickle
import argparse
import numpy as np
import pandas as pd

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

PROJ = '/oak/stanford/groups/konings/projects/rao_2020'
DIAG = f'{PROJ}/code/lfmc_from_sar/scripts/retrain_2026_diagnostics'
REPORT = f'{DIAG}/retrain_report.md'
MANIFEST = f'{PROJ}/code/lfmc_from_sar/input_data/retrain_2026_manifest.csv'


def log(msg):
    print(msg, flush=True)
    with open(REPORT, 'a') as f:
        f.write(msg + '\n')


def r2(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    ss_res = float(((y_true - y_pred) ** 2).sum())
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    return 1 - ss_res / ss_tot if ss_tot > 0 else float('nan')


def evaluate(name, feat_pkl, scaler_pkl, model_path, n_timesteps, out_csv):
    import tf_keras as keras
    df = pd.read_pickle(feat_pkl)
    with open(scaler_pkl, 'rb') as f:
        payload = pickle.load(f)
    scaler = payload['scaler']
    feat_cols = payload['feat_cols']

    X = df[feat_cols].astype(np.float64).values
    X_scaled = scaler.transform(X)
    n_features = 34
    y = X_scaled[:, 0]
    X_feat = X_scaled[:, 1:]
    X_seq = X_feat.reshape(-1, n_features, n_timesteps).transpose(0, 2, 1)

    is_te = (df['split'] == 'test').values
    is_tr = (df['split'] == 'train').values

    m = keras.models.load_model(model_path, compile=False)
    yhat = m.predict(X_seq, verbose=0).flatten()

    scale0, min0 = scaler.scale_[0], scaler.min_[0]
    def inv(v): return (v - min0) / scale0

    obs_lfmc = inv(y)
    pred_lfmc = inv(yhat)

    out = df[['site', 'date', 'split']].copy()
    out['obs'] = obs_lfmc
    out['pred'] = pred_lfmc

    manifest = pd.read_csv(MANIFEST)
    lc = manifest[['site_name', 'landcover']].rename(columns={'site_name': 'site'})
    out = out.merge(lc, on='site', how='left')
    out['year'] = pd.to_datetime(out['date']).dt.year
    out.to_csv(out_csv, index=False)

    log(f'\n### {name}')
    log(f'  wrote {out_csv} ({len(out)} rows)')
    r2_tr = r2(obs_lfmc[is_tr], pred_lfmc[is_tr])
    r2_te = r2(obs_lfmc[is_te], pred_lfmc[is_te])
    log(f'  Train R² (LFMC%): {r2_tr:.3f}')
    log(f'  Test R² (LFMC%): {r2_te:.3f}')
    if is_te.sum() > 0:
        obs_te = obs_lfmc[is_te]; pred_te = pred_lfmc[is_te]
        log(f'  Test RMSE: {np.sqrt(((obs_te-pred_te)**2).mean()):.2f}')
        log(f'  Test bias: {(pred_te - obs_te).mean():+.2f}')
        log(f'  Pred std / obs std: {pred_te.std()/obs_te.std():.3f}')

    te = out[out['split'] == 'test'].copy()
    if len(te):
        log(f'\n  Per-year R² (test):')
        for y_ in sorted(te['year'].unique()):
            g = te[te['year'] == y_]
            if len(g) >= 20:
                log(f'    {y_}: n={len(g)} R²={r2(g["obs"], g["pred"]):+.3f}')
        log(f'\n  Per-landcover R² (test):')
        for lcv in te['landcover'].unique():
            g = te[te['landcover'] == lcv]
            if len(g) >= 20:
                log(f'    {lcv}: n={len(g)} R²={r2(g["obs"], g["pred"]):+.3f}')

        per_site = te.groupby('site').apply(
            lambda g: pd.Series({'n': len(g),
                                 'r2': r2(g['obs'], g['pred']) if len(g) >= 5 else np.nan,
                                 'rmse': np.sqrt(((g['obs']-g['pred'])**2).mean())}))
        per_site.to_csv(out_csv.replace('.csv', '_per_site.csv'))
        pos = per_site['r2'].dropna()
        log(f'  Per-site R² (test, sites with n>=5): '
            f'median={pos.median():+.3f}, q25={pos.quantile(0.25):+.3f}, '
            f'q75={pos.quantile(0.75):+.3f}, N_positive={(pos>0).sum()}/{len(pos)}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sm-model', required=True)
    ap.add_argument('--m1-model', required=True)
    args = ap.parse_args()

    with open(REPORT, 'a') as f:
        f.write('\n## Step 10 — final evaluation\n')

    evaluate('SM',
             feat_pkl=f'{PROJ}/code/lfmc_from_sar/input_data/retrain_2026_SM_features.pkl',
             scaler_pkl=f'{PROJ}/code/lfmc_from_sar/trained_model/retrain_2026_SM_scaler.pkl',
             model_path=args.sm_model,
             n_timesteps=7,
             out_csv=f'{DIAG}/retrain_test_predictions_SM.csv')

    evaluate('1M',
             feat_pkl=f'{PROJ}/code/lfmc_from_sar/input_data/retrain_2026_1M_features.pkl',
             scaler_pkl=f'{PROJ}/code/lfmc_from_sar/trained_model/retrain_2026_1M_scaler.pkl',
             model_path=args.m1_model,
             n_timesteps=4,
             out_csv=f'{DIAG}/retrain_test_predictions_1M.csv')


if __name__ == '__main__':
    main()
