"""Retry Steps 8-9 with larger LSTM architecture to test capacity hypothesis.

Original architecture: 3x LSTM(10), 3491 params — matches paper.
New: 2x LSTM(64), Dropout(0.2), Dense(32, relu), Dense(1), ~50k params.

Also try random-row validation split (leakage — this gives us the ceiling
if site-level generalization is the problem).
"""
import os
import sys
import pickle
import argparse
import numpy as np
import pandas as pd

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

PROJ = '/oak/stanford/groups/konings/projects/rao_2020'
DIAG_DIR = f'{PROJ}/code/lfmc_from_sar/scripts/retrain_2026_diagnostics'
REPORT = f'{PROJ}/code/lfmc_from_sar/scripts/retrain_2026_diagnostics/retrain_report.md'


def log(msg):
    print(msg, flush=True)
    with open(REPORT, 'a') as f:
        f.write(msg + '\n')


def r2(y_true, y_pred):
    ss_res = float(((y_true - y_pred) ** 2).sum())
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    return 1 - ss_res / ss_tot if ss_tot > 0 else float('nan')


def train_variant(name, feat_pkl, scaler_pkl, out_model, n_timesteps,
                  units=64, epochs=200, batch=32, patience=15,
                  val_strategy='site'):
    import tf_keras as keras
    from tf_keras.layers import LSTM, Dense, Dropout, Input
    from tf_keras.models import Sequential
    from tf_keras.callbacks import EarlyStopping, ReduceLROnPlateau
    import tensorflow as tf

    tf.random.set_seed(0)
    np.random.seed(0)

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

    is_tr = (df['split'] == 'train').values
    is_te = (df['split'] == 'test').values

    if val_strategy == 'site':
        train_sites = sorted(df.loc[is_tr, 'site'].unique().tolist())
        rng = np.random.RandomState(0)
        perm = rng.permutation(train_sites)
        n_val = max(1, int(0.10 * len(train_sites)))
        val_sites = set(perm[:n_val])
        is_val = df['site'].isin(val_sites).values & is_tr
        is_train_only = is_tr & ~is_val
    else:  # random row-level val (leakage — ceiling probe only)
        rng = np.random.RandomState(0)
        tr_idx = np.where(is_tr)[0]
        rng.shuffle(tr_idx)
        n_val = int(0.10 * len(tr_idx))
        val_idx = set(tr_idx[:n_val])
        is_val = np.zeros(len(df), dtype=bool); is_val[list(val_idx)] = True
        is_train_only = is_tr & ~is_val

    X_tr = X_seq[is_train_only]; y_tr = y[is_train_only]
    X_val = X_seq[is_val]; y_val = y[is_val]
    X_te = X_seq[is_te]; y_te = y[is_te]

    log(f'\n=== {name} (val_strategy={val_strategy}, units={units}) ===')
    log(f'  tr={X_tr.shape}, val={X_val.shape}, test={X_te.shape}')

    m = Sequential([
        Input(shape=(n_timesteps, n_features)),
        LSTM(units, return_sequences=True, dropout=0.15),
        LSTM(units, return_sequences=False, dropout=0.15),
        Dense(32, activation='relu'),
        Dropout(0.1),
        Dense(1, activation='linear'),
    ])
    m.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3),
              loss='mse', metrics=['mae'])
    log(f'  params: {m.count_params()}')

    cbs = [
        EarlyStopping(monitor='val_loss', patience=patience,
                      restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=6, min_lr=1e-5),
    ]
    hist = m.fit(X_tr, y_tr, batch_size=batch, epochs=epochs,
                 validation_data=(X_val, y_val), callbacks=cbs, verbose=2)
    m.save(out_model)

    # eval
    yhat_tr = m.predict(X_tr, verbose=0).flatten()
    yhat_val = m.predict(X_val, verbose=0).flatten()
    yhat_te = m.predict(X_te, verbose=0).flatten()
    log(f'  R² (scaled) train={r2(y_tr, yhat_tr):.3f} '
        f'val={r2(y_val, yhat_val):.3f} test={r2(y_te, yhat_te):.3f}')

    scale0, min0 = scaler.scale_[0], scaler.min_[0]
    def inv(v): return (v - min0) / scale0
    log(f'  Test R² (LFMC%): {r2(inv(y_te), inv(yhat_te)):.3f}')
    log(f'  Test RMSE (LFMC%): '
        f'{np.sqrt(((inv(y_te)-inv(yhat_te))**2).mean()):.2f}')
    log(f'  Pred std/obs std (test): '
        f'{yhat_te.std()/y_te.std():.3f}')


def main():
    with open(REPORT, 'a') as f:
        f.write('\n## Retry: bigger LSTM\n')
    os.makedirs(DIAG_DIR, exist_ok=True)

    for which, tsteps in [('SM', 7), ('1M', 4)]:
        for vstrat in ['site', 'random']:
            out = f'{PROJ}/code/lfmc_from_sar/trained_model/retrain_2026_{which}_bigger_{vstrat}.hdf5'
            train_variant(
                f'{which}_bigger_{vstrat}',
                feat_pkl=f'{PROJ}/code/lfmc_from_sar/input_data/retrain_2026_{which}_features.pkl',
                scaler_pkl=f'{PROJ}/code/lfmc_from_sar/trained_model/retrain_2026_{which}_scaler.pkl',
                out_model=out,
                n_timesteps=tsteps,
                val_strategy=vstrat)


if __name__ == '__main__':
    main()
