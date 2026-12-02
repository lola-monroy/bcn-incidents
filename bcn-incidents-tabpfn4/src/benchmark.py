"""Evaluate lag-12 baseline, gradient boosting and optional API-hosted TabPFN-4.

All metrics are for one-month-ahead, walk-forward neighborhood-level forecasts.
TabPFN-4 is opt-in because it sends data to the hosted Prior Labs API and uses credits.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from build_dataset import FEATURES, TARGET


def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={'neighborhood_code': 'string', 'district_code': 'string'}, low_memory=False)
    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f'{path} missing {sorted(missing)}')
    if df.isna().any().any():
        raise ValueError(f'{path} contains missing values (fix upstream)')
    return df


def scores(y: np.ndarray, prediction: np.ndarray) -> dict:
    y = np.asarray(y, dtype=float)
    prediction = np.maximum(0, np.asarray(prediction, dtype=float))
    return {'MAE': round(float(mean_absolute_error(y, prediction)), 3),
            'RMSE': round(float(np.sqrt(mean_squared_error(y, prediction))), 3),
            'WAPE_%': round(float(np.abs(y - prediction).sum() / max(np.abs(y).sum(), 1) * 100), 2)}


def tree_features(df: pd.DataFrame, reference_columns=None) -> pd.DataFrame:
    x = df[FEATURES].copy()
    for col in ('neighborhood_code', 'district_code'):
        x[col] = x[col].astype(str)
    x = pd.get_dummies(x, columns=['neighborhood_code', 'district_code'], dtype=float)
    return x.reindex(columns=reference_columns, fill_value=0) if reference_columns is not None else x


def evaluate_model(train: pd.DataFrame, evaluate: pd.DataFrame, model_name: str, api: bool = False):
    y_train = train[TARGET].to_numpy(dtype=float)
    y_eval = evaluate[TARGET].to_numpy(dtype=float)
    print(f'\n{model_name} (train={len(train):,}, eval={len(evaluate):,})')
    print('  seasonal_naive_lag12', scores(y_eval, evaluate['lag_12']))
    if not api:
        x_train = tree_features(train)
        x_eval = tree_features(evaluate, x_train.columns)
        model = HistGradientBoostingRegressor(loss='poisson', learning_rate=.05, max_iter=230, max_leaf_nodes=31, random_state=42)
        model.fit(x_train, y_train)
        pred = np.maximum(0, model.predict(x_eval))
    else:
        from tabpfn_client import TabPFNRegressor
        if not __import__('os').environ.get('TABPFN_TOKEN'):
            raise RuntimeError('Set TABPFN_TOKEN to your Prior Labs API key before using --tabpfn')
        x_train = train[FEATURES].copy()
        x_eval = evaluate[FEATURES].copy()
        for col in ('neighborhood_code', 'district_code'):
            x_train[col] = x_train[col].astype(str)
            x_eval[col] = x_eval[col].astype(str)
        model = TabPFNRegressor.create_default_for_version('v4')
        model.fit(x_train, y_train)
        pred = np.maximum(0, np.asarray(model.predict(x_eval), dtype=float).reshape(-1))
    print(' ', 'TabPFN4' if api else 'HistGradientBoosting', scores(y_eval, pred))
    return pred


def run(folder: Path, use_api: bool = False):
    train, val, test = [load(folder / f'{x}.csv') for x in ('train', 'validation', 'test')]
    evaluate_model(train, val, '2024 validation', api=False)
    # Fixed hyperparameters selected before checking 2025: do not tune on test.
    full_train = pd.concat([train, val], ignore_index=True)
    test_prediction = evaluate_model(full_train, test, '2025 held-out test', api=False)
    out = test[['date', 'neighborhood_code', TARGET]].copy()
    out['seasonal_naive'] = test['lag_12']
    out['gradient_boosting_prediction'] = test_prediction
    if use_api:
        out['tabpfn4_prediction'] = evaluate_model(full_train, test, '2025 held-out test / TabPFN-4', api=True)
    out.to_csv(folder / 'test_predictions.csv', index=False)
    print(f'Predictions: {folder / "test_predictions.csv"}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=Path('data/model'))
    p.add_argument('--tabpfn', action='store_true', help='Opt in to the external TabPFN-4 API; consumes credits')
    a = p.parse_args()
    run(a.data_dir, a.tabpfn)
