"""Turn fused aggregated incidents into a leakage-safe one-month-ahead forecasting table.

Each observation is one (neighborhood, calendar month). The target is
number of GUB-managed incidents reported in that neighborhood/month.
Features use strictly preceding months, never the current month's target.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = ['year', 'month', 'neighborhood_code', 'district_code', 'month_sin', 'month_cos',
            'lag_1', 'lag_3', 'lag_12', 'rolling_3', 'rolling_12', 'yoy_lag_ratio']
TARGET = 'incidents'


def make_panel(source: pd.DataFrame) -> pd.DataFrame:
    columns = {'year', 'month', 'neighborhood_code', 'district_code', 'incidents'}
    if not columns.issubset(source.columns):
        raise ValueError(f'Fused CSV missing: {sorted(columns - set(source.columns))}')
    source = source.copy()
    source['neighborhood_code'] = source['neighborhood_code'].astype('string')
    source['district_code'] = source['district_code'].astype('string').fillna('unknown')
    source['year'] = pd.to_numeric(source['year']).astype(int)
    source['month'] = pd.to_numeric(source['month']).astype(int)
    source['incidents'] = pd.to_numeric(source['incidents'])
    if source['incidents'].isna().any() or source['incidents'].lt(0).any():
        raise ValueError('Missing or negative counts')
    if source['year'].nunique() < 3:
        raise ValueError('Need at least three years of historical data for annual seasonality')

    # aggregate types into monthly neighborhood totals; preserves underlying fused categories
    monthly = (source.groupby(['year', 'month', 'neighborhood_code'], as_index=False, dropna=False)
              .agg(incidents=('incidents', 'sum')))
    assert monthly[['year', 'month', 'neighborhood_code']].duplicated().sum() == 0

    # Same neighborhood may have multiple district mappings due to data quality changes.
    district_lookups = (source.dropna(subset=['neighborhood_code'])
                        .sort_values(['year', 'month'])
                        .drop_duplicates('neighborhood_code', keep='last')
                        .set_index('neighborhood_code')['district_code'])
    months = pd.date_range(f"{source.year.min()}-01-01", f"{source.year.max()}-12-01", freq='MS')
    observed_months = set(zip(source.year, source.month))
    gaps = [(d.year, d.month) for d in months if (d.year, d.month) not in observed_months]
    if gaps:
        raise ValueError(f'Entire city missing months: {gaps[:10]}. Cannot interpret them as zero incidents.')
    area_codes = sorted(monthly['neighborhood_code'].dropna().unique())
    grid = pd.MultiIndex.from_product([area_codes, months], names=['neighborhood_code', 'date']).to_frame(index=False)
    grid['year'] = grid['date'].dt.year
    grid['month'] = grid['date'].dt.month
    panel = grid.merge(monthly, on=['year', 'month', 'neighborhood_code'], how='left', validate='one_to_one')
    # Missing neighborhood-month cells within otherwise complete city-months are treated as zero.
    panel['imputed_zero'] = panel['incidents'].isna()
    panel['incidents'] = panel['incidents'].fillna(0).astype(float)
    panel['district_code'] = panel['neighborhood_code'].map(district_lookups).fillna('unknown').astype('string')
    panel = panel.sort_values(['neighborhood_code', 'date']).reset_index(drop=True)
    g = panel.groupby('neighborhood_code', sort=False)['incidents']
    for lag in (1, 3, 12):
        panel[f'lag_{lag}'] = g.shift(lag)
    for window in (3, 12):
        panel[f'rolling_{window}'] = (g.transform(lambda s: s.shift(1).rolling(window, min_periods=window).mean()))
    panel['yoy_lag_ratio'] = (panel['lag_1'] + 1.0) / (panel['lag_12'] + 1.0)
    panel['month_sin'] = np.sin(2 * np.pi * panel['month'] / 12)
    panel['month_cos'] = np.cos(2 * np.pi * panel['month'] / 12)
    panel = panel.dropna(subset=['lag_1', 'lag_3', 'lag_12', 'rolling_3', 'rolling_12']).reset_index(drop=True)
    panel['incidents'] = panel['incidents'].astype(int)
    return panel


def build(input_path: Path, out_dir: Path):
    source = pd.read_csv(input_path, dtype={'neighborhood_code': 'string', 'district_code': 'string'}, low_memory=False)
    panel = make_panel(source)
    out_dir.mkdir(parents=True, exist_ok=True)
    years = panel.year
    subsets = {'train': panel[years <= 2023], 'validation': panel[years == 2024], 'test': panel[years == 2025]}
    for name, part in subsets.items():
        if part.empty:
            print(f'WARNING: {name} has no rows (do you have all 2010–2025 CSVs?)')
            continue
        part[['date', 'imputed_zero'] + FEATURES + [TARGET]].to_csv(out_dir / f'{name}.csv', index=False)
        print(f'{name:>10}: {len(part):,} rows, {part.incidents.sum():,} incidents')
    panel[['date', 'imputed_zero'] + FEATURES + [TARGET]].to_csv(out_dir / 'monthly_neighborhood_panel.csv', index=False)
    report = {
        'train_years': '2011–2023', 'validation_year': 2024, 'test_year': 2025,
        'one_step_ahead': True,
        'target': TARGET,
        'features': FEATURES,
        'units': 'Counts of reported GUB-managed incidents, not crimes or individual events',
        'zero_imputed_neighborhood_months': int(panel.imputed_zero.sum()),
        'observations': len(panel),
        'notes': 'Lag features for test month t can use observed earlier months of that same test year: walk-forward evaluation, not forecast-all-2025-at-once.',
    }
    (out_dir / 'dataset_info.json').write_text(json.dumps(report, indent=2))
    print(f'Output in {out_dir}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=Path('data/processed/incidents_2010_2025_fused.csv'))
    p.add_argument('--out-dir', type=Path, default=Path('data/model'))
    a = p.parse_args()
    build(a.input, a.out_dir)
