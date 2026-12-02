"""Download and harmonize 2010–2025 Barcelona GUB annual incident CSVs.

Input is aggregated counts, NOT event-level individual incidents.
Download from Barcelona Open Data CKAN resource IDs verified against datos.gob.es.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import time
import unicodedata
from pathlib import Path

import pandas as pd
import requests

# Source metadata: https://datos.gob.es/en/catalogo/l01080193-incidentes-gestionados-por-la-guardia-urbana-en-la-ciudad-de-barcelona
RESOURCE_IDS = {
    2010: '20cee08a-9cf3-4b51-a451-5dac19e9c4b0',
    2011: '4f10bf38-cb55-4fa9-a76f-5c83d299f1bc',
    2012: '37b84435-c072-4eef-ad16-43297baf01ff',
    2013: '60211b73-5195-4691-a315-d2ee24f7d543',
    2014: '68b544cd-db7a-42da-8018-30ca6c154a24',
    2015: '82d44d94-2e18-42e5-a0e2-2aedf7fa636b',
    2016: '78c92b8c-ed9a-432c-aa68-90866b43cc37',
    2017: '7cf94a66-b3d5-4c5d-8d44-5a806905b11c',
    2018: 'b72a5374-e5e5-4904-9d8b-a51551da1536',
    2019: '00e17d4b-ff16-45aa-9089-ddb60a129bcf',
    2020: '0da45262-e472-46ba-a44f-665b5b849693',
    2021: 'f4ab0c87-d31d-47e5-bb0e-d368f1e28524',
    2022: 'e81d71be-6c93-4df3-ae58-948649c4c614',
    2023: 'a9cb243c-ca59-4c68-b4fb-bcb0c542ff62',
    2024: '0a7c67f7-fe8c-4b95-9e71-68c26fafc3db',
    2025: '2ccf81f5-e913-41f1-85ab-3f8a6be74855',
}
BASE = 'https://opendata-ajuntament.barcelona.cat/data/dataset/8181e647-083e-48ec-b8a3-68b25b91ab83/resource/{id}/download'
ALT_BASE = 'https://opendata-ajuntament.barcelona.cat/data/dataset/incidents-gestionats-gub/resource/{id}/download'


def clean_col(s: str) -> str:
    s = unicodedata.normalize('NFKD', str(s)).encode('ascii', 'ignore').decode().lower().strip()
    return re.sub(r'_+', '_', re.sub(r'[^a-z0-9]+', '_', s)).strip('_')


# Explicit aliases. Unknown schemas fail closed rather than silently produce bad data.
ALIASES = {
    'year': ('nk_any', 'any', 'ano', 'anio', 'year'),
    'month': ('mes_de_any', 'mes', 'month', 'mes_any', 'nom_mes'),
    'district_code': ('codi_districte', 'codigo_distrito', 'district_code', 'cod_districte'),
    'district': ('nom_districte', 'nombre_distrito', 'districte', 'distrito', 'district'),
    'neighborhood_code': ('codi_barri', 'codigo_barrio', 'barri_codi', 'neighborhood_code', 'cod_barri'),
    'neighborhood': ('nom_barri', 'nombre_barrio', 'barri', 'barrio', 'neighborhood'),
    'category': ('descripcio_incident', 'descripcio_de_l_incident', 'descripcio_incidents',
                 'descripcio', 'tipus_incident', 'tipus_d_incident', 'tipo_incidente',
                 'incident', 'incident_type'),
    'incidents': ('numero_incidents_gub', 'numero_d_incidents_gub', 'nombre_incidents_gub',
                  'num_incidents_gub', 'numero_incidents', 'nombre_incidents',
                  'num_incidents', 'incidents', 'n_incidents'),
}

MONTHS = {
    'gener': 1, 'enero': 1, 'january': 1, 'febrer': 2, 'febrero': 2, 'february': 2,
    'marc': 3, 'marzo': 3, 'march': 3, 'abril': 4, 'april': 4,
    'maig': 5, 'mayo': 5, 'may': 5, 'juny': 6, 'junio': 6, 'june': 6,
    'juliol': 7, 'julio': 7, 'july': 7, 'agost': 8, 'agosto': 8, 'august': 8,
    'setembre': 9, 'septiembre': 9, 'september': 9, 'octubre': 10, 'october': 10,
    'novembre': 11, 'noviembre': 11, 'november': 11,
    'desembre': 12, 'diciembre': 12, 'december': 12,
}


def download_year(year: int, folder: Path, force: bool = False) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f'{year}_incidents_gub.csv'
    if target.exists() and not force:
        return target
    rid = RESOURCE_IDS[year]
    errors = []
    for template in (BASE, ALT_BASE):
        url = template.format(id=rid)
        for attempt in range(3):
            try:
                resp = requests.get(url, timeout=(15, 120), headers={'User-Agent': 'BCN-Incidents-TabPFN-Research/1.0'})
                resp.raise_for_status()
                content = resp.content
                if len(content) < 1000 or b'<html' in content[:400].lower():
                    raise ValueError(f'not a plausible CSV: size={len(content)}')
                target.write_bytes(content)
                print(f'Downloaded {year}: {len(content):,} bytes')
                return target
            except (requests.RequestException, ValueError) as exc:
                errors.append(f'{url}: {exc}')
                time.sleep(1.0 + attempt)
    raise RuntimeError(f'Could not download {year}. Try downloading this CSV manually to {target}.\n' + '\n'.join(errors[-2:]))


def read_csv_robust(path: Path) -> pd.DataFrame:
    raw = path.read_bytes()
    best_error = None
    for encoding in ('utf-8-sig', 'cp1252', 'latin1'):
        try:
            decoded = raw.decode(encoding)
        except UnicodeDecodeError as exc:
            best_error = exc
            continue
        for sep in (';', ',', '\t'):
            try:
                data = pd.read_csv(io.StringIO(decoded), sep=sep, dtype='string', low_memory=False)
                if len(data.columns) >= 5 and len(data) > 0:
                    return data
            except Exception as exc:
                best_error = exc
    raise ValueError(f'{path}: cannot parse CSV: {best_error}')


def parse_month(series: pd.Series) -> pd.Series:
    def one(value):
        if pd.isna(value):
            return None
        original = str(value).strip().replace(',', '.')
        try:
            numeric = float(original)
            return int(numeric) if numeric.is_integer() else None
        except ValueError:
            pass
        return MONTHS.get(clean_col(original).replace('_', ''))
    return pd.to_numeric(series.map(one), errors='coerce').astype('Int64')


def select_col(columns: list[str], key: str) -> str | None:
    for option in ALIASES[key]:
        if option in columns:
            return option
    return None


def harmonize(frame: pd.DataFrame, source_year: int) -> pd.DataFrame:
    df = frame.copy()
    df.columns = [clean_col(c) for c in df.columns]
    if len(set(df.columns)) != len(df.columns):
        raise ValueError(f'{source_year}: duplicated normalized headers {df.columns.tolist()}')
    cols = list(df.columns)
    matches = {k: select_col(cols, k) for k in ALIASES}
    required = ('month', 'neighborhood_code', 'incidents')
    missing = [c for c in required if matches[c] is None]
    if missing:
        raise ValueError(f'{source_year}: missing {missing}; actual CSV headers: {cols}. Update ALIASES if needed.')
    out = pd.DataFrame(index=df.index)
    out['year'] = int(source_year)
    if matches['year'] is not None:
        reported = pd.to_numeric(df[matches['year']], errors='coerce')
        bad = reported.notna() & reported.ne(source_year)
        if bad.any():
            raise ValueError(f'{source_year}: {bad.sum()} rows report a different year')
    out['month'] = parse_month(df[matches['month']])
    for key in ('district_code', 'district', 'neighborhood_code', 'neighborhood', 'category'):
        if matches[key] is None:
            out[key] = pd.Series(pd.NA, index=df.index, dtype='string')
        else:
            out[key] = df[matches[key]].astype('string').str.strip()
            out[key] = out[key].replace({'': pd.NA, 'nan': pd.NA, 'NaN': pd.NA})
    # Standardize integer-like codes (e.g. 01 vs 1). Do not cast to floating point.
    for key in ('district_code', 'neighborhood_code'):
        out[key] = out[key].str.replace(r'\.0$', '', regex=True).str.replace(r'^0+(?=\d)', '', regex=True)
    counts_raw = df[matches['incidents']].astype('string').str.strip().str.replace(r'\s+', '', regex=True)
    # Count column should be an integer, not a decimal or thousands-separated value.
    out['incidents'] = pd.to_numeric(counts_raw, errors='coerce')
# Identify genuinely invalid records
    invalid = (
        out['month'].isna()
        | ~out['month'].between(1, 12)
        | out['incidents'].isna()
        | out['incidents'].lt(0)
        | out['incidents'].mod(1).ne(0)
    ).fillna(True)

    if invalid.any():
        print(f"WARNING: {source_year}: Dropping {invalid.sum()} invalid rows.")

        if invalid.mean() > 0.01:
            raise ValueError(f"{source_year}: More than 1% of rows are invalid.")

        out = out.loc[~invalid].copy()

    # Preserve records with missing geographical information
    missing_geo = out['neighborhood_code'].isna()

    if missing_geo.any():
        print(
            f"WARNING: {source_year}: "
            f"{missing_geo.sum()} rows without neighborhood information, "
            f"representing {out.loc[missing_geo, 'incidents'].sum():,.0f} incidents."
        )

    out['neighborhood_code'] = out['neighborhood_code'].fillna('unknown')
    out['neighborhood'] = out['neighborhood'].fillna('unknown')
    out['district_code'] = out['district_code'].fillna('unknown')
    out['district'] = out['district'].fillna('unknown')
    out['month'] = out['month'].astype(int)
    out['incidents'] = out['incidents'].astype('int64')
    out['category'] = out['category'].fillna('unspecified')
    out['neighborhood'] = out['neighborhood'].fillna(out['neighborhood_code'])
    out['source_year'] = source_year
    return out


def build(input_dir: Path, output_dir: Path, years: list[int], download: bool = False, force: bool = False) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    frames, audit = [], []
    for year in years:
        source = download_year(year, input_dir, force=force) if download else input_dir / f'{year}_incidents_gub.csv'
        if not source.exists():
            raise FileNotFoundError(f'Missing {source}. Run with --download or put the annual CSV there.')
        raw = read_csv_robust(source)
        cleaned = harmonize(raw, year)
        print(f'{year}: {len(cleaned):,} rows, {cleaned.incidents.sum():,} reported incidents')
        frames.append(cleaned)
        audit.append({'year': year, 'raw_rows': len(raw), 'months_present': sorted(cleaned.month.unique().tolist()),
                      'neighborhoods': int(cleaned.neighborhood_code.nunique()),
                      'categories': int(cleaned.category.nunique()), 'reported_incidents': int(cleaned.incidents.sum()),
                      'filename': source.name})
    merged = pd.concat(frames, ignore_index=True)
    # Do NOT drop duplicates in count data: two identical-looking rows can be additive records.
    merged.to_csv(output_dir / 'incidents_2010_2025_fused.csv', index=False, encoding='utf-8')
    pd.DataFrame(audit).to_csv(output_dir / 'year_audit.csv', index=False)
    (output_dir / 'year_audit.json').write_text(json.dumps(audit, indent=2, ensure_ascii=False))
    for check in audit:
        if check['months_present'] != list(range(1, 13)):
            raise ValueError(f"{check['year']} missing month(s) {sorted(set(range(1,13)) - set(check['months_present']))}. "
                             'Check dataset completeness before filling missing cells with zero.')
    print(f'Fused {len(frames)} years, {len(merged):,} input rows. Outputs in {output_dir}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true', help='Download all 16 CSVs using official resource IDs')
    parser.add_argument('--force', action='store_true', help='Re-download even if CSV already exists')
    parser.add_argument('--start', type=int, default=2010)
    parser.add_argument('--end', type=int, default=2025)
    parser.add_argument('--raw-dir', type=Path, default=Path('data/raw'))
    parser.add_argument('--out-dir', type=Path, default=Path('data/processed'))
    args = parser.parse_args()
    if args.start < 2010 or args.end > 2025 or args.start > args.end:
        parser.error('Supported dates: 2010–2025')
    build(args.raw_dir, args.out_dir, list(range(args.start, args.end + 1)), args.download, args.force)
