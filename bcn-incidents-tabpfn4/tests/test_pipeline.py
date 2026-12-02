"""Synthetic unit tests; do not treat test data as Barcelona observed incidents."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from build_dataset import FEATURES, build, make_panel
from download_and_merge import harmonize, read_csv_robust


class TestPipeline(unittest.TestCase):
    def test_harmonize_catalan(self):
        raw = pd.DataFrame({'Any': ['2012', '2012'], 'Mes': ['Gener', '2.0'],
                            'Codi_districte': ['01', '01'], 'Nom_districte': ['Ciutat Vella'] * 2,
                            'Codi_barri': ['01', '01'], 'Nom_barri': ['El Raval'] * 2,
                            'Descripcio_incident': ['A', 'B'], 'Numero_incidents_GUB': ['42', '3']})
        fused = harmonize(raw, 2012)
        self.assertEqual(fused.month.tolist(), [1, 2])
        self.assertEqual(fused.neighborhood_code.tolist(), ['1', '1'])
        self.assertEqual(fused.incidents.sum(), 45)
        self.assertEqual(fused.category.tolist(), ['A', 'B'])

    def test_bad_schema_fails(self):
        with self.assertRaisesRegex(ValueError, 'missing'):
            harmonize(pd.DataFrame({'nonsense': ['a']}), 2012)

    def test_csv_delimiters(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / 'source.csv'
            source.write_text('Any;Mes;Codi_districte;Nom_districte;Codi_barri;Nom_barri;Descripcio_incident;Numero_incidents_GUB\n2012;1;1;A;1;B;C;12\n', encoding='utf-8')
            self.assertEqual(len(read_csv_robust(source).columns), 8)

    def test_monthly_lags_and_splits(self):
        rows = []
        for year in range(2010, 2026):
            for month in range(1, 13):
                for area, district in [('1', 'A'), ('2', 'B')]:
                    for category in ('noise', 'traffic'):
                        count = year - 2000 + month + int(area) + (5 if category == 'traffic' else 0)
                        rows.append({'year': year, 'month': month, 'neighborhood_code': area,
                                     'district_code': district, 'category': category, 'incidents': count})
        fused = pd.DataFrame(rows)
        panel = make_panel(fused)
        self.assertEqual(len(panel), 2 * 15 * 12)
        area = panel.loc[panel.neighborhood_code == '1']
        january_2011 = area.loc[(area.year == 2011) & (area.month == 1)].iloc[0]
        expected_jan2010 = fused.loc[(fused.neighborhood_code == '1') & (fused.year == 2010) & (fused.month == 1), 'incidents'].sum()
        self.assertEqual(january_2011['lag_12'], expected_jan2010)
        self.assertFalse(panel[FEATURES].isna().any().any())
        self.assertEqual(int(panel.loc[panel.year == 2025, 'incidents'].sum()),
                         int(fused.loc[fused.year == 2025, 'incidents'].sum()))
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            in_file = folder / 'fused.csv'
            fused.to_csv(in_file, index=False)
            build(in_file, folder / 'model')
            self.assertEqual(len(pd.read_csv(folder / 'model' / 'test.csv')), 2 * 12)
            self.assertTrue((folder / 'model' / 'train.csv').is_file())


if __name__ == '__main__':
    unittest.main()
