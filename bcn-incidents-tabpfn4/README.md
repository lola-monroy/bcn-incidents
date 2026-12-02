# Barcelona GUB Incident Fusion · TabPFN-4 Advent Project

## Research question

**Can 16 years of Barcelona's urban-police incident history forecast next month's incident workload for each neighborhood?**

The official dataset consists of **annual files for 2010–2025 (16 years, not 15)**. According to the public source description, its incidents follow the police application's internal classifications. The files are **aggregated incident counts**, not individual police reports, and they should **not** be presented as crime or personal safety risk predictions.

Data source: https://opendata-ajuntament.barcelona.cat/data/es/dataset/incidents-gestionats-gub
Catalog mirror: https://datos.gob.es/en/catalogo/l01080193-incidentes-gestionados-por-la-guardia-urbana-en-la-ciudad-de-barcelona
License indicated by catalog: CC BY 4.0; attribute Ajuntament de Barcelona.

## Run (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Download all 16 CSVs + fuse with year/category/neighborhood preserved
python src/download_and_merge.py --download

# Build neighborhood-month count regression table and chronological splits
python src/build_dataset.py

# Compare seasonal-naive against a non-API gradient boosting model
python src/benchmark.py
```

**Optional TabPFN-4 experiment:** the following uploads data to Prior Labs and uses API credits. Only run it when you choose to.

```powershell
pip install --upgrade tabpfn-client
$env:TABPFN_TOKEN = "YOUR_API_KEY"  # never commit it
python src/benchmark.py --tabpfn
```

API instructions: https://github.com/PriorLabs/tabpfn-client

If downloading a CSV fails, download each annual resource manually from the official dataset page and save it under `data/raw/{year}_incidents_gub.csv`. Then run `python src/download_and_merge.py` without `--download`. Annual IDs are in `src/download_and_merge.py`.

## Artifacts

- `data/raw/`: the 16 original CSVs (cached locally)
- `data/processed/incidents_2010_2025_fused.csv`: harmonized union of all years; maintains category and year.
- `data/processed/year_audit.csv`: annual row counts, category counts, number of neighborhoods, monthly completeness, overall incident totals.
- `data/model/monthly_neighborhood_panel.csv`: full monthly count panel with lag/seasonality features.
- `data/model/{train,validation,test}.csv`: training through **2023**, validation **2024**, held-out test **2025**.
- `data/model/test_predictions.csv`: benchmark predictions with observed 2025 counts.

## How the fusion works

1. Download one CSV per source year (2010–2025).
2. Standardize known column aliases; **raise an error** if a required column is missing, rather than silently pretending a schema is compatible. See `ALIASES` if the city changes field names.
3. Preserve raw category labels, year/month, and district/neighborhood identifiers in the fused dataset. **Do not remove apparently duplicated rows** when incident counts are additive.
4. Check month coverage for every year. Inspect `year_audit.csv` for large shifts in reported categories/incident totals (especially 2024 and 2025, which have smaller published file sizes than previous years).
5. Aggregate all incident types for each `(neighborhood, month)` into a single workload target. This reduces exposure to category label changes. Build a full month-neighborhood grid; impute missing neighborhood cells as zero **only if the city has observations in that month**. This assumption must still be verified with the dataset documentation.
6. Predict neighborhood-month total count using month, year, neighborhood, district, 1/3/12-month lags, 3/12-month rolling means and seasonal sine/cosine. **All lagged features are shifted** to exclude the target month.

## Evaluation and honest limitations

- **Baseline:** same month of the previous year (`lag_12`).
- **Additional comparison:** histogram gradient-boosted trees with Poisson loss.
- **Optional:** TabPFN-4 regression through `tabpfn-client`.
- **Metrics:** MAE (counts), RMSE (counts), and WAPE (%).
- **Chronological split only:** the data cannot be randomly split without mixing future and past.
- **Prediction horizon:** the experiment is *walk-forward, one-month-ahead*. For, say, November 2025 the model can use incident counts from October 2025; it does **not** predict the whole of 2025 in January 2025.
- **Data quality:** administrative reporting and categories may change between years. A change in the count does not prove a change in real-world incident rates. Neighborhood boundaries and codes can also evolve. Inaccurate zero-filling is a risk.
- **Not population-normalized:** higher counts may reflect population, geography, tourist footfall, or reporting behavior. Do not rank neighborhoods as safe/unsafe from absolute counts.

## Before the challenge submission

Check the annual audit, compare baselines against TabPFN-4, make a plot of actual vs predicted incident counts for 2025 and explain the chronological evaluation. Future extension: neighborhood × incident-category forecasting after validating category stability across years; external weather/event/calendar features must be available as-of the prediction date (no hindsight leakage).

**Status:** Source catalog and resource IDs researched; code tested with synthetic examples. Original CSV downloads, real-data fusion, TabPFN API calls and actual benchmark metrics have **not** been run from the assistant's environment because the Barcelona download server was inaccessible there. Run the above locally to produce real results.
