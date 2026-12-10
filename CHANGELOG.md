# Changelog

## 0.2.0 - 2026-12-10

All four packages move to version 0.2.0.

### License

- The project is relicensed from MIT to the Apache License, Version 2.0 (`LICENSE`, `NOTICE`, and SPDX `license` metadata in every package). Releases up to paper-asset-pricing 0.1.3, paper-data 0.1.2, paper-model 0.1.1 and paper-portfolio 0.1.1 remain available under the MIT License.

Fixes from a full audit of the four packages.

### Breaking changes

- **Strict configuration files.** Unknown keys in `data-config.yaml`, `models-config.yaml` and `portfolio-config.yaml` are now a validation error instead of being silently dropped. `firm_id_column` is accepted as an alias of `id_column` in the data config (giving both is an error); before, `firm_id_column` was ignored and firm datasets were treated as time series, so `lag` took values from other firms. `risk_free_rate_col` in the models config is still accepted but deprecated and unused.
- **Required risk-free convention.** `risk_free_dataset.rf_frequency` (`monthly` or `annual`) is required, with optional `rf_units` (`decimal` or `percent`). The rate is converted once to a monthly decimal rate (annual: `(1 + r) ** (1/12) - 1`); before, it was always divided by 12. `sharpe_ratio` of the zero-cost long-short portfolio no longer subtracts the risk-free rate; the new `long_leg_sharpe_ratio` reports the long leg in excess of it.
- **Fail fast.** Errors in any model or window, too few months for a window, empty windows or training sets, a saved model with no predictions, a missing prediction file, a configured additional dataset that is missing or unparseable, a prediction month without a risk-free rate, and a model with no portfolio returns now stop the run with a non-zero exit code. Before, they were logged and the run reported success with missing output.
- **Value weights lagged one month.** `company_value_weights.observation_lag_months` (default `1`): market cap observed at `date` weights returns realized that many months later. Before, the same-month market cap was used (look-ahead). Set `0` for the old behaviour.
- **Rolling-window validation.** `step_month < testing_month` is an error (overlapping test windows duplicated predictions); `metrics` accepts only `mse`, `r2_oos`, `r2_adj_oos`.
- **Evaluation report names.** Monthly aggregates are renamed `avg_monthly_<metric>` / `std_monthly_<metric>` (were `avg_<metric>` / `std_<metric>`).
- **`paper init --force`** is refused for the current directory or its ancestors, the home directory, a filesystem root, or a non-empty directory that is not a P.A.P.E.R project.

### Fixed

- Per-firm `lag` misaligned values on unsorted input (own current or future values). The frame is now sorted by `(id, date)` before shifting; duplicate keys raise.
- Year-partitioned export wrote `name_(2000,).parquet`, so `paper-model` found no data and reported success. Files are `name_2000.parquet`; stale partitions of the same base name are removed; `paper-model` accepts only `<dataset>_<YYYY>.parquet` and raises on unexpected names.
- Train and validation windows dropped their last month when dates were month ends; windows now filter on the month.
- Grid search crashed unless every tunable parameter was a list (RF `max_features`, HistGB). Scalars are fixed on the estimator, lists are tuned. **M6** ElasticNet with Huber loss ignored a scalar `alpha`.
- CSV type inference used only the first 100 rows (sparse columns became text, int-then-float columns failed). New CSV options `infer_schema_length` (default: whole file), `schema_overrides`, `null_values`; float date columns parse; text columns are logged; `scale_to_range` raises on non-numeric columns instead of nulling them.
- Portfolio joins used exact dates, so a benchmark dated on the last trading day missed months. Predictions and all additional datasets now join on the month; duplicate months raise; configured prediction date/id column names are used everywhere.
- Neural-network early stopping returned the last epoch's weights; it now restores the best validation epoch. Validation loss is weighted by batch size.
- A failed `train` could leave the previous window's model in place; models (and the NN scaler) are reset at the start of every `train`.
- Tuned sklearn models are refit on the training rows only (were refit on training + validation), consistent with the neural network.
- Predictions were joined back on `(date, id)`, multiplying rows with duplicate keys; they are now aligned by position, and duplicate `(date, id)` keys in a window raise.
- The Zenodo archive excluded neither `.env*` files nor model binaries (`.joblib`, `.pt`, `.pkl`), and could include WRDS credentials; publishing now aborts when a config holds a non-empty `wrds_credentials` user or password. HTTP calls have timeouts.
- `ignore_thousands_separator` nulled text columns and converted the id column; it now converts a column only if every value is numeric, and never the date or id column.
- A lazy `create_macro_interactions` output can feed later steps (it is collected with a warning).
- An ingested date column that is already `Date`/`Datetime` is accepted.

### Added

- Pooled out-of-sample R² (`pooled_r2_oos`, over all test observations) in the evaluation report and a new `<model>_summary.parquet`.

### Removed

- The unused, broken `paper_data.ingestion.google_drive` module.

### Internal

- CI installs from `uv.lock` (`uv sync --all-packages --frozen`) and tests Python 3.11, 3.12 and 3.13.

### Documentation

- Date convention (row date = month the return is realized), strict configs, fail-fast behaviour, CSV options, risk-free and value-weight conventions, and pooled R² documented in the READMEs and templates. The Gu, Kelly and Xiu example is described as "inspired by" the paper, with its known differences.
