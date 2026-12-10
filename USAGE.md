# Usage

This guide walks through a P.A.P.E.R research project from start to finish. For installation, see [INSTALL.md](INSTALL.md). Each package README documents every configuration option in detail.

## The workflow

A project runs in three phases, each driven by one YAML file in `configs/`:

```
data/raw/ ──paper execute data──▶ data/processed/ ──paper execute models──▶ models/predictions/ ──paper execute portfolio──▶ portfolios/results/
             data-config.yaml                       models-config.yaml                           portfolio-config.yaml
```

Every command logs its detailed steps to `logs.log` in the project root and prints only a short status line on the console. Commands detect the project root from the current directory; pass `-p <path>` to run them from elsewhere.

## Conventions every phase follows

- **Row dates.** The `date` on a row is the month in which the return is realized (end of month). Features on that row must use information available at the end of the previous month: lag them with the data pipeline's `lag` step. Market caps used as value weights for month *t* are those observed at the end of *t-1* (`observation_lag_months: 1`, the default). The risk-free rate and benchmark return on a row are those for month *t*.
- **Strict configuration files.** An unknown key in any YAML config is an error, so a typo is never silently ignored. `firm_id_column` is accepted as an alias of `id_column` in the data config.
- **Fail fast.** An error in any model, window or dataset stops the run with a non-zero exit code. A run never reports success with missing output.

## 1. Create a project

```bash
paper init MyStudy
cd MyStudy
```

This creates `configs/` (with commented templates for every phase), `data/`, `models/` and `portfolios/`, a `.gitignore`, a README and a git repository with an initial commit. `paper init --force` overwrites an existing P.A.P.E.R project but refuses to delete any other non-empty directory.

## 2. Data phase

1. Put raw files (CSV or Parquet) in `data/raw/`, or configure a Google Sheets or WRDS source.
2. Edit `configs/data-config.yaml`: the datasets to ingest, the wrangling steps (imputation, scaling, merging, lags, macro interactions, custom Python scripts) and the export format.
3. Run:

   ```bash
   paper execute data
   ```

The processed dataset is written to `data/processed/`, optionally split into one Parquet file per year (`<name>_<YYYY>.parquet`).

For large or sparse CSV files, the ingestion options `infer_schema_length`, `schema_overrides` and `null_values` control how column types are inferred. See [paper-data/README.md](paper-data/README.md).

## 3. Models phase

1. Edit `configs/models-config.yaml`: the processed dataset, the target column, the features, one or more models, and the rolling window (`train_month`, `validation_month`, `testing_month`, `step_month`).
2. Run:

   ```bash
   paper execute models
   ```

Supported models: OLS (optionally with Huber loss), Elastic Net, PCR, PLS, GLM with group lasso, random forest, gradient-boosted trees and feed-forward neural networks. A hyperparameter given as a list is tuned on the validation window; a scalar is fixed.

Outputs in `models/`:

- `predictions/<model>_predictions.parquet`: out-of-sample predictions for every firm and test month.
- `evaluations/`: per model, a text report, a `<model>_summary.parquet` and per-month metrics. The headline number is the pooled out-of-sample R² over all test observations (`pooled_r2_oos`), as in Gu, Kelly and Xiu (2020); averages of the monthly metrics (`avg_monthly_r2_oos`, `avg_monthly_mse`, ...) are reported next to it.
- `saved/`: model checkpoints for each window, if `save_model_checkpoints: true`.

See [paper-model/README.md](paper-model/README.md) for every model parameter.

## 4. Portfolio phase

1. Edit `configs/portfolio-config.yaml`: the models whose predictions to use, the strategies (long and short quantiles), equal or value weighting, the risk-free series and an optional benchmark.
2. Run:

   ```bash
   paper execute portfolio
   ```

The risk-free series must declare its convention with `rf_frequency` (`monthly` or `annual`) and, optionally, `rf_units` (`decimal` or `percent`). The Sharpe ratio of the zero-cost long-short portfolio does not subtract the risk-free rate; `long_leg_sharpe_ratio` reports the long leg in excess of it.

`portfolios/results/` receives, for each model and strategy, a text report (Sharpe ratios, expected shortfall, cumulative return), the monthly returns as Parquet and a cumulative-return plot, plus a cross-sectional analysis of returns by prediction quantile. See [paper-portfolio/README.md](paper-portfolio/README.md).

## 5. Publish

```bash
paper publish zenodo --sandbox    # try it on Zenodo's test server first
paper publish zenodo
```

The command reads a Zenodo personal access token from `ZENODO_TOKEN` (or asks for it), bundles the project's code and configuration (excluding data files, model binaries and `.env*` files), and creates a draft record. Review the metadata on Zenodo and press "Publish" to receive a DOI. Projects whose configs contain credentials are refused.

## Examples

| Example | Shows | Runs offline |
|---|---|---|
| [DataExampleProject](examples/DataExampleProject) | Ingestion, imputation, scaling, merging, lags, macro interactions | Yes |
| [ModelExampleProject](examples/ModelExampleProject) | All model types on an anonymized panel | Yes |
| [PortfolioExampleProject](examples/PortfolioExampleProject) | Equal-weighted top/bottom-quantile strategies against the S&P 500 | Yes |
| [OnlineDataExampleProject](examples/OnlineDataExampleProject) | Ingestion from Google Sheets | No |
| [GuKellyXiu_EmpiricalAssetPricingViaML](examples/GuKellyXiu_EmpiricalAssetPricingViaML) | A full study inspired by Gu, Kelly and Xiu (2020) | No (needs the GKX datashare) |

To run one, use `-p` from the repository root, for example:

```bash
paper execute data -p examples/DataExampleProject
```
