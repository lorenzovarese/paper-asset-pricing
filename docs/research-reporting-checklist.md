# Research reporting checklist

Use this checklist when reporting P.A.P.E.R experiments so readers can judge whether a result is robust, reproducible and comparable with other studies.

## Data and universe

- Name the data source, sample period, market and asset universe.
- State how delisted, suspended and illiquid assets were handled.
- Describe filters, winsorisation, missing value rules and feature timing.
- Confirm that features use only information available before the prediction date.
- Note any licence limits that stop the raw data being shared.

## Model and validation

- Record the model, hyperparameters, random seed and software version.
- Explain the train, validation and test split, including any embargo or gap between periods.
- Say how many model variants were tried before the reported result was chosen.
- Report simple baselines beside complex models.
- Show results by subperiod when the sample is long enough.

## Portfolio backtest

- State the holding period, rebalancing rule, weighting scheme and long short construction.
- Report turnover, transaction costs, borrowing assumptions and capacity limits.
- Show gross and net performance separately.
- Include drawdown, volatility and exposure measures, not only mean return or Sharpe ratio.
- Check whether a small number of assets or months drives the result.

## Reproducibility

- Save the configuration, package versions and data snapshot date with the result.
- Keep scripts that rebuild tables and charts from the saved outputs.
- Record failed runs and excluded experiments when they affect model selection.
- Label exploratory findings clearly and separate them from confirmatory tests.

Backtests are research evidence, not a promise of future returns. Reports should state that clearly when results are shared outside a research setting.
