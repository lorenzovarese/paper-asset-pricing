# P.A.P.E.R: Platform for Asset-Pricing Experimentation and Research

[![Python CI](https://github.com/lorenzovarese/paper-asset-pricing/actions/workflows/ci.yaml/badge.svg)](https://github.com/lorenzovarese/paper-asset-pricing/actions/workflows/ci.yaml)
[![codecov](https://codecov.io/github/lorenzovarese/paper-asset-pricing/graph/badge.svg?token=ZUDEPEPJFK)](https://codecov.io/github/lorenzovarese/paper-asset-pricing)
[![PyPI version](https://badge.fury.io/py/paper-asset-pricing.svg)](https://badge.fury.io/py/paper-asset-pricing)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://www.apache.org/licenses/LICENSE-2.0)

A configuration-driven pipeline for empirical asset pricing: from raw firm and macro data to out-of-sample return predictions and long-short portfolio backtests, with every step described in YAML and reproducible from the command line.

![A P.A.P.E.R session: create a project, then run the data, models and portfolio phases on the bundled examples](docs/demo.gif)

## What it does

| Phase | Command | What you get |
|---|---|---|
| Data | `paper execute data` | A clean, lagged, analysis-ready panel from local files, Google Sheets or WRDS |
| Models | `paper execute models` | Rolling-window out-of-sample predictions and R² from linear, tree and neural-network models |
| Portfolios | `paper execute portfolio` | Long-short quantile portfolios with Sharpe ratio, expected shortfall and cumulative-return plots |
| Publish | `paper publish zenodo` | A draft Zenodo record of the project, ready to receive a DOI |

## Quick start

```bash
pip install "paper-asset-pricing[all]"
paper init MyStudy && cd MyStudy
# edit configs/*.yaml, then:
paper execute data && paper execute models && paper execute portfolio
```

- [INSTALL.md](INSTALL.md): installing from PyPI or from source, GPU notes, running the tests.
- [USAGE.md](USAGE.md): the full workflow, the conventions every phase follows, and the outputs of each phase.
- [examples/](examples/): runnable example projects, including a study inspired by Gu, Kelly and Xiu (2020).

## Packages

| Package | Role |
|---|---|
| [`paper-asset-pricing`](paper-asset-pricing/README.md) | The `paper` CLI: project scaffolding, phase orchestration, logging, publishing |
| [`paper-data`](paper-data/README.md) | Ingestion and wrangling: imputation, scaling, merging, lags, custom scripts |
| [`paper-model`](paper-model/README.md) | Model training and rolling-window evaluation (scikit-learn and PyTorch) |
| [`paper-portfolio`](paper-portfolio/README.md) | Portfolio construction, weighting and performance analysis |

Each package can be installed on its own; `paper-asset-pricing[all]` installs all four. Changes are listed in the [CHANGELOG](CHANGELOG.md).

## License

Copyright 2025-2026 Lorenzo Varese. Licensed under the [Apache License, Version 2.0](LICENSE); see also [NOTICE](NOTICE).

Releases up to paper-asset-pricing 0.1.3, paper-data 0.1.2, paper-model 0.1.1 and paper-portfolio 0.1.1 were distributed under the MIT License and remain available under those terms.
