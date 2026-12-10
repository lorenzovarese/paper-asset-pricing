# Installation

P.A.P.E.R requires Python 3.11 or later.

## From PyPI

Install the CLI together with all three components:

```bash
pip install "paper-asset-pricing[all]"
```

Or install only the components you need:

```bash
pip install "paper-asset-pricing[data]"        # CLI + paper-data
pip install "paper-asset-pricing[model]"       # CLI + paper-model
pip install "paper-asset-pricing[portfolio]"   # CLI + paper-portfolio
```

Check the installation:

```bash
paper --help
```

PyPI holds the latest release. Changes made since then are listed under "Unreleased" in the [CHANGELOG](CHANGELOG.md); install from source to use them.

## From source

The repository is a [uv](https://docs.astral.sh/uv/) workspace with four packages. With uv:

```bash
git clone https://github.com/lorenzovarese/paper-asset-pricing.git
cd paper-asset-pricing
uv sync --all-packages      # creates .venv with all packages (editable) and the dev tools
uv run paper --help
```

`uv sync --all-packages --frozen` installs exactly the versions in `uv.lock`, as CI does.

Without uv, install the four packages in editable mode into a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ./paper-data -e ./paper-model -e ./paper-portfolio -e ./paper-asset-pricing
```

## GPU support

Neural-network models use PyTorch. `device: "auto"` in `models-config.yaml` picks CUDA or Apple MPS when available and falls back to the CPU. If the installed PyTorch build does not support your GPU (for example the error `no kernel image is available for execution on the device`), set `device: "cpu"` for those models, or install a PyTorch build that matches your CUDA version from [pytorch.org](https://pytorch.org/get-started/locally/).

## Data access

- **Local files** (CSV, Parquet) need nothing beyond the installation.
- **Google Sheets** sources are downloaded over HTTP and need network access.
- **WRDS** sources need a WRDS account. Keep credentials out of the YAML configs: `paper publish zenodo` refuses to archive a project whose configs contain them.

## Development

```bash
uv sync --all-packages
uv run pytest                       # whole test suite, no network needed
uv run pre-commit install           # ruff, pyupgrade and file checks on every commit
uv run pre-commit run --all-files
```

CI runs the test suite on Python 3.11, 3.12 and 3.13.
