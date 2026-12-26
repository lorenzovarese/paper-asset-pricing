# Contributing to paper-asset-pricing

Thanks for helping improve paper-asset-pricing. This guide covers local setup, the checks to run, and opening a pull request.

## Setup

The project uses [uv](https://docs.astral.sh/uv/) for dependency management. From the repository root:

```bash
uv sync
```

See [INSTALL.md](INSTALL.md) for full installation details and [USAGE.md](USAGE.md) for usage examples.

## Checks

Before opening a pull request, please run the test suite and the linter:

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

The repository also uses pre-commit hooks, configured in `.pre-commit-config.yaml`. Install them once with:

```bash
uv run pre-commit install
```

If you fix a bug, add a test that covers it where practical.

## Pull requests

1. Fork the repository and create a branch from `main`.
2. Keep each pull request focused on one change. Describe what changed and why, and link any related issue.
3. Follow the style of the surrounding code, and update the documentation in `docs/`, README.md, or USAGE.md when behaviour changes.
4. Open the pull request against `main` and be ready to respond to review comments.

## Reporting issues

Search the existing issues before opening a new one. Include your Python version, operating system, and steps to reproduce the problem. Please remove any tokens or other secrets from logs before sharing them.
