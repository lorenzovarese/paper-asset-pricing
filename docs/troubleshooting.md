# Troubleshooting

This guide covers common problems when installing or running P.A.P.E.R locally.

## Install fails

1. Confirm that your Python version matches the requirement in the README and `INSTALL.md`.
2. Install into a clean virtual environment so older packages do not conflict.
3. If you use uv, sync from the repository root so the lockfile is used.
4. Read the first failing package in the output, since later errors often follow from it.

## Data loading fails

Check that the input files are in the location expected by the example or notebook you are running. Confirm the date range and column names in your data match the format described in the docs, and try the smallest example dataset first.

## A model run fails or takes too long

Start with a smaller sample, fewer features and a simple model such as Elastic Net before trying random forest, gradient boosting or a neural network. Note the model, sample period and feature count when you report a failure, and include the first error line.

## Results differ from the examples

Check the package version, data vintage, sample period and random seed. Small differences can follow from library updates, so compare the full configuration before assuming a bug.

## Reporting a problem

Open an issue with your operating system, Python version, install method, the command or notebook you ran, and the full error message. Remove private data and credentials before posting.
