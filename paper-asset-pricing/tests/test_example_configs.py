"""Every example config must validate under the strict schemas."""

from pathlib import Path

import pytest
import yaml

from paper_data.config_parser import load_config as load_data_config
from paper_model.config_parser import load_config as load_models_config
from paper_portfolio.config_parser import load_config as load_portfolio_config

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLES_DIR = REPO_ROOT / "examples"

LOADERS = {
    "data-config.yaml": load_data_config,
    "models-config.yaml": load_models_config,
    "portfolio-config.yaml": load_portfolio_config,
}


def _example_configs():
    paths = sorted(EXAMPLES_DIR.glob("*/configs/*-config.yaml"))
    extra = REPO_ROOT / "paper-model/examples/anonymized_data/models-config.yaml"
    if extra.is_file():
        paths.append(extra)
    return paths


@pytest.mark.skipif(not EXAMPLES_DIR.is_dir(), reason="examples dir not present")
@pytest.mark.parametrize(
    "config_path", _example_configs(), ids=lambda p: str(p.relative_to(REPO_ROOT))
)
def test_example_config_validates(config_path):
    raw = yaml.safe_load(config_path.read_text())
    if not isinstance(raw, dict):
        pytest.skip("placeholder config (comments only)")
    LOADERS[config_path.name](config_path)
