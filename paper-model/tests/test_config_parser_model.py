import logging

import pytest
import yaml
from paper_model.config_parser import (  # type: ignore
    load_config,
    ModelsConfig,
    OLSConfig,
)


def make_minimal_config(tmp_path, override: dict = None):  # type: ignore
    cfg = {
        "input_data": {
            "dataset_name": "macro",
            "splitted": "none",
            "date_column": "date",
            "id_column": "id",
        },
        "evaluation": {
            "implementation": "rolling window",
            "train_month": 12,
            "validation_month": 1,
            "testing_month": 3,
            "step_month": 3,
            "metrics": ["mse", "r2_oos"],
        },
        "models": [
            {
                "name": "model1",
                "type": "ols",
                "target_column": "y",
                "features": ["x1", "x2"],
                "weighting_scheme": "none",
            }
        ],
    }
    if override:
        cfg.update(override)
    path = tmp_path / "models-config.yaml"
    path.write_text(yaml.dump(cfg))
    return path


def test_load_valid_config(tmp_path):
    cfg_path = make_minimal_config(tmp_path)
    cfg = load_config(cfg_path)
    assert isinstance(cfg, ModelsConfig)
    # input_data parsed correctly
    assert cfg.input_data.dataset_name == "macro"
    # our single model is an OLSConfig
    model = cfg.models[0]
    assert isinstance(model, OLSConfig)
    assert model.type == "ols"
    # no tuning required by default
    assert model.requires_tuning is False


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "no-such.yaml")


def test_unsupported_model_type(tmp_path):
    # Inject a model with invalid type
    bad = make_minimal_config(
        tmp_path,
        override={
            "models": [
                {
                    "name": "bad",
                    "type": "foo",
                    "target_column": "y",
                    "features": ["x"],
                    "weighting_scheme": "none",
                }
            ]
        },
    )
    with pytest.raises(ValueError):
        load_config(bad)


def test_ols_requires_market_cap(tmp_path):
    # weighting_scheme=mkt_cap but no market_cap_column → should fail
    override = {
        "models": [
            {
                "name": "mcap",
                "type": "ols",
                "target_column": "y",
                "features": ["x"],
                "weighting_scheme": "mkt_cap",
            }
        ]
    }
    bad = make_minimal_config(tmp_path, override=override)
    with pytest.raises(ValueError):
        load_config(bad)


def test_unknown_key_raises(tmp_path):
    """Unknown keys are rejected, at top level, nested, and inside a model."""
    path = make_minimal_config(tmp_path, {"evalution": {}})
    with pytest.raises(ValueError, match="evalution"):
        load_config(path)

    cfg = yaml.safe_load(make_minimal_config(tmp_path).read_text())
    cfg["evaluation"]["test_month"] = 3
    path.write_text(yaml.dump(cfg))
    with pytest.raises(ValueError, match="test_month"):
        load_config(path)

    cfg = yaml.safe_load(make_minimal_config(tmp_path).read_text())
    cfg["models"][0]["n_estimator"] = 3
    path.write_text(yaml.dump(cfg))
    with pytest.raises(ValueError, match="n_estimator"):
        load_config(path)


def test_deprecated_risk_free_rate_col_still_accepted(tmp_path, caplog):
    cfg = yaml.safe_load(make_minimal_config(tmp_path).read_text())
    cfg["input_data"]["risk_free_rate_col"] = "rf"
    path = tmp_path / "models-config.yaml"
    path.write_text(yaml.dump(cfg))
    loaded = load_config(path)
    assert loaded.input_data.risk_free_rate_col == "rf"
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "risk_free_rate_col is deprecated and unused" in warnings[0].message


@pytest.mark.parametrize("explicit_null", [False, True])
def test_no_warning_when_risk_free_rate_col_is_not_set(tmp_path, caplog, explicit_null):
    path = make_minimal_config(tmp_path)
    if explicit_null:
        cfg = yaml.safe_load(path.read_text())
        cfg["input_data"]["risk_free_rate_col"] = None
        path.write_text(yaml.dump(cfg))
    assert load_config(path).input_data.risk_free_rate_col is None
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_step_smaller_than_testing_raises(tmp_path):
    """Overlapping test windows would duplicate (date, id) predictions."""
    cfg = yaml.safe_load(make_minimal_config(tmp_path).read_text())
    cfg["evaluation"]["step_month"] = 1
    path = tmp_path / "models-config.yaml"
    path.write_text(yaml.dump(cfg))
    with pytest.raises(ValueError, match="step_month"):
        load_config(path)


def test_step_larger_than_testing_is_allowed(tmp_path):
    cfg = yaml.safe_load(make_minimal_config(tmp_path).read_text())
    cfg["evaluation"]["step_month"] = 6
    path = tmp_path / "models-config.yaml"
    path.write_text(yaml.dump(cfg))
    assert load_config(path).evaluation.step_month == 6


def test_unknown_metric_raises(tmp_path):
    cfg = yaml.safe_load(make_minimal_config(tmp_path).read_text())
    cfg["evaluation"]["metrics"] = ["mse", "r2"]
    path = tmp_path / "models-config.yaml"
    path.write_text(yaml.dump(cfg))
    with pytest.raises(ValueError, match="metrics"):
        load_config(path)
