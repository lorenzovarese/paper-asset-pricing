import polars as pl
import pytest
from datetime import date

from paper_portfolio.manager import PortfolioManager  # type: ignore[import]
from paper_portfolio.config_parser import load_config  # type: ignore[import]

# A minimal but complete YAML config string for tests
MINIMAL_YAML_CONFIG = """
input_data:
  prediction_model_names: ["m1"]
  prediction_extraction_method: "precomputed_prediction_files"
  precomputed_prediction_files:
    date_column: "date"
    id_column: "permno"
  risk_free_dataset:
    file_name: "risk_free.csv"
    date_column: "date"
    return_column: "rf"
    date_format: "%Y-%m-%d"
    rf_frequency: "monthly"
  company_value_weights:
    file_name: "company_values.csv"
    date_column: "date"
    id_column: "permno"
    value_weight_col: "mktcap"
    date_format: "%Y-%m-%d"

portfolio_strategies:
- name: "s1"
  weighting_scheme: "equal"
  long_quantiles: [0.0, 1.0]
  short_quantiles: [0.0, 1.0]

metrics: ["sharpe_ratio"]
"""


@pytest.fixture
def setup_project_files(tmp_path):
    """A fixture to create a standard project structure and mock data files."""
    proj_root = tmp_path / "proj"

    # Create directories
    (proj_root / "models" / "predictions").mkdir(parents=True)
    (proj_root / "portfolios" / "additional_datasets").mkdir(parents=True)
    (proj_root / "configs").mkdir(parents=True)

    # Create config file
    (proj_root / "configs" / "portfolio-config.yaml").write_text(MINIMAL_YAML_CONFIG)

    # Create mock prediction file
    preds = pl.DataFrame(
        {
            "date": [date(2020, 1, 31), date(2020, 2, 29)],
            "permno": [101, 102],
            "predicted_ret": [0.05, -0.02],
            "actual_ret": [0.04, -0.03],
        }
    )
    preds.write_parquet(proj_root / "models" / "predictions" / "m1_predictions.parquet")

    # Create mock additional data files
    (proj_root / "portfolios" / "additional_datasets" / "risk_free.csv").write_text(
        "date,rf\n2020-01-31,0.001\n2020-02-29,0.002"
    )
    (
        proj_root / "portfolios" / "additional_datasets" / "company_values.csv"
    ).write_text("date,permno,mktcap\n2020-01-31,101,1000\n2020-02-29,102,2000")

    return proj_root


def test_load_and_merge_data_success(setup_project_files):
    """Tests that data from multiple sources is loaded and merged correctly."""
    proj_root = setup_project_files
    config = load_config(proj_root / "configs" / "portfolio-config.yaml")
    mgr = PortfolioManager(config)

    data = mgr._load_and_merge_data(proj_root)

    assert "m1" in data
    out_df = data["m1"]

    # Check for columns from all sources
    assert "predicted_ret" in out_df.schema.names()
    assert "actual_ret" in out_df.schema.names()
    assert "risk_free_rate" in out_df.schema.names()
    assert "value_weight" in out_df.schema.names()
    assert out_df.height == 2


def test_load_data_missing_prediction_file(setup_project_files):
    """A configured model without a prediction file is an error."""
    proj_root = setup_project_files
    config = load_config(proj_root / "configs" / "portfolio-config.yaml")
    # Add a model for which no prediction file exists
    config.input_data.prediction_model_names.append("m2_missing")
    mgr = PortfolioManager(config)

    with pytest.raises(FileNotFoundError, match="m2_missing"):
        mgr._load_and_merge_data(proj_root)


def test_load_data_missing_risk_free_month_raises(setup_project_files):
    """Every prediction month needs a risk-free rate."""
    proj_root = setup_project_files
    (proj_root / "portfolios" / "additional_datasets" / "risk_free.csv").write_text(
        "date,rf\n2020-01-31,0.001"
    )
    config = load_config(proj_root / "configs" / "portfolio-config.yaml")
    mgr = PortfolioManager(config)

    with pytest.raises(ValueError, match="2020-02"):
        mgr._load_and_merge_data(proj_root)


def test_load_data_missing_value_weights_file_raises(setup_project_files):
    """A configured additional dataset that cannot be loaded is an error."""
    proj_root = setup_project_files
    (proj_root / "portfolios" / "additional_datasets" / "company_values.csv").unlink()
    config = load_config(proj_root / "configs" / "portfolio-config.yaml")
    mgr = PortfolioManager(config)

    with pytest.raises(FileNotFoundError, match="company_values.csv"):
        mgr._load_and_merge_data(proj_root)


def test_load_data_missing_risk_free_file(setup_project_files):
    """Tests that the process fails if a required file like risk_free is missing."""
    proj_root = setup_project_files
    # Delete the required risk-free file
    (proj_root / "portfolios" / "additional_datasets" / "risk_free.csv").unlink()

    config = load_config(proj_root / "configs" / "portfolio-config.yaml")
    mgr = PortfolioManager(config)

    with pytest.raises(
        FileNotFoundError, match="Risk-free rate dataset could not be loaded"
    ):
        mgr._load_and_merge_data(proj_root)


def test_calculate_monthly_returns_equal_weight(setup_project_files):
    """Tests the calculation of equal-weighted portfolio returns."""
    proj_root = setup_project_files
    config = load_config(proj_root / "configs" / "portfolio-config.yaml")
    mgr = PortfolioManager(config)

    # Create a single-month dataframe for testing
    df = pl.DataFrame(
        {
            "date": [date(2020, 1, 31)] * 4,
            "permno": [1, 2, 3, 4],
            "predicted_ret": [0.1, 0.4, 0.2, 0.3],  # Ranks: 1, 4, 2, 3
            "actual_ret": [0.01, 0.04, 0.02, 0.03],
            "risk_free_rate": [0.001] * 4,
        }
    )

    # Modify strategy to be a simple top/bottom half split
    mgr.config.portfolio_strategies[0].long_quantiles = [0.5, 1.0]  # Top 2
    mgr.config.portfolio_strategies[0].short_quantiles = [0.0, 0.5]  # Bottom 2

    out = mgr._calculate_monthly_returns(df)
    assert not out.is_empty()

    # Expected long return: mean(0.04, 0.03) = 0.035
    # Expected short return: mean(0.01, 0.02) = 0.015
    # Expected portfolio return: 0.035 - 0.015 = 0.02
    assert out["long_return"][0] == pytest.approx(0.035)
    assert out["short_return"][0] == pytest.approx(0.015)
    assert out["portfolio_return"][0] == pytest.approx(0.02)


def test_calculate_monthly_returns_value_weight(setup_project_files):
    """Tests the calculation of value-weighted portfolio returns."""
    proj_root = setup_project_files
    config = load_config(proj_root / "configs" / "portfolio-config.yaml")
    # Add a value-weighted strategy
    config.portfolio_strategies.append(
        type(config.portfolio_strategies[0])(
            name="s2_value",
            weighting_scheme="value",
            long_quantiles=[0.5, 1.0],
            short_quantiles=[0.0, 0.5],
        )
    )
    mgr = PortfolioManager(config)

    df = pl.DataFrame(
        {
            "date": [date(2020, 1, 31)] * 4,
            "permno": [1, 2, 3, 4],
            "predicted_ret": [0.1, 0.4, 0.2, 0.3],  # Ranks: 1, 4, 2, 3
            "actual_ret": [0.01, 0.04, 0.02, 0.03],
            "risk_free_rate": [0.001] * 4,
            "value_weight": [
                100,
                300,
                200,
                400,
            ],  # Weights for permno 2 and 4 are 300, 400
        }
    )

    out = mgr._calculate_monthly_returns(df)
    value_strat_out = out.filter(pl.col("strategy") == "s2_value")

    # Long portfolio: permno 2 (ret 0.04, w 300) and 4 (ret 0.03, w 400)
    # Total weight = 700. Expected long ret = (0.04*300 + 0.03*400) / 700 = 24/700
    # Short portfolio: permno 1 (ret 0.01, w 100) and 3 (ret 0.02, w 200)
    # Total weight = 300. Expected short ret = (0.01*100 + 0.02*200) / 300 = 5/300
    expected_long = 24 / 700
    expected_short = 5 / 300

    assert value_strat_out["long_return"][0] == pytest.approx(expected_long)
    assert value_strat_out["short_return"][0] == pytest.approx(expected_short)
    assert value_strat_out["portfolio_return"][0] == pytest.approx(
        expected_long - expected_short
    )


# --- risk-free normalization and long-short Sharpe ---


def _rf_project(setup_project_files, rf_text, frequency, units=None):
    proj_root = setup_project_files
    (proj_root / "portfolios" / "additional_datasets" / "risk_free.csv").write_text(
        rf_text
    )
    cfg_path = proj_root / "configs" / "portfolio-config.yaml"
    extra = f'\n    rf_units: "{units}"' if units else ""
    cfg_path.write_text(
        MINIMAL_YAML_CONFIG.replace(
            'rf_frequency: "monthly"', f'rf_frequency: "{frequency}"{extra}'
        )
    )
    return PortfolioManager(load_config(cfg_path)), proj_root


@pytest.mark.parametrize(
    "rf_text, frequency, units, expected",
    [
        (
            "date,rf\n2020-01-31,0.12\n2020-02-29,0.12",
            "annual",
            None,
            1.12 ** (1 / 12) - 1,
        ),
        ("date,rf\n2020-01-31,0.004\n2020-02-29,0.004", "monthly", None, 0.004),
        ("date,rf\n2020-01-31,0.4\n2020-02-29,0.4", "monthly", "percent", 0.004),
        (
            "date,rf\n2020-01-31,12\n2020-02-29,12",
            "annual",
            "percent",
            1.12 ** (1 / 12) - 1,
        ),
    ],
)
def test_risk_free_normalized_to_monthly_decimal(
    setup_project_files, rf_text, frequency, units, expected
):
    mgr, proj_root = _rf_project(setup_project_files, rf_text, frequency, units)
    data = mgr._load_and_merge_data(proj_root)["m1"]
    assert data["risk_free_rate"].to_list() == pytest.approx([expected, expected])
    if frequency == "annual" and units is None:
        assert expected == pytest.approx(0.009489, abs=1e-6)


def test_long_short_sharpe_independent_of_rf(setup_project_files, monkeypatch):
    """The zero-cost long-short Sharpe must not depend on the risk-free rate."""
    from paper_portfolio.evaluation import reporter as reporter_mod

    captured = {}

    def fake_report(self, model_name, strat_name, metrics):
        captured.setdefault("reports", []).append(dict(metrics))

    monkeypatch.setattr(reporter_mod.PortfolioReporter, "generate_report", fake_report)
    monkeypatch.setattr(
        reporter_mod.PortfolioReporter, "save_monthly_returns", lambda *a, **k: None
    )

    preds = pl.DataFrame(
        {
            "date": [date(2020, m, 28) for m in (1, 1, 2, 2, 3, 3)],
            "permno": [101, 102] * 3,
            "predicted_ret": [0.05, -0.02] * 3,
            "actual_ret": [0.04, -0.03, 0.01, 0.02, 0.03, -0.01],
        }
    )
    results = []
    for rf in ("0.0", "0.05"):
        mgr, proj_root = _rf_project(
            setup_project_files,
            "date,rf\n" + "\n".join(f"2020-0{m}-28,{rf}" for m in (1, 2, 3)),
            "monthly",
        )
        preds.write_parquet(
            proj_root / "models" / "predictions" / "m1_predictions.parquet"
        )
        mgr.config.portfolio_strategies[0].long_quantiles = [0.5, 1.0]
        mgr.config.portfolio_strategies[0].short_quantiles = [0.0, 0.5]
        captured.clear()
        mgr.run(proj_root)
        results.append(captured["reports"][0])

    assert results[0]["sharpe_ratio"] == pytest.approx(results[1]["sharpe_ratio"])
    assert results[0]["long_leg_sharpe_ratio"] != pytest.approx(
        results[1]["long_leg_sharpe_ratio"]
    )


# --- month-key joins ---


def _cfg_with_benchmark(proj_root):
    cfg_path = proj_root / "configs" / "portfolio-config.yaml"
    text = MINIMAL_YAML_CONFIG.replace(
        "\nportfolio_strategies:",
        """  market_benchmark:
    name: "Bench"
    file_name: "bench.csv"
    date_column: "caldt"
    return_column: "vwretd"
    date_format: "%Y-%m-%d"

portfolio_strategies:""",
    )
    cfg_path.write_text(text)
    return cfg_path


def test_benchmark_last_trading_day_joins_month_end_prediction(setup_project_files):
    proj_root = setup_project_files
    cfg_path = _cfg_with_benchmark(proj_root)
    # last trading days, not calendar month ends
    (proj_root / "portfolios" / "additional_datasets" / "bench.csv").write_text(
        "caldt,vwretd\n2020-01-30,0.01\n2020-02-28,0.02"
    )
    (proj_root / "portfolios" / "additional_datasets" / "risk_free.csv").write_text(
        "date,rf\n2020-01-02,0.001\n2020-02-03,0.002"
    )
    data = PortfolioManager(load_config(cfg_path))._load_and_merge_data(proj_root)["m1"]
    assert data.sort("date")["index_ret"].to_list() == [0.01, 0.02]
    assert data.sort("date")["risk_free_rate"].to_list() == [0.001, 0.002]


@pytest.mark.parametrize(
    "file_name, text",
    [
        (
            "risk_free.csv",
            "date,rf\n2020-01-31,0.001\n2020-01-15,0.001\n2020-02-29,0.002",
        ),
        (
            "bench.csv",
            "caldt,vwretd\n2020-01-30,0.01\n2020-01-31,0.01\n2020-02-28,0.02",
        ),
        (
            "company_values.csv",
            "date,permno,mktcap\n2020-01-31,101,1000\n2020-01-15,101,900\n2020-02-29,102,2000",
        ),
    ],
)
def test_duplicate_month_keys_raise(setup_project_files, file_name, text):
    proj_root = setup_project_files
    cfg_path = _cfg_with_benchmark(proj_root)
    (proj_root / "portfolios" / "additional_datasets" / "bench.csv").write_text(
        "caldt,vwretd\n2020-01-30,0.01\n2020-02-28,0.02"
    )
    (proj_root / "portfolios" / "additional_datasets" / file_name).write_text(text)
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        PortfolioManager(load_config(cfg_path))._load_and_merge_data(proj_root)


def test_non_default_date_and_id_column_end_to_end(tmp_path):
    """Prediction files with date column 'eom' and id 'gvkey' work end to end."""
    proj_root = tmp_path / "proj"
    (proj_root / "models" / "predictions").mkdir(parents=True)
    add = proj_root / "portfolios" / "additional_datasets"
    add.mkdir(parents=True)
    (proj_root / "configs").mkdir()
    months = [date(2020, 1, 31), date(2020, 2, 29), date(2020, 3, 31)]
    rows = []
    for m_i, m in enumerate(months):
        for firm in range(10):
            rows.append(
                {
                    "eom": m,
                    "gvkey": firm,
                    "predicted_ret": firm / 100,
                    "actual_ret": firm / 100 + m_i / 1000,
                }
            )
    pl.DataFrame(rows).write_parquet(
        proj_root / "models" / "predictions" / "m1_predictions.parquet"
    )
    (add / "rf.csv").write_text(
        "d,rf\n2020-01-31,0.001\n2020-02-28,0.001\n2020-03-31,0.001"
    )
    (add / "bench.csv").write_text(
        "d,r\n2020-01-30,0.01\n2020-02-27,0.02\n2020-03-30,0.0"
    )
    (add / "mcap.csv").write_text(
        "d,firm,cap\n"
        + "\n".join(f"{m.isoformat()},{f},{100 + f}" for m in months for f in range(10))
    )
    cfg = """
input_data:
  prediction_model_names: ["m1"]
  prediction_extraction_method: "precomputed_prediction_files"
  precomputed_prediction_files:
    date_column: "eom"
    id_column: "gvkey"
  risk_free_dataset:
    file_name: "rf.csv"
    date_column: "d"
    return_column: "rf"
    rf_frequency: "monthly"
  company_value_weights:
    file_name: "mcap.csv"
    date_column: "d"
    id_column: "firm"
    value_weight_col: "cap"
  market_benchmark:
    name: "Bench"
    file_name: "bench.csv"
    date_column: "d"
    return_column: "r"
portfolio_strategies:
- name: "ew"
  weighting_scheme: "equal"
  long_quantiles: [0.8, 1.0]
  short_quantiles: [0.0, 0.2]
- name: "vw"
  weighting_scheme: "value"
  long_quantiles: [0.8, 1.0]
  short_quantiles: [0.0, 0.2]
metrics: ["sharpe_ratio", "expected_shortfall", "cumulative_return"]
cross_sectional_analysis: true
"""
    cfg_path = proj_root / "configs" / "portfolio-config.yaml"
    cfg_path.write_text(cfg)
    PortfolioManager(load_config(cfg_path)).run(proj_root)
    results = proj_root / "portfolios" / "results"
    assert any(results.rglob("*ew*report.txt"))
    assert any(results.rglob("*vw*report.txt"))


# --- value weights use the previous month's market cap ---


def _vw_manager(setup_project_files, lag_line):
    proj_root = setup_project_files
    pl.DataFrame(
        {
            "date": [date(2020, 1, 31), date(2020, 2, 29)] * 2,
            "permno": [101, 101, 102, 102],
            "predicted_ret": [0.05, 0.05, -0.02, -0.02],
            "actual_ret": [0.04, 0.01, -0.03, 0.02],
        }
    ).write_parquet(proj_root / "models" / "predictions" / "m1_predictions.parquet")
    (
        proj_root / "portfolios" / "additional_datasets" / "company_values.csv"
    ).write_text(
        "date,permno,mktcap\n"
        "2020-01-31,101,1000\n2020-01-31,102,3000\n"
        "2020-02-29,101,1100\n2020-02-29,102,2900\n"
    )
    cfg_path = proj_root / "configs" / "portfolio-config.yaml"
    cfg_path.write_text(
        MINIMAL_YAML_CONFIG.replace(
            '    value_weight_col: "mktcap"\n',
            '    value_weight_col: "mktcap"\n' + lag_line,
        )
    )
    return PortfolioManager(load_config(cfg_path)), proj_root


def test_value_weight_from_previous_month_by_default(setup_project_files):
    mgr, proj_root = _vw_manager(setup_project_files, "")
    data = mgr._load_and_merge_data(proj_root)["m1"].sort("permno", "date")
    # Jan-31 cap weights the Feb return; January has no prior cap.
    assert data["value_weight"].to_list() == [None, 1000, None, 3000]


def test_value_weight_lag_zero_is_same_month(setup_project_files):
    mgr, proj_root = _vw_manager(setup_project_files, "    observation_lag_months: 0\n")
    data = mgr._load_and_merge_data(proj_root)["m1"].sort("permno", "date")
    assert data["value_weight"].to_list() == [1000, 1100, 3000, 2900]


def test_value_weight_lag_must_be_non_negative(setup_project_files):
    with pytest.raises(ValueError, match="observation_lag_months"):
        _vw_manager(setup_project_files, "    observation_lag_months: -1\n")
