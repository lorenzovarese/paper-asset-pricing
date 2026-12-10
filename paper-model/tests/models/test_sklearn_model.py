import pytest
import polars as pl
import numpy as np
from unittest.mock import patch, MagicMock

from paper_model.models.sklearn_model import SklearnModel  # type: ignore
from sklearn.linear_model import LinearRegression, ElasticNet, HuberRegressor  # type: ignore
from sklearn.ensemble import (  # type: ignore
    RandomForestRegressor,
    HistGradientBoostingRegressor,
    GradientBoostingRegressor,
)
from sklearn.pipeline import Pipeline  # type: ignore
from sklearn.cross_decomposition import PLSRegression  # type: ignore

# --- Fixtures ---


@pytest.fixture
def sample_data():
    """Provides sample training, validation, and prediction data."""
    train_df = pl.DataFrame(
        {
            "date": ["2020-01-31"] * 10,
            "permno": range(10),
            "feat1": np.random.rand(10),
            "feat2": np.random.rand(10),
            "mkt_cap": np.random.rand(10) * 1000,
            "ret": np.random.rand(10),
        }
    )
    val_df = pl.DataFrame(
        {
            "date": ["2020-02-29"] * 5,
            "permno": range(5),
            "feat1": np.random.rand(5),
            "feat2": np.random.rand(5),
            "mkt_cap": np.random.rand(5) * 1000,
            "ret": np.random.rand(5),
        }
    )
    return train_df, val_df


@pytest.fixture
def base_config():
    """Provides a base configuration dictionary."""
    return {
        "name": "test_model",
        "target_column": "ret",
        "feature_columns": ["feat1", "feat2"],
        "date_column": "date",
        "id_column": "permno",
    }


# --- Tests for SklearnModel ---


@pytest.mark.parametrize(
    "model_type, expected_class",
    [
        ("ols", LinearRegression),
        ("enet", ElasticNet),
        ("rf", RandomForestRegressor),
        ("gbrt", HistGradientBoostingRegressor),
        ("gbrt_no_hist", GradientBoostingRegressor),
        ("pcr", HuberRegressor),  # PCR with huber objective
        ("pls", PLSRegression),
    ],
)
def test_model_creation_no_tuning(model_type, expected_class, base_config, sample_data):
    """Tests that the correct sklearn model is created for non-tuning scenarios."""
    train_df, _ = sample_data
    config = base_config.copy()

    # Special handling for gbrt without hist
    use_hist = True
    if model_type == "gbrt_no_hist":
        model_type = "gbrt"
        use_hist = False

    config.update(
        {
            "type": model_type,
            "objective_function": "huber" if model_type == "pcr" else "l2",
            "alpha": 0.1,
            "l1_ratio": 0.5,
            "n_components": 2,
            "n_estimators": 10,
            "max_depth": 3,
            "learning_rate": 0.1,
            "use_hist_implementation": use_hist,
            "max_features": "sqrt",
        }
    )

    model = SklearnModel(name="test", config=config)
    model.train(train_df)

    assert model.model is not None

    if model_type in ["ols", "enet", "pls"]:
        final_estimator = model.model.named_steps["model"]
    elif model_type == "pcr":
        final_estimator = model.model.named_steps["pcr_pipeline"].named_steps[
            "regressor"
        ]
    else:
        final_estimator = model.model

    assert isinstance(final_estimator, expected_class)


@pytest.mark.parametrize(
    "model_type, tuning_params",
    [
        ("enet", {"alpha": [0.1, 1.0]}),
        ("pcr", {"n_components": [1, 2]}),
        ("pls", {"n_components": [1, 2]}),
        ("glm", {"alpha": [0.1, 0.2], "n_knots": 2}),
        ("rf", {"max_depth": [2, 3]}),
        ("gbrt", {"learning_rate": [0.05, 0.1]}),
    ],
)
@patch("paper_model.models.sklearn_model.GridSearchCV")
def test_model_tuning_scenarios(
    mock_grid_search_class, model_type, tuning_params, base_config, sample_data
):
    """Tests that GridSearchCV is used for all tuning-enabled models."""
    train_df, val_df = sample_data

    mock_instance = MagicMock()
    # best params are applied to a clone of the pipeline, so they must be valid
    mock_instance.best_params_ = {}
    mock_grid_search_class.return_value = mock_instance

    config = base_config.copy()
    config.update({"type": model_type, **tuning_params})

    config.setdefault("n_estimators", 10)
    config.setdefault("max_depth", 3)
    config.setdefault("learning_rate", 0.1)
    config.setdefault("max_features", "sqrt")

    model = SklearnModel(name=f"test_{model_type}_tuning", config=config)
    model.train(train_df, val_df)

    mock_grid_search_class.assert_called_once()
    assert mock_grid_search_class.call_args.kwargs["refit"] is False
    mock_instance.fit.assert_called_once()
    assert model.model is not None


def test_predict_logic(base_config, sample_data):
    """Tests the predict method on a trained model."""
    train_df, _ = sample_data
    config = base_config.copy()
    config["type"] = "ols"

    model = SklearnModel(name="test_ols", config=config)
    model.train(train_df)

    pred_df = pl.DataFrame(
        {
            "date": ["2020-03-31"] * 3,
            "permno": range(3),
            "feat1": [0.1, 0.2, 0.3],
            "feat2": [0.4, 0.5, 0.6],
        }
    )

    predictions = model.predict(pred_df)

    assert isinstance(predictions, pl.Series)
    assert len(predictions) == len(pred_df)
    assert not predictions.is_null().any()


def test_predict_with_missing_features_in_data(base_config, sample_data):
    """Tests that predict returns nulls for rows with missing features."""
    train_df, _ = sample_data
    config = base_config.copy()
    config["type"] = "ols"

    model = SklearnModel(name="test_ols", config=config)
    model.train(train_df)

    pred_df_with_nulls = pl.DataFrame(
        {
            "date": ["2020-03-31"] * 2,
            "permno": [1, 2],
            "feat1": [0.1, None],
            "feat2": [0.4, 0.5],
        }
    )

    predictions = model.predict(pred_df_with_nulls)

    assert len(predictions) == 2
    assert predictions[0] is not None
    assert predictions[1] is None


def test_train_handles_empty_clean_data(base_config):
    """Training without clean rows fails fast instead of silently skipping."""
    config = base_config.copy()
    config["type"] = "ols"

    train_df_with_nulls = pl.DataFrame(
        {"feat1": [1.0, None], "feat2": [None, 2.0], "ret": [0.1, 0.2]}
    )

    model = SklearnModel(name="test_empty", config=config)
    with pytest.raises(ValueError, match="No clean training rows"):
        model.train(train_df_with_nulls)

    assert model.model is None


def test_train_raises_with_single_clean_row(base_config):
    """Fewer than 2 clean rows is an error."""
    config = {**base_config, "type": "ols"}
    df = pl.DataFrame({"feat1": [1.0], "feat2": [2.0], "ret": [0.1]})
    with pytest.raises(ValueError, match="at least 2"):
        SklearnModel(name="one_row", config=config).train(df)


def test_ols_with_market_cap_weighting(base_config, sample_data):
    """Tests the OLS market cap weighting scheme."""
    train_df, _ = sample_data
    config = base_config.copy()
    config.update(
        {"type": "ols", "weighting_scheme": "mkt_cap", "market_cap_column": "mkt_cap"}
    )

    model = SklearnModel(name="test_ols_weighted", config=config)

    with patch.object(Pipeline, "fit") as mock_fit:
        model.train(train_df)
        mock_fit.assert_called_once()
        _, kwargs = mock_fit.call_args
        assert "model__sample_weight" in kwargs
        assert isinstance(kwargs["model__sample_weight"], np.ndarray)


# --- tuning with exactly one list hyperparameter, the rest scalar ---


@pytest.mark.parametrize(
    "model_type, params",
    [
        ("enet", {"alpha": [0.01, 0.1], "l1_ratio": 0.5, "max_iter": 1000}),
        ("enet", {"alpha": 0.01, "l1_ratio": [0.2, 0.8], "max_iter": 1000}),
        (
            "enet_huber",
            {"alpha": 0.01, "l1_ratio": [0.2, 0.8], "max_iter": 1000},
        ),
        ("pcr", {"n_components": [1, 2]}),
        ("pls", {"n_components": [1, 2]}),
        ("glm", {"alpha": [0.01, 0.1], "n_knots": 3}),
        ("rf", {"n_estimators": 5, "max_depth": [2, 3], "max_features": "sqrt"}),
        ("rf", {"n_estimators": 5, "max_depth": 2, "max_features": [1, 2]}),
        (
            "gbrt",
            {"n_estimators": [5, 10], "max_depth": 2, "learning_rate": 0.1},
        ),
        (
            "hist_gbrt",
            {"n_estimators": 5, "max_depth": [2, 3], "learning_rate": 0.1},
        ),
        (
            "hist_gbrt",
            {"n_estimators": 5, "max_depth": 2, "learning_rate": [0.05, 0.1]},
        ),
    ],
)
def test_tuning_with_one_list_param_rest_scalar(
    model_type, params, base_config, sample_data
):
    train_df, val_df = sample_data
    config = {**base_config, **params, "random_state": 0}
    if model_type == "enet_huber":
        config.update(type="enet", objective_function="huber")
    elif model_type == "hist_gbrt":
        config.update(type="gbrt", use_hist_implementation=True)
    elif model_type == "gbrt":
        config.update(type="gbrt", use_hist_implementation=False)
    else:
        config["type"] = model_type

    model = SklearnModel("tune_test", config)
    model.train(train_df, val_df)
    assert model.model is not None
    preds = model.predict(val_df)
    assert preds.len() == val_df.height
    assert preds.null_count() == 0


def test_enet_huber_scalar_alpha_is_used(base_config, sample_data):
    """A scalar alpha must be applied when only l1_ratio is tuned."""
    train_df, val_df = sample_data
    config = {
        **base_config,
        "type": "enet",
        "objective_function": "huber",
        "alpha": 0.3,
        "l1_ratio": [0.2, 0.8],
        "max_iter": 1000,
        "random_state": 0,
    }
    model = SklearnModel("enet_huber", config)
    model.train(train_df, val_df)
    assert model.model.named_steps["model"].alpha == 0.3


# --- no stale model survives a failed train ---


@pytest.mark.parametrize("failing", ["no_clean_rows", "missing_validation"])
def test_failed_train_does_not_keep_previous_model(base_config, sample_data, failing):
    train_df, val_df = sample_data
    config = {**base_config, "type": "enet", "alpha": [0.01, 0.1], "l1_ratio": 0.5}
    model = SklearnModel("stale", config)
    model.train(train_df, val_df)
    assert model.model is not None

    with pytest.raises(ValueError):
        if failing == "no_clean_rows":
            model.train(
                train_df.with_columns(pl.lit(None, dtype=pl.Float64).alias("ret")),
                val_df,
            )
        else:
            model.train(train_df, None)
    assert model.model is None


# --- tuned models are refit on the training rows only ---


@pytest.mark.parametrize(
    "params",
    [
        {"type": "enet", "alpha": [0.01, 0.1], "l1_ratio": 0.5, "max_iter": 1000},
        {"type": "pls", "n_components": [1, 2]},
    ],
)
def test_tuned_model_refit_on_train_rows_only(base_config, sample_data, params):
    train_df, val_df = sample_data
    # one training row with a null target is not a clean row
    train_df = train_df.with_columns(
        pl.when(pl.col("permno") == 0).then(None).otherwise(pl.col("ret")).alias("ret")
    )
    n_clean_train = train_df.drop_nulls().height
    assert n_clean_train == 9

    model = SklearnModel("refit", {**base_config, **params})
    model.train(train_df, val_df)
    assert model.model.named_steps["scaler"].n_samples_seen_ == n_clean_train
    if params["type"] == "pls":
        assert model.model.named_steps["model"].x_scores_.shape[0] == n_clean_train


# --- predictions align by position, not by a (date, id) join ---


def test_predict_aligns_rows_by_position(base_config, sample_data):
    train_df, _ = sample_data
    model = SklearnModel("align", {**base_config, "type": "ols"})
    model.train(train_df)
    data = pl.DataFrame(
        {
            "date": [
                "2020-03-31",
                "2020-02-29",
                "2020-03-31",
                "2020-02-29",
                "2020-02-29",
            ],
            "permno": [3, 1, 1, 2, 2],  # unsorted, and (2020-02-29, 2) duplicated
            "feat1": [0.3, None, 0.1, 0.2, 0.9],
            "feat2": [0.6, 0.4, None, 0.5, 0.1],
        }
    )
    preds = model.predict(data)
    assert preds.len() == data.height
    assert preds.dtype == pl.Float64
    assert preds.is_null().to_list() == [False, True, True, False, False]
    for i in (0, 3, 4):
        x = data.select(["feat1", "feat2"]).row(i)
        expected = model.model.predict(np.array([x]))[0]
        assert preds[i] == pytest.approx(expected)
