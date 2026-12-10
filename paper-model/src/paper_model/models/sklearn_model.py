import polars as pl
import numpy as np
import logging
from typing import Any, Dict, List, Optional, Tuple

from sklearn.linear_model import (  # type: ignore
    LinearRegression,
    ElasticNet,
    HuberRegressor,
    SGDRegressor,
)
from sklearn.ensemble import (  # type: ignore
    RandomForestRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.base import clone  # type: ignore
from sklearn.pipeline import Pipeline  # type: ignore
from sklearn.preprocessing import StandardScaler, SplineTransformer  # type: ignore
from sklearn.compose import ColumnTransformer  # type: ignore
from sklearn.decomposition import PCA  # type: ignore
from sklearn.cross_decomposition import PLSRegression  # type: ignore
from sklearn.model_selection import GridSearchCV, PredefinedSplit  # type: ignore

from group_lasso import GroupLasso  # type: ignore

from .base import BaseModel, predict_by_position

logger = logging.getLogger(__name__)


class SklearnModel(BaseModel[Pipeline]):
    """
    A generic wrapper for scikit-learn compatible models.
    Handles model creation, training (with optional hyperparameter tuning), and prediction.
    """

    def __init__(self, name: str, config: Dict[str, Any]):
        super().__init__(name, config)
        self.target_col = config["target_column"]
        self.feature_cols = config.get("feature_columns", [])
        self.model: Optional[Pipeline] = None

    def _create_pipeline(self, model_instance: Any) -> Pipeline:
        """Helper to create a standard pipeline with a scaler."""
        model_type = self.config["type"]

        if model_type in ["glm", "rf", "gbrt"]:
            return model_instance

        steps = [("scaler", StandardScaler())]
        if model_type == "pcr":
            steps.append(("pcr_pipeline", model_instance))
        else:
            steps.append(("model", model_instance))

        return Pipeline(steps)

    @staticmethod
    def _split_hyperparameters(
        model_config: Dict[str, Any], param_map: Dict[str, str], grid_prefix: str
    ) -> Tuple[Dict[str, List[Any]], Dict[str, Any]]:
        """
        Splits tunable hyperparameters into a grid (list values) and fixed values (scalars).

        Args:
            model_config: The model configuration.
            param_map: Config key -> parameter name on the un-wrapped base estimator.
            grid_prefix: Prefix that the wrapping pipeline adds to the parameter names.

        Returns:
            (param_grid, fixed_params): `param_grid` keys carry `grid_prefix` and are
            meant for GridSearchCV; `fixed_params` are meant for `base_model.set_params`.
        """
        param_grid: Dict[str, List[Any]] = {}
        fixed_params: Dict[str, Any] = {}
        for config_key, param_name in param_map.items():
            if config_key not in model_config:
                continue
            value = model_config[config_key]
            if isinstance(value, (list, tuple)):
                param_grid[f"{grid_prefix}{param_name}"] = list(value)
            else:
                fixed_params[param_name] = value
        return param_grid, fixed_params

    def train(
        self, train_data: pl.DataFrame, validation_data: Optional[pl.DataFrame] = None
    ) -> None:
        """
        Trains the sklearn model. If the configuration specifies multiple hyperparameters,
        it performs a grid search using the validation set.
        """
        # Never let a previous window's model survive a failed train.
        self.model = None
        logger.info(f"Training {self.config['type']} model '{self.name}'...")

        model_config = self.config
        model_type = model_config["type"]
        objective = model_config.get("objective_function", "l2")
        random_state = model_config.get("random_state")

        is_tuning_required = (
            (
                model_type == "enet"
                and (
                    isinstance(model_config.get("alpha"), list)
                    or isinstance(model_config.get("l1_ratio"), list)
                )
            )
            or (
                model_type == "pcr"
                and isinstance(model_config.get("n_components"), list)
            )
            or (
                model_type == "pls"
                and isinstance(model_config.get("n_components"), list)
            )
            or (model_type == "glm" and isinstance(model_config.get("alpha"), list))
            or (
                model_type == "rf"
                and (
                    isinstance(model_config.get("max_depth"), list)
                    or isinstance(model_config.get("max_features"), list)
                )
            )
            or (
                model_type == "gbrt"
                and (
                    isinstance(model_config.get("n_estimators"), list)
                    or isinstance(model_config.get("max_depth"), list)
                    or isinstance(model_config.get("learning_rate"), list)
                )
            )
        )

        if is_tuning_required and (
            validation_data is None or validation_data.is_empty()
        ):
            raise ValueError(
                f"Model '{self.name}' requires hyperparameter tuning, but no validation data was provided."
            )

        # --- Prepare data ---
        required_cols = [self.target_col] + self.feature_cols
        ps: Optional[PredefinedSplit] = None
        n_train_clean = 0

        initial_rows = train_data.height
        if is_tuning_required:
            if validation_data is None:
                raise ValueError(
                    "Logically unreachable: Validation data is required for tuning."
                )
            initial_rows += validation_data.height
            full_train_data = pl.concat([train_data, validation_data])
            clean_data = full_train_data.drop_nulls(subset=required_cols)
            # Clean training rows come first in `clean_data` (concat order), so
            # the first `n_train_clean` rows of X/y are the training rows.
            n_train_clean = train_data.drop_nulls(subset=required_cols).height
            train_indices = np.full(n_train_clean, -1, dtype=int)
            validation_indices = np.zeros(
                validation_data.drop_nulls(subset=required_cols).height, dtype=int
            )
            test_fold = np.concatenate([train_indices, validation_indices])
            ps = PredefinedSplit(test_fold)
        else:
            clean_data = train_data.drop_nulls(subset=required_cols)

        if clean_data.is_empty():
            self.model = None
            raise ValueError(
                f"[{self.name}] No clean training rows after dropping nulls from required columns. "
                f"Initial rows: {initial_rows}. "
                f"Check for nulls in target '{self.target_col}' or features: {self.feature_cols[:5]}..."
            )

        X = clean_data.select(self.feature_cols).to_numpy()
        y = clean_data.select(self.target_col).to_numpy().ravel()

        if len(X) < 2:
            self.model = None
            raise ValueError(
                f"[{self.name}] Need at least 2 clean training rows, got {len(X)}."
            )

        # --- Model Fitting ---
        if is_tuning_required:
            if ps is None:
                raise RuntimeError("PredefinedSplit was not created for tuning.")
            logger.info(f"Starting hyperparameter tuning for '{self.name}'...")
            base_model: Any
            # Maps config keys to parameter names on `base_model`, and the prefix
            # that `_create_pipeline` adds in front of them.
            param_map: Dict[str, str]
            grid_prefix = ""

            if model_type == "enet":
                param_map = {"alpha": "alpha", "l1_ratio": "l1_ratio"}
                grid_prefix = "model__"
                if objective == "huber":
                    base_model = SGDRegressor(
                        loss="huber",
                        penalty="elasticnet",
                        random_state=random_state,
                        max_iter=model_config.get("max_iter", 1000),
                        tol=1e-3,
                    )
                else:
                    base_model = ElasticNet(
                        random_state=random_state,
                        max_iter=model_config.get("max_iter", 1000),
                    )

            elif model_type == "pcr":
                param_map = {"n_components": "pca__n_components"}
                grid_prefix = "pcr_pipeline__"
                regressor = (
                    HuberRegressor() if objective == "huber" else LinearRegression()
                )
                base_model = Pipeline([("pca", PCA()), ("regressor", regressor)])

            elif model_type == "pls":
                param_map = {"n_components": "n_components"}
                grid_prefix = "model__"
                base_model = PLSRegression()

            elif model_type == "glm":
                param_map = {"alpha": "regressor__group_reg"}
                n_knots = model_config.get("n_knots", 3)
                degree = 2
                n_splines = n_knots + degree - 1

                spline_transformer = ColumnTransformer(
                    transformers=[
                        (
                            f"spline_{col}",
                            SplineTransformer(n_knots=n_knots, degree=degree),
                            [i],
                        )
                        for i, col in enumerate(self.feature_cols)
                    ],
                    remainder="drop",
                )

                groups = np.repeat(np.arange(len(self.feature_cols)), n_splines)

                regressor = GroupLasso(
                    groups=groups,
                    random_state=random_state,
                    supress_warning=True,
                    n_iter=2000,
                )

                base_model = Pipeline(
                    [
                        ("splines", spline_transformer),
                        ("scaler", StandardScaler()),
                        ("regressor", regressor),
                    ]
                )

            elif model_type == "rf":
                param_map = {
                    "n_estimators": "n_estimators",
                    "max_depth": "max_depth",
                    "max_features": "max_features",
                }
                base_model = RandomForestRegressor(
                    random_state=random_state,
                    n_jobs=-1,
                )

            elif model_type == "gbrt":
                if model_config.get("use_hist_implementation"):
                    param_map = {
                        "n_estimators": "max_iter",
                        "max_depth": "max_depth",
                        "learning_rate": "learning_rate",
                    }
                    loss = "squared_error"
                    if objective == "huber":
                        loss = "absolute_error"
                        logger.info(
                            "Mapping 'huber' objective to 'absolute_error' loss for HistGradientBoostingRegressor."
                        )
                    base_model = HistGradientBoostingRegressor(
                        loss=loss, random_state=random_state
                    )
                else:
                    param_map = {
                        "n_estimators": "n_estimators",
                        "max_depth": "max_depth",
                        "learning_rate": "learning_rate",
                    }
                    loss = "huber" if objective == "huber" else "squared_error"
                    base_model = GradientBoostingRegressor(
                        loss=loss, random_state=random_state
                    )

            else:
                raise ValueError(
                    f"Hyperparameter tuning is not supported for model type '{model_type}'."
                )

            param_grid, fixed_params = self._split_hyperparameters(
                model_config, param_map, grid_prefix
            )
            if fixed_params:
                base_model.set_params(**fixed_params)

            pipeline = self._create_pipeline(base_model)
            # Select hyperparameters on the validation fold, then refit on the
            # training rows only (consistent with the NN, which trains on the
            # training set and uses validation only for selection).
            grid_search = GridSearchCV(
                estimator=pipeline,
                param_grid=param_grid,
                cv=ps,
                scoring="neg_mean_squared_error",
                refit=False,
                n_jobs=-1,
            )
            grid_search.fit(X, y)
            best_params = grid_search.best_params_
            logger.info(f"Best params for '{self.name}': {best_params}")
            if n_train_clean < 2:
                raise ValueError(
                    f"[{self.name}] Need at least 2 clean training rows to refit, got {n_train_clean}."
                )
            final_model = clone(pipeline).set_params(**best_params)
            final_model.fit(X[:n_train_clean], y[:n_train_clean])
            self.model = final_model

        else:
            model_instance: Any
            fit_params = {}

            if model_type == "ols":
                weights: Optional[np.ndarray] = None
                weighting_scheme = model_config.get("weighting_scheme")
                if weighting_scheme == "inv_n_stocks":
                    date_col = self.config["date_column"]
                    n_stocks_per_month = (
                        clean_data.group_by(pl.col(date_col).dt.truncate("1mo"))
                        .len()
                        .rename({"len": "n_stocks"})
                    )
                    weighted_data = clean_data.join(
                        n_stocks_per_month, on=pl.col(date_col).dt.truncate("1mo")
                    )
                    weights = (1 / weighted_data.get_column("n_stocks")).to_numpy()
                elif weighting_scheme == "mkt_cap":
                    mkt_cap_col = model_config.get("market_cap_column")
                    if mkt_cap_col not in clean_data.columns:
                        raise ValueError(
                            f"Market cap column '{mkt_cap_col}' not found in data."
                        )
                    weights = clean_data.get_column(mkt_cap_col).to_numpy()
                if weights is not None:
                    fit_params["model__sample_weight"] = weights
                if objective == "huber":
                    huber_epsilon = 1.35
                    huber_quantile = model_config.get("huber_epsilon_quantile")
                    if huber_quantile is not None:
                        temp_ols = LinearRegression()
                        temp_pipeline = Pipeline(
                            [("scaler", StandardScaler()), ("model", temp_ols)]
                        )
                        temp_pipeline.fit(X, y, **fit_params)
                        residuals = y - temp_pipeline.predict(X)
                        huber_epsilon = np.quantile(np.abs(residuals), huber_quantile)
                        logger.info(
                            f"Calculated Huber epsilon (ξ) = {huber_epsilon:.4f}"
                        )
                    model_instance = SGDRegressor(
                        loss="huber",
                        penalty=None,
                        epsilon=huber_epsilon,
                        random_state=random_state,
                    )
                else:
                    model_instance = LinearRegression()

            elif model_type == "enet":
                if objective == "huber":
                    model_instance = SGDRegressor(
                        loss="huber",
                        penalty="elasticnet",
                        alpha=model_config["alpha"],
                        l1_ratio=model_config["l1_ratio"],
                        random_state=random_state,
                        max_iter=model_config.get("max_iter", 1000),
                    )
                else:
                    model_instance = ElasticNet(
                        alpha=model_config["alpha"],
                        l1_ratio=model_config["l1_ratio"],
                        random_state=random_state,
                        max_iter=model_config.get("max_iter", 1000),
                    )

            elif model_type == "pcr":
                regressor = (
                    HuberRegressor() if objective == "huber" else LinearRegression()
                )
                model_instance = Pipeline(
                    [
                        ("pca", PCA(n_components=model_config["n_components"])),
                        ("regressor", regressor),
                    ]
                )

            elif model_type == "pls":
                model_instance = PLSRegression(
                    n_components=model_config["n_components"]
                )

            elif model_type == "glm":
                n_knots = model_config.get("n_knots", 3)
                alpha = model_config["alpha"]
                degree = 2
                n_splines = n_knots + degree - 1

                spline_transformer = ColumnTransformer(
                    transformers=[
                        (
                            f"spline_{col}",
                            SplineTransformer(n_knots=n_knots, degree=degree),
                            [i],
                        )
                        for i, col in enumerate(self.feature_cols)
                    ],
                    remainder="drop",
                )

                groups = np.repeat(np.arange(len(self.feature_cols)), n_splines)

                regressor = GroupLasso(
                    group_reg=alpha,
                    groups=groups,
                    random_state=random_state,
                    supress_warning=True,
                    n_iter=2000,
                )

                model_instance = Pipeline(
                    [
                        ("splines", spline_transformer),
                        ("scaler", StandardScaler()),
                        ("regressor", regressor),
                    ]
                )
            elif model_type == "rf":
                model_instance = RandomForestRegressor(
                    n_estimators=model_config["n_estimators"],
                    max_depth=model_config["max_depth"],
                    max_features=model_config["max_features"],
                    random_state=random_state,
                    n_jobs=-1,
                )

            elif model_type == "gbrt":
                loss = "huber" if objective == "huber" else "squared_error"
                if model_config.get("use_hist_implementation"):
                    if loss == "huber":
                        loss = "absolute_error"
                        logger.info(
                            "Mapping 'huber' objective to 'absolute_error' loss for HistGradientBoostingRegressor."
                        )
                    model_instance = HistGradientBoostingRegressor(
                        loss=loss,
                        max_iter=model_config["n_estimators"],
                        max_depth=model_config["max_depth"],
                        learning_rate=model_config["learning_rate"],
                        random_state=random_state,
                    )
                else:
                    model_instance = GradientBoostingRegressor(
                        loss=loss,
                        n_estimators=model_config["n_estimators"],
                        max_depth=model_config["max_depth"],
                        learning_rate=model_config["learning_rate"],
                        random_state=random_state,
                    )

            else:
                raise ValueError(
                    f"Unsupported model type for SklearnModel: {model_type}"
                )

            self.model = self._create_pipeline(model_instance)
            self.model.fit(X, y, **fit_params)

        logger.info(f"Model '{self.name}' training complete.")

    def predict(self, data: pl.DataFrame) -> pl.Series:
        """Generates predictions using the trained model."""
        if self.model is None:
            logger.warning(
                f"Model '{self.name}' is not trained. Cannot generate predictions."
            )
            return pl.Series(
                name=f"{self.target_col}_predicted",
                values=[None] * len(data),
                dtype=pl.Float64,
            )

        missing_cols = [col for col in self.feature_cols if col not in data.columns]
        if missing_cols:
            raise ValueError(
                f"Missing required feature columns for prediction: {missing_cols}"
            )

        return predict_by_position(
            data,
            self.feature_cols,
            f"{self.target_col}_predicted",
            lambda rows: self.model.predict(rows.select(self.feature_cols).to_numpy()),
        )

    def evaluate(self, y_true: pl.Series, y_pred: pl.Series) -> Dict[str, Any]:
        raise NotImplementedError("Evaluation logic is handled by the ModelManager.")
