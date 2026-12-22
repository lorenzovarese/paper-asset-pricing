import re
import numpy as np
import polars as pl
import logging
from pathlib import Path
from typing import Dict, Any, List, Tuple, Union
import joblib  # type: ignore
from datetime import datetime

from paper_model.config_parser import ModelsConfig, FeatureSelectionConfig
from paper_model.models.base import BaseModel
from paper_model.models.sklearn_model import SklearnModel
from paper_model.models.torch_model import TorchModel
from paper_model.evaluation.reporter import EvaluationReporter
from paper_model.evaluation.metrics import (
    mean_squared_error,
    r2_out_of_sample,
    r2_adj_out_of_sample,
    r2_oos_from_sums,
)

logger = logging.getLogger(__name__)


class ModelManager:
    MODEL_REGISTRY: Dict[str, type[BaseModel]] = {
        "ols": SklearnModel,
        "enet": SklearnModel,
        "pcr": SklearnModel,
        "pls": SklearnModel,
        "glm": SklearnModel,
        "rf": SklearnModel,
        "gbrt": SklearnModel,
        "nn": TorchModel,
    }

    METRIC_FUNCTIONS: Dict[str, Any] = {
        "mse": mean_squared_error,
        "r2_oos": r2_out_of_sample,
        "r2_adj_oos": r2_adj_out_of_sample,
    }

    def __init__(self, config: ModelsConfig):
        self.config = config
        self.models: Dict[str, BaseModel] = {}
        self.all_evaluation_results: Dict[str, List[Dict[str, Any]]] = {}
        self.all_prediction_results: Dict[str, List[pl.DataFrame]] = {}
        # Per model: sums over ALL test observations for the pooled R²_oos.
        self.pooled_sums: Dict[str, Dict[str, float]] = {}
        self._project_root: Path | None = None
        self._all_data_columns: List[str] = []

    def _get_data_for_window(
        self, start_date: datetime, end_date: datetime
    ) -> pl.DataFrame:
        """
        Lazily loads only the necessary yearly Parquet files for a given date window.
        """
        if self._project_root is None:
            raise ValueError("Project root must be set before loading data.")

        input_conf = self.config.input_data
        processed_dir = self._project_root / "data" / "processed"

        if input_conf.splitted != "year":
            # For non-split data, load it once and cache it.
            if not hasattr(self, "_cached_full_data"):
                file_path = processed_dir / f"{input_conf.dataset_name}.parquet"
                if not file_path.is_file():
                    raise FileNotFoundError(f"Data file {file_path} not found.")
                df = pl.read_parquet(file_path)
                float64_cols = [col.name for col in df if col.dtype == pl.Float64]
                if float64_cols:
                    df = df.with_columns(
                        [pl.col(c).cast(pl.Float32) for c in float64_cols]
                    )
                if df[input_conf.date_column].dtype != pl.Date:
                    df = df.with_columns(pl.col(input_conf.date_column).cast(pl.Date))
                self._cached_full_data = df.sort(
                    input_conf.date_column, input_conf.id_column
                )
            return self._cached_full_data

        # --- Logic for year-splitted data ---
        start_year = start_date.year
        end_year = end_date.year
        files_to_load = []
        for year in range(start_year, end_year + 1):
            file_path = processed_dir / f"{input_conf.dataset_name}_{year}.parquet"
            if file_path.is_file():
                files_to_load.append(file_path)

        if not files_to_load:
            logger.warning(
                f"No data files found for window {start_date.strftime('%Y-%m')} to {end_date.strftime('%Y-%m')}."
            )
            # Return an empty dataframe with the correct schema
            # Assuming schema is already populated
            date_col = self.config.input_data.date_column
            id_col = self.config.input_data.id_column
            schema = {
                col: (
                    pl.Date
                    if col == date_col
                    else pl.Int64
                    if col == id_col
                    else pl.Float32
                )
                for col in self._all_data_columns
            }
            return pl.DataFrame(schema=schema)

        logger.info(f"Loading data for years {start_year}-{end_year}...")
        df = pl.concat([pl.read_parquet(f) for f in files_to_load], rechunk=True)

        # Cast all 64-bit float columns to 32-bit floats to reduce memory usage.
        # This is safe as monthly financial data rarely requires double precision.
        float64_cols = [col.name for col in df if col.dtype == pl.Float64]
        if float64_cols:
            df = df.with_columns([pl.col(c).cast(pl.Float32) for c in float64_cols])
            logger.info(
                f"Casted {len(float64_cols)} columns to Float32 to save memory."
            )

        if df[input_conf.date_column].dtype != pl.Date:
            df = df.with_columns(pl.col(input_conf.date_column).cast(pl.Date))

        return df.sort(input_conf.date_column, input_conf.id_column)

    def _get_all_data_columns_and_months(self) -> Tuple[List[str], List[datetime]]:
        """
        Scans all data files to get the full column schema and the universe of unique months
        without loading all data into memory.
        """
        if self._project_root is None:
            raise ValueError("Project root must be set.")

        input_conf = self.config.input_data
        processed_dir = self._project_root / "data" / "processed"
        all_months = set()

        if input_conf.splitted == "year":
            candidates = sorted(
                processed_dir.glob(f"{input_conf.dataset_name}_*.parquet")
            )
            if not candidates:
                raise FileNotFoundError(
                    f"No data files found for dataset '{input_conf.dataset_name}' in {processed_dir}"
                )
            year_file = re.compile(
                rf"^{re.escape(input_conf.dataset_name)}_\d{{4}}\.parquet$"
            )
            files = [f for f in candidates if year_file.match(f.name)]
            if not files:
                raise FileNotFoundError(
                    f"Found files for dataset '{input_conf.dataset_name}' in {processed_dir}, "
                    f"but none named '{input_conf.dataset_name}_<YYYY>.parquet': "
                    f"{[f.name for f in candidates]}"
                )
            # Get schema from the first file
            schema = pl.read_parquet_schema(files[0])
            all_columns = list(schema.keys())

            # Scan all files for unique months
            for f in files:
                months_in_file = (
                    pl.scan_parquet(f)
                    .select(pl.col(input_conf.date_column).dt.truncate("1mo"))
                    .unique()
                    .collect()
                    .get_column(input_conf.date_column)
                    .to_list()
                )
                all_months.update(months_in_file)
        else:
            file_path = processed_dir / f"{input_conf.dataset_name}.parquet"
            if not file_path.is_file():
                raise FileNotFoundError(f"Data file {file_path} not found.")

            scan = pl.scan_parquet(file_path)
            all_columns = scan.collect_schema().names()
            all_months.update(
                scan.select(pl.col(input_conf.date_column).dt.truncate("1mo"))
                .unique()
                .collect()
                .get_column(input_conf.date_column)
                .to_list()
            )

        return all_columns, sorted(list(all_months))

    def _resolve_feature_columns(
        self,
        features_config: Union[List[str], FeatureSelectionConfig],
        all_df_columns: List[str],
    ) -> List[str]:
        """
        Resolves the feature configuration into a final list of feature column names.
        """
        if isinstance(features_config, list):
            missing = [col for col in features_config if col not in all_df_columns]
            if missing:
                raise ValueError(
                    f"Specified feature columns not found in data: {missing}"
                )
            return features_config

        elif isinstance(features_config, FeatureSelectionConfig):
            if features_config.method == "all_except":
                exclude_cols = set(features_config.columns)
                resolved_features = [
                    col for col in all_df_columns if col not in exclude_cols
                ]
                if not resolved_features:
                    raise ValueError(
                        "Feature selection by exclusion resulted in an empty feature list."
                    )
                return resolved_features
            else:
                raise NotImplementedError(
                    f"Feature selection method '{features_config.method}' is not implemented."
                )

        else:
            raise TypeError(
                f"Invalid type for 'features' configuration: {type(features_config)}"
            )

    def _initialize_models(self) -> None:
        """
        Initializes models and resolves their feature columns.
        """
        for model_config in self.config.models:
            model_name = model_config.name
            model_type = model_config.type

            if model_type not in self.MODEL_REGISTRY:
                raise ValueError(f"Unknown model type: '{model_type}'")

            model_class = self.MODEL_REGISTRY[model_type]
            resolved_features = self._resolve_feature_columns(
                model_config.features, self._all_data_columns
            )
            final_model_config_dict = model_config.model_dump()
            final_model_config_dict["feature_columns"] = resolved_features
            final_model_config_dict["date_column"] = self.config.input_data.date_column
            final_model_config_dict["id_column"] = self.config.input_data.id_column

            self.models[model_name] = model_class(model_name, final_model_config_dict)
            self.all_evaluation_results[model_name] = []
            self.all_prediction_results[model_name] = []
            self.pooled_sums[model_name] = {"ss_res": 0.0, "ss_tot": 0.0, "n": 0}
            logger.info(
                f"Initialized model: '{model_name}' with {len(resolved_features)} features."
            )

    def _run_rolling_window_evaluation(self, unique_months: List[datetime]) -> None:
        eval_config = self.config.evaluation
        date_col = self.config.input_data.date_column
        id_col = self.config.input_data.id_column

        total_window_months = (
            eval_config.train_month
            + eval_config.validation_month
            + eval_config.testing_month
        )
        if len(unique_months) < total_window_months:
            raise ValueError(
                f"Not enough data for the rolling window configuration. "
                f"Need {total_window_months} months, but have {len(unique_months)}."
            )

        if eval_config.step_month > eval_config.testing_month:
            logger.warning(
                f"'step_month' ({eval_config.step_month}) > 'testing_month' "
                f"({eval_config.testing_month}): "
                f"{eval_config.step_month - eval_config.testing_month} month(s) between "
                "consecutive test windows are never tested."
            )

        logger.info(
            f"Starting rolling window evaluation with {len(unique_months)} total months."
        )

        window_start_idx = 0
        while True:
            train_end_idx = window_start_idx + eval_config.train_month
            validation_end_idx = train_end_idx + eval_config.validation_month
            test_end_idx = validation_end_idx + eval_config.testing_month

            if test_end_idx > len(unique_months):
                logger.info("Reached the end of the dataset. Stopping evaluation.")
                break

            # Define the full date range for the current window
            window_start_date = unique_months[window_start_idx]
            window_end_date = unique_months[test_end_idx - 1]

            # Load data just for this window
            window_data = self._get_data_for_window(window_start_date, window_end_date)
            if window_data.is_empty():
                raise ValueError(
                    f"Window {window_start_date.strftime('%Y-%m')} to "
                    f"{window_end_date.strftime('%Y-%m')} has no data."
                )
            dup_mask = window_data.select([date_col, id_col]).is_duplicated()
            if dup_mask.any():
                examples = (
                    window_data.filter(dup_mask)
                    .select([date_col, id_col])
                    .unique()
                    .head(5)
                    .to_dicts()
                )
                raise ValueError(
                    f"Duplicate ({date_col}, {id_col}) keys in window "
                    f"{window_start_date.strftime('%Y-%m')} to "
                    f"{window_end_date.strftime('%Y-%m')}: {int(dup_mask.sum())} rows. "
                    f"Examples: {examples}"
                )

            # Define specific dates for train/val/test sets
            train_start_date = unique_months[window_start_idx]
            train_end_date = unique_months[train_end_idx - 1]
            validation_start_date = unique_months[train_end_idx]
            validation_end_date = unique_months[validation_end_idx - 1]
            test_start_date = unique_months[validation_end_idx]
            test_end_date = unique_months[test_end_idx - 1]

            logger.info(
                f"Processing window: Train from {train_start_date.strftime('%Y-%m')} to "
                f"{train_end_date.strftime('%Y-%m')}"
            )
            if eval_config.validation_month > 0:
                logger.info(
                    f"  Validation from {validation_start_date.strftime('%Y-%m')} to "
                    f"{validation_end_date.strftime('%Y-%m')}"
                )
            logger.info(
                f"  Test from {test_start_date.strftime('%Y-%m')} to "
                f"{test_end_date.strftime('%Y-%m')}"
            )

            # Filter on a month key: window bounds are month starts while raw
            # dates are usually month ends, so filtering raw dates would drop
            # the last month of each range.
            month_key = window_data.get_column(date_col).dt.truncate("1mo")
            train_data = window_data.filter(
                month_key.is_between(train_start_date, train_end_date)
            )

            validation_data = None
            if eval_config.validation_month > 0:
                validation_data = window_data.filter(
                    month_key.is_between(validation_start_date, validation_end_date)
                )

            window_desc = (
                f"train {train_start_date.strftime('%Y-%m')}..{train_end_date.strftime('%Y-%m')}, "
                f"test {test_start_date.strftime('%Y-%m')}..{test_end_date.strftime('%Y-%m')}"
            )
            for model_name, model_instance in self.models.items():
                try:
                    if train_data.is_empty():
                        raise ValueError("training data is empty.")

                    model_instance.train(train_data, validation_data)

                    for test_month_idx in range(validation_end_idx, test_end_idx):
                        current_month = unique_months[test_month_idx]
                        monthly_test_data = window_data.filter(
                            month_key == current_month
                        )
                        if monthly_test_data.is_empty():
                            continue

                        target_col = model_instance.config["target_column"]
                        y_true_month = monthly_test_data.get_column(target_col)
                        y_pred_month = model_instance.predict(monthly_test_data)

                        aligned_df = pl.DataFrame(
                            {"y_true": y_true_month, "y_pred": y_pred_month}
                        ).drop_nulls()
                        if aligned_df.is_empty():
                            logger.warning(
                                f"Model '{model_name}' produced no non-null predictions "
                                f"for {current_month.strftime('%Y-%m')}."
                            )
                            continue

                        y_true_np = aligned_df["y_true"].to_numpy().astype(np.float64)
                        y_pred_np = aligned_df["y_pred"].to_numpy().astype(np.float64)
                        sums = self.pooled_sums[model_name]
                        sums["ss_res"] += float(np.sum((y_true_np - y_pred_np) ** 2))
                        sums["ss_tot"] += float(np.sum(y_true_np**2))
                        sums["n"] += int(y_true_np.size)
                        n_predictors = len(model_instance.config["feature_columns"])

                        monthly_metrics = {
                            "evaluation_date": current_month.strftime("%Y-%m-%d")
                        }
                        for metric_name in eval_config.metrics:
                            metric_func = self.METRIC_FUNCTIONS.get(metric_name)
                            if metric_func:
                                if metric_name == "r2_adj_oos":
                                    monthly_metrics[metric_name] = metric_func(
                                        y_true_np, y_pred_np, n_predictors
                                    )
                                else:
                                    monthly_metrics[metric_name] = metric_func(
                                        y_true_np, y_pred_np
                                    )
                        self.all_evaluation_results[model_name].append(monthly_metrics)

                        if model_instance.config.get("save_prediction_results"):
                            preds_to_save = monthly_test_data.select(
                                [date_col, id_col]
                            ).with_columns(
                                predicted_ret=y_pred_month, actual_ret=y_true_month
                            )
                            self.all_prediction_results[model_name].append(
                                preds_to_save
                            )

                    if model_instance.config.get("save_model_checkpoints"):
                        self._save_checkpoint(model_instance, train_end_date)

                except Exception as e:
                    raise RuntimeError(
                        f"Model '{model_name}' failed in window {window_desc}: {e}"
                    ) from e

            window_start_idx += eval_config.step_month

    def _check_predictions_were_produced(self) -> None:
        """Fail if a model that should save predictions produced none (fail fast)."""
        for name, model_instance in self.models.items():
            if not model_instance.config.get("save_prediction_results"):
                continue
            preds = self.all_prediction_results.get(name, [])
            n_valid = sum(
                df.get_column("predicted_ret").drop_nulls().len() for df in preds
            )
            if n_valid == 0:
                raise RuntimeError(
                    f"Model '{name}' has 'save_prediction_results: true' but produced no predictions."
                )

    def _save_checkpoint(self, model_instance: BaseModel, date: Any) -> None:
        if self._project_root is None:
            return
        checkpoint_dir = self._project_root / "models" / "saved"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        filename = (
            checkpoint_dir
            / f"{model_instance.name}_checkpoint_{date.strftime('%Y%m%d')}.joblib"
        )
        joblib.dump(model_instance.model, filename)
        logger.info(f"Saved checkpoint for '{model_instance.name}' to {filename}")

    def _export_results(self) -> None:
        if self._project_root is None:
            return

        eval_dir = self._project_root / "models" / "evaluations"
        pred_dir = self._project_root / "models" / "predictions"
        eval_dir.mkdir(parents=True, exist_ok=True)
        pred_dir.mkdir(parents=True, exist_ok=True)

        reporter = EvaluationReporter(eval_dir)

        for name, results in self.all_evaluation_results.items():
            if results:
                reporter.save_metrics_to_parquet(name, results)
                df = pl.DataFrame(results)
                sums = self.pooled_sums.get(
                    name, {"ss_res": 0.0, "ss_tot": 0.0, "n": 0}
                )
                # Pooled over all test observations (GKX-style); the monthly
                # statistics below are averages of per-month values.
                agg_metrics: Dict[str, Any] = {
                    "pooled_r2_oos": r2_oos_from_sums(sums["ss_res"], sums["ss_tot"]),
                    "n_test_obs": int(sums["n"]),
                    "n_test_months": df.height,
                }
                for metric in self.config.evaluation.metrics:
                    if metric in df.schema.names():
                        agg_metrics[f"avg_monthly_{metric}"] = df.get_column(
                            metric
                        ).mean()
                        agg_metrics[f"std_monthly_{metric}"] = df.get_column(
                            metric
                        ).std()
                reporter.generate_text_report(name, agg_metrics)
                summary_path = eval_dir / f"{name}_summary.parquet"
                pl.DataFrame([{"model": name, **agg_metrics}]).write_parquet(
                    summary_path
                )
                logger.info(f"Saved summary metrics for '{name}' to {summary_path}")

        for name, preds_list in self.all_prediction_results.items():
            if preds_list:
                final_preds_df = pl.concat(preds_list)
                if not final_preds_df.is_empty():
                    pred_file_path = pred_dir / f"{name}_predictions.parquet"
                    final_preds_df.write_parquet(pred_file_path)
                    logger.info(
                        f"Saved final predictions for '{name}' to {pred_file_path}"
                    )

    def run(self, project_root: Union[str, Path]) -> Dict[str, pl.DataFrame]:
        """
        Executes the full model training and evaluation pipeline.
        """
        self._project_root = Path(project_root).expanduser()
        logger.info(f"Running model pipeline for project: {self._project_root}")

        logger.info("--- Scanning Data Files for Schema and Date Range ---")
        self._all_data_columns, unique_months = self._get_all_data_columns_and_months()
        logger.info(
            f"Data scan complete. Found {len(self._all_data_columns)} columns and {len(unique_months)} unique months."
        )

        logger.info("--- Initializing Models ---")
        self._initialize_models()

        logger.info("--- Running Rolling Window Evaluation ---")
        self._run_rolling_window_evaluation(unique_months)

        self._check_predictions_were_produced()

        logger.info("--- Exporting Results ---")
        self._export_results()

        logger.info("Model pipeline completed successfully.")

        # This method now returns an empty dictionary as results are written directly to disk.
        # We could optionally load them back from disk if needed, but for now this is cleaner.
        return {}
