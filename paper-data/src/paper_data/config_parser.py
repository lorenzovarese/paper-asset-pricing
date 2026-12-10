from pathlib import Path
import yaml
from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)
from typing import Annotated, Any, List, Literal, Optional, Union, Dict

import polars as pl
from enum import Enum


class StrictModel(BaseModel):
    """Base for all config models: unknown keys are an error, not silently dropped."""

    model_config = ConfigDict(extra="forbid")


def _is_polars_dtype_name(name: str) -> bool:
    dtype = getattr(pl, name, None)
    return isinstance(dtype, type) and issubclass(dtype, pl.DataType)


# --- Enums for controlled vocabularies ---
class IngestionFormat(str, Enum):
    CSV = "csv"
    GOOGLE_SHEET = "google_sheet"
    WRDS = "wrds"


class MergeStrategy(str, Enum):
    LEFT = "left"
    INNER = "inner"
    OUTER = "outer"
    FULL = "full"


class LagMethod(str, Enum):
    ALL_EXCEPT = "all_except"


class PartitionStrategy(str, Enum):
    YEAR = "year"
    NONE = "none"


# --- Ingestion Configuration Models ---
class BaseIngestionConfig(StrictModel):
    name: str
    format: IngestionFormat
    date_column: Dict[str, str] = Field(
        ..., description="A single-entry dict mapping date column name to its format."
    )
    id_column: Optional[str] = Field(
        None,
        validation_alias=AliasChoices("id_column", "firm_id_column"),
        description=(
            "The firm/entity identifier column (alias: 'firm_id_column'). "
            "Leave unset for time-series data."
        ),
    )
    to_lowercase_cols: bool = False
    ignore_thousands_separator: bool = Field(
        False,
        description="If True, removes commas from numeric strings before parsing.",
    )

    @model_validator(mode="before")
    @classmethod
    def _reject_both_id_aliases(cls, data):
        if isinstance(data, dict) and "id_column" in data and "firm_id_column" in data:
            raise ValueError(
                "Specify only one of 'id_column' and 'firm_id_column' (they are aliases)."
            )
        return data

    @field_validator("date_column")
    def _validate_date_column(cls, v: Dict[str, str]) -> Dict[str, str]:
        if len(v) != 1:
            raise ValueError("'date_column' must contain exactly one key-value pair.")
        return v

    @property
    def date_col_name(self) -> str:
        return list(self.date_column.keys())[0]

    @property
    def date_col_format(self) -> str:
        return list(self.date_column.values())[0]


class CSVConfig(BaseIngestionConfig):
    format: Literal[IngestionFormat.CSV]
    path: str
    infer_schema_length: Optional[int] = Field(
        None,
        ge=0,
        description=(
            "Rows used to infer column types. None (default) scans the whole file, "
            "which is needed for large sparse files such as OSAP."
        ),
    )
    schema_overrides: Dict[str, str] = Field(
        default_factory=dict,
        description="Column -> polars dtype name (e.g. 'Float64', 'Int64', 'String').",
    )
    null_values: List[str] = Field(
        default_factory=lambda: ["", "NA", "NaN", "nan", "."],
        description="Strings read as null.",
    )

    @field_validator("schema_overrides")
    @classmethod
    def _validate_schema_overrides(cls, v: Dict[str, str]) -> Dict[str, str]:
        for col, name in v.items():
            if not _is_polars_dtype_name(name):
                raise ValueError(
                    f"Unknown polars dtype '{name}' for column '{col}' in 'schema_overrides'. "
                    "Use a name such as 'Float64', 'Float32', 'Int64' or 'String'."
                )
        return v

    def polars_schema_overrides(self) -> Dict[str, Any]:
        """Returns `schema_overrides` with dtype names resolved to polars dtypes."""
        return {col: getattr(pl, name) for col, name in self.schema_overrides.items()}


class GoogleSheetConfig(BaseIngestionConfig):
    format: Literal[IngestionFormat.GOOGLE_SHEET]
    url: str


class WRDSConfig(BaseIngestionConfig):
    format: Literal[IngestionFormat.WRDS]
    query: str


AnyIngestionConfig = Union[CSVConfig, GoogleSheetConfig, WRDSConfig]


# --- Wrangling Pipeline Operation Models ---
class BaseOperation(StrictModel):
    operation: str
    output_name: str


class ImputationConfig(BaseOperation):
    operation: Literal["monthly_imputation"]
    dataset: str
    numeric_columns: List[str] = Field(default_factory=list)
    categorical_columns: List[str] = Field(default_factory=list)
    fallback_to_zero: bool = False


class ScaleRangeConfig(StrictModel):
    min: float
    max: float


class ScaleConfig(BaseOperation):
    operation: Literal["scale_to_range"]
    dataset: str
    cols_to_scale: List[str]
    range: ScaleRangeConfig


class MergeConfig(BaseOperation):
    operation: Literal["merge"]
    left_dataset: str
    right_dataset: str
    on: List[str]
    how: MergeStrategy


class LagColumnsConfig(StrictModel):
    method: LagMethod
    columns: List[str]


class LagConfig(BaseOperation):
    operation: Literal["lag"]
    dataset: str
    periods: int
    columns_to_lag: LagColumnsConfig
    drop_original_cols_after_lag: bool = False
    restore_names: bool = False
    drop_generated_nans: bool = False

    @model_validator(mode="after")
    def _validate_restore_names(self) -> "LagConfig":
        if self.restore_names and not self.drop_original_cols_after_lag:
            raise ValueError(
                "If 'restore_names' is true, 'drop_original_cols_after_lag' must also be true."
            )
        return self


class DummyConfig(BaseOperation):
    operation: Literal["dummy_generation"]
    dataset: str
    column_to_dummy: str
    drop_original_col: bool = False


class RunScriptConfig(BaseOperation):
    """Configuration for running a custom Python script."""

    operation: Literal["run_script"]
    dataset: str
    script: str = Field(
        ...,
        description="Filename of the Python script, located inside the project's 'data/scripts/' directory.",
    )
    function_name: str = Field(
        "transform",
        description="The name of the function within the script to execute.",
    )


class InteractionConfig(BaseOperation):
    operation: Literal["create_macro_interactions"]
    dataset: str
    macro_columns: List[str]
    firm_columns: List[str]
    drop_macro_columns: bool = False
    use_lazy_engine: bool = False


AnyWranglingOperation = Union[
    ImputationConfig,
    ScaleConfig,
    MergeConfig,
    LagConfig,
    DummyConfig,
    RunScriptConfig,
    InteractionConfig,
]


# --- Export Configuration Models ---
class ExportConfig(StrictModel):
    dataset_name: str
    output_filename_base: str
    format: Literal["parquet"]
    partition_by: Optional[PartitionStrategy] = PartitionStrategy.NONE


# --- Top-Level Configuration Schema ---
class WRDSCredentials(StrictModel):
    user: Optional[str] = None
    password: Optional[str] = None


class DataConfig(StrictModel):
    ingestion: List[AnyIngestionConfig]
    wrangling_pipeline: List[
        Annotated[AnyWranglingOperation, Field(discriminator="operation")]
    ] = Field(default_factory=list)
    export: List[ExportConfig]
    wrds_credentials: Optional[WRDSCredentials] = None

    @model_validator(mode="after")
    def _validate_dataset_flow(self) -> "DataConfig":
        """Ensures that all datasets used in wrangling/export are defined."""
        known_datasets = {d.name for d in self.ingestion}

        for op in self.wrangling_pipeline:
            if isinstance(op, MergeConfig):
                if op.left_dataset not in known_datasets:
                    raise ValueError(
                        f"In merge operation, left_dataset '{op.left_dataset}' is not defined. "
                        f"Available datasets: {sorted(list(known_datasets))}"
                    )
                if op.right_dataset not in known_datasets:
                    raise ValueError(
                        f"In merge operation, right_dataset '{op.right_dataset}' is not defined. "
                        f"Available datasets: {sorted(list(known_datasets))}"
                    )
            else:
                if op.dataset not in known_datasets:
                    raise ValueError(
                        f"In operation '{op.operation}', input dataset '{op.dataset}' is not defined. "
                        f"Available datasets: {sorted(list(known_datasets))}"
                    )

            known_datasets.add(op.output_name)

        for exp in self.export:
            if exp.dataset_name not in known_datasets:
                raise ValueError(
                    f"In export config, dataset '{exp.dataset_name}' is not defined. "
                    f"Available datasets: {sorted(list(known_datasets))}"
                )
        return self


def load_config(config_path: Union[str, Path]) -> DataConfig:
    """
    Loads and validates the data configuration YAML file using Pydantic models.
    """
    config_path = Path(config_path).expanduser()
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_path) as file:
        try:
            raw_config = yaml.safe_load(file)
        except yaml.YAMLError as exc:
            raise yaml.YAMLError(
                f"Error parsing YAML file {config_path}: {exc}"
            ) from exc

    if not isinstance(raw_config, dict):
        raise ValueError(f"Configuration file '{config_path}' is empty or invalid.")

    try:
        return DataConfig.model_validate(raw_config)
    except ValidationError as e:
        raise ValueError(
            f"Configuration schema validation failed for {config_path}:\n{e}"
        ) from e
