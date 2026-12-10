import pytest
import polars as pl
from paper_data.ingestion.local import CSVLoader  # type: ignore


def test_csv_loader(tmp_path):
    data = "date,id,val\n20200101,1,10\n20200201,2,20"
    file = tmp_path / "data.csv"
    file.write_text(data)
    loader = CSVLoader(path=file, date_col="date", id_col="id")
    df = loader.get_data(date_format="%Y%m%d")
    assert isinstance(df, pl.DataFrame)
    assert list(df.schema.names()) == ["date", "id", "val"]
    assert df.shape == (2, 3)


def test_missing_cols(tmp_path):
    file = tmp_path / "data.csv"
    file.write_text("x,y\n1,2")
    loader = CSVLoader(path=file, date_col="date", id_col="id")
    with pytest.raises(ValueError):
        loader.get_data()


# --- robust type inference for large / sparse files (OSAP) ---


def _sparse_csv(tmp_path, n_head=150):
    """A column empty in the first rows, and one integer-looking early but float later."""
    rows = ["date,id,sparse,intfloat"]
    for i in range(n_head):
        rows.append(f"20200131,{i},,{i}")
    rows.append(f"20200131,{n_head},1.5,0.5")
    f = tmp_path / "osap.csv"
    f.write_text("\n".join(rows) + "\n")
    return f


def test_csv_loader_scans_whole_file_by_default(tmp_path):
    f = _sparse_csv(tmp_path)
    loader = CSVLoader(path=f, date_col="date", id_col="id", infer_schema_length=None)
    df = loader.get_data(date_format="%Y%m%d")
    assert df["sparse"].dtype == pl.Float64
    assert df["intfloat"].dtype == pl.Float64
    assert df["sparse"].drop_nulls().to_list() == [1.5]
    assert df["intfloat"][-1] == 0.5


def test_csv_loader_schema_overrides_and_null_values(tmp_path):
    f = tmp_path / "x.csv"
    f.write_text("date,id,a\n20200131,1,.\n20200229,2,3\n")
    loader = CSVLoader(
        path=f,
        date_col="date",
        id_col="id",
        schema_overrides={"a": pl.Float64},
        null_values=["", "."],
    )
    df = loader.get_data(date_format="%Y%m%d")
    assert df["a"].dtype == pl.Float64
    assert df["a"].to_list() == [None, 3.0]


def test_csv_loader_parses_float_date_column(tmp_path):
    f = tmp_path / "x.csv"
    f.write_text("date,id,a\n199001.0,1,1.0\n199002.0,1,2.0\n")
    df = CSVLoader(path=f, date_col="date", id_col="id").get_data(date_format="%Y%m")
    assert df["date"].dtype == pl.Date
    assert df["date"].dt.month().to_list() == [1, 2]


def test_csv_loader_warns_about_string_columns(tmp_path, caplog):
    f = tmp_path / "x.csv"
    f.write_text("date,id,ticker,a\n20200131,1,AAPL,1.0\n")
    CSVLoader(path=f, date_col="date", id_col="id").get_data(date_format="%Y%m%d")
    assert "ticker" in caplog.text and "String" in caplog.text
