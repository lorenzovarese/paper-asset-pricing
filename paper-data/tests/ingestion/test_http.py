"""Tests for GoogleSheetConnector. The cache file is pre-populated: no network."""

import polars as pl

from paper_data.ingestion.http import GoogleSheetConnector  # type: ignore

URL = "https://docs.google.com/spreadsheets/d/abc123/edit#gid=0"


def _connector(tmp_path, text, **kwargs):
    cache = tmp_path / "sheet.csv"
    cache.write_text(text)
    return GoogleSheetConnector(
        url=URL, cache_path=cache, ignore_thousands_separator=True, **kwargs
    )


def test_thousands_separator_cleaning_keeps_text_and_id_columns(tmp_path):
    """'1,234' -> 1234.0; text column stays string; id column untouched."""
    text = 'date,permco,ticker,volume\n20200131,00123,AAPL,"1,234"\n20200229,00456,MSFT,"5,678.5"\n'
    df = _connector(
        tmp_path, text, date_column={"date": "%Y%m%d"}, id_column="permco"
    ).get_data()
    assert df["volume"].dtype == pl.Float64
    assert df["volume"].to_list() == [1234.0, 5678.5]
    assert df["ticker"].dtype == pl.String
    assert df["ticker"].to_list() == ["AAPL", "MSFT"]
    assert df["permco"].dtype == pl.String
    assert df["permco"].to_list() == ["00123", "00456"]
    assert df["date"].to_list() == ["20200131", "20200229"]


def test_thousands_separator_keeps_column_with_partial_text(tmp_path):
    """A column where some values are not numeric is kept as string, not nulled."""
    text = 'date,x\n20200131,"1,000"\n20200229,n/a\n'
    df = _connector(tmp_path, text, date_column={"date": "%Y%m%d"}).get_data()
    assert df["x"].dtype == pl.String
    assert df["x"].to_list() == ["1,000", "n/a"]
