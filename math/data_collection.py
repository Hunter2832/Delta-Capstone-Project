"""
Load downloaded asset-class data from CSV files.

This script deliberately does not scrape paid/index-provider portals. Download
the series you are authorized to use from HFR, Cliffwater, EDHECinfra, WRDS,
Bloomberg, or another approved source and place each CSV in data/raw/.

Expected default files:
  data/raw/market_neutral.csv
  data/raw/private_credit.csv
  data/raw/infrastructure.csv

Each file should contain a date column and either:
  - an index / total-return level column (recommended where available), or
  - a periodic return column.

Edit ASSET_FILES below to match your provider's exported column names.
"""
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
OUTPUT_DIR = PROJECT_DIR / "data" / "interim"

# Set value_type to "index" or "return" for each file.
ASSET_FILES = {
    "market_neutral": {
        "path": RAW_DIR / "market_neutral.csv",
        "date_col": "date",
        "value_col": "value",
        "value_type": "return",
    },
    "private_credit": {
        "path": RAW_DIR / "private_credit.csv",
        "date_col": "date",
        "value_col": "value",
        "value_type": "return",
    },
    "infrastructure": {
        "path": RAW_DIR / "infrastructure.csv",
        "date_col": "date",
        "value_col": "value",
        "value_type": "return",
    },
}


def load_one_series(asset_name: str, spec: dict) -> pd.Series:
    """Load one provider CSV and return a date-indexed numeric Series."""
    path = Path(spec["path"])
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {asset_name} file: {path}\n"
            "Download/export the series, save it at that path, and update "
            "ASSET_FILES if the filename or columns differ."
        )

    df = pd.read_csv(path)
    required = [spec["date_col"], spec["value_col"]]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(
            f"{path.name} is missing columns {missing}. "
            f"Available columns: {list(df.columns)}"
        )

    dates = pd.to_datetime(df[spec["date_col"]], errors="coerce")
    values = pd.to_numeric(
        df[spec["value_col"]].astype(str).str.replace(",", "", regex=False),
        errors="coerce",
    )
    series = pd.Series(values.to_numpy(), index=dates, name=asset_name)
    series = series[series.index.notna()].dropna().sort_index()
    series = series[~series.index.duplicated(keep="last")]

    if series.empty:
        raise ValueError(f"No usable observations found in {path}")

    value_type = spec["value_type"].lower()
    if value_type not in {"index", "return"}:
        raise ValueError(
            f"{asset_name}: value_type must be 'index' or 'return', "
            f"not {spec['value_type']!r}"
        )

    # Store metadata as a Series attribute for the processing stage.
    series.attrs["value_type"] = value_type
    return series


def collect_data() -> pd.DataFrame:
    """Load all series and save a wide interim CSV."""
    series_list = []
    value_types = {}
    for asset_name, spec in ASSET_FILES.items():
        series = load_one_series(asset_name, spec)
        value_types[asset_name] = series.attrs["value_type"]
        series_list.append(series)

    combined = pd.concat(series_list, axis=1).sort_index()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "raw_asset_series.csv"
    combined.index.name = "date"
    combined.to_csv(output_path)

    metadata_path = OUTPUT_DIR / "series_metadata.csv"
    pd.DataFrame(
        [{"asset": name, "value_type": kind} for name, kind in value_types.items()]
    ).to_csv(metadata_path, index=False)

    print(f"Saved raw series to: {output_path}")
    print(f"Saved series metadata to: {metadata_path}")
    print(f"Observation range: {combined.index.min().date()} to "
          f"{combined.index.max().date()}")
    print(f"Rows: {len(combined)}")
    return combined


if __name__ == "__main__":
    collect_data()
