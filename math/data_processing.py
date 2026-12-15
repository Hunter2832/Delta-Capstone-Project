"""Convert raw provider series to aligned monthly return scenarios."""
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
INTERIM_DIR = PROJECT_DIR / "data" / "interim"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"

# Choose "M" for month-end or "Q" for quarter-end.
# Monthly is usually preferable if all series support it; do not manufacture
# monthly observations from a quarterly private-asset index.
TARGET_FREQUENCY = "M"


def process_data(
    target_frequency: str = TARGET_FREQUENCY,
    min_observations: int = 24,
) -> pd.DataFrame:
    """Create a complete-case return matrix, without filling missing values."""
    raw_path = INTERIM_DIR / "raw_asset_series.csv"
    metadata_path = INTERIM_DIR / "series_metadata.csv"
    if not raw_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(
            "Run data_collection.py first and ensure provider CSVs are present."
        )

    raw = pd.read_csv(raw_path, parse_dates=["date"]).set_index("date").sort_index()
    metadata = pd.read_csv(metadata_path).set_index("asset")["value_type"].to_dict()

    # Resample index levels to period-end observations. For returns, compound
    # observations within each period: product(1+r)-1. This assumes provider
    # returns are decimal values (e.g. 0.02 means 2%, not 2).
    if target_frequency.upper() == "M":
        rule = "ME"
    elif target_frequency.upper() == "Q":
        rule = "QE"
    else:
        raise ValueError("target_frequency must be 'M' or 'Q'.")

    output = {}
    for asset in raw.columns:
        s = raw[asset].dropna().sort_index()
        kind = metadata.get(asset)
        if kind == "index":
            levels = s.resample(rule).last()
            returns = levels.pct_change(fill_method=None)
        elif kind == "return":
            # If observations are already at target frequency, this is
            # unchanged; if more frequent, returns are compounded.
            returns = (1.0 + s).resample(rule).prod(min_count=1) - 1.0
        else:
            raise ValueError(
                f"No value_type metadata for {asset}. Check series_metadata.csv."
            )
        output[asset] = returns

    returns_df = pd.DataFrame(output).sort_index()
    # Use common observed periods only. Do not forward-fill private-asset returns.
    returns_df = returns_df.dropna(how="any")

    if len(returns_df) < min_observations:
        raise ValueError(
            f"Only {len(returns_df)} complete {target_frequency}-period scenarios "
            f"remain; at least {min_observations} requested. Check date ranges, "
            "frequency, missing observations, and CSV mappings."
        )

    # Guard against likely percentage rather than decimal returns.
    max_abs = returns_df.abs().max()
    suspicious = max_abs[max_abs > 1.5]
    if not suspicious.empty:
        raise ValueError(
            "Some returns exceed 150% in absolute value. This may indicate "
            "provider returns are in percentage points rather than decimals. "
            f"Review these columns: {list(suspicious.index)}"
        )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / f"asset_returns_{target_frequency.lower()}.csv"
    returns_df.index.name = "date"
    returns_df.to_csv(out_path)
    print(f"Saved {len(returns_df)} aligned scenarios to {out_path}")
    print("Return summary:")
    print(returns_df.describe().round(4))
    return returns_df


if __name__ == "__main__":
    process_data()
