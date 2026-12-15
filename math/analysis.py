"""Compare Mean-CVaR and Markowitz allocations; run liquidity sensitivity."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from assumptions import ModelAssumptions
from optimization import solve_portfolio

PROJECT_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
OUTPUT_DIR = PROJECT_DIR / "outputs"


def load_returns():
    monthly = PROCESSED_DIR / "asset_returns_m.csv"
    quarterly = PROCESSED_DIR / "asset_returns_q.csv"
    path = monthly if monthly.exists() else quarterly
    if not path.exists():
        raise FileNotFoundError(
            "No processed return matrix found. Run data_collection.py and "
            "data_processing.py first."
        )
    returns = pd.read_csv(path, parse_dates=["date"]).set_index("date")
    periods_per_year = 12 if path.name.endswith("_m.csv") else 4
    return returns, periods_per_year


def compare_baseline(returns: pd.DataFrame, assumptions: ModelAssumptions):
    """Solve each baseline model and save a compact comparison table."""
    results = [
        solve_portfolio(returns, assumptions, method="cvar"),
        solve_portfolio(returns, assumptions, method="markowitz"),
    ]
    rows = []
    for result in results:
        row = {
            "method": result["method"],
            "expected_annual_return_compounded":
                result["expected_annual_return_compounded"],
            "historical_annualized_volatility":
                result["historical_annualized_volatility"],
            "period_var_loss": result["empirical_period_var_loss"],
            "period_cvar_loss": result["empirical_period_cvar_loss"],
        }
        row.update({f"weight_{a}": float(w)
                    for a, w in result["weights"].items()})
        rows.append(row)

    table = pd.DataFrame(rows)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUTPUT_DIR / "baseline_comparison.csv", index=False)
    print("\nBaseline comparison")
    print(table.round(4).to_string(index=False))
    return table


def liquidity_sensitivity(
    returns: pd.DataFrame,
    assumptions: ModelAssumptions,
    caps=(0.30, 0.40, 0.50, 0.60, 0.70, 0.80),
):
    """
    Re-optimize Mean-CVaR for different caps on combined private credit +
    infrastructure allocation. Caps that make the problem infeasible are
    recorded as failed rows rather than silently skipped.
    """
    rows = []
    for cap in caps:
        try:
            result = solve_portfolio(
                returns, assumptions, method="cvar", max_illiquid_weight=cap
            )
            row = {
                "max_illiquid_weight": cap,
                "status": result["status"],
                "expected_annual_return_compounded":
                    result["expected_annual_return_compounded"],
                "annualized_volatility":
                    result["historical_annualized_volatility"],
                "period_cvar_loss": result["empirical_period_cvar_loss"],
            }
            row.update({f"weight_{a}": float(w)
                        for a, w in result["weights"].items()})
        except Exception as exc:
            row = {
                "max_illiquid_weight": cap,
                "status": f"failed: {exc}",
            }
        rows.append(row)

    table = pd.DataFrame(rows)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUTPUT_DIR / "liquidity_sensitivity.csv", index=False)

    valid = table[table["status"].isin(["optimal", "optimal_inaccurate"])]
    if not valid.empty:
        weight_cols = [c for c in valid.columns if c.startswith("weight_")]
        ax = valid.plot(
            x="max_illiquid_weight", y=weight_cols, marker="o",
            figsize=(9, 5)
        )
        ax.set_xlabel("Maximum combined illiquid allocation")
        ax.set_ylabel("Optimal portfolio weight")
        ax.set_title("Mean-CVaR allocation sensitivity to liquidity cap")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "liquidity_sensitivity.png", dpi=160)
        plt.close()

    print("\nLiquidity sensitivity")
    print(table.round(4).to_string(index=False))
    return table


def target_return_sensitivity(
    returns: pd.DataFrame,
    assumptions: ModelAssumptions,
    targets=(0.04, 0.05, 0.06, 0.07, 0.08),
):
    """Show how the CVaR-optimal allocation changes with required return."""
    rows = []
    for target in targets:
        try:
            result = solve_portfolio(
                returns, assumptions, method="cvar",
                target_annual_return=target
            )
            row = {
                "target_annual_return": target,
                "status": result["status"],
                "expected_annual_return_compounded":
                    result["expected_annual_return_compounded"],
                "period_cvar_loss": result["empirical_period_cvar_loss"],
            }
            row.update({f"weight_{a}": float(w)
                        for a, w in result["weights"].items()})
        except Exception as exc:
            row = {
                "target_annual_return": target,
                "status": f"failed: {exc}",
            }
        rows.append(row)

    table = pd.DataFrame(rows)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUTPUT_DIR / "target_return_sensitivity.csv", index=False)
    print("\nTarget-return sensitivity")
    print(table.round(4).to_string(index=False))
    return table


def main():
    returns, periods = load_returns()
    assumptions = ModelAssumptions()
    assumptions.periods_per_year = periods

    compare_baseline(returns, assumptions)
    liquidity_sensitivity(returns, assumptions)
    target_return_sensitivity(returns, assumptions)


if __name__ == "__main__":
    main()
