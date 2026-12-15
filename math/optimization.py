"""Mean-CVaR and Markowitz portfolio optimization using CVXPY."""
from pathlib import Path
import numpy as np
import pandas as pd
import cvxpy as cp

from assumptions import ModelAssumptions, get_expected_returns

PROJECT_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
OUTPUT_DIR = PROJECT_DIR / "outputs"


def _annualized_tracking_error_constraint(w, asset_returns, liability_returns,
                                          periods_per_year, limit_annual):
    """Return a CVXPY constraint for annualized sample tracking error."""
    portfolio_returns = asset_returns @ w
    active_returns = portfolio_returns - liability_returns
    centered = active_returns - cp.sum(active_returns) / len(liability_returns)
    annualized_te = cp.norm(centered, 2) / np.sqrt(max(len(liability_returns) - 1, 1))
    annualized_te *= np.sqrt(periods_per_year)
    return annualized_te <= limit_annual


def solve_portfolio(
    returns_df: pd.DataFrame,
    assumptions: ModelAssumptions,
    method: str = "cvar",
    target_annual_return: float | None = None,
    max_illiquid_weight: float | None = None,
) -> dict:
    """
    Optimize weights using 'cvar' or 'markowitz'.

    Returns a dictionary with weights, objective/risk metrics, and solver status.
    Returns matrix must contain decimal periodic returns (e.g. 0.02 = 2%).
    """
    method = method.lower()
    if method not in {"cvar", "markowitz"}:
        raise ValueError("method must be 'cvar' or 'markowitz'.")

    liability_col = assumptions.liability_column
    liability = None
    if liability_col in returns_df.columns:
        liability = returns_df[liability_col].to_numpy(dtype=float)

    asset_cols = [c for c in returns_df.columns if c != liability_col]
    if not asset_cols:
        raise ValueError("No asset return columns found.")

    data = returns_df[asset_cols].dropna()
    if liability is not None:
        # Align the liability series to the complete-case asset rows.
        aligned = returns_df.loc[data.index, liability_col]
        liability = aligned.to_numpy(dtype=float)

    assets = list(data.columns)
    R = data.to_numpy(dtype=float)
    S, N = R.shape
    if S < 2:
        raise ValueError("Need at least two aligned return scenarios.")

    mu = get_expected_returns(assets, data, assumptions).to_numpy(dtype=float)
    target_annual = (
        assumptions.target_annual_return
        if target_annual_return is None else target_annual_return
    )
    target_period = (1.0 + target_annual) ** (
        1.0 / assumptions.periods_per_year
    ) - 1.0

    w = cp.Variable(N)
    constraints = [
        w >= assumptions.min_weight,
        w <= assumptions.max_weight,
        mu @ w >= target_period,
    ]
    if assumptions.sum_weights_to_one:
        constraints.append(cp.sum(w) == 1)

    illiquid_cap = (
        assumptions.max_illiquid_weight
        if max_illiquid_weight is None else max_illiquid_weight
    )
    if illiquid_cap is not None:
        illiquid_indices = [
            i for i, name in enumerate(assets)
            if name in assumptions.illiquid_assets
        ]
        if illiquid_indices:
            constraints.append(cp.sum(w[illiquid_indices]) <= illiquid_cap)

    if (liability is not None
            and assumptions.max_liability_tracking_error_annual is not None):
        constraints.append(
            _annualized_tracking_error_constraint(
                w, R, liability, assumptions.periods_per_year,
                assumptions.max_liability_tracking_error_annual
            )
        )

    portfolio_scenario_returns = R @ w
    scenario_losses = -portfolio_scenario_returns

    if method == "cvar":
        alpha = cp.Variable()
        z = cp.Variable(S, nonneg=True)
        constraints.append(z >= scenario_losses - alpha)
        objective_expr = alpha + cp.sum(z) / (
            (1.0 - assumptions.cvar_confidence) * S
        )
        problem = cp.Problem(cp.Minimize(objective_expr), constraints)
    else:
        # Markowitz variance minimization using the same scenario returns.
        mean_return = cp.sum(portfolio_scenario_returns) / S
        centered = portfolio_scenario_returns - mean_return
        variance = cp.sum_squares(centered) / max(S - 1, 1)
        problem = cp.Problem(cp.Minimize(variance), constraints)

    solve_kwargs = {}
    if assumptions.solver:
        solve_kwargs["solver"] = assumptions.solver
    problem.solve(**solve_kwargs)

    if problem.status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
        raise RuntimeError(
            f"{method} optimization did not solve successfully. "
            f"Status: {problem.status}. Check target return and constraints."
        )

    weights = np.asarray(w.value).reshape(-1)
    p_returns = R @ weights
    losses = -p_returns
    alpha_value = float(np.quantile(losses, assumptions.cvar_confidence))
    tail_losses = losses[losses >= alpha_value]
    cvar_empirical = float(tail_losses.mean()) if len(tail_losses) else alpha_value

    periodic_mean = float(np.dot(mu, weights))
    annualized_geometric_from_period_mean = (
        (1.0 + periodic_mean) ** assumptions.periods_per_year - 1.0
    )
    periodic_vol = float(np.std(p_returns, ddof=1))
    annualized_vol = periodic_vol * np.sqrt(assumptions.periods_per_year)

    result = {
        "method": method,
        "status": problem.status,
        "objective_value": float(problem.value),
        "weights": pd.Series(weights, index=assets, name="weight"),
        "expected_period_return": periodic_mean,
        "expected_annual_return_compounded": annualized_geometric_from_period_mean,
        "historical_period_return_mean": float(np.mean(p_returns)),
        "historical_annualized_volatility": annualized_vol,
        "empirical_period_var_loss": alpha_value,
        "empirical_period_cvar_loss": cvar_empirical,
        "scenario_returns": pd.Series(p_returns, index=data.index, name="portfolio_return"),
    }
    return result


def run_default_optimizations():
    input_path = PROCESSED_DIR / "asset_returns_m.csv"
    if not input_path.exists():
        input_path = PROCESSED_DIR / "asset_returns_q.csv"
    if not input_path.exists():
        raise FileNotFoundError(
            "Processed return file not found. Run data_collection.py and "
            "data_processing.py first."
        )

    returns = pd.read_csv(input_path, parse_dates=["date"]).set_index("date")
    assumptions = ModelAssumptions()
    # Match periods/year to the input frequency.
    assumptions.periods_per_year = 12 if "_m.csv" in input_path.name else 4

    cvar = solve_portfolio(returns, assumptions, method="cvar")
    markowitz = solve_portfolio(returns, assumptions, method="markowitz")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for result in [cvar, markowitz]:
        row = {
            "method": result["method"],
            "status": result["status"],
            "expected_period_return": result["expected_period_return"],
            "expected_annual_return_compounded":
                result["expected_annual_return_compounded"],
            "historical_annualized_volatility":
                result["historical_annualized_volatility"],
            "empirical_period_var_loss": result["empirical_period_var_loss"],
            "empirical_period_cvar_loss": result["empirical_period_cvar_loss"],
        }
        row.update({f"weight_{k}": v for k, v in result["weights"].items()})
        rows.append(row)

    summary_path = OUTPUT_DIR / "optimization_summary.csv"
    pd.DataFrame(rows).to_csv(summary_path, index=False)
    print(f"Saved optimization summary to {summary_path}")
    print(pd.DataFrame(rows).to_string(index=False))
    return cvar, markowitz


if __name__ == "__main__":
    run_default_optimizations()
