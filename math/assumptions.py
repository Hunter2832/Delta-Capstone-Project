"""
Editable modeling assumptions.

IMPORTANT:
- The expected-return values below are placeholders, not forecasts or advice.
  Replace them with CIO-approved / sourced capital-market assumptions.
- All expected returns are annual arithmetic assumptions expressed as decimals.
- The optimizer converts annual expected returns to the selected scenario
  frequency. Asset return scenarios themselves should be decimals.
"""
from dataclasses import dataclass, field
from typing import Dict, Optional


@dataclass
class ModelAssumptions:
    # Confidence level for CVaR (e.g. 0.95 means worst 5% tail).
    cvar_confidence: float = 0.95

    # Minimum annual expected return required by the portfolio.
    # Set this to a project-approved target; this is only a placeholder.
    target_annual_return: float = 0.06

    # Annual arithmetic expected-return assumptions (PLACEHOLDERS; edit these).
    expected_annual_returns: Dict[str, float] = field(default_factory=lambda: {
        "market_neutral": 0.06,
        "private_credit": 0.08,
        "infrastructure": 0.07,
    })

    # Basic portfolio constraints.
    min_weight: float = 0.0
    max_weight: float = 1.0
    sum_weights_to_one: bool = True

    # Maximum combined allocation to assets treated as illiquid.
    # Set to None to disable. In this universe, private credit and infrastructure
    # are grouped as illiquid for this simple constraint.
    max_illiquid_weight: Optional[float] = 0.60
    illiquid_assets: tuple = ("private_credit", "infrastructure")

    # Optional liability-relative risk constraint. Requires a liability return
    # series aligned to the same scenarios and expressed at the same frequency.
    # This is a scenario-frequency tracking-error limit, not a liability model.
    max_liability_tracking_error_annual: Optional[float] = None
    liability_column: str = "liability_return"

    # Number of periods per year for monthly or quarterly data.
    periods_per_year: int = 12

    # Historical-return alternative for sensitivity/robustness analysis:
    # use sample annualized means instead of the capital-market assumptions.
    use_historical_means: bool = False

    # Numerical/solver controls.
    solver: Optional[str] = None  # e.g. "CLARABEL", "ECOS", or None for CVXPY default


def annual_to_period_return(annual_return, periods_per_year: int):
    """Convert effective annual return to an effective periodic return."""
    return (1.0 + annual_return) ** (1.0 / periods_per_year) - 1.0


def get_expected_returns(assets, scenario_returns, assumptions: ModelAssumptions):
    """Return expected returns per scenario period in the asset column order."""
    if assumptions.use_historical_means:
        return scenario_returns[assets].mean().reindex(assets)

    missing = [asset for asset in assets
               if asset not in assumptions.expected_annual_returns]
    if missing:
        raise ValueError(
            f"Missing expected-return assumptions for {missing}. "
            "Edit assumptions.py before running the optimizer."
        )
    annual = [assumptions.expected_annual_returns[a] for a in assets]
    period = [
        annual_to_period_return(x, assumptions.periods_per_year) for x in annual
    ]
    import pandas as pd
    return pd.Series(period, index=assets, dtype=float)
