"""
Monte Carlo retirement withdrawal simulator (educational).

Compares a portfolio fully exposed to market returns with a simplified
"capped and floored" strategy, over randomized yearly return sequences.
This is a teaching model. It is NOT a product illustration or advice.
"""

from dataclasses import dataclass
from typing import Dict, Optional

import json
import sys

import numpy as np


@dataclass
class SimulationConfig:
    starting_balance: float = 500_000.0
    annual_withdrawal: float = 25_000.0
    years: int = 30
    simulations: int = 10_000
    mean_return: float = 0.07
    volatility: float = 0.16
    return_distribution: str = "normal"  # "normal" or "student_t"
    student_t_df: float = 5.0  # used only for student_t; must exceed 2
    annual_fee: float = 0.0   # deducted from the credited return each year
    annual_inflation: float = 0.0  # compounds withdrawals; 0 preserves fixed withdrawals
    seed: Optional[int] = 42  # fixed seed so results are reproducible

    def __post_init__(self):
        if (
            isinstance(self.years, (bool, np.bool_))
            or not isinstance(self.years, (int, np.integer))
            or self.years <= 0
        ):
            raise ValueError("years must be a positive integer")
        if (
            isinstance(self.simulations, (bool, np.bool_))
            or not isinstance(self.simulations, (int, np.integer))
            or self.simulations <= 0
        ):
            raise ValueError("simulations must be a positive integer")

        numeric_fields = (
            ("starting_balance", self.starting_balance),
            ("annual_withdrawal", self.annual_withdrawal),
            ("mean_return", self.mean_return),
            ("volatility", self.volatility),
            ("annual_fee", self.annual_fee),
            ("annual_inflation", self.annual_inflation),
        )
        for name, value in numeric_fields:
            if isinstance(value, (bool, np.bool_)) or not isinstance(
                value, (int, float, np.integer, np.floating)
            ):
                raise ValueError(f"{name} must be a number")
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite")

        if self.starting_balance < 0:
            raise ValueError("starting_balance must be non-negative")
        if self.annual_withdrawal < 0:
            raise ValueError("annual_withdrawal must be non-negative")
        if self.mean_return < -1:
            raise ValueError("mean_return must be at least -1 for simple returns")
        if self.volatility < 0:
            raise ValueError("volatility must be non-negative")
        if self.annual_fee < 0:
            raise ValueError("annual_fee must be non-negative")
        if self.annual_inflation < -1:
            raise ValueError("annual_inflation must be at least -1")

        if self.seed is not None and (
            isinstance(self.seed, (bool, np.bool_))
            or not isinstance(self.seed, (int, np.integer))
        ):
            raise ValueError("seed must be a non-negative integer or None")
        if self.seed is not None and self.seed < 0:
            raise ValueError("seed must be a non-negative integer or None")

        if (
            not isinstance(self.return_distribution, str)
            or self.return_distribution not in {"normal", "student_t"}
        ):
            raise ValueError("return_distribution must be 'normal' or 'student_t'")
        if self.return_distribution == "student_t":
            if isinstance(self.student_t_df, (bool, np.bool_)) or not isinstance(
                self.student_t_df, (int, float, np.integer, np.floating)
            ):
                raise ValueError("student_t_df must be a number")
            if not np.isfinite(self.student_t_df) or self.student_t_df <= 2:
                raise ValueError("student_t_df must be finite and > 2 for finite variance")


class RetirementSimulator:
    def __init__(self, config: Optional[SimulationConfig] = None):
        self.cfg = config or SimulationConfig()
        rng = np.random.default_rng(self.cfg.seed)
        shape = (self.cfg.simulations, self.cfg.years)
        if self.cfg.return_distribution == "normal":
            sampled_returns = rng.normal(self.cfg.mean_return, self.cfg.volatility, size=shape)
        else:
            # Standardize Student-t draws to unit variance before applying the
            # configured mean and volatility. A simple return cannot fall below -100%.
            draws = rng.standard_t(df=self.cfg.student_t_df, size=shape)
            draws *= np.sqrt((self.cfg.student_t_df - 2) / self.cfg.student_t_df)
            sampled_returns = self.cfg.mean_return + self.cfg.volatility * draws
        # A return below -100% is an impossible loss of more than the investment;
        # model it as a total loss instead.
        self.returns = np.maximum(sampled_returns, -1.0)

    def _run(self, credited: np.ndarray, label: str) -> Dict[str, float]:
        c = self.cfg
        balance = np.full(c.simulations, c.starting_balance, dtype=float)
        ruined = np.zeros(c.simulations, dtype=bool)
        for y in range(c.years):
            if c.annual_withdrawal == 0:
                withdrawal = 0.0
            else:
                try:
                    withdrawal = c.annual_withdrawal * (1.0 + c.annual_inflation) ** y
                except OverflowError:
                    raise ValueError(
                        "inflation-adjusted withdrawal exceeded the finite numeric range"
                    ) from None
                if not np.isfinite(withdrawal):
                    raise ValueError(
                        "inflation-adjusted withdrawal exceeded the finite numeric range"
                    )
            after_withdrawal = balance - withdrawal
            # A fee on top of a total loss must not turn an overdrawn (negative)
            # balance positive, so the growth factor never drops below zero and
            # an overdraft counts as ruin before growth is applied.
            growth = np.maximum(1.0 + credited[:, y] - c.annual_fee, 0.0)
            ruined |= after_withdrawal <= 0
            with np.errstate(over="ignore", invalid="ignore"):
                balance = after_withdrawal * growth
            if np.any(~np.isfinite(balance) & ~ruined):
                raise ValueError("simulation balance exceeded the finite numeric range")
            ruined |= balance <= 0
            balance = np.where(ruined, 0.0, balance)
        return {
            "strategy": label,
            "success_rate_pct": round(float((~ruined).mean() * 100), 2),
            "median_terminal_wealth": round(float(np.median(balance)), 2),
            "p10_terminal_wealth": round(float(np.percentile(balance, 10)), 2),
            "p90_terminal_wealth": round(float(np.percentile(balance, 90)), 2),
        }

    def run_market(self) -> Dict[str, float]:
        return self._run(self.returns, "Full market exposure")

    def run_floor_cap(self, floor: float = 0.0, cap: float = 0.095) -> Dict[str, float]:
        """Run with simple-return bounds where -1 <= floor <= cap."""
        for rate in (floor, cap):
            if isinstance(rate, (bool, np.bool_)) or not isinstance(
                rate, (int, float, np.integer, np.floating)
            ):
                raise ValueError("floor and cap must be numeric rates")
        if not np.isfinite(floor) or not np.isfinite(cap):
            raise ValueError("floor and cap must be finite rates")
        if floor < -1.0:
            raise ValueError("floor must be at least -1 for simple returns")
        if cap < -1.0:
            raise ValueError("cap must be at least -1 for simple returns")
        if floor > cap:
            raise ValueError("floor must be less than or equal to cap")
        credited = np.clip(self.returns, floor, cap)
        return self._run(credited, f"Floor {floor*100:.1f}% / cap {cap*100:.1f}%")


def _parse_seed(value: str) -> Optional[int]:
    """Parse an integer seed, or ``none`` to let NumPy choose fresh entropy."""
    if value.casefold() == "none":
        return None
    return int(value)


def build_arg_parser():
    """Command-line options mapped onto SimulationConfig fields."""
    import argparse

    d = SimulationConfig.__dataclass_fields__
    parser = argparse.ArgumentParser(
        description="Educational Monte Carlo comparison of full market exposure and a floor/cap strategy."
    )
    parser.add_argument("--starting-balance", type=float, default=d["starting_balance"].default)
    parser.add_argument("--annual-withdrawal", type=float, default=d["annual_withdrawal"].default)
    parser.add_argument("--years", type=int, default=d["years"].default)
    parser.add_argument("--simulations", type=int, default=d["simulations"].default)
    parser.add_argument("--mean-return", type=float, default=d["mean_return"].default)
    parser.add_argument("--volatility", type=float, default=d["volatility"].default)
    parser.add_argument(
        "--distribution", choices=("normal", "student_t"), default=d["return_distribution"].default
    )
    parser.add_argument("--student-t-df", type=float, default=d["student_t_df"].default)
    parser.add_argument("--annual-fee", type=float, default=d["annual_fee"].default)
    parser.add_argument("--annual-inflation", type=float, default=d["annual_inflation"].default)
    parser.add_argument("--seed", type=_parse_seed, default=d["seed"].default, help="integer seed, or none for fresh random entropy")
    parser.add_argument("--floor", type=float, default=0.0, help="annual floor rate, e.g. 0.0")
    parser.add_argument("--cap", type=float, default=0.095, help="annual cap rate, e.g. 0.095")
    parser.add_argument("--json", action="store_true", help="print results as a JSON array")
    return parser


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    try:
        cfg = SimulationConfig(
            starting_balance=args.starting_balance,
            annual_withdrawal=args.annual_withdrawal,
            years=args.years,
            simulations=args.simulations,
            mean_return=args.mean_return,
            volatility=args.volatility,
            return_distribution=args.distribution,
            student_t_df=args.student_t_df,
            annual_fee=args.annual_fee,
            annual_inflation=args.annual_inflation,
            seed=args.seed,
        )
        sim = RetirementSimulator(cfg)
        results = [sim.run_market(), sim.run_floor_cap(args.floor, args.cap)]
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        for r in results:
            print(r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
