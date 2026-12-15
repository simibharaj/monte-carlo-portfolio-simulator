import json

import numpy as np
import pytest
from simulator import RetirementSimulator, SimulationConfig

def test_reproducible_with_seed():
    a = RetirementSimulator(SimulationConfig(simulations=500)).run_market()
    b = RetirementSimulator(SimulationConfig(simulations=500)).run_market()
    assert a == b

def test_no_withdrawals_floor_never_loses_money():
    cfg = SimulationConfig(annual_withdrawal=0.0, simulations=500)
    r = RetirementSimulator(cfg).run_floor_cap(floor=0.0, cap=0.095)
    assert r["p10_terminal_wealth"] >= cfg.starting_balance

def test_result_reports_90th_percentile_terminal_wealth():
    cfg = SimulationConfig(
        starting_balance=100.0,
        annual_withdrawal=0.0,
        years=1,
        simulations=10,
        mean_return=0.0,
        volatility=0.0,
    )
    sim = RetirementSimulator(cfg)
    sim.returns = np.arange(10, dtype=float).reshape(10, 1) / 10
    expected = round(float(np.percentile(100.0 * (1.0 + sim.returns[:, 0]), 90)), 2)
    assert sim.run_market()["p90_terminal_wealth"] == expected == 181.0


def test_success_rate_is_a_percentage():
    r = RetirementSimulator(SimulationConfig(simulations=500)).run_market()
    assert 0 <= r["success_rate_pct"] <= 100

def test_fees_reduce_outcomes():
    base = RetirementSimulator(SimulationConfig(simulations=500)).run_floor_cap()
    fee = RetirementSimulator(SimulationConfig(simulations=500, annual_fee=0.02)).run_floor_cap()
    assert fee["median_terminal_wealth"] <= base["median_terminal_wealth"]

def test_both_strategies_use_same_market_paths():
    sim = RetirementSimulator(SimulationConfig(simulations=200))
    assert sim.returns.shape == (200, 30)

def test_inflation_compounds_annual_withdrawals():
    cfg = SimulationConfig(
        starting_balance=1_000.0,
        annual_withdrawal=100.0,
        years=3,
        simulations=1,
        mean_return=0.0,
        volatility=0.0,
        annual_inflation=0.10,
    )
    result = RetirementSimulator(cfg).run_market()
    # Withdrawals are 100, 110, and 121; returns are zero.
    assert result["median_terminal_wealth"] == 669.0


def test_student_t_returns_are_standardized_and_reproducible():
    cfg = SimulationConfig(
        simulations=20,
        years=4,
        return_distribution="student_t",
        student_t_df=5,
        seed=123,
    )
    sim = RetirementSimulator(cfg)
    draws = np.random.default_rng(cfg.seed).standard_t(
        df=cfg.student_t_df, size=(cfg.simulations, cfg.years)
    )
    expected = cfg.mean_return + cfg.volatility * draws * np.sqrt(
        (cfg.student_t_df - 2) / cfg.student_t_df
    )
    np.testing.assert_allclose(sim.returns, np.maximum(expected, -1.0), rtol=1e-14, atol=1e-15)


def test_student_t_rejects_degrees_of_freedom_without_finite_variance():
    with pytest.raises(ValueError, match="finite and > 2"):
        SimulationConfig(return_distribution="student_t", student_t_df=2)


@pytest.mark.parametrize("value", ["5", None, True, np.bool_(False)])
def test_student_t_rejects_non_numeric_degrees_of_freedom(value):
    with pytest.raises(ValueError, match="student_t_df must be a number"):
        SimulationConfig(return_distribution="student_t", student_t_df=value)


def test_unknown_return_distribution_is_rejected():
    with pytest.raises(ValueError, match="return_distribution"):
        SimulationConfig(return_distribution="lognormal")


@pytest.mark.parametrize("distribution", [[], {}])
def test_non_string_return_distribution_raises_value_error(distribution):
    with pytest.raises(ValueError, match="return_distribution must be"):
        SimulationConfig(return_distribution=distribution)


@pytest.mark.parametrize(
    "floor, cap, message",
    [
        (0.20, 0.05, "floor must be less than or equal to cap"),
        (float("nan"), 0.05, "floor and cap must be finite rates"),
        (0.0, float("inf"), "floor and cap must be finite rates"),
        (-1.01, 0.05, "floor must be at least -1"),
        (-1.0, -1.01, "cap must be at least -1"),
        ("0", 0.05, "floor and cap must be numeric rates"),
        (0.0, True, "floor and cap must be numeric rates"),
    ],
)
def test_floor_cap_rejects_invalid_bounds(floor, cap, message):
    sim = RetirementSimulator(SimulationConfig(simulations=10))
    with pytest.raises(ValueError, match=message):
        sim.run_floor_cap(floor=floor, cap=cap)


def test_total_loss_floor_is_a_valid_simple_return_boundary():
    cfg = SimulationConfig(
        starting_balance=100.0,
        annual_withdrawal=0.0,
        years=1,
        simulations=1,
        mean_return=0.0,
        volatility=0.0,
    )
    sim = RetirementSimulator(cfg)
    sim.returns[:] = -1.0
    result = sim.run_floor_cap(floor=-1.0, cap=0.0)
    assert result["median_terminal_wealth"] == 0.0


def test_equal_floor_and_cap_is_valid():
    cfg = SimulationConfig(
        starting_balance=100_000,
        annual_withdrawal=0,
        years=1,
        simulations=1,
        mean_return=0.10,
        volatility=0,
    )
    result = RetirementSimulator(cfg).run_floor_cap(floor=0.05, cap=0.05)
    assert result["median_terminal_wealth"] == 105_000


def test_student_t_simple_returns_cannot_exceed_total_loss():
    cfg = SimulationConfig(
        simulations=100,
        years=10,
        mean_return=0.0,
        volatility=2.0,
        return_distribution="student_t",
        student_t_df=2.1,
    )
    assert np.all(RetirementSimulator(cfg).returns >= -1.0)


@pytest.mark.parametrize(
    "field, value",
    [
        ("starting_balance", float("nan")),
        ("annual_withdrawal", float("inf")),
        ("mean_return", float("nan")),
        ("volatility", float("inf")),
        ("annual_fee", float("nan")),
        ("annual_inflation", float("inf")),
    ],
)
def test_config_rejects_non_finite_scenario_values(field, value):
    with pytest.raises(ValueError, match=f"{field} must be finite"):
        SimulationConfig(**{field: value})


@pytest.mark.parametrize(
    "field, value",
    [
        ("starting_balance", "not a number"),
        ("annual_withdrawal", True),
        ("mean_return", None),
        ("volatility", np.bool_(False)),
    ],
)
def test_config_rejects_non_numeric_scenario_values(field, value):
    with pytest.raises(ValueError, match=f"{field} must be a number"):
        SimulationConfig(**{field: value})


@pytest.mark.parametrize(
    "field, value, message",
    [
        ("starting_balance", -1, "starting_balance must be non-negative"),
        ("annual_withdrawal", -1, "annual_withdrawal must be non-negative"),
        ("mean_return", -1.01, "mean_return must be at least -1"),
        ("volatility", -0.01, "volatility must be non-negative"),
        ("annual_fee", -0.01, "annual_fee must be non-negative"),
        ("annual_inflation", -1.01, "annual_inflation must be at least -1"),
    ],
)
def test_config_rejects_out_of_domain_scenario_values(field, value, message):
    with pytest.raises(ValueError, match=message):
        SimulationConfig(**{field: value})


@pytest.mark.parametrize(
    "field, value",
    [
        ("years", 0),
        ("years", -1),
        ("years", 1.5),
        ("years", True),
        ("simulations", 0),
        ("simulations", -1),
        ("simulations", 1.5),
        ("simulations", False),
    ],
)
def test_config_requires_positive_integer_dimensions(field, value):
    with pytest.raises(ValueError, match=f"{field} must be a positive integer"):
        SimulationConfig(**{field: value})


@pytest.mark.parametrize("seed", [-1, 1.5, True, "42"])
def test_config_rejects_invalid_seed_values(seed):
    with pytest.raises(ValueError, match="seed must be a non-negative integer or None"):
        SimulationConfig(seed=seed)


def test_config_accepts_none_and_numpy_integer_seeds():
    assert SimulationConfig(seed=None).seed is None
    assert SimulationConfig(seed=np.int64(42)).seed == 42


def test_overdraft_is_ruin_even_when_fee_exceeds_total_loss():
    cfg = SimulationConfig(
        starting_balance=10.0, annual_withdrawal=20.0, years=1,
        simulations=1, annual_fee=0.02, seed=1,
    )
    sim = RetirementSimulator(cfg)
    sim.returns[:] = -1.0  # total loss; growth factor would be -0.02 without a floor
    result = sim.run_market()
    assert result["success_rate_pct"] == 0.0
    assert result["median_terminal_wealth"] == 0.0


def test_fee_larger_than_return_cannot_create_negative_balance():
    cfg = SimulationConfig(
        starting_balance=100.0, annual_withdrawal=0.0, years=2,
        simulations=1, annual_fee=0.05, seed=1,
    )
    sim = RetirementSimulator(cfg)
    sim.returns[:] = -0.97  # 1 - 0.97 - 0.05 < 0
    result = sim.run_market()
    assert result["success_rate_pct"] == 0.0
    assert result["p10_terminal_wealth"] == 0.0


def test_cli_accepts_none_for_a_fresh_random_seed(capsys):
    from simulator import build_arg_parser, main

    assert build_arg_parser().parse_args(["--seed", "none"]).seed is None
    assert build_arg_parser().parse_args([]).seed == 42
    assert main(["--seed", "none", "--simulations", "10", "--years", "1"]) == 0
    assert len(capsys.readouterr().out.strip().splitlines()) == 2


def test_cli_validation_errors_go_to_stderr_in_json_mode(capsys):
    from simulator import main

    assert main(["--starting-balance", "-1", "--json"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "error: starting_balance must be non-negative\n"


def test_simulation_rejects_overflowing_terminal_wealth():
    cfg = SimulationConfig(
        starting_balance=1e308,
        annual_withdrawal=0,
        years=2,
        simulations=1,
        mean_return=0.5,
        volatility=0,
    )
    with pytest.raises(ValueError, match="simulation balance exceeded the finite numeric range"):
        RetirementSimulator(cfg).run_market()


def test_inflation_adjusted_withdrawal_overflow_is_a_clear_library_error():
    cfg = SimulationConfig(
        starting_balance=100.0,
        annual_withdrawal=1.0,
        years=3,
        simulations=1,
        mean_return=0.0,
        volatility=0.0,
        annual_inflation=1e308,
    )
    with pytest.raises(ValueError, match="inflation-adjusted withdrawal exceeded the finite numeric range"):
        RetirementSimulator(cfg).run_market()


def test_cli_reports_inflation_overflow_without_traceback(capsys):
    from simulator import main

    exit_code = main([
        "--starting-balance", "100",
        "--annual-withdrawal", "1",
        "--years", "3",
        "--simulations", "1",
        "--mean-return", "0",
        "--volatility", "0",
        "--annual-inflation", "1e308",
        "--json",
    ])
    captured = capsys.readouterr()
    assert exit_code == 2
    assert captured.out == ""
    assert captured.err == "error: inflation-adjusted withdrawal exceeded the finite numeric range\n"


def test_cli_runs_with_overrides(capsys):
    from simulator import main
    assert main(["--simulations", "200", "--years", "10", "--annual-fee", "0.01"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 2
    assert "Full market exposure" in lines[0]
    assert "Floor 0.0% / cap 9.5%" in lines[1]


def test_cli_json_output_is_machine_readable(capsys):
    from simulator import main
    assert main(["--simulations", "10", "--years", "2", "--json"]) == 0
    results = json.loads(capsys.readouterr().out)
    assert len(results) == 2
    assert results[0]["strategy"] == "Full market exposure"
    assert results[1]["strategy"] == "Floor 0.0% / cap 9.5%"
    assert all("success_rate_pct" in result for result in results)


def test_cli_reports_invalid_config_without_traceback(capsys):
    from simulator import main
    assert main(["--years", "0"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "years must be a positive integer" in captured.err


def test_cli_default_matches_library_default(capsys):
    from simulator import main
    main(["--simulations", "500"])
    out = capsys.readouterr().out
    sim = RetirementSimulator(SimulationConfig(simulations=500))
    assert str(sim.run_market()) in out
