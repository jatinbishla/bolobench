import pytest

from common import costguard as cg


def test_below_limit_passes(capsys):
    cg.check(cg.CostEstimate("x", 24.99))
    assert "estimated $24.99" in capsys.readouterr().out


def test_above_limit_refuses_without_approve():
    with pytest.raises(cg.CostGuardError):
        cg.check(cg.CostEstimate("x", 25.01))


def test_above_limit_allowed_with_approve():
    cg.check(cg.CostEstimate("x", 100.0), approve=True)


def test_exactly_at_limit_ok():
    cg.check(cg.CostEstimate("x", 25.0))


def test_enforce_exits_2():
    with pytest.raises(SystemExit) as e:
        cg.enforce(cg.CostEstimate("x", 99), approve=False)
    assert e.value.code == 2


def test_cost_helpers():
    assert cg.audio_minutes_cost(600, 0.016) == pytest.approx(0.16)
    assert cg.gpu_hours_cost(2, 1.5, 2) == pytest.approx(6.0)
