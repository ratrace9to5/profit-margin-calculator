"""EV, break-even and Kelly, checked against hand calculations."""
import pytest

from pricer.engine import ev, kelly, odds_for_ev

C = 0.02


def test_ev_matches_the_specified_formula():
    # p = 0.5, odds 2.2: 0.5 * (1 + 1.2 * 0.98) - 1 = 0.5 * 2.176 - 1 = 0.088
    assert ev(0.5, 2.2, C) == pytest.approx(0.088)


def test_ev_equals_win_minus_loss_view():
    p, o = 0.31, 3.4
    assert ev(p, o, C) == pytest.approx(p * (o - 1) * (1 - C) - (1 - p))


def test_breakeven_odds():
    # 1 + (1/0.5 - 1) / 0.98 = 2.020408...
    assert odds_for_ev(0.5, 0.0, C) == pytest.approx(1 + 1 / 0.98)
    assert ev(0.4, odds_for_ev(0.4, 0.0, C), C) == pytest.approx(0.0, abs=1e-12)


def test_min_odds_for_threshold():
    o = odds_for_ev(0.3, 0.05, C)
    assert ev(0.3, o, C) == pytest.approx(0.05)


def test_kelly_with_commission():
    # b = 1.2 * 0.98 = 1.176; f = EV / b = 0.088 / 1.176
    assert kelly(0.5, 2.2, C) == pytest.approx(0.088 / 1.176)
    assert kelly(0.3, 2.0, C) == 0.0   # negative edge -> no bet
