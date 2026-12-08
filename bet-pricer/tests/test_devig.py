import pytest

from pricer.devig import Quote, devig_market, parse_quote
from pricer.errors import CannotPrice, InputError


def q(*odds):
    return {f"o{i}": Quote(o) for i, o in enumerate(odds)}


def test_all_methods_sum_to_one():
    d = devig_market("1X2", q(1.95, 3.80, 4.10))
    for m, probs in d.methods.items():
        assert sum(probs.values()) == pytest.approx(1.0), m


def test_even_two_way_is_fifty_fifty():
    d = devig_market("OU", q(1.90, 1.90))
    for probs in d.methods.values():
        assert probs["o0"] == pytest.approx(0.5)


def test_power_takes_more_margin_from_longshots():
    d = devig_market("1X2", q(1.30, 6.25, 10.5))
    assert d.methods["power"]["o2"] < d.methods["multiplicative"]["o2"]
    assert d.methods["power"]["o0"] > d.methods["multiplicative"]["o0"]


def test_arbitrage_prices_rejected():
    with pytest.raises(InputError):
        devig_market("bad", q(2.2, 2.2))


def test_one_sided_needs_more_information():
    with pytest.raises(CannotPrice):
        devig_market("player", {"yes": Quote(2.8)})
    ex = devig_market("player", {"yes": Quote(2.86, 2.96)})
    assert ex.prob(["yes"]) == pytest.approx((1 / 2.86 + 1 / 2.96) / 2)
    assert ex.band(["yes"])[0] == pytest.approx(1 / 2.96)   # conservative = lay side
    am = devig_market("player", {"yes": Quote(2.5)}, assumed_margin_pct=8)
    assert am.prob(["yes"]) == pytest.approx(0.4 / 1.08)


def test_bad_quotes_rejected():
    with pytest.raises(InputError):
        parse_quote({"back": 2.0, "lay": 1.9}, "x")   # crossed
    with pytest.raises(InputError):
        parse_quote(1.0, "x")
