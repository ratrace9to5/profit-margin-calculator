import numpy as np
import pytest

from pricer.errors import CannotPrice
from pricer.legs import parse_leg


def wins(code, h, a):
    leg = parse_leg(code, "Home", "Away")
    return bool(leg.mask(np.array(h), np.array(a)))


@pytest.mark.parametrize("code,score,expected", [
    ("home_win", (2, 1), True), ("home_win", (1, 1), False),
    ("away_win", (0, 1), True), ("draw", (2, 2), True),
    ("home_or_draw", (1, 1), True), ("home_or_draw", (0, 1), False),
    ("over_2.5", (2, 1), True), ("over_2.5", (1, 1), False), ("under_2.5", (1, 1), True),
    ("btts_yes", (1, 1), True), ("btts_yes", (2, 0), False), ("btts_no", (2, 0), True),
    ("home_over_1.5", (2, 0), True), ("home_over_1.5", (1, 3), False),
    ("home_clean_sheet", (0, 0), True), ("away_clean_sheet", (1, 0), False),
    ("home_win_to_nil", (2, 0), True), ("home_win_to_nil", (2, 1), False),
    ("home_ah_-1.5", (2, 0), True), ("home_ah_-1.5", (1, 0), False),
    ("away_ah_+1.5", (1, 0), True), ("away_ah_+1.5", (2, 0), False),
    ("cs_2-1", (2, 1), True), ("cs_2-1", (1, 2), False),
])
def test_masks(code, score, expected):
    assert wins(code, *score) is expected


@pytest.mark.parametrize("code", ["over_2", "over_2.25", "corners_over_9.5", "home_cards_over_1.5",
                                  "saka_to_score", "ht_home_win", "draw_no_bet_home", "nonsense"])
def test_unpriceable_codes(code):
    with pytest.raises(CannotPrice):
        parse_leg(code, "Home", "Away")


def test_direct_markets():
    assert parse_leg("home_win", "H", "A").direct == ("match_odds", ("home",))
    assert parse_leg("over_2.5", "H", "A").direct == ("totals:2.5", ("over",))
    assert parse_leg("home_win_to_nil", "H", "A").direct is None   # must be modelled
