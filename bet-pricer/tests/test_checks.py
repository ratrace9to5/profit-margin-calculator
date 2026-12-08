from datetime import datetime, timedelta, timezone

import pytest

from pricer.checks import time_checks, wording_checks
from pricer.config import Config
from pricer.errors import CannotPrice
from pricer.legs import parse_leg

KO = datetime(2026, 12, 13, 17, 30, tzinfo=timezone.utc)
CFG = Config()


def levels(ref_min_before_ko, asof_min_before_ko):
    flags, _ = time_checks(KO - timedelta(minutes=ref_min_before_ko), KO,
                           KO - timedelta(minutes=asof_min_before_ko), CFG, "m")
    return [f.level for f in flags]


def test_fresh_reference_ok():
    assert levels(150, 140) == []


def test_old_reference_is_stale():
    assert levels(300, 140) == ["HARD"]          # 160 min old
    assert levels(110, 90) == ["HARD"]           # 20 min old, inside 2h of KO (limit 15)


def test_team_news_after_reference_is_stale():
    assert levels(65, 55) == ["HARD"]            # only 10 min old, but lineups landed at KO-60


def test_impossible_times():
    with pytest.raises(CannotPrice):
        time_checks(KO - timedelta(hours=1), KO, KO + timedelta(minutes=1), CFG, "m")   # kicked off
    with pytest.raises(CannotPrice):
        time_checks(KO + timedelta(minutes=5), KO, KO - timedelta(minutes=30), CFG, "m")  # in-play ref
    with pytest.raises(CannotPrice):
        time_checks(KO - timedelta(minutes=10), KO, KO - timedelta(minutes=60), CFG, "m")  # future ref


def hard(wording, codes, home="Arsenal", away="Chelsea"):
    legs = [parse_leg(c, home, away) for c in codes]
    return [f.text for f in wording_checks(wording, [(home, away, legs)]) if f.level == "HARD"]


def test_wording_matches_legs():
    assert hard("Arsenal to win and over 2.5 goals", ["home_win", "over_2.5"]) == []
    assert hard("Liverpool to win and both teams to score", ["home_win", "btts_yes"], "Liverpool", "Villa") == []


def test_wording_mismatches_caught():
    assert hard("Arsenal to win and over 2.5 goals", ["home_win", "over_3.5"])
    assert hard("Chelsea to win and over 2.5 goals", ["home_win", "over_2.5"])
    assert hard("Arsenal to win and both teams to score", ["home_win"])
    assert hard("Arsenal to win and over 9.5 corners", ["home_win"])
    assert hard("Saka to score and Arsenal to win", ["home_win"])
    assert hard("Saka to score first", [{"type": "player_anytime", "player": "Saka", "team": "home"}])
    assert hard("Arsenal to win in the first half", ["home_win"])
    assert hard("Arsenal to qualify", ["home_win"])
