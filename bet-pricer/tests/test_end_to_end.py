"""Every worked example, priced end to end, with the decision it must reach."""
from datetime import datetime, timezone
from pathlib import Path

import pytest

from pricer.betfile import load_bets, parse_bet
from pricer.config import Config
from pricer.devig import Quote, devig_market
from pricer.engine import ev, evaluate
from pricer.ledger import log_result, next_id, settle, summary

EX = Path(__file__).resolve().parent.parent / "examples"
ASOF = datetime(2026, 12, 13, 15, 20, tzinfo=timezone.utc)
ASOF_LATE = datetime(2026, 12, 13, 16, 35, tzinfo=timezone.utc)


def run(name, asof=ASOF, **cfg):
    c = Config(bankroll=1000, **cfg)
    return [evaluate(b, c, asof) for b in load_bets(EX / name, c.timezone)]


@pytest.mark.parametrize("name,asof,expected", [
    ("01_single_home_win.toml", ASOF, ["BET", "NO BET"]),
    ("02_combo_win_and_over.toml", ASOF, ["BET", "NO BET"]),
    ("03_combo_win_and_btts.toml", ASOF, ["BET"]),
    ("04a_player_no_reference.toml", ASOF, ["CANNOT PRICE"]),
    ("04b_player_with_exchange_reference.toml", ASOF, ["BET"]),
    ("05a_corners_combo.toml", ASOF, ["CANNOT PRICE"]),
    ("05b_corners_single.toml", ASOF, ["BET"]),
    ("06_stale_reference.toml", ASOF_LATE, ["STALE"]),
    ("07_multi_match_treble.toml", ASOF, ["NO BET"]),
])
def test_worked_examples(name, asof, expected):
    assert [r.decision for r in run(name, asof)] == expected


def test_single_market_is_plain_devig():
    r = run("01_single_home_win.toml")[0]
    d = devig_market("1X2", {"home": Quote(1.95), "draw": Quote(3.80), "away": Quote(4.10)})
    assert r.p_central == pytest.approx(d.methods["power"]["home"])
    assert r.p_low == pytest.approx(min(m["home"] for m in d.methods.values()))
    assert r.ev_low == pytest.approx(ev(r.p_low, 2.30, 0.02))
    assert r.threshold == 0.02 and not r.modelled


def test_stake_caps():
    r = run("01_single_home_win.toml")[0]
    assert r.kelly_full * 0.25 > 0.02            # quarter Kelly wants more than 2%...
    assert r.stake_pct == pytest.approx(0.02)     # ...capped at 2%
    assert r.stake == pytest.approx(20.0)
    c = Config(bankroll=5000)
    r2 = evaluate(load_bets(EX / "01_single_home_win.toml", c.timezone)[0], c, ASOF)
    assert r2.stake == pytest.approx(25.0)        # 2% of 5000 = 100, but the offer max is 25


def test_combo_is_never_multiplied():
    r = run("02_combo_win_and_over.toml")[0]
    mr = r.matches[0]
    assert mr.mode == "model" and r.threshold == 0.05
    assert abs(mr.p_central - mr.naive_product) > 0.03


def test_multi_match_multiplies_independent_matches():
    r = run("07_multi_match_treble.toml")[0]
    prod = 1.0
    for mr in r.matches:
        prod *= mr.p_central
    assert r.p_central == pytest.approx(prod)
    assert r.threshold == 0.05


def test_player_conservative_uses_lay_side():
    r = run("04b_player_with_exchange_reference.toml")[0]
    assert r.p_low < r.p_central < r.p_high
    assert r.confidence == "LOW"


def test_wording_mismatch_blocks_pricing():
    c = Config()
    d = {
        "wording": "Arsenal to win and over 2.5 goals", "odds": 3.4,
        "home": "Arsenal", "away": "Chelsea", "kickoff": "2026-12-13T17:30:00Z",
        "legs": ["home_win", "over_3.5"],
        "reference": {"source": "x", "timestamp": "2026-12-13T15:05:00Z",
                      "match_odds": {"home": 1.95, "draw": 3.8, "away": 4.1},
                      "totals": [{"line": 3.5, "over": 3.1, "under": 1.38}]},
    }
    r = evaluate(parse_bet(d, c.timezone), c, ASOF)
    assert r.decision == "CANNOT PRICE"


def test_model_refuses_inconsistent_references():
    c = Config()
    d = {
        "wording": "Arsenal to win and over 2.5 goals", "odds": 3.4,
        "home": "Arsenal", "away": "Chelsea", "kickoff": "2026-12-13T17:30:00Z",
        "legs": ["home_win", "over_2.5"],
        "reference": {"source": "x", "timestamp": "2026-12-13T15:05:00Z",
                      "match_odds": {"home": 1.95, "draw": 3.8, "away": 4.1},
                      "totals": [{"line": 2.5, "over": 1.87, "under": 2.03},
                                 {"line": 3.5, "over": 1.50, "under": 2.70}]},   # 3.5 line contradicts 2.5
    }
    r = evaluate(parse_bet(d, c.timezone), c, ASOF)
    assert r.decision == "CANNOT PRICE" and "can't reproduce" in r.reason


def test_ledger_log_and_settle(tmp_path):
    log = tmp_path / "bets.csv"
    c = Config(bankroll=1000)
    rs = run("01_single_home_win.toml")
    for r in rs:
        log_result(r, log, next_id(log))
    assert next_id(log) == "B0003"
    row = settle(log, "B0001", c, result="won", closing_fair_odds=1.90)
    assert float(row["pnl"]) == pytest.approx(20.0 * 1.3 * 0.98)
    assert float(row["clv_ev_pct"]) == pytest.approx(ev(1 / 1.90, 2.30, 0.02) * 100, abs=0.01)
    assert "Settled bets: 1" in summary(log)


def test_too_good_to_be_true_is_flagged():
    c = Config(bankroll=1000)
    d = {
        "wording": "Arsenal to win", "odds": 3.0,
        "home": "Arsenal", "away": "Chelsea", "kickoff": "2026-12-13T17:30:00Z",
        "legs": ["home_win"],
        "reference": {"source": "x", "timestamp": "2026-12-13T15:05:00Z",
                      "match_odds": {"home": 1.95, "draw": 3.8, "away": 4.1}},
    }
    r = evaluate(parse_bet(d, c.timezone), c, ASOF)
    assert r.decision == "BET"            # still a bet: boosts can be genuinely huge...
    assert r.confidence == "MEDIUM"       # ...but confidence drops
    assert r.biggest_risk.startswith("Misread bet")


def test_closing_file_gives_closing_fair_odds():
    from pricer.cli import closing_fair_odds_from_file
    c = Config()
    closing = closing_fair_odds_from_file(str(EX / "02_closing.toml"), c)
    opening = run("02_combo_win_and_over.toml")[0].fair_odds
    assert closing < opening    # the illustrative close shortened Arsenal and the over
