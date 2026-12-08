"""Sceptical checks: stale prices, and bet wording that the legs don't cover."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta

from .config import Config
from .errors import CannotPrice
from .legs import Leg


@dataclass
class Flag:
    level: str   # HARD (blocks BET) | WARN (lowers confidence)
    text: str


def time_checks(ref_ts: datetime, kickoff: datetime, asof: datetime, cfg: Config, label: str) -> tuple[list[Flag], float]:
    """Returns flags and the reference age in minutes. Raises CannotPrice for impossible timing."""
    if asof >= kickoff:
        raise CannotPrice(f"{label}: already kicked off at the pricing time; pre-match references no longer apply")
    if ref_ts >= kickoff:
        raise CannotPrice(f"{label}: reference timestamp is at/after kick-off, so it's an in-play price")
    if ref_ts > asof + timedelta(minutes=1):
        raise CannotPrice(f"{label}: reference timestamp is in the future relative to pricing time; check the time zone")

    flags: list[Flag] = []
    age = (asof - ref_ts).total_seconds() / 60
    to_ko = (kickoff - asof).total_seconds() / 60
    limit = cfg.stale_minutes_near_ko if to_ko <= cfg.near_ko_window_minutes else cfg.stale_minutes
    lineups = kickoff - timedelta(minutes=cfg.lineups_minutes_before_ko)

    if age > limit:
        flags.append(Flag("HARD", f"{label}: reference is {age:.0f} min old (limit {limit:.0f} min "
                                  f"with {to_ko:.0f} min to kick-off). Refresh it."))
    elif ref_ts < lineups <= asof:
        flags.append(Flag("HARD", f"{label}: team news (~{cfg.lineups_minutes_before_ko:.0f} min before KO) has come "
                                  "out since the reference was taken. Refresh it."))
    elif age > limit / 2:
        flags.append(Flag("WARN", f"{label}: reference is {age:.0f} min old; re-check before placing."))
    return flags, age


# ---------------------------------------------------------------- wording

_HALF = r"\b(1st|first|2nd|second)[ -]half\b|half[ -]time|\bht\b"
_BEYOND_90 = r"extra[ -]time|penalt(y|ies) shoot|to qualify|to progress|to advance|to lift|win the (cup|tie|trophy)"
_NOT_ANYTIME = r"first goal ?scorer|first scorer|score first|last goal ?scorer|2\+ goals|\bbrace\b|hat[- ]?trick|score 2 or more|score two or more"
_PLAYER = r"to score|goal ?scorer|anytime|\bscorer\b"
_PROPS = r"\bshots?\b|on target|\bassists?\b|tackles?|fouls?|offsides?|\bsaves?\b"


def wording_checks(wording: str, legs_by_match: list[tuple[str, str, list[Leg]]]) -> list[Flag]:
    """legs_by_match: [(home, away, legs)]. HARD = the legs miss something the wording says."""
    w = " " + wording.lower() + " "
    all_legs = [l for _, _, ls in legs_by_match for l in ls]
    codes = {l.code for l in all_legs}
    market_text = " ".join((l.market or "") + " " + (l.selection or "") for l in all_legs if l.kind == "market").lower()
    has_market = any(l.kind == "market" for l in all_legs)
    has_player = any(l.kind == "player" for l in all_legs)
    flags: list[Flag] = []

    def hard(msg):
        flags.append(Flag("HARD", f"Wording vs legs: {msg}"))

    if re.search(_HALF, w) and not has_market:
        hard("wording refers to a half/half-time, but the legs are full-time")
    if re.search(_BEYOND_90, w):
        hard("wording suggests settlement beyond 90 minutes (extra time / qualify); the model is 90-minute only")
    if "draw no bet" in w:
        hard("draw-no-bet has a refund outcome; not supported")
    if re.search(r"corner", w) and "corner" not in market_text:
        hard("wording mentions corners but no corner leg is priced")
    if re.search(r"\bcards?\b|booking|booked|sent off", w) and not re.search(r"card|booking", market_text):
        hard("wording mentions cards/bookings but no card leg is priced")
    if re.search(_PROPS, w) and not has_market:
        hard("wording mentions a player/stat prop (shots, assists...) that no leg covers")
    if re.search(_NOT_ANYTIME, w):
        hard("wording is a first/last scorer or 2+ goals bet; only 'anytime scorer' is supported")
    w_no_btts = re.sub(r"both teams to score", "", w)
    if re.search(_PLAYER, w_no_btts) and not has_player:
        hard("wording mentions a goalscorer but there's no player leg")
    if re.search(r"both teams (to )?score|\bbtts\b", w) and not codes & {"btts_yes", "btts_no"}:
        hard("wording mentions both teams to score but there's no btts leg")
    if "to nil" in w and not any("to_nil" in c for c in codes):
        hard("wording says 'to nil' but there's no win_to_nil leg")

    for m in re.finditer(r"\b(over|under)\s+(\d+(?:\.\d+)?)", w):
        d, line = m[1], float(m[2])
        ok = any(re.fullmatch(rf"(home_|away_)?{d}_{line:g}", c) for c in codes) or f"{line:g}" in market_text
        if not ok:
            hard(f"wording says '{d} {line:g}' but no leg has that line")

    for home, away, legs in legs_by_match:
        cs = {l.code for l in legs}
        for team, side in ((home, "home"), (away, "away")):
            t = re.escape(team.lower())
            if re.search(rf"{t}\s+(to\s+)?(win|beat)", w):
                fam = {f"{side}_win", f"{side}_win_to_nil"}
                if not (cs & fam or any(c.startswith(f"{side}_ah_-") for c in cs)):
                    hard(f"wording says {team} to win but there's no {side}_win leg")
        for code, side_team in (("home_win", home), ("away_win", away)):
            if code in cs and side_team.lower() not in w:
                flags.append(Flag("WARN", f"Wording vs legs: leg {code} ({side_team}) but the wording doesn't name {side_team}; check home/away"))
    return flags
