"""Bet legs: what each one means, how it settles, how to price it.

Leg codes (strings), all settled on 90 minutes plus stoppage time:
    home_win  draw  away_win
    home_or_draw  away_or_draw  home_or_away        (double chance)
    over_2.5  under_2.5                             (any x.5 line)
    btts_yes  btts_no
    home_over_1.5  away_under_0.5                   (team goals, x.5 lines)
    home_clean_sheet  away_clean_sheet
    home_win_to_nil  away_win_to_nil
    home_ah_-1.5  away_ah_+1.5                      (half-line handicaps)
    cs_2-1                                          (correct score, home-away)

Leg tables:
    { type = "player_anytime", player = "Name", team = "home" | "away" }
    { type = "market", market = "<name in reference.markets>", selection = "<outcome>" }
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .errors import CannotPrice, InputError

Mask = Callable[[np.ndarray, np.ndarray], np.ndarray]

SUPPORTED_CODES = (
    "home_win, draw, away_win, home_or_draw, away_or_draw, home_or_away, over_X.5, under_X.5, "
    "btts_yes, btts_no, home_over_X.5, away_under_X.5, home_clean_sheet, away_clean_sheet, "
    "home_win_to_nil, away_win_to_nil, home_ah_-1.5, away_ah_+1.5, cs_H-A, "
    "{type='player_anytime',...}, {type='market',...}"
)

FT = "after 90 minutes plus stoppage time (extra time and penalties don't count)"


@dataclass
class Leg:
    code: str
    kind: str                    # score | player | market
    label: str                   # short: "Arsenal win"
    settlement: str              # plain-English settlement condition
    mask: Mask | None = None     # score legs: which (home, away) scores win
    direct: tuple[str, tuple[str, ...]] | None = None   # exact reference market, if one exists
    side: str | None = None      # player legs: home | away
    player: str | None = None
    market: str | None = None
    selection: str | None = None


def _half_line(text: str, code: str) -> float:
    line = float(text)
    if abs(line * 2 - round(line * 2)) > 1e-9 or round(line * 2) % 2 == 0:
        raise CannotPrice(
            f"leg '{code}': only half-goal lines (0.5, 1.5, 2.5 ...) are supported in bet legs; "
            "whole/quarter lines can push (refund) and need different maths"
        )
    return line


def _goals(n: float) -> str:
    k = int(n + 0.5)
    return f"{k}+ goals" if k != 1 else "1+ goal"


def parse_leg(spec, home: str, away: str) -> Leg:
    if isinstance(spec, dict):
        return _parse_table(spec, home, away)
    if not isinstance(spec, str):
        raise InputError(f"leg {spec!r}: expected a code string or a table")
    code = spec.strip().lower().replace(" ", "")
    team = {"home": home, "away": away}
    other = {"home": away, "away": home}

    if m := re.fullmatch(r"(home|away)_win", code):
        s = m[1]
        sign = 1 if s == "home" else -1
        return Leg(code, "score", f"{team[s]} win",
                   f"{team[s]} score more goals than {other[s]} {FT}.",
                   mask=lambda H, A, sign=sign: sign * (H - A) > 0,
                   direct=("match_odds", (s,)))
    if code == "draw":
        return Leg(code, "score", "Draw", f"Scores level {FT}.",
                   mask=lambda H, A: H == A, direct=("match_odds", ("draw",)))
    dc = {"home_or_draw": ("home", "draw"), "1x": ("home", "draw"),
          "away_or_draw": ("away", "draw"), "x2": ("away", "draw"),
          "home_or_away": ("home", "away"), "12": ("home", "away")}
    if code in dc:
        outs = dc[code]
        masks = {"home": lambda H, A: H > A, "away": lambda H, A: H < A, "draw": lambda H, A: H == A}
        names = {"home": home, "away": away, "draw": "draw"}
        lbl = f"{names[outs[0]]} or {names[outs[1]]}"
        return Leg(code, "score", lbl, f"Double chance: {lbl} {FT}.",
                   mask=lambda H, A, o=outs: masks[o[0]](H, A) | masks[o[1]](H, A),
                   direct=("match_odds", outs))
    if m := re.fullmatch(r"(over|under)_(\d+(?:\.\d+)?)", code):
        line = _half_line(m[2], code)
        if m[1] == "over":
            return Leg(code, "score", f"Over {line:g} goals",
                       f"{_goals(line)} in total {FT}. Own goals count.",
                       mask=lambda H, A, l=line: H + A > l, direct=(f"totals:{line:g}", ("over",)))
        return Leg(code, "score", f"Under {line:g} goals",
                   f"{int(line)} or fewer goals in total {FT}. Own goals count.",
                   mask=lambda H, A, l=line: H + A < l, direct=(f"totals:{line:g}", ("under",)))
    if m := re.fullmatch(r"btts_(yes|no)", code):
        if m[1] == "yes":
            return Leg(code, "score", "Both teams to score",
                       f"Both {home} and {away} score at least once {FT}. Own goals count for the team credited.",
                       mask=lambda H, A: (H > 0) & (A > 0), direct=("btts", ("yes",)))
        return Leg(code, "score", "Both teams to score: No",
                   f"At least one of {home} / {away} fails to score {FT}.",
                   mask=lambda H, A: (H == 0) | (A == 0), direct=("btts", ("no",)))
    if m := re.fullmatch(r"(home|away)_(over|under)_(\d+(?:\.\d+)?)", code):
        s, d = m[1], m[2]
        line = _half_line(m[3], code)
        pick = (lambda H, A: H) if s == "home" else (lambda H, A: A)
        if d == "over":
            return Leg(code, "score", f"{team[s]} over {line:g} goals",
                       f"{team[s]} score {_goals(line)} {FT}. Own goals by {other[s]} usually count for {team[s]}: CHECK.",
                       mask=lambda H, A, p=pick, l=line: p(H, A) > l)
        return Leg(code, "score", f"{team[s]} under {line:g} goals",
                   f"{team[s]} score {int(line)} or fewer {FT}.",
                   mask=lambda H, A, p=pick, l=line: p(H, A) < l)
    if m := re.fullmatch(r"(home|away)_clean_sheet", code):
        s = m[1]
        return Leg(code, "score", f"{team[s]} clean sheet", f"{other[s]} score 0 {FT}.",
                   mask=(lambda H, A: A == 0) if s == "home" else (lambda H, A: H == 0))
    if m := re.fullmatch(r"(home|away)_win_to_nil", code):
        s = m[1]
        return Leg(code, "score", f"{team[s]} win to nil",
                   f"{team[s]} win AND {other[s]} score 0 {FT}.",
                   mask=(lambda H, A: (H > A) & (A == 0)) if s == "home" else (lambda H, A: (A > H) & (H == 0)))
    if m := re.fullmatch(r"(home|away)_ah_([+-]?\d+(?:\.\d+)?)", code):
        s = m[1]
        h = float(m[2])
        _half_line(str(abs(h)), code)
        sign = 1 if s == "home" else -1
        # side covers if (its goals - other's goals) + h > 0
        need = -h  # margin must exceed this
        if h < 0:
            desc = f"{team[s]} win by {int(abs(h) + 0.5)} or more goals {FT}."
        else:
            desc = f"{team[s]} don't lose by {int(h + 0.5)} or more goals {FT}."
        return Leg(code, "score", f"{team[s]} {h:+g}", desc,
                   mask=lambda H, A, sg=sign, n=need: sg * (H - A) > n)
    if m := re.fullmatch(r"cs_(\d+)-(\d+)", code):
        h, a = int(m[1]), int(m[2])
        return Leg(code, "score", f"Correct score {h}-{a}",
                   f"Final score {home} {h}-{a} {away} {FT}.",
                   mask=lambda H, A, h=h, a=a: (H == h) & (A == a))

    # Recognisable but not priceable from a goals model
    if any(w in code for w in ("corner", "card", "booking")):
        raise CannotPrice(
            f"leg '{spec}': corner/card legs need a reference market with all outcomes. "
            "Add it under [reference.markets] and use {type='market', ...}."
        )
    if "scor" in code or "player" in code:
        raise CannotPrice(f"leg '{spec}': use {{ type = 'player_anytime', player = .., team = .. }} with a player reference price")
    if "half" in code or code.startswith(("ht_", "1h", "2h")):
        raise CannotPrice(f"leg '{spec}': half-time / single-half legs aren't supported by the full-time model")
    if "dnb" in code or "draw_no_bet" in code:
        raise CannotPrice(f"leg '{spec}': draw-no-bet has a refund outcome; not supported")
    raise CannotPrice(f"unknown leg code '{spec}'. Supported: {SUPPORTED_CODES}")


def _parse_table(spec: dict, home: str, away: str) -> Leg:
    t = spec.get("type")
    if t == "player_anytime":
        player, side = spec.get("player"), spec.get("team")
        if not player or side not in ("home", "away"):
            raise InputError(f"player leg {spec}: needs player = '..' and team = 'home' | 'away'")
        team = home if side == "home" else away
        return Leg(f"player:{player}", "player", f"{player} to score",
                   f"{player} ({team}) scores at least once {FT}. Own goals usually don't count. "
                   f"CHECK: what happens if {player} doesn't start or doesn't play (void leg, void bet, or loser)?",
                   direct=(f"player:{player}", ("yes",)), side=side, player=player)
    if t == "market":
        market, sel = spec.get("market"), spec.get("selection")
        if not market or not sel:
            raise InputError(f"market leg {spec}: needs market = '..' and selection = '..'")
        return Leg(f"market:{market}:{sel}", "market", f"{market}: {sel}",
                   "Settles under the bookmaker's own rules for this market. "
                   "CHECK what counts (90 mins only? which events?).",
                   direct=(f"market:{market}", (sel,)), market=market, selection=sel)
    raise InputError(f"leg table {spec}: type must be 'player_anytime' or 'market'")
