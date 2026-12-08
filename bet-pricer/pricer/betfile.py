"""Read a bet file (TOML) into plain objects. See examples/ for the format."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from .devig import Devigged, Quote, devig_market, parse_quote
from .errors import CannotPrice, InputError


def parse_time(value, tz_name: str, where: str) -> datetime:
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str):
        try:
            dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError:
            raise InputError(f"{where}: can't read time {value!r}; use e.g. 2026-12-13T17:30:00+00:00")
    elif isinstance(value, date):
        raise InputError(f"{where}: needs a time as well as a date")
    else:
        raise InputError(f"{where}: missing or invalid time")
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=ZoneInfo(tz_name))   # naive -> configured zone (stated in the report)
    return dt.astimezone(timezone.utc)


@dataclass
class Reference:
    source: str
    timestamp: datetime
    naive_timestamp: bool
    markets: dict[str, Devigged] = field(default_factory=dict)   # key -> de-vigged market
    unpriceable: dict[str, str] = field(default_factory=dict)    # key -> why it can't be de-vigged

    def get(self, key: str) -> Devigged | None:
        if key in self.unpriceable:
            raise CannotPrice(self.unpriceable[key])
        return self.markets.get(key)

    @property
    def match_odds(self):
        return self.markets.get("match_odds")

    @property
    def totals(self) -> dict[str, Devigged]:
        return {k: v for k, v in self.markets.items() if k.startswith("totals:")}

    @property
    def asian(self) -> dict[str, Devigged]:
        return {k: v for k, v in self.markets.items() if k.startswith("ah:")}


@dataclass
class MatchSpec:
    home: str
    away: str
    kickoff: datetime
    naive_kickoff: bool
    competition: str
    legs: list
    reference: Reference

    @property
    def name(self) -> str:
        return f"{self.home} v {self.away}"


@dataclass
class BetSpec:
    wording: str
    odds: float
    bookmaker: str
    max_stake: float | None
    notes: str
    matches: list[MatchSpec]
    source_file: str = ""


def _req(d: dict, key: str, where: str):
    if key not in d:
        raise InputError(f"{where}: missing '{key}'")
    return d[key]


def _line_key(line) -> str:
    return f"{float(line):g}"


def _add(ref: Reference, key: str, name: str, quotes: dict[str, Quote], margin=None):
    try:
        ref.markets[key] = devig_market(name, quotes, margin)
    except CannotPrice as e:   # e.g. a one-sided player price: only fatal if a leg needs it
        ref.unpriceable[key] = str(e)


def parse_reference(d: dict, tz: str, where: str) -> Reference:
    ts_raw = _req(d, "timestamp", where)
    ref = Reference(source=str(_req(d, "source", where)), timestamp=parse_time(ts_raw, tz, f"{where}.timestamp"),
                    naive_timestamp=_is_naive(ts_raw))
    known = {"source", "timestamp", "match_odds", "totals", "btts", "asian_handicap", "players", "markets"}
    extra = set(d) - known
    if extra:
        raise InputError(f"{where}: unknown field(s) {sorted(extra)}; allowed: {sorted(known)}")

    if "match_odds" in d:
        mo = d["match_odds"]
        if set(mo) != {"home", "draw", "away"}:
            raise InputError(f"{where}.match_odds: need exactly home, draw and away (all outcomes)")
        _add(ref, "match_odds", "1X2",
             {k: parse_quote(mo[k], f"{where}.match_odds.{k}") for k in ("home", "draw", "away")})
    for i, t in enumerate(d.get("totals", [])):
        w = f"{where}.totals[{i}]"
        line = float(_req(t, "line", w))
        if set(t) != {"line", "over", "under"}:
            raise InputError(f"{w}: need line, over and under")
        _add(ref, f"totals:{_line_key(line)}", f"O/U {line:g}",
             {"over": parse_quote(t["over"], f"{w}.over"), "under": parse_quote(t["under"], f"{w}.under")})
    for i, t in enumerate(d.get("asian_handicap", [])):
        w = f"{where}.asian_handicap[{i}]"
        line = float(_req(t, "line", w))
        if set(t) != {"line", "home", "away"}:
            raise InputError(f"{w}: need line (home team's handicap), home and away")
        _add(ref, f"ah:{_line_key(line)}", f"AH home {line:+g}",
             {"home": parse_quote(t["home"], f"{w}.home"), "away": parse_quote(t["away"], f"{w}.away")})
    if "btts" in d:
        b = d["btts"]
        if set(b) != {"yes", "no"}:
            raise InputError(f"{where}.btts: need yes and no")
        _add(ref, "btts", "BTTS", {k: parse_quote(b[k], f"{where}.btts.{k}") for k in ("yes", "no")})
    for name, p in d.get("players", {}).items():
        w = f"{where}.players.{name}"
        margin = p.get("assumed_margin_pct")
        outs = {k: v for k, v in p.items() if k != "assumed_margin_pct"}
        if not set(outs) <= {"yes", "no"} or "yes" not in outs:
            raise InputError(f"{w}: give yes (and ideally no), or yes = {{ back = .., lay = .. }}")
        _add(ref, f"player:{name}", f"{name} to score",
             {k: parse_quote(v, f"{w}.{k}") for k, v in outs.items()}, margin)
    for name, m in d.get("markets", {}).items():
        w = f"{where}.markets.{name}"
        margin = m.get("assumed_margin_pct")
        outs = {k: v for k, v in m.items() if k != "assumed_margin_pct"}
        _add(ref, f"market:{name}", name, {k: parse_quote(v, f"{w}.{k}") for k, v in outs.items()}, margin)
    return ref


def parse_naive(s: str) -> bool:
    try:
        return datetime.fromisoformat(s.strip().replace("Z", "+00:00")).tzinfo is None
    except ValueError:
        return False


def _is_naive(v) -> bool:
    if isinstance(v, datetime):
        return v.tzinfo is None
    return isinstance(v, str) and parse_naive(v)


def parse_match(d: dict, tz: str, where: str) -> MatchSpec:
    ko_raw = _req(d, "kickoff", where)
    legs = _req(d, "legs", where)
    if not isinstance(legs, list) or not legs:
        raise InputError(f"{where}: legs must be a non-empty list")
    return MatchSpec(
        home=str(_req(d, "home", where)),
        away=str(_req(d, "away", where)),
        kickoff=parse_time(ko_raw, tz, f"{where}.kickoff"),
        naive_kickoff=_is_naive(ko_raw),
        competition=str(d.get("competition", "")),
        legs=legs,
        reference=parse_reference(_req(d, "reference", where), tz, f"{where}.reference"),
    )


MATCH_KEYS = {"home", "away", "kickoff", "competition", "legs", "reference"}
BET_KEYS = {"wording", "odds", "bookmaker", "max_stake", "notes", "matches"}


def parse_bet(d: dict, tz: str, where: str = "bet") -> BetSpec:
    extra = set(d) - MATCH_KEYS - BET_KEYS
    if extra:
        raise InputError(f"{where}: unknown field(s) {sorted(extra)}")
    odds = float(_req(d, "odds", where))
    if odds <= 1.0:
        raise InputError(f"{where}: odds must be above 1.0")
    if "matches" in d:
        if set(d) & MATCH_KEYS:
            raise InputError(f"{where}: use either [[matches]] or top-level match fields, not both")
        matches = [parse_match(m, tz, f"{where}.matches[{i}]") for i, m in enumerate(d["matches"])]
    else:
        matches = [parse_match({k: d[k] for k in MATCH_KEYS if k in d}, tz, where)]
    ms = d.get("max_stake")
    return BetSpec(
        wording=str(_req(d, "wording", where)),
        odds=odds,
        bookmaker=str(d.get("bookmaker", "")),
        max_stake=float(ms) if ms is not None else None,
        notes=str(d.get("notes", "")),
        matches=matches,
    )


def load_bets(path: str | Path, tz: str) -> list[BetSpec]:
    p = Path(path)
    try:
        with open(p, "rb") as fh:
            data = tomllib.load(fh)
    except FileNotFoundError:
        raise InputError(f"bet file not found: {p}")
    except tomllib.TOMLDecodeError as e:
        raise InputError(f"{p}: not valid TOML ({e})")
    if "bets" in data:
        bets = [parse_bet(b, tz, f"bets[{i}]") for i, b in enumerate(data["bets"])]
    else:
        bets = [parse_bet(data, tz)]
    for b in bets:
        b.source_file = str(p)
    return bets
