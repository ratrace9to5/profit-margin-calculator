"""CSV log of every evaluation, including passes and CANNOT PRICE.

Passes are logged on purpose: recording the closing price on bets you
skipped tells you whether the filter is too strict or too loose.

After the match, fill in closing_fair_odds (fair odds of the SAME
selection from the sharp book at kick-off) and result. `settle` does
it for you and works out CLV and P&L.

CLV (closing-line value) = EV of your bet measured against the closing
fair price. Over a few hundred bets it says far more about your edge
than P&L does, because results are mostly noise.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path

from .config import Config
from .engine import BetResult, ev
from .errors import InputError

DEFAULT_LOG = Path(__file__).resolve().parent.parent / "logs" / "bets.csv"

COLUMNS = [
    "bet_id", "logged_at_utc", "bookmaker", "match", "competition", "kickoff_utc", "wording", "legs",
    "odds", "max_stake", "ref_source", "ref_time_utc", "ref_age_min",
    "p_central", "p_conservative", "fair_odds", "breakeven_odds", "min_odds_to_bet",
    "ev_central_pct", "ev_conservative_pct", "threshold_pct", "decision", "confidence",
    "stake_pct", "stake", "biggest_risk", "flags", "reason",
    # filled in after the match
    "closing_fair_odds", "clv_ev_pct", "result", "pnl", "settled_at_utc",
]


def _f(x, nd=4):
    return "" if x is None else f"{x:.{nd}f}"


def _read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def next_id(path: Path) -> str:
    rows = _read(path)
    nums = [int(r["bet_id"][1:]) for r in rows if r.get("bet_id", "").startswith("B") and r["bet_id"][1:].isdigit()]
    return f"B{(max(nums) + 1) if nums else 1:04d}"


def log_result(r: BetResult, path: Path, bet_id: str) -> None:
    s = r.spec
    rows = _read(path)
    legs = " | ".join(f"{mr.spec.name}: " + " & ".join(l.label for l in mr.legs) for mr in r.matches) or \
           " | ".join(f"{m.name}: {m.legs}" for m in s.matches)
    rows.append({
        "bet_id": bet_id,
        "logged_at_utc": r.asof.astimezone(timezone.utc).isoformat(timespec="seconds"),
        "bookmaker": s.bookmaker,
        "match": " + ".join(m.name for m in s.matches),
        "competition": " + ".join(m.competition for m in s.matches if m.competition),
        "kickoff_utc": " + ".join(m.kickoff.isoformat(timespec="minutes") for m in s.matches),
        "wording": s.wording,
        "legs": legs,
        "odds": f"{s.odds:g}",
        "max_stake": "" if s.max_stake is None else f"{s.max_stake:g}",
        "ref_source": " + ".join(m.reference.source for m in s.matches),
        "ref_time_utc": " + ".join(m.reference.timestamp.isoformat(timespec="minutes") for m in s.matches),
        "ref_age_min": " + ".join(f"{mr.ref_age_min:.0f}" for mr in r.matches),
        "p_central": _f(r.p_central),
        "p_conservative": _f(r.p_low),
        "fair_odds": _f(r.fair_odds, 3),
        "breakeven_odds": _f(r.breakeven_odds, 3),
        "min_odds_to_bet": _f(r.min_odds_to_bet, 3),
        "ev_central_pct": _f(r.ev_central * 100 if r.ev_central is not None else None, 2),
        "ev_conservative_pct": _f(r.ev_low * 100 if r.ev_low is not None else None, 2),
        "threshold_pct": _f(r.threshold * 100 if r.threshold else None, 1),
        "decision": r.decision,
        "confidence": r.confidence,
        "stake_pct": _f(r.stake_pct * 100, 2),
        "stake": _f(r.stake, 2),
        "biggest_risk": r.biggest_risk,
        "flags": " || ".join(f"{f.level}: {f.text}" for f in r.flags),
        "reason": r.reason,
    })
    _write(path, rows)


def settle(path: Path, bet_id: str, cfg: Config, result: str | None = None,
           closing_fair_odds: float | None = None) -> dict:
    rows = _read(path)
    match = [r for r in rows if r["bet_id"] == bet_id]
    if not match:
        raise InputError(f"{bet_id} not found in {path}")
    row = match[0]
    odds = float(row["odds"])
    if closing_fair_odds is not None:
        if closing_fair_odds <= 1:
            raise InputError("closing fair odds must be above 1.0")
        row["closing_fair_odds"] = f"{closing_fair_odds:.3f}"
        row["clv_ev_pct"] = f"{ev(1 / closing_fair_odds, odds, cfg.commission) * 100:.2f}"
    if result is not None:
        result = result.lower()
        if result not in ("won", "lost", "void"):
            raise InputError("result must be won, lost or void")
        row["result"] = result
        stake = float(row["stake"]) if row["stake"] else 0.0
        pnl = {"won": stake * (odds - 1) * (1 - cfg.commission), "lost": -stake, "void": 0.0}[result]
        row["pnl"] = f"{pnl:.2f}"
    row["settled_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    _write(path, rows)
    return row


def summary(path: Path, shown_as: str | None = None) -> str:
    rows = _read(path)
    shown_as = shown_as or str(path)
    if not rows:
        return f"No bets logged yet ({shown_as})."
    bets = [r for r in rows if r["decision"] == "BET"]
    settled = [r for r in bets if r["result"]]
    staked = sum(float(r["stake"] or 0) for r in settled)
    pnl = sum(float(r["pnl"] or 0) for r in settled)
    clv = [float(r["clv_ev_pct"]) for r in bets if r["clv_ev_pct"]]
    clv_pass = [float(r["clv_ev_pct"]) for r in rows if r["decision"] == "NO BET" and r["clv_ev_pct"]]
    exp = sum(float(r["stake"] or 0) * float(r["ev_conservative_pct"] or 0) / 100 for r in settled)
    by = {}
    for r in rows:
        by[r["decision"]] = by.get(r["decision"], 0) + 1
    lines = [
        f"Log: {shown_as}",
        "Evaluated: " + ", ".join(f"{k} {v}" for k, v in sorted(by.items())),
        f"Settled bets: {len(settled)}  staked {staked:.2f}  P&L {pnl:+.2f}  "
        f"(expected at entry {exp:+.2f})" + (f"  ROI {pnl / staked:+.1%}" if staked else ""),
    ]
    if clv:
        lines.append(f"Avg CLV-EV on BETs: {sum(clv) / len(clv):+.2f}% over {len(clv)}  (the number that matters)")
    if clv_pass:
        lines.append(f"Avg CLV-EV on NO BETs: {sum(clv_pass) / len(clv_pass):+.2f}% over {len(clv_pass)}  "
                     "(if this is high, the filter is too strict)")
    return "\n".join(lines)
