"""Plain-text report for one evaluated bet."""

from __future__ import annotations

import textwrap
from zoneinfo import ZoneInfo

from .config import Config
from .engine import BetResult

W = 78


def _t(dt, tz: str) -> str:
    return dt.astimezone(ZoneInfo(tz)).strftime("%a %d %b %Y %H:%M %Z")


def _wrap(text: str, indent: str = "  ", first: str | None = None) -> str:
    return textwrap.fill(text, W, initial_indent=first if first is not None else indent, subsequent_indent=indent)


def render(r: BetResult, cfg: Config, bet_id: str = "") -> str:
    s, tz, cur = r.spec, cfg.timezone, cfg.currency
    out = ["=" * W]
    head = f"BET {bet_id}  " if bet_id else "BET  "
    out.append(head + " + ".join(m.name for m in s.matches))
    out.append(f"Offer      {s.bookmaker or '?'}: \"{s.wording}\" @ {s.odds:g}"
               + (f"  (max stake {cur}{s.max_stake:g})" if s.max_stake is not None else ""))
    out.append(f"Priced at  {_t(r.asof, tz)}")
    for m in s.matches:
        comp = f" [{m.competition}]" if m.competition else ""
        mins = (m.kickoff - r.asof).total_seconds() / 60
        out.append(f"Kick-off   {m.name}{comp}: {_t(m.kickoff, tz)} ({mins / 60:.1f}h away)")
    out.append("-" * W)

    out.append("LEGS & SETTLEMENT")
    n = 1
    for name, legs in r.legs_display:
        for label, settlement in legs:
            out.append(_wrap(f"{label}: {settlement}", "     ", f"  {n}. "))
            n += 1
        if len(legs) > 1:
            out.append(_wrap(f"-> {name}: legs are in the same match, so they're correlated "
                             "and are never multiplied together.", "     "))
    if len(r.legs_display) > 1:
        out.append(_wrap("-> Different matches: treated as independent, so their probabilities multiply.", "     "))
    out.append("")
    if r.matches:
        out.append("REFERENCE")
        for mr in r.matches:
            rf = mr.spec.reference
            out.append(f"  {mr.spec.name}: {rf.source} @ {_t(rf.timestamp, tz)} ({mr.ref_age_min:.0f} min old)")
            for line in mr.ref_lines:
                out.append(_wrap(line, "      ", "    "))
            for line in mr.model_lines:
                out.append(_wrap(line, "      ", "    "))
    out.append("-" * W)

    if r.decision == "CANNOT PRICE":
        out.append("DECISION   CANNOT PRICE")
        for c in r.case_against:
            out.append(_wrap(c, "    ", "  - "))
        out.append("=" * W)
        return "\n".join(out)

    out.append("PRICE                    central     conservative")
    out.append(f"  Probability            {r.p_central:8.2%}     {r.p_low:8.2%}")
    out.append(f"  Fair odds              {r.fair_odds:8.2f}     {r.fair_odds_low:8.2f}")
    out.append(f"  Break-even odds        {r.breakeven_odds:8.2f}     {r.breakeven_odds_low:8.2f}   (EV = 0 after {cfg.commission:.0%} commission)")
    out.append(f"  EV at {s.odds:<6g}           {r.ev_central:+8.2%}     {r.ev_low:+8.2%}   (threshold {r.threshold:.0%}, "
               f"{'modelled/combo' if r.modelled else 'single market'})")
    out.append(f"  Min odds to BET                     {r.min_odds_to_bet:8.2f}")
    if r.decision == "BET":
        amt = f"{cur}{r.stake:.2f}" if r.stake is not None else "(amount: set bankroll)"
        out.append(f"  Stake                  {r.stake_pct:.2%} of bankroll -> {amt}")
        out.append(_wrap(f"({r.stake_note})", "      ", "      "))
    else:
        out.append("  Stake                  0")
    out.append("-" * W)
    out.append(f"DECISION   {r.decision}    Confidence: {r.confidence}")
    out.append(_wrap(r.reason, "           ", "           "))
    out.append(_wrap("Confidence: " + "; ".join(r.confidence_why) + ".", "           ", "           "))
    out.append(_wrap(r.biggest_risk, "           ", "BIGGEST RISK  "))
    out.append("CASE AGAINST")
    for c in r.case_against:
        out.append(_wrap(c, "    ", "  - "))
    out.append("=" * W)
    return "\n".join(out)
