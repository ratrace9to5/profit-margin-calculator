"""Command line.

  python -m pricer price examples/02_combo_win_over.toml
  python -m pricer price my_bet.toml --bankroll 2000 --asof 2026-12-13T15:20:00+00:00
  python -m pricer settle B0003 --closing-fair-odds 2.95 --result won
  python -m pricer summary
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

from .betfile import load_bets, parse_time
from .config import load_config
from .engine import evaluate
from .errors import InputError
from .ledger import DEFAULT_LOG, log_result, next_id, settle, summary
from .report import render


def _short(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(Path.cwd()))
    except ValueError:
        return str(path)


def closing_fair_odds_from_file(path: str, cfg) -> float:
    """Re-price the bet with its closing reference; return central fair odds."""
    spec = load_bets(path, cfg.timezone)[0]
    asof = max(m.reference.timestamp for m in spec.matches)
    res = evaluate(spec, cfg, asof)
    if res.p_central is None:
        raise InputError(f"{path}: closing reference can't be priced: {res.reason}")
    return 1 / res.p_central


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pricer", description="Sceptical enhanced-odds bet pricer")
    ap.add_argument("--config", help="config file (default: config.toml next to the pricer folder)")
    ap.add_argument("--log", help=f"CSV log (default: {DEFAULT_LOG})")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("price", help="price one or more bet files")
    p.add_argument("files", nargs="+")
    p.add_argument("--bankroll", type=float, help="overrides config bankroll")
    p.add_argument("--asof", help="pricing time (default: now). For testing and replays.")
    p.add_argument("--no-log", action="store_true", help="what-if run: don't write to the CSV")

    s = sub.add_parser("settle", help="record closing price and/or result")
    s.add_argument("bet_id")
    s.add_argument("--closing-fair-odds", type=float,
                   help="fair (de-vigged) odds of the same selection from the sharp book at kick-off")
    s.add_argument("--closing-file",
                   help="copy of the bet file with the sharp reference at kick-off; fair odds are worked out "
                        "with the same method (use this for combos)")
    s.add_argument("--result", choices=["won", "lost", "void"])

    sub.add_parser("summary", help="P&L and CLV summary of the log")

    a = ap.parse_args(argv)
    try:
        cfg = load_config(a.config)
        log_path = Path(a.log) if a.log else DEFAULT_LOG

        if a.cmd == "price":
            if a.bankroll is not None:
                cfg.bankroll = a.bankroll
            asof = parse_time(a.asof, cfg.timezone, "--asof") if a.asof else datetime.now(timezone.utc)
            for f in a.files:
                for spec in load_bets(f, cfg.timezone):
                    res = evaluate(spec, cfg, asof)
                    bet_id = "" if a.no_log else next_id(log_path)
                    print(render(res, cfg, bet_id))
                    if not a.no_log:
                        log_result(res, log_path, bet_id)
                        print(f"Logged as {bet_id} -> {_short(log_path)}\n")
        elif a.cmd == "settle":
            if a.closing_fair_odds is None and a.closing_file is None and a.result is None:
                raise InputError("give --closing-fair-odds or --closing-file, and/or --result")
            if a.closing_fair_odds is not None and a.closing_file is not None:
                raise InputError("give --closing-fair-odds OR --closing-file, not both")
            closing = a.closing_fair_odds
            if a.closing_file:
                closing = closing_fair_odds_from_file(a.closing_file, cfg)
                print(f"Closing fair odds from {a.closing_file}: {closing:.3f}")
            row = settle(log_path, a.bet_id, cfg, a.result, closing)
            print(f"{row['bet_id']} {row['match']} @ {row['odds']}: closing fair {row['closing_fair_odds'] or '-'}, "
                  f"CLV-EV {row['clv_ev_pct'] or '-'}%, result {row['result'] or '-'}, P&L {row['pnl'] or '-'}")
        elif a.cmd == "summary":
            print(summary(log_path, _short(log_path)))
    except InputError as e:
        print(f"INPUT ERROR: {e}", file=sys.stderr)
        return 2
    return 0
