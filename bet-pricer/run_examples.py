"""Run every worked example, log them to logs/examples.csv, then settle one.

    python run_examples.py            (prints everything; writes examples/OUTPUT.txt)

Pricing times are fixed (--asof) so the output is reproducible.
Bankroll is an illustrative 1,000.
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOG = HERE / "logs" / "examples.csv"
RUNS = [
    ("01_single_home_win.toml", "2026-12-13T15:20:00Z"),
    ("02_combo_win_and_over.toml", "2026-12-13T15:20:00Z"),
    ("03_combo_win_and_btts.toml", "2026-12-13T15:20:00Z"),
    ("04a_player_no_reference.toml", "2026-12-13T15:20:00Z"),
    ("04b_player_with_exchange_reference.toml", "2026-12-13T15:20:00Z"),
    ("05a_corners_combo.toml", "2026-12-13T15:20:00Z"),
    ("05b_corners_single.toml", "2026-12-13T15:20:00Z"),
    ("06_stale_reference.toml", "2026-12-13T16:35:00Z"),
    ("07_multi_match_treble.toml", "2026-12-13T15:20:00Z"),
]


def cli(*args: str) -> str:
    out = subprocess.run([sys.executable, "-m", "pricer", "--log", str(LOG), *args],
                         cwd=HERE, capture_output=True, text=True, check=True)
    return out.stdout


def main() -> None:
    LOG.unlink(missing_ok=True)
    text = ["WORKED EXAMPLES: ILLUSTRATIVE PRICES ONLY, NOT REAL MARKET DATA. Bankroll 1,000 (illustrative).\n"]
    for f, asof in RUNS:
        text.append(f"$ python -m pricer price examples/{f} --asof {asof} --bankroll 1000\n")
        text.append(cli("price", f"examples/{f}", "--asof", asof, "--bankroll", "1000"))
    text.append("--- after the match: record closing fair odds and the result ---\n")
    text.append("$ python -m pricer settle B0001 --closing-fair-odds 1.92 --result won\n")
    text.append(cli("settle", "B0001", "--closing-fair-odds", "1.92", "--result", "won"))
    text.append("$ python -m pricer settle B0002 --closing-fair-odds 4.40\n")
    text.append(cli("settle", "B0002", "--closing-fair-odds", "4.40"))
    text.append("$ python -m pricer settle B0003 --closing-file examples/02_closing.toml --result lost\n")
    text.append(cli("settle", "B0003", "--closing-file", "examples/02_closing.toml", "--result", "lost"))
    text.append("$ python -m pricer summary\n")
    text.append(cli("summary"))
    out = "\n".join(text)
    (HERE / "examples" / "OUTPUT.txt").write_text(out, encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
