# Bet pricer: sceptical pricing of enhanced-odds football bets

Prices the "enhanced odds" specials on **Smarkets** and **Matchbook** against sharp reference prices,
then tries to find reasons **not** to bet. It only says BET when the edge survives the most pessimistic
reasonable reading of the data.

```
pip install -r requirements.txt
python -m pricer price examples/02_combo_win_and_over.toml --asof 2026-12-13T15:20:00Z --bankroll 1000 --no-log
python run_examples.py          # all worked examples -> examples/OUTPUT.txt
python -m pytest -q             # 74 tests
```

Run everything from this `bet-pricer/` folder.

## Daily use

1. Copy `bets/_template.toml`, fill in the offer and the sharp reference **with its timestamp**.
2. `python -m pricer price bets/<file>.toml`: prints the report and logs it to `logs/bets.csv`.
3. After the match: `python -m pricer settle B0007 --closing-fair-odds 2.95 --result won`
   (for combos: `--closing-file` with a copy of the bet file holding the kick-off reference prices).
4. `python -m pricer summary`: P&L and average closing-line value.

Set your `bankroll` in `config.toml` once (until then, stakes are shown as % of bankroll).

## Method

| Step | What happens | Sceptical twist |
|---|---|---|
| 1. Legs | Each leg is a code (`home_win`, `over_2.5`, `btts_yes`, player, market). The report prints every leg's settlement condition in plain English. | The wording is cross-checked against the legs. "Over 2.5" with an `over_3.5` leg, corners/cards/first-half/extra-time words with no leg for them, or "Chelsea to win" with `home_win` → **CANNOT PRICE**. |
| 2. Single market | Margin removed with power, multiplicative and Shin (plus exchange mid-price if back/lay given). All outcomes are required. | Central = power method; **the decision uses the worst method** for your selection. |
| 3. Same-match combos | Dixon-Coles fitted to 1X2 + over/under (+ Asian lines, + BTTS). Joint probability = sum of the score grid over the scores where every leg wins. **Never multiplied.** | rho is fitted to the prices. Then rho values from −0.20 to 0 and fit ±0.05 are tested with each de-vig method; every scenario that still matches the market within 1pp counts, and the decision uses the **lowest**. If the model can't reproduce the reference within 3pp → CANNOT PRICE. |
| 4. Player / corner / card legs | No reference → **CANNOT PRICE**. Player + result: anytime price → player's share of team goals inside the score grid. Corners/cards: priced only as a standalone market. | One-sided player prices can't be de-vigged: need both sides, exchange back **and** lay, or your explicit `assumed_margin_pct` (LOW confidence). Corners/cards combined with anything in the same match → CANNOT PRICE (correlated, no joint model). |
| 5. EV | `EV = p × (1 + (odds − 1) × 0.98) − 1`, shown for central and conservative p. | |
| 6. Decision | BET if **conservative** EV ≥ 2% (exact market de-vigged) or ≥ 5% (anything modelled, or multi-match). | Passing only on the central estimate = NO BET. |
| 7. Stake | Quarter Kelly on the conservative p, capped at 2% of bankroll, and at the offer's max stake. | |

Also checked: reference older than 60 min (15 min inside 2h of kick-off) or taken before team news
(about KO − 60 min) → **STALE**; kick-off passed or in-play reference → CANNOT PRICE; reference margin above 5%
(not sharp); EV above 25% (assume a misread: wording, settlement, max stake, paid-as-free-bet).

Different matches are treated as independent, so their probabilities multiply. A multi-match combo still uses the 5% bar,
because margin-removal errors compound.

## Output

Fair odds, EV %, break-even odds (EV = 0 after commission), the minimum odds needed to clear the threshold,
stake, decision (BET / NO BET / STALE / CANNOT PRICE), confidence (HIGH / MEDIUM / LOW, with the reasons it
was lowered), the **biggest risk** to the estimate (quantified where possible), and a **case against** list.
Every evaluation is logged, including passes.

## Logging and closing-line value (CLV)

`logs/bets.csv` has one row per evaluation. Passes are logged too, because the closing price on bets you
*skipped* tells you whether the filter is too strict.

**CLV-EV** = your bet's EV measured against the sharp book's **closing** fair price for the same selection.
Over a few hundred bets it's a far better test of edge than P&L, which is mostly noise.
"Closing odds" here means the de-vigged sharp price at kick-off, not the exchange's price for the boost.

If you use this in Claude Code on the web, commit `logs/bets.csv` after each session or it's lost with the container.

## Known limits (read before trusting it)

- Settlement rules are **assumed** to be 90 minutes plus stoppage time. Check each offer's terms, especially for
  player non-starters, own goals and abandoned matches.
- Without BTTS prices, rho rests mainly on the draw price (weakly identified). Supply BTTS when you can.
- Player model: each team goal is the player's with a fixed probability. It ignores minutes played (subs) and game state.
- Whole/quarter goal lines can be used in the *reference* (e.g. Asian 2.75) but not as bet legs.
- No first/last scorer, half-time, cards/corners combos, draw-no-bet or "to qualify" bets.
- The worked examples use **made-up prices**. They show how the tool behaves, not what is value today.
