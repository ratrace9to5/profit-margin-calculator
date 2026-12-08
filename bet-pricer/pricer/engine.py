"""Price one match's legs, then the whole bet, then decide.

Per match, the probability that every leg on that match wins:
  * one leg with an exact reference market  -> de-vig that market (direct)
  * anything else (combos, win-to-nil, player + result) -> Dixon-Coles
  * corner/card/other "market" legs: direct only, never combined, since
    there's no joint model for corners/cards and goals.

Across matches: multiply (different matches are treated as independent).

Every probability comes as a band (low / central / high) across de-vig
methods and Dixon-Coles rho scenarios. The decision uses LOW.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from . import dixon_coles as dc
from .betfile import BetSpec, MatchSpec, Reference
from .checks import Flag, time_checks, wording_checks
from .config import Config
from .errors import CannotPrice
from .legs import Leg, parse_leg


# ------------------------------------------------------------------ results

@dataclass
class MatchResult:
    spec: MatchSpec
    legs: list[Leg]
    mode: str = ""                       # direct | model
    p_central: float = 0.0
    p_low: float = 0.0
    p_high: float = 0.0
    ref_lines: list[str] = field(default_factory=list)
    model_lines: list[str] = field(default_factory=list)
    flags: list[Flag] = field(default_factory=list)
    spreads: dict[str, float] = field(default_factory=dict)   # source -> probability spread
    naive_product: float | None = None
    fit_err_pp: float | None = None
    ref_age_min: float = 0.0
    uses_player_model: bool = False
    uses_assumed_margin: bool = False
    max_overround: float = 0.0


@dataclass
class BetResult:
    spec: BetSpec
    asof: datetime
    matches: list[MatchResult] = field(default_factory=list)
    decision: str = ""                   # BET | NO BET | STALE | CANNOT PRICE
    reason: str = ""
    combo: bool = False
    modelled: bool = False
    threshold: float = 0.0
    p_central: float | None = None
    p_low: float | None = None
    p_high: float | None = None
    ev_central: float | None = None
    ev_low: float | None = None
    fair_odds: float | None = None
    fair_odds_low: float | None = None
    breakeven_odds: float | None = None
    breakeven_odds_low: float | None = None
    min_odds_to_bet: float | None = None
    cushion_pp: float | None = None
    kelly_full: float = 0.0
    stake_pct: float = 0.0
    stake: float | None = None
    stake_note: str = ""
    exp_profit: float | None = None
    confidence: str = "n/a"
    confidence_why: list[str] = field(default_factory=list)
    biggest_risk: str = ""
    case_against: list[str] = field(default_factory=list)
    flags: list[Flag] = field(default_factory=list)
    legs_display: list[tuple[str, list[tuple[str, str]]]] = field(default_factory=list)


# ------------------------------------------------------------------ maths

def ev(p: float, odds: float, commission: float) -> float:
    """EV per unit staked: p * (1 + (odds - 1) * (1 - c)) - 1."""
    return p * (1 + (odds - 1) * (1 - commission)) - 1


def odds_for_ev(p: float, target_ev: float, commission: float) -> float:
    """Smallest odds giving EV >= target. target 0 = break-even odds."""
    return 1 + ((1 + target_ev) / p - 1) / (1 - commission)


def kelly(p: float, odds: float, commission: float) -> float:
    """Full Kelly fraction with commission on winnings (0 if no edge)."""
    b = (odds - 1) * (1 - commission)
    return max(0.0, (p * (b + 1) - 1) / b)


# ------------------------------------------------------------------ one match

def _direct(m: MatchSpec, leg: Leg, res: MatchResult) -> bool:
    key, outs = leg.direct
    mk = m.reference.get(key)     # raises CannotPrice if present but one-sided
    if mk is None:
        return False
    lo, c, hi = mk.band(outs)
    res.mode = "direct"
    res.p_low, res.p_central, res.p_high = lo, c, hi
    res.spreads["de-vig method"] = hi - lo
    res.ref_lines.append(mk.describe())
    res.uses_assumed_margin = mk.kind == "assumed-margin"
    if mk.kind == "exchange-binary":
        res.ref_lines.append("  (exchange back/lay: central = midpoint, conservative = lay side)")
    if mk.overround is not None:
        res.max_overround = mk.overround
    return True


def H_A(g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return dc.axes(g.shape[0])


def _targets(ref: Reference, method: str) -> list[dc.Target]:
    """Every de-vigged reference outcome the model must reproduce, for one de-vig method."""
    t: list[dc.Target] = []
    mo = ref.match_odds
    me = mo.method_for(method)
    t.append(("1X2 home", lambda g: float(np.tril(g, -1).sum()), mo.prob(["home"], me)))   # rows = home goals
    t.append(("1X2 draw", lambda g: float(np.trace(g)), mo.prob(["draw"], me)))
    t.append(("1X2 away", lambda g: float(np.triu(g, 1).sum()), mo.prob(["away"], me)))
    for key, mk in ref.totals.items():
        line = float(key.split(":")[1])
        me = mk.method_for(method)

        def f_over(g, line=line):
            H, A = H_A(g)
            return dc.asian_over_share(g, H + A, line)
        t.append((f"O/U {line:g} over", f_over, mk.prob(["over"], me)))
    for key, mk in ref.asian.items():
        line = float(key.split(":")[1])
        me = mk.method_for(method)

        def f_ah(g, line=line):
            H, A = H_A(g)
            return dc.asian_over_share(g, H - A, -line)   # home covers if H - A > -line
        t.append((f"AH home {line:+g}", f_ah, mk.prob(["home"], me)))
    bt = ref.markets.get("btts")
    if bt:
        me = bt.method_for(method)

        def f_btts(g):
            return float(g[1:, 1:].sum())
        t.append(("BTTS yes", f_btts, bt.prob(["yes"], me)))
    return t


def _player_share(team_goals: np.ndarray, p_player: float, name: str) -> float:
    """Share s of team goals scored by the player, so that
    sum_k P(team scores k) * (1 - (1 - s)^k) = p_player."""
    k = np.arange(len(team_goals))
    f = lambda s: float((team_goals * (1 - (1 - s) ** k)).sum()) - p_player
    if f(1.0) < 0:
        raise CannotPrice(
            f"{name}: anytime-scorer price ({p_player:.1%}) is higher than the chance the player's team scores "
            f"at all ({f(1.0) + p_player:.1%}). The references are inconsistent."
        )
    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    return (lo + hi) / 2


def _joint(grid: np.ndarray, legs: list[Leg], player_probs: dict[str, float]) -> tuple[float, list[float]]:
    """P(all legs) on the grid, plus each leg's own marginal (for the 'naive product')."""
    H, A = dc.axes(grid.shape[0])
    w = grid.copy()
    marg = []
    for leg in legs:
        if leg.kind == "score":
            mk = leg.mask(H, A)
            w = w * mk
            marg.append(float(grid[mk].sum()))
        else:  # player
            team_goals = grid.sum(axis=1) if leg.side == "home" else grid.sum(axis=0)
            s = _player_share(team_goals, player_probs[leg.player], leg.player)
            k = H if leg.side == "home" else A
            w = w * (1 - (1 - s) ** k)
            marg.append(player_probs[leg.player])
    return float(w.sum()), marg


def _model(m: MatchSpec, legs: list[Leg], res: MatchResult, cfg: Config) -> None:
    ref = m.reference
    if ref.match_odds is None or not (ref.totals or ref.asian):
        raise CannotPrice(
            f"{m.name}: these legs need the Dixon-Coles model, which needs a full 1X2 AND at least one "
            "over/under (or Asian handicap) reference with all outcomes"
        )
    if not ref.totals:
        raise CannotPrice(f"{m.name}: need at least one over/under line to pin down total goals")
    sides = [l.side for l in legs if l.kind == "player"]
    if len(sides) != len(set(sides)):
        raise CannotPrice(f"{m.name}: two players from the same team in one bet isn't supported")

    player_mk = {}
    for l in legs:
        if l.kind == "player":
            mk = ref.get(l.direct[0])
            if mk is None:
                raise CannotPrice(f"{l.label}: no reference price for this player. Player legs need one.")
            player_mk[l.player] = mk
            res.uses_player_model = True
            res.uses_assumed_margin |= mk.kind == "assumed-margin"

    methods = list(dict.fromkeys([ref.match_odds.central, *ref.match_odds.methods]))
    has_btts = "btts" in ref.markets
    names = list(player_mk)
    # every way of reading each player's price (e.g. exchange mid / lay / back), central first
    player_combos = list(itertools.product(
        *[list(dict.fromkeys([player_mk[n].central, *player_mk[n].methods])) for n in names])) or [()]
    scen: dict[tuple, tuple[float, dc.Fit, list[float]]] = {}

    def add(meth: str, tag: str, f: dc.Fit) -> None:
        for combo in player_combos:
            pp = {n: player_mk[n].prob(["yes"], pm) for n, pm in zip(names, combo)}
            p, marg = _joint(f.grid, legs, pp)
            scen[(meth, tag, combo)] = (p, f, marg)

    for meth in methods:
        targets = _targets(ref, meth)
        free = dc.fit(targets, None, cfg.max_goals)          # lam, mu AND rho fitted to the market
        add(meth, "fit", free)
        lo_b, hi_b = dc.RHO_FIT_BOUNDS
        rhos = sorted({round(r, 4) for r in [*cfg.rho_sweep, free.rho - cfg.rho_fit_band, free.rho + cfg.rho_fit_band]
                       if lo_b <= r <= hi_b})
        for r in rhos:
            add(meth, f"{r:+.4f}", dc.fit(targets, r, cfg.max_goals))

    central_key = (methods[0], "fit", player_combos[0])
    p_c, f_c, marg_c = scen[central_key]
    if f_c.max_err_pp > cfg.fit_refuse_pp:
        raise CannotPrice(
            f"{m.name}: the model can't reproduce the reference prices (max error {f_c.max_err_pp:.1f}pp). "
            "References are inconsistent (mixed times/books?) or this match isn't Poisson-like."
        )
    # Keep only scenarios that still reproduce the market about as well as the best fit:
    # a rho the prices rule out shouldn't drive the decision.
    tol = max(cfg.fit_warn_pp, f_c.max_err_pp)
    usable = {k: v for k, v in scen.items() if v[1].max_err_pp <= tol + 1e-9}
    excluded = len({k[:2] for k in scen}) - len({k[:2] for k in usable})
    ps = [v[0] for v in usable.values()]
    kept_rhos = sorted({v[1].rho for v in usable.values()})

    res.mode = "model"
    res.p_central, res.p_low, res.p_high = p_c, min(ps), max(ps)
    res.fit_err_pp = f_c.max_err_pp
    cm, _, cc = central_key
    by_rho = [v[0] for k, v in usable.items() if k[0] == cm and k[2] == cc]
    by_meth = [v[0] for k, v in usable.items() if k[1] == "fit" and k[2] == cc]
    res.spreads["Dixon-Coles rho"] = max(by_rho) - min(by_rho)
    res.spreads["de-vig method"] = max(by_meth) - min(by_meth)
    if names:
        by_pl = [v[0] for k, v in usable.items() if k[0] == cm and k[1] == "fit"]
        res.spreads["player price (back/lay or de-vig)"] = max(by_pl) - min(by_pl)
    if len(legs) > 1:
        res.naive_product = float(np.prod(marg_c))

    for mk in [ref.match_odds, *ref.totals.values(), *ref.asian.values(), ref.markets.get("btts"), *player_mk.values()]:
        if mk is not None:
            res.ref_lines.append(mk.describe())
            if mk.overround is not None:
                res.max_overround = max(res.max_overround, mk.overround)

    how = ("fitted; BTTS prices pin it down" if has_btts
           else "fitted, but WEAKLY: without BTTS it rests mostly on the draw price")
    res.model_lines.append(f"Dixon-Coles: home goals {f_c.lam:.2f}, away goals {f_c.mu:.2f}, rho {f_c.rho:+.3f} ({how})")
    res.model_lines.append(f"Fit to market: max error {f_c.max_err_pp:.2f}pp  "
                           + "  ".join(f"[{lbl} {mod:.1%} v {mkt:.1%}]" for lbl, mod, mkt in f_c.residuals))
    res.model_lines.append(
        f"Uncertainty: {len(usable)} scenarios (de-vig method x rho {kept_rhos[0]:+.2f} to {kept_rhos[-1]:+.2f}"
        + (" x player price" if names else "") + f") fit the market within {tol:.1f}pp: "
        f"joint p {res.p_low:.2%} to {res.p_high:.2%}"
        + (f"; {excluded} fits ruled out by the prices" if excluded else ""))
    if not has_btts:
        res.flags.append(Flag("WARN", f"{m.name}: rho is weakly identified (no BTTS reference). Add BTTS prices to pin it down."))
    if any(abs(f_c.rho - b) < 1e-3 for b in dc.RHO_FIT_BOUNDS):
        res.flags.append(Flag("WARN", f"{m.name}: fitted rho hit its bound ({f_c.rho:+.2f}); the model is strained"))
    if res.uses_player_model:
        res.model_lines.append("Player: anytime price converted to the player's share of team goals; "
                               "each team goal is assumed to be theirs with that probability, independently")
    if f_c.max_err_pp > cfg.fit_warn_pp:
        res.flags.append(Flag("WARN", f"{m.name}: model misfits the market by up to {f_c.max_err_pp:.1f}pp"))


def price_match(m: MatchSpec, cfg: Config, asof: datetime) -> MatchResult:
    legs = [parse_leg(s, m.home, m.away) for s in m.legs]
    res = MatchResult(spec=m, legs=legs)
    flags, age = time_checks(m.reference.timestamp, m.kickoff, asof, cfg, m.name)
    res.flags += flags
    res.ref_age_min = age
    if m.reference.naive_timestamp or m.naive_kickoff:
        res.flags.append(Flag("WARN", f"{m.name}: time(s) given without a time zone; read as {cfg.timezone}"))

    market_legs = [l for l in legs if l.kind == "market"]
    if market_legs:
        if len(legs) > 1:
            raise CannotPrice(
                f"{m.name}: '{market_legs[0].label}' is combined with other legs in the same match. Corners/cards "
                "are correlated with the scoreline and there's no joint model, so it can't be priced "
                "(and multiplying the two prices would be wrong)."
            )
        if not _direct(m, market_legs[0], res):
            raise CannotPrice(f"{market_legs[0].label}: no reference price given. Corner/card/prop legs need one.")
        return res

    if len(legs) == 1 and legs[0].kind == "player":
        if not _direct(m, legs[0], res):
            raise CannotPrice(f"{legs[0].label}: no reference price given. Player legs need one.")
        return res

    if len(legs) == 1 and legs[0].direct and _direct(m, legs[0], res):
        return res

    _model(m, legs, res, cfg)
    return res


# ------------------------------------------------------------------ whole bet

def evaluate(spec: BetSpec, cfg: Config, asof: datetime) -> BetResult:
    r = BetResult(spec=spec, asof=asof)
    c = cfg.commission
    for m in spec.matches:
        shown = []
        for leg_spec in m.legs:
            try:
                leg = parse_leg(leg_spec, m.home, m.away)
                shown.append((leg.label, leg.settlement))
            except CannotPrice as e:
                shown.append((str(leg_spec), f"NOT PRICEABLE: {e}"))
        r.legs_display.append((m.name, shown))
    try:
        r.matches = [price_match(m, cfg, asof) for m in spec.matches]
    except CannotPrice as e:
        r.decision, r.reason = "CANNOT PRICE", str(e)
        r.case_against = [str(e)]
        return r

    legs_by_match = [(mr.spec.home, mr.spec.away, mr.legs) for mr in r.matches]
    r.flags = wording_checks(spec.wording, legs_by_match) + [f for mr in r.matches for f in mr.flags]
    if any(f.level == "HARD" and f.text.startswith("Wording") for f in r.flags):
        r.decision = "CANNOT PRICE"
        r.reason = "The legs don't match the bet wording; fix the legs first."
        r.case_against = [f.text for f in r.flags if f.level == "HARD"]
        return r

    r.combo = len(r.matches) > 1
    r.modelled = r.combo or any(mr.mode == "model" for mr in r.matches)
    r.threshold = cfg.threshold_combo if r.modelled else cfg.threshold_single
    r.p_central = float(np.prod([mr.p_central for mr in r.matches]))
    r.p_low = float(np.prod([mr.p_low for mr in r.matches]))
    r.p_high = float(np.prod([mr.p_high for mr in r.matches]))
    o = spec.odds
    r.ev_central, r.ev_low = ev(r.p_central, o, c), ev(r.p_low, o, c)
    r.fair_odds, r.fair_odds_low = 1 / r.p_central, 1 / r.p_low
    r.breakeven_odds = odds_for_ev(r.p_central, 0.0, c)
    r.breakeven_odds_low = odds_for_ev(r.p_low, 0.0, c)
    r.min_odds_to_bet = odds_for_ev(r.p_low, r.threshold, c)
    p_needed = (1 + r.threshold) / (1 + (o - 1) * (1 - c))
    r.cushion_pp = (r.p_low - p_needed) * 100

    stale = any(f.level == "HARD" for f in r.flags)
    if stale:
        r.decision, r.reason = "STALE", "Reference price too old to trust. Refresh it and re-run."
    elif r.ev_low >= r.threshold:
        r.decision = "BET"
        r.reason = f"Conservative EV {r.ev_low:+.1%} clears the {r.threshold:.0%} threshold."
    else:
        r.decision = "NO BET"
        if r.ev_central >= r.threshold:
            r.reason = (f"Central EV {r.ev_central:+.1%} passes, but conservative EV {r.ev_low:+.1%} doesn't "
                        f"clear {r.threshold:.0%}. The edge depends on model choices.")
        else:
            r.reason = f"EV {r.ev_low:+.1%} (conservative) is below the {r.threshold:.0%} threshold."

    _stake(r, cfg)
    _confidence(r, cfg)
    _risk_and_case(r, cfg)
    return r


def _stake(r: BetResult, cfg: Config) -> None:
    c = cfg.commission
    r.kelly_full = kelly(r.p_low, r.spec.odds, c)
    if r.decision != "BET":
        return
    frac = cfg.kelly_fraction * r.kelly_full
    r.stake_pct = min(frac, cfg.max_stake_pct)
    notes = [f"{cfg.kelly_fraction:g} Kelly = {frac:.2%} of bankroll"]
    if frac > cfg.max_stake_pct:
        notes.append(f"capped at {cfg.max_stake_pct:.0%}")
    if cfg.bankroll > 0:
        amt = r.stake_pct * cfg.bankroll
        if r.spec.max_stake is not None and amt > r.spec.max_stake:
            amt = r.spec.max_stake
            notes.append(f"capped by the offer's max stake {cfg.currency}{r.spec.max_stake:g}")
        r.stake = int(amt * 100) / 100   # round down to the penny
        r.exp_profit = r.stake * r.ev_low
    else:
        notes.append("set bankroll in config.toml or use --bankroll to get an amount")
    r.stake_note = "; ".join(notes)


def _confidence(r: BetResult, cfg: Config) -> None:
    score = 3 if not r.modelled else 2
    if not r.modelled:
        why = ["exact market de-vigged"]
    elif any(mr.mode == "model" for mr in r.matches):
        why = ["relies on the Dixon-Coles model"]
    else:
        why = [f"{len(r.matches)}-match combination"]

    def down(msg):
        nonlocal score
        score -= 1
        why.append(msg)

    if any(f.level == "HARD" for f in r.flags):
        down("stale reference")
    elif any("min old" in f.text for f in r.flags):
        down("reference ageing")
    if max(mr.max_overround for mr in r.matches) > cfg.sharp_max_overround:
        down(f"reference margin above {cfg.sharp_max_overround:.0%}: not a sharp book")
    if any(mr.fit_err_pp and mr.fit_err_pp > cfg.fit_warn_pp for mr in r.matches):
        down("model misfits the market")
    if r.p_central and (r.p_high - r.p_low) / r.p_central > 0.10:
        down(f"wide probability band ({r.p_low:.1%} to {r.p_high:.1%})")
    if any(mr.uses_player_model for mr in r.matches):
        down("player goal-share model")
    if any(mr.uses_assumed_margin for mr in r.matches):
        down("one-sided price with an assumed margin")
    if r.ev_central > cfg.too_good_ev:
        down(f"EV over {cfg.too_good_ev:.0%} is suspicious")
    r.confidence = {3: "HIGH", 2: "MEDIUM"}.get(score, "LOW")
    r.confidence_why = why


def _risk_and_case(r: BetResult, cfg: Config) -> None:
    o, c = r.spec.odds, cfg.commission
    ev_per_p = 1 + (o - 1) * (1 - c)   # EV changes by this per unit of probability
    hard = [f for f in r.flags if f.level == "HARD"]
    spreads: dict[str, float] = {}
    for mr in r.matches:
        for k, v in mr.spreads.items():
            # spread of this match's p scaled by the other matches' p -> effect on the bet's p
            other = r.p_central / mr.p_central if mr.p_central else 0
            spreads[k] = spreads.get(k, 0) + v * other

    if hard:
        r.biggest_risk = "Stale price: " + hard[0].text
    elif r.ev_central > cfg.too_good_ev:
        r.biggest_risk = ("Misread bet. An edge this big against a sharp price usually means the wording, "
                          "settlement rules, max stake or a bonus-paid-as-free-bet condition differs from what was priced.")
    elif max(mr.max_overround for mr in r.matches) > cfg.sharp_max_overround:
        worst = max(mr.max_overround for mr in r.matches)
        r.biggest_risk = (f"Reference quality: margin of {worst:.1%} means this isn't a sharp price, so removing "
                          "the margin doesn't give a reliable fair value. Find a sharper reference.")
    elif any(mr.uses_player_model for mr in r.matches):
        r.biggest_risk = ("Player assumptions: the goal-share model (goals assumed independent, no allowance for "
                          "minutes) and the non-starter rule. If the player is benched, does the bet void or lose?")
    elif spreads and max(spreads.values()) * ev_per_p >= 0.005:
        k = max(spreads, key=spreads.get)
        r.biggest_risk = (f"{k}: changing it moves EV by {spreads[k] * ev_per_p * 100:.1f} points "
                          f"({r.p_low:.1%} to {r.p_high:.1%} probability).")
    else:
        r.biggest_risk = ("Price movement: the sharp price can move before you place. The edge is gone if the fair "
                          f"probability falls {max(r.cushion_pp, 0):.1f}pp (fair odds out to {r.min_odds_to_bet:.2f}+ "
                          "would make the offer just break even against the threshold).")

    case = ([r.reason] if r.decision == "NO BET" else []) + [f.text for f in r.flags]
    for w in r.confidence_why[1:]:
        if w not in ("stale reference", "reference ageing"):   # already in flags
            case.append(f"Confidence lowered: {w}.")
    if r.ev_central >= r.threshold > r.ev_low:
        case.append("Passes on the central estimate only; the conservative estimate fails.")
    if r.decision == "BET" and r.cushion_pp is not None and r.cushion_pp < 1.0:
        case.append(f"Thin cushion: probability only needs to be {r.cushion_pp:.2f}pp lower for this to fail the threshold.")
    for mr in r.matches:
        if mr.naive_product is not None:
            diff = mr.p_central - mr.naive_product
            case.append(f"{mr.spec.name}: multiplying the legs would give {mr.naive_product:.1%} "
                        f"(fair {1 / mr.naive_product:.2f}) v joint {mr.p_central:.1%}. "
                        f"The legs are {'positively' if diff > 0 else 'negatively'} correlated, so multiplying is wrong.")
    if r.combo:
        case.append("Multi-match: assumes results are independent, and margin-removal errors compound across legs.")
    if r.spec.max_stake is not None and r.stake is not None and r.exp_profit is not None:
        case.append(f"Offer is capped at {cfg.currency}{r.spec.max_stake:g}: expected profit is only "
                    f"{cfg.currency}{r.exp_profit:.2f} on {cfg.currency}{r.stake:.2f}.")
    if not case:
        case.append("No specific objection found. Recheck the reference price right before placing.")
    r.case_against = case
