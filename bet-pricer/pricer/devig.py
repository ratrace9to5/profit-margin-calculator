"""Turning reference odds into fair probabilities (margin removal).

Several methods are computed for every market. They agree closely on a
low-margin book and disagree on longshots and high-margin books. The
spread between them is part of the uncertainty: the decision uses the
WORST method for the selection you're backing, not the average.

    multiplicative  scale implied probabilities so they sum to 1
    power           p_i = q_i ** k, with k chosen so the p_i sum to 1
                    (takes more margin off longshots: favourite-longshot bias)
    shin            Shin (1993) insider-trading model
    mid             exchange only: midpoint of back and lay, normalised
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .errors import CannotPrice, InputError


@dataclass(frozen=True)
class Quote:
    back: float              # bookmaker price, or exchange best back
    lay: float | None = None # exchange best lay, if you have it


def parse_quote(value, where: str) -> Quote:
    if isinstance(value, bool):
        raise InputError(f"{where}: expected odds, got {value!r}")
    if isinstance(value, (int, float)):
        back, lay = float(value), None
    elif isinstance(value, dict):
        extra = set(value) - {"back", "lay"}
        if extra or "back" not in value:
            raise InputError(f"{where}: expected a number or {{ back = .., lay = .. }}")
        back = float(value["back"])
        lay = float(value["lay"]) if "lay" in value else None
    else:
        raise InputError(f"{where}: expected odds, got {value!r}")
    if back <= 1.0:
        raise InputError(f"{where}: decimal odds must be above 1.0 (got {back})")
    if lay is not None:
        if lay <= 1.0:
            raise InputError(f"{where}: lay odds must be above 1.0 (got {lay})")
        if lay < back:
            raise InputError(f"{where}: lay {lay} is below back {back}; crossed book, check the prices")
    return Quote(back, lay)


@dataclass
class Devigged:
    name: str
    quotes: dict[str, Quote]
    methods: dict[str, dict[str, float]]   # method -> outcome -> probability
    central: str
    overround: float | None                # None for one-sided markets
    kind: str                              # bookmaker | exchange | exchange-binary | assumed-margin

    def prob(self, outcomes: tuple[str, ...] | list[str], method: str | None = None) -> float:
        m = self.methods[method or self.central]
        return sum(m[o] for o in outcomes)

    def method_for(self, method: str) -> str:
        """Use `method` if this market has it, else this market's central method."""
        return method if method in self.methods else self.central

    def band(self, outcomes) -> tuple[float, float, float]:
        vals = [self.prob(outcomes, m) for m in self.methods]
        return min(vals), self.prob(outcomes), max(vals)

    def describe(self) -> str:
        def q(o: Quote) -> str:
            return f"{o.back:g}" if o.lay is None else f"{o.back:g}/{o.lay:g}"
        prices = "  ".join(f"{k} {q(v)}" for k, v in self.quotes.items())
        fair = "  ".join(f"{k} {self.methods[self.central][k]:.1%}" for k in self.quotes)
        orr = f"overround {self.overround:+.1%}" if self.overround is not None else self.kind
        return f"{self.name}: {prices}  ({orr}) -> fair [{self.central}] {fair}"


def _multiplicative(q: list[float]) -> list[float]:
    s = sum(q)
    return [x / s for x in q]


def _power(q: list[float]) -> list[float]:
    # sum(q^k) is decreasing in k; it is > 1 at k = 1 when there's a margin.
    lo, hi = 1.0, 1.0
    while sum(x ** hi for x in q) > 1.0:
        hi *= 2.0
        if hi > 1e3:
            raise CannotPrice("power de-vig failed to converge")
    for _ in range(200):
        mid = (lo + hi) / 2
        if sum(x ** mid for x in q) > 1.0:
            lo = mid
        else:
            hi = mid
    k = (lo + hi) / 2
    p = [x ** k for x in q]
    s = sum(p)
    return [x / s for x in p]


def _shin(q: list[float]) -> list[float]:
    big_q = sum(q)

    def probs(z: float) -> list[float]:
        return [(math.sqrt(z * z + 4 * (1 - z) * x * x / big_q) - z) / (2 * (1 - z)) for x in q]

    lo, hi = 0.0, 0.999
    for _ in range(200):
        mid = (lo + hi) / 2
        if sum(probs(mid)) > 1.0:
            lo = mid
        else:
            hi = mid
    p = probs((lo + hi) / 2)
    s = sum(p)
    return [x / s for x in p]


def devig_market(name: str, quotes: dict[str, Quote], assumed_margin_pct: float | None = None) -> Devigged:
    outcomes = list(quotes)
    if not outcomes:
        raise InputError(f"{name}: no prices given")

    if len(outcomes) == 1:
        (o, qt), = quotes.items()
        if qt.lay is not None:
            # Exchange "yes" with back and lay: the truth is very likely between them.
            methods = {
                "mid": {o: (1 / qt.back + 1 / qt.lay) / 2},
                "lay": {o: 1 / qt.lay},     # lowest implied probability
                "back": {o: 1 / qt.back},   # highest implied probability
            }
            return Devigged(name, quotes, methods, "mid", None, "exchange-binary")
        if assumed_margin_pct is not None:
            p = (1 / qt.back) / (1 + assumed_margin_pct / 100)
            return Devigged(name, quotes, {"assumed-margin": {o: p}}, "assumed-margin", None, "assumed-margin")
        raise CannotPrice(
            f"{name}: only one side is quoted ({o} @ {qt.back:g}), so the margin can't be removed. "
            "Give every outcome, an exchange back AND lay, or an explicit assumed_margin_pct."
        )

    if assumed_margin_pct is not None:
        raise InputError(f"{name}: assumed_margin_pct is only for one-sided prices; all outcomes are given")

    implied = [1 / quotes[o].back for o in outcomes]
    total = sum(implied)
    if total < 1.0:
        raise InputError(
            f"{name}: implied probabilities sum to {total:.2%} (under 100%). That's an arbitrage, "
            "so a price is wrong or an outcome is missing."
        )
    methods = {
        "power": dict(zip(outcomes, _power(implied))),
        "multiplicative": dict(zip(outcomes, _multiplicative(implied))),
        "shin": dict(zip(outcomes, _shin(implied))),
    }
    central, kind = "power", "bookmaker"
    if all(quotes[o].lay is not None for o in outcomes):
        mids = [(1 / quotes[o].back + 1 / quotes[o].lay) / 2 for o in outcomes]
        methods["mid"] = dict(zip(outcomes, _multiplicative(mids)))
        central, kind = "mid", "exchange"
    return Devigged(name, quotes, methods, central, total - 1.0, kind)
