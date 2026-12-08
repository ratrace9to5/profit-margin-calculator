"""Settings. Defaults live here; override any of them in config.toml."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

from .errors import InputError

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.toml"


@dataclass
class Config:
    # Money
    commission: float = 0.02          # 2% on net winnings
    bankroll: float = 0.0             # 0 = unknown: stake shown as % of bankroll only
    currency: str = "£"
    kelly_fraction: float = 0.25      # quarter Kelly
    max_stake_pct: float = 0.02       # hard cap: 2% of bankroll

    # Decision thresholds (EV on the CONSERVATIVE probability)
    threshold_single: float = 0.02    # exact selection priced straight from a reference market
    threshold_combo: float = 0.05     # anything that relies on a model or combines matches

    # Time
    timezone: str = "Europe/London"   # used for naive timestamps and for display
    stale_minutes: float = 60         # reference older than this = stale
    stale_minutes_near_ko: float = 15 # ...tighter limit when kick-off is close
    near_ko_window_minutes: float = 120
    lineups_minutes_before_ko: float = 60  # team news usually lands about now

    # Reference quality
    sharp_max_overround: float = 0.05 # above this the book isn't sharp enough to trust

    # Dixon-Coles
    # rho is always fitted to the market. These alternative values are also tested;
    # those that still fit the market (within fit_warn_pp) set the uncertainty band.
    rho_sweep: list = field(default_factory=lambda: [-0.20, -0.15, -0.10, -0.05, 0.0])
    rho_fit_band: float = 0.05        # also test fitted rho +/- this
    fit_warn_pp: float = 1.0          # model vs market error that lowers confidence
    fit_refuse_pp: float = 3.0        # ...that makes the model unusable
    max_goals: int = 15

    # Sanity
    too_good_ev: float = 0.25         # EV above this = assume you've misread something


def load_config(path: Path | str | None = None) -> Config:
    cfg = Config()
    p = Path(path) if path else DEFAULT_CONFIG_PATH
    if not p.exists():
        if path:
            raise InputError(f"Config file not found: {p}")
        return cfg
    with open(p, "rb") as fh:
        data = tomllib.load(fh)
    known = {f.name for f in fields(Config)}
    unknown = set(data) - known
    if unknown:
        raise InputError(f"{p}: unknown setting(s) {sorted(unknown)}")
    for k, v in data.items():
        setattr(cfg, k, v)
    return cfg
