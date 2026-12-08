import numpy as np
import pytest

from pricer import dixon_coles as dc


def test_grid_is_a_distribution():
    g = dc.score_grid(1.7, 1.1, -0.1)
    assert g.sum() == pytest.approx(1.0)
    assert (g >= 0).all()


def test_tau_moves_mass_to_draws():
    a = dc.score_grid(1.4, 1.1, 0.0)
    b = dc.score_grid(1.4, 1.1, -0.15)
    assert b[0, 0] > a[0, 0] and b[1, 1] > a[1, 1]
    assert b[1, 0] < a[1, 0] and b[0, 1] < a[0, 1]


def _targets_from(g):
    H, A = dc.axes(g.shape[0])
    return [
        ("home", lambda x: float(np.tril(x, -1).sum()), float(np.tril(g, -1).sum())),
        ("draw", lambda x: float(np.trace(x)), float(np.trace(g))),
        ("over2.5", lambda x: float(x[(H + A) > 2.5].sum()), float(g[(H + A) > 2.5].sum())),
        ("btts", lambda x: float(x[1:, 1:].sum()), float(g[1:, 1:].sum())),
    ]


def test_fit_recovers_known_parameters():
    true = dc.score_grid(1.6, 1.1, -0.08)
    f = dc.fit(_targets_from(true), None)
    assert f.lam == pytest.approx(1.6, abs=1e-3)
    assert f.mu == pytest.approx(1.1, abs=1e-3)
    assert f.rho == pytest.approx(-0.08, abs=1e-3)
    assert f.max_err_pp < 1e-4


def test_asian_lines():
    g = dc.score_grid(1.5, 1.2, -0.05)
    H, A = dc.axes(g.shape[0])
    T = H + A
    assert dc.asian_over_share(g, T, 2.5) == pytest.approx(g[T > 2.5].sum())
    w, l = g[T > 3].sum(), g[T < 3].sum()
    assert dc.asian_over_share(g, T, 3.0) == pytest.approx(w / (w + l))
    w2 = g[T > 2.5].sum() + g[T > 3].sum()
    l2 = g[T < 2.5].sum() + g[T < 3].sum()
    assert dc.asian_over_share(g, T, 2.75) == pytest.approx(w2 / (w2 + l2))


def test_win_and_over_are_not_independent():
    g = dc.score_grid(1.7, 1.1, -0.06)
    H, A = dc.axes(g.shape[0])
    win, over = H > A, (H + A) > 2.5
    joint = g[win & over].sum()
    assert joint > g[win].sum() * g[over].sum() + 0.03   # clearly positively correlated
