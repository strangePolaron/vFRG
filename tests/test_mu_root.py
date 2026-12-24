"""Tests for bcs.mu_root.find_mu (density-constraint root finder)."""
import numpy as np
import pytest

from bcs.mu_root import find_mu, bisect_with_guess


def test_simple_root_found():
    f = lambda m: m - 0.5
    mu, dev, path = find_mu(f, -1.0, 2.0)
    assert abs(mu - 0.5) < 1e-6
    assert abs(dev) < 1e-6
    assert path in (0, 1)


def test_hint_accepts_a_root():
    f = lambda m: m - 0.5
    mu, dev, path = find_mu(f, -1.0, 2.0, hint=0.5)
    assert path == 0
    assert abs(mu - 0.5) < 1e-9


def test_walk_reaches_a_root_outside_the_hint_bracket():
    # root at 0.80, hint at 0.02, walk must travel a long way
    f = lambda m: m - 0.80
    mu, dev, path = find_mu(f, -1.0, 2.0, hint=0.02)
    assert abs(mu - 0.80) < 1e-6
    assert path in (0, 1)


def test_rejects_negative_compressibility():
    # f(m) = -(m-0.5) has a root at 0.5 but negative slope everywhere
    f = lambda m: -(m - 0.5)
    mu, dev, path = find_mu(f, 0.0, 1.0, require_positive=True)
    assert np.isnan(mu)
    assert path == 2


def test_positive_root_chosen_among_two():
    # f(m) = (m-0.25)(m-0.75): slope + at 0.25 and ... sign flips; only one is
    # positive-slope in a monotone bracket. Use a cubic for two roots of opposite slope.
    f = lambda m: (m - 0.25) * (0.75 - m)      # roots 0.25 (rising) and 0.75 (falling)
    mu, dev, path = find_mu(f, 0.0, 1.0, require_positive=True)
    assert abs(mu - 0.25) < 1e-6


def test_discontinuity_is_not_a_root():
    # step function: sign changes but there is no root
    f = lambda m: -0.5 if m < 0.5 else 0.5
    mu, dev, path = find_mu(f, 0.0, 1.0)
    assert np.isnan(mu)
    assert path == 2


def test_nan_region_is_skipped():
    def f(m):
        if 0.4 < m < 0.6:
            return float("nan")
        return m - 0.8
    mu, dev, path = find_mu(f, 0.0, 1.0)
    assert abs(mu - 0.8) < 1e-6


def test_no_root_in_range():
    f = lambda m: m + 5.0
    mu, dev, path = find_mu(f, -1.0, 1.0)
    assert np.isnan(mu)
    assert path == 2


def test_bisect_with_guess_still_works():
    f = lambda m: m - 0.3
    r = bisect_with_guess(f, -1.0, 1.0, 1e-6, mu_guess=0.25)
    assert abs(r - 0.3) < 1e-6
