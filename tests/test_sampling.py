import numpy as np
import pytest

from sigtools.sampling import irregular_cadence, regular_cadence


def test_regular_cadence_basic():
    t = regular_cadence(start=2.0, dt=0.5, n=10)
    assert len(t) == 10
    assert t[0] == pytest.approx(2.0)
    assert t[-1] == pytest.approx(2.0 + 9 * 0.5)
    assert np.allclose(np.diff(t), 0.5)


def test_regular_cadence_single_point():
    t = regular_cadence(start=5.0, dt=1.0, n=1)
    assert len(t) == 1
    assert t[0] == pytest.approx(5.0)


@pytest.mark.parametrize("dt,n", [(0.0, 10), (-1.0, 10), (1.0, 0), (1.0, -5)])
def test_regular_cadence_invalid(dt, n):
    with pytest.raises(ValueError):
        regular_cadence(start=0.0, dt=dt, n=n)


def test_irregular_cadence_properties():
    rng = np.random.default_rng(42)
    t = irregular_cadence(start=1.0, dt=2.0, n=50, jitter=0.4, rng=rng)
    assert len(t) == 50
    assert np.all(np.diff(t) > 0)
    assert t[0] >= 1.0 - 0.4 * 2.0
    assert t[-1] <= 1.0 + 49 * 2.0 + 0.4 * 2.0


def test_irregular_cadence_gaps():
    rng = np.random.default_rng(42)
    t = irregular_cadence(start=0.0, dt=1.0, n=100, jitter=0.3, gap_fraction=0.2, rng=rng)
    assert len(t) < 100
    assert np.all(np.diff(t) > 0)


def test_irregular_cadence_reproducibility():
    t1 = irregular_cadence(start=0.0, dt=1.0, n=30, jitter=0.4, rng=np.random.default_rng(123))
    t2 = irregular_cadence(start=0.0, dt=1.0, n=30, jitter=0.4, rng=np.random.default_rng(123))
    t3 = irregular_cadence(start=0.0, dt=1.0, n=30, jitter=0.4, rng=np.random.default_rng(999))

    assert np.array_equal(t1, t2)
    assert not np.array_equal(t1, t3)


def test_irregular_cadence_invalid():
    with pytest.raises(ValueError):
        irregular_cadence(dt=0.0)
    with pytest.raises(ValueError):
        irregular_cadence(n=0)
    with pytest.raises(ValueError):
        irregular_cadence(jitter=0.5)
    with pytest.raises(ValueError):
        irregular_cadence(jitter=-0.1)
    with pytest.raises(ValueError):
        irregular_cadence(gap_fraction=1.0)
    with pytest.raises(ValueError):
        irregular_cadence(gap_fraction=-0.1)


def test_irregular_cadence_jitter_stats():
    """Verify sample mean and variance of jitter offsets against Uniform(-a, a)."""
    dt = 2.0
    jitter = 0.4
    a = jitter * dt
    rng = np.random.default_rng(0)
    m = 5000
    n = 20

    grid = regular_cadence(start=0.0, dt=dt, n=n)
    offsets = np.array([
        irregular_cadence(start=0.0, dt=dt, n=n, jitter=jitter, rng=rng) - grid
        for _ in range(m)
    ]).ravel()

    expected_mean = 0.0
    expected_var = (2 * a) ** 2 / 12.0
    se_mean = np.sqrt(expected_var / offsets.size)

    assert abs(np.mean(offsets) - expected_mean) < 4 * se_mean
    se_var = expected_var * np.sqrt(0.8 / offsets.size)

    assert abs(np.var(offsets, ddof=1) - expected_var) < 4 * se_var