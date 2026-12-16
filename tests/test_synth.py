import numpy as np
import pytest
from sigtools.synth import DRW, sin_wave, white_noise, random_walk


def test_drw_stationary_moments():
    """Verify mean is 0 and std equals sigma across the full series."""
    rng = np.random.default_rng(42)
    tau = 20.0
    sigma = 3.5
    dt = rng.uniform(0.5, 2.0, size=100_000)
    t = np.cumsum(dt)

    y = DRW(t, tau=tau, sigma=sigma, rng=rng)

    assert np.isclose(np.mean(y), 0.0, atol=0.1)
    assert np.isclose(np.std(y), sigma, rtol=0.05)


def test_drw_autocorrelation_and_sf():
    """Verify lag-dt autocorrelation follows exp(-dt/tau) and SF matches theory."""
    rng = np.random.default_rng(123)
    tau = 15.0
    sigma = 2.0
    dt = 1.5
    t = np.arange(0, 200_000 * dt, dt)

    y = DRW(t, tau=tau, sigma=sigma, rng=rng)

    # 1. Lag-1 autocorrelation: exp(-dt / tau)
    expected_rho = np.exp(-dt / tau)
    empirical_rho = np.corrcoef(y[:-1], y[1:])[0, 1]
    assert np.isclose(empirical_rho, expected_rho, rtol=0.02)

    # 2. Theoretical 1st-order Structure Function at lag = tau
    lag_steps = int(round(tau / dt))
    actual_lag = lag_steps * dt
    diffs = y[lag_steps:] - y[:-lag_steps]
    empirical_sf = np.sqrt(np.mean(diffs**2))
    theoretical_sf = np.sqrt(2) * sigma * np.sqrt(1.0 - np.exp(-actual_lag / tau))

    assert np.isclose(empirical_sf, theoretical_sf, rtol=0.03)


def test_drw_limiting_regimes():
    """Check white-noise limit (dt >> tau) and shape/finiteness."""
    rng = np.random.default_rng(7)
    tau = 1.0
    sigma = 4.0
    t = np.arange(0, 50_000) * 100.0  # dt = 100 * tau (uncorrelated limit)

    y = DRW(t, tau=tau, sigma=sigma, rng=rng)

    assert y.shape == t.shape
    assert np.all(np.isfinite(y))
    rho = np.corrcoef(y[:-1], y[1:])[0, 1]
    assert abs(rho) < 0.03


def test_drw_reproducibility_and_input_validation():
    """Same seed produces identical series; non-increasing t raises an error."""
    t = np.array([0.0, 1.0, 2.5, 4.0])
    y1 = DRW(t, tau=5.0, sigma=1.0, rng=np.random.default_rng(99))
    y2 = DRW(t, tau=5.0, sigma=1.0, rng=np.random.default_rng(99))
    np.testing.assert_array_equal(y1, y2)

    t_bad = np.array([0.0, 2.0, 2.0, 3.0])
    with pytest.raises((AssertionError, ValueError)):
        DRW(t_bad, tau=5.0, sigma=1.0, rng=np.random.default_rng(99))
        
def test_white_noise_moments_and_uncorrelated():
    """Verify white noise matches target mean/std and has near-zero autocorrelation."""
    rng = np.random.default_rng(10)
    t = np.linspace(0, 1000, 100_000)
    y = white_noise(t, sigma=2.5, mean=-1.0, rng=rng)

    assert y.shape == t.shape
    assert np.isclose(np.mean(y), -1.0, atol=0.05)
    assert np.isclose(np.std(y), 2.5, rtol=0.02)
    rho = np.corrcoef(y[:-1], y[1:])[0, 1]
    assert abs(rho) < 0.02


def test_random_walk_increment_scaling():
    """Verify irregular random walk increments satisfy Var(dy) = sigma^2 * dt."""
    rng = np.random.default_rng(20)
    sigma = 1.8
    dt = rng.uniform(0.2, 3.0, size=100_000)
    t = np.concatenate(([0.0], np.cumsum(dt)))

    y = random_walk(t, sigma=sigma, y0=5.0, rng=rng)

    assert y[0] == 5.0
    normalized_steps = np.diff(y) / np.sqrt(dt)
    assert np.isclose(np.mean(normalized_steps), 0.0, atol=0.03)
    assert np.isclose(np.std(normalized_steps), sigma, rtol=0.02)