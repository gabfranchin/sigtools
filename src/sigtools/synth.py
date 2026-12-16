import numpy as np


def sin_wave(t:np.ndarray, amp: float = 2.0, periodo:float = 10.0 , fase:float = 0.0) -> np.ndarray:
    """generates a pure sin wave"""
    omega = 2 * np.pi/periodo
    return amp * np.sin(omega * t + fase)

def DRW(t: np.ndarray, tau: float, sigma: float, rng: np.random.Generator | None = None) -> np.ndarray:
    """Generates a Damped Random Walk (Ornstein-Uhlenbeck process).
    Stationary standard deviation is sigma (variance = sigma**2).
    """
    if len(t) == 0:
        raise ValueError("t must not be empty")
    if not np.all(np.diff(t) > 0):
        raise ValueError("t must be strictly increasing")
    if tau <= 0 or sigma < 0:
        raise ValueError("tau must be positive and sigma non-negative")

    if rng is None:
        rng = np.random.default_rng()

    y = np.zeros(len(t))
    y[0] = rng.normal(0.0, sigma)

    dt = np.diff(t)
    damp_factors = np.exp(-dt / tau)
    sigma_steps = sigma * np.sqrt(1.0 - np.exp(-2.0 * dt / tau))
    innovations = rng.normal(0.0, sigma_steps)

    for i in range(1, len(t)):
        y[i] = y[i - 1] * damp_factors[i - 1] + innovations[i - 1]

    return y

def white_noise(t: np.ndarray, sigma: float = 1.0, mean: float = 0.0, rng: np.random.Generator | None = None) -> np.ndarray:
    """ Generates a continuos-time RandoGenerates uncorrelated Gaussian white noise. """
    if sigma < 0:
        raise ValueError("sigma must be non-negative")
    if rng is None:
        rng = np.random.default_rng()

    return rng.normal(loc=mean, scale=sigma, size=len(t))

def random_walk(t: np.ndarray, sigma: float = 1.0, y0: float = 0.0, rng: np.random.Generator | None = None) -> np.ndarray:
    """Generates a continuous-time Random Walk (Wiener process).

    Increments scale as sigma * sqrt(dt) so variance grows linearly with time:
    Var[y(t + dt) - y(t)] = sigma**2 * dt.
    """
    if len(t) == 0:
        raise ValueError("t must not be empty")
    if not np.all(np.diff(t) > 0):
        raise ValueError("t must be strictly increasing")
    if sigma < 0:
        raise ValueError("sigma must be non-negative")
    if rng is None:
        rng = np.random.default_rng()

    dt = np.diff(t)
    steps = rng.normal(loc=0.0, scale=sigma * np.sqrt(dt))

    y = np.empty(len(t), dtype=float)
    y[0] = y0
    y[1:] = y0 + np.cumsum(steps)
    return y
    
        