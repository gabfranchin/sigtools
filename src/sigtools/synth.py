import numpy as np


def sin_wave(t:np.ndarray, amp: float = 2.0, periodo:float = 10.0 , fase:float = 0.0) -> np.ndarray:
    """Generate a pure sinusoidal wave.

    Parameters
    ----------
    t : np.ndarray
        Array of time stamps.
    amp : float
        Wave amplitude.
    periodo : float
        Wave period in the same time units as ``t``.
    fase : float
        Initial phase offset in radians.

    Returns
    -------
    np.ndarray
        Array with the sinusoidal signal evaluated at ``t``.
    """
    omega = 2 * np.pi/periodo
    return amp * np.sin(omega * t + fase)

def DRW(t: np.ndarray, tau: float, sigma: float, rng: np.random.Generator | None = None) -> np.ndarray:
    """Generate a Damped Random Walk (Ornstein-Uhlenbeck process).

    The stationary distribution has zero mean and standard deviation
    ``sigma`` (variance ``sigma**2``).

    Parameters
    ----------
    t : np.ndarray
        Strictly increasing array of time stamps. Must not be empty.
    tau : float
        Damping (characteristic correlation) timescale. Must be positive.
    sigma : float
        Stationary standard deviation of the process. Must be non-negative.
    rng : np.random.Generator | None
        Optional random number generator for reproducibility.

    Returns
    -------
    np.ndarray
        Simulated DRW time series evaluated at ``t``.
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

def random(t: np.ndarray, sigma: float = 1.0, mean: float = 0.0, rng: np.random.Generator | None = None) -> np.ndarray:
    """Generate uncorrelated Gaussian white noise.

    Parameters
    ----------
    t : np.ndarray
        Array of time stamps (only its length is used).
    sigma : float
        Standard deviation of the Gaussian noise. Must be non-negative.
    mean : float
        Mean value of the Gaussian noise.
    rng : np.random.Generator | None
        Optional random number generator for reproducibility.

    Returns
    -------
    np.ndarray
        Array of independent Gaussian samples with the same length as ``t``.
    """
    if sigma < 0:
        raise ValueError("sigma must be non-negative")
    if rng is None:
        rng = np.random.default_rng()

    return rng.normal(loc=mean, scale=sigma, size=len(t))

def random_walk(t: np.ndarray, sigma: float = 1.0, y0: float = 0.0, rng: np.random.Generator | None = None) -> np.ndarray:
    """Generate a continuous-time Random Walk (Wiener process).

    Increments scale as ``sigma * sqrt(dt)`` so that variance grows
    linearly with time: ``Var[y(t + dt) - y(t)] = sigma**2 * dt``.

    Parameters
    ----------
    t : np.ndarray
        Strictly increasing array of time stamps. Must not be empty.
    sigma : float
        Diffusion scale parameter per square root of unit time. Must be
        non-negative.
    y0 : float
        Initial value at ``t[0]``.
    rng : np.random.Generator | None
        Optional random number generator for reproducibility.

    Returns
    -------
    np.ndarray
        Simulated random walk time series evaluated at ``t``.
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