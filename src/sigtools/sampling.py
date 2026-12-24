import numpy as np

def regular_cadence(start: float = 0.0, dt: float = 1.0 , n: int = 100) -> np.ndarray:
    """Return n equally spaced time stamps starting at start with step dt.

    Parameters
    ----------
    start : float
        Initial reference time.
    dt : float
        Constant step size between consecutive points. Must be positive.
    n : int
        Number of time stamps to generate. Must be positive.

    Returns
    -------
    np.ndarray
        Array of length n with equally spaced time stamps starting at start.
    """
    

    if n <= 0:
        raise ValueError ('n must be positive')
    if dt<=0:
        raise ValueError('dt must be positive')
        
    t = start + np.arange(n) * dt
    return t

def irregular_cadence(start: float = 0.0, dt: float = 1.0, n: int = 100, jitter: float = 0.4, gap_fraction: float = 0.0, rng: np.random.Generator | None = None) -> np.ndarray:
    """Return strictly increasing time stamps from a jittered regular grid.

    Parameters
    ----------
    start : float
        Initial reference time of the underlying regular grid.
    dt : float
        Nominal step size of the underlying regular grid.
    n : int
        Number of points in the underlying grid before applying gaps.
    jitter : float
        Maximum relative offset as a fraction of dt. Must satisfy
        0 <= jitter < 0.5 to guarantee strictly increasing times.
    gap_fraction : float
        Fraction of interior points to randomly drop to simulate gaps.
        Must satisfy 0 <= gap_fraction < 1.
    rng : np.random.Generator | None
        Optional random number generator for reproducibility.
    """
    
    if dt <= 0:
        raise ValueError("dt must be positive")
    if n <= 0:
        raise ValueError("n must be positive")
    if not (0.0 <= jitter < 0.5):
        raise ValueError("jitter must be in [0, 0.5)")
    if not (0.0 <= gap_fraction < 1.0):
        raise ValueError("gap_fraction must be in [0, 1)")
    if rng is None:
        rng = np.random.default_rng()

    t = regular_cadence(start=start, dt=dt, n=n)
    if jitter > 0.0:
        t = t + rng.uniform(low=-jitter * dt, high=jitter * dt, size=n)

    if gap_fraction > 0.0 and n > 2:
        n_drop = int(round(gap_fraction * (n - 2)))
        if n_drop > 0:
            interior = np.arange(1, n - 1)
            drop_idx = rng.choice(interior, size=n_drop, replace=False)
            keep_mask = np.ones(n, dtype=bool)
            keep_mask[drop_idx] = False
            t = t[keep_mask]

    return t
    
    
    