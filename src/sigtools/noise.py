import numpy as np

def add_white_noise(y: np.ndarray, sigma: float = 0.05,    rng: np.random.Generator | None = None) -> np.ndarray:
    """add white noise to the signal as a fraction of standard deviation"""
    if sigma < 0:
        raise ValueError("sigma must be non-negative")
    if rng is None:
        rng = np.random.default_rng()
    return y + sigma * np.std(y) * rng.normal(size=len(y))


def _colored_unit_noise( n: int, beta: float = 2.0, dt: float = 1.0, rng: np.random.Generator | None = None, oversample: int = 10) -> np.ndarray:
    """Raw Timmer & Koenig (1995) noise with E[|rfft(x)|^2] = f^(-beta) for f > 0.

    Requires regular sampling with step dt. The underlying `irfft` produces a
    periodic series of length `n * oversample` (so `x[-1]` wraps around to `x[0]`
    at lag `dt`). With `oversample == 1`, the returned array is itself periodic
    with period `n * dt`; with `oversample > 1`, a random non-periodic segment
    of length `n` is cut out so that power from frequencies below `1 / (n * dt)`
    is present.
    """
    if n < 3:
        raise ValueError("n must be at least 3")
    if dt <= 0:
        raise ValueError("dt must be positive")
    if oversample < 1:
        raise ValueError("oversample must be at least 1")
    if rng is None:
        rng = np.random.default_rng()

    m = n * oversample
    freqs = np.fft.rfftfreq(m, d=dt)
    fft_vals = np.zeros(freqs.shape, dtype=complex)

    pos = freqs > 0
    a = rng.normal(size=np.sum(pos))
    b = rng.normal(size=np.sum(pos))
    scale = freqs[pos] ** (-beta / 2.0)
    fft_vals[pos] = scale * (a + 1j * b) / np.sqrt(2.0)

    if m % 2 == 0:
        fft_vals[-1] = scale[-1] * rng.normal()

    x = np.fft.irfft(fft_vals, n=m)

    if oversample > 1:
        start = rng.integers(0, m - n)
        x = x[start : start + n]

    return x


def add_color_noise( y: np.ndarray, sigma: float = 0.05, beta: float = 2.0, dt: float = 1.0, rng: np.random.Generator | None = None, oversample: int = 10) -> np.ndarray:
    """Add colored noise with PSD P(f) ~ f^(-beta) (Timmer & Koenig 1995).

    Requires regular sampling with step dt. Noise amplitude is scaled as sigma * std(y).
    """
    if sigma < 0:
        raise ValueError("sigma must be non-negative")
    if dt <= 0:
        raise ValueError("dt must be positive")
    if len(y) < 3:
        raise ValueError("len(y) must be at least 3")
    if oversample < 1:
        raise ValueError("oversample must be at least 1")
    if sigma > 0 and np.ptp(y) == 0:
        raise ValueError("y must not be constant when sigma > 0")
    if rng is None:
        rng = np.random.default_rng()

    if sigma == 0.0:
        return y.copy()

    noise = _colored_unit_noise(len(y), beta=beta, dt=dt, rng=rng, oversample=oversample)
    noise = (noise - noise.mean()) / noise.std()
    return y + sigma * np.std(y) * noise