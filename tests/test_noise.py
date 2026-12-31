import numpy as np
import pytest

from sigtools.synth import sin_wave
from sigtools.noise import _colored_unit_noise, add_white_noise, add_color_noise, add_heteroscedastic_noise


def _log_bin(freqs: np.ndarray, psd: np.ndarray, n_bins: int = 20):
    edges = np.logspace(np.log10(freqs[0]), np.log10(freqs[-1]), n_bins + 1)
    idx = np.clip(np.digitize(freqs, edges) - 1, 0, n_bins - 1)
    f_bin, p_bin = [], []
    for i in range(n_bins):
        mask = idx == i
        if np.any(mask):
            f_bin.append(np.mean(freqs[mask]))
            p_bin.append(np.mean(psd[mask]))
    return np.array(f_bin), np.array(p_bin)


# ---------------------------------------------------------------------------
# add_white_noise
# ---------------------------------------------------------------------------

def test_add_white_noise_stats_and_immutability():
    sigma = 0.05
    n = 10_000
    rng = np.random.default_rng(42)
    t = np.linspace(0, 100, n)
    y = sin_wave(t)
    y_orig = y.copy()

    y_n = add_white_noise(y, sigma, rng)
    noise = y_n - y
    expected_std = sigma * np.std(y)

    np.testing.assert_array_equal(y, y_orig)
    assert y_n.shape == y.shape

    assert abs(np.mean(noise)) < 4 * expected_std / np.sqrt(n)
    assert abs(np.std(noise) - expected_std) < 4 * expected_std / np.sqrt(2 * n)

    noise_c = noise - np.mean(noise)
    r1 = np.dot(noise_c[:-1], noise_c[1:]) / np.dot(noise_c, noise_c)
    assert abs(r1) < 4 / np.sqrt(n)


def test_add_white_noise_reproducibility():
    t = np.linspace(0, 100, 1000)
    y = sin_wave(t)

    y1 = add_white_noise(y, 0.05, np.random.default_rng(42))
    y2 = add_white_noise(y, 0.05, np.random.default_rng(42))
    y3 = add_white_noise(y, 0.05, np.random.default_rng(43))

    np.testing.assert_array_equal(y1, y2)
    assert not np.array_equal(y1, y3)


def test_add_white_noise_negative_sigma():
    with pytest.raises(ValueError):
        add_white_noise(np.zeros(100), -0.01, np.random.default_rng(42))


def test_add_white_noise_offset_invariance():
    t = np.linspace(0, 100, 1000)
    y = sin_wave(t)
    sigma = 0.05

    noise_base = add_white_noise(y, sigma, np.random.default_rng(42)) - y
    noise_offset = add_white_noise(y + 10.0, sigma, np.random.default_rng(42)) - (y + 10.0)

    np.testing.assert_allclose(noise_offset, noise_base, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# _colored_unit_noise (raw generator)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [256, 257])
@pytest.mark.parametrize("beta", [0.0, 2.0])
def test_colored_unit_noise_psd_normalization(n, beta):
    dt = 1.0
    m = 2000
    rng = np.random.default_rng(42)

    freqs = np.fft.rfftfreq(n, d=dt)[1:]
    expected_psd = freqs ** (-beta)
    psd_sum = np.zeros_like(freqs)

    for _ in range(m):
        x = _colored_unit_noise(n, beta=beta, dt=dt, rng=rng, oversample=1)
        psd_sum += np.abs(np.fft.rfft(x)[1:]) ** 2

    ratio = (psd_sum / m) / expected_psd
    mid = ratio[:-1] if n % 2 == 0 else ratio
    tol_mid = 4.5 / np.sqrt(m)
    tol_mean = 4.5 / np.sqrt(m * len(mid))

    assert np.all(np.abs(mid - 1.0) < tol_mid)
    assert abs(np.mean(mid) - 1.0) < tol_mean

    if n % 2 == 0:
        tol_nyq = 4.5 * np.sqrt(2.0 / m)
        assert abs(ratio[-1] - 1.0) < tol_nyq


@pytest.mark.parametrize("beta", [1.0, 2.0, 3.0])
def test_colored_unit_noise_psd_slope_log_binned(beta):
    n = 1024
    dt = 1.0
    m = 300
    rng = np.random.default_rng(123)
    freqs = np.fft.rfftfreq(n, d=dt)[1:]
    psd_sum = np.zeros_like(freqs)

    for _ in range(m):
        x = _colored_unit_noise(n, beta=beta, dt=dt, rng=rng, oversample=1)
        psd_sum += np.abs(np.fft.rfft(x)[1:]) ** 2

    psd_mean = psd_sum / m
    fb, pb = _log_bin(freqs, psd_mean, n_bins=20)
    slope, _ = np.polyfit(np.log10(fb), np.log10(pb), 1)
    assert abs(slope - (-beta)) < 0.05


def test_colored_unit_noise_leakage_with_oversample():
    n = 1024
    dt = 1.0
    m = 100
    beta = 3.0
    rng = np.random.default_rng(123)
    freqs = np.fft.rfftfreq(n, d=dt)[1:]
    psd_sum = np.zeros_like(freqs)

    for _ in range(m):
        x = _colored_unit_noise(n, beta=beta, dt=dt, rng=rng, oversample=10)
        psd_sum += np.abs(np.fft.rfft(x)[1:]) ** 2

    fb, pb = _log_bin(freqs, psd_sum / m, n_bins=20)
    slope, _ = np.polyfit(np.log10(fb), np.log10(pb), 1)
    assert slope > -2.5


def test_colored_unit_noise_input_validation():
    for bad_n in [0, 1, 2]:
        with pytest.raises(ValueError):
            _colored_unit_noise(bad_n)
    with pytest.raises(ValueError):
        _colored_unit_noise(100, dt=0.0)
    with pytest.raises(ValueError):
        _colored_unit_noise(100, dt=-1.0)
    with pytest.raises(ValueError):
        _colored_unit_noise(100, oversample=0)


# ---------------------------------------------------------------------------
# add_color_noise (wrapper with scale y)
# ---------------------------------------------------------------------------

def test_add_color_noise_normalization_and_immutability():
    sigma = 0.05
    n = 1024
    t = np.linspace(0, 100, n)
    y = sin_wave(t)
    y_orig = y.copy()

    y_n = add_color_noise(y, sigma=sigma, beta=2.0, dt=1.0, rng=np.random.default_rng(42))
    noise = y_n - y
    expected_std = sigma * np.std(y)

    np.testing.assert_array_equal(y, y_orig)
    assert y_n.shape == y.shape
    assert abs(np.mean(noise)) < 1e-12
    assert abs(np.std(noise) - expected_std) < 1e-12


def test_add_color_noise_zero_sigma():
    t = np.linspace(0, 100, 1000)
    y = sin_wave(t)
    y_n = add_color_noise(y, sigma=0.0, beta=2.0, rng=np.random.default_rng(42))
    np.testing.assert_array_equal(y_n, y)


def test_add_color_noise_reproducibility():
    t = np.linspace(0, 100, 1000)
    y = sin_wave(t)

    y1 = add_color_noise(y, sigma=0.05, beta=2.0, rng=np.random.default_rng(42))
    y2 = add_color_noise(y, sigma=0.05, beta=2.0, rng=np.random.default_rng(42))
    y3 = add_color_noise(y, sigma=0.05, beta=2.0, rng=np.random.default_rng(43))

    np.testing.assert_array_equal(y1, y2)
    assert not np.array_equal(y1, y3)


def test_add_color_noise_offset_invariance():
    t = np.linspace(0, 100, 1000)
    y = sin_wave(t)
    sigma = 0.05

    noise_base = add_color_noise(y, sigma=sigma, beta=2.0, rng=np.random.default_rng(42)) - y
    noise_offset = add_color_noise(y + 10.0, sigma=sigma, beta=2.0, rng=np.random.default_rng(42)) - (y + 10.0)

    np.testing.assert_allclose(noise_offset, noise_base, rtol=1e-12, atol=1e-12)


def test_add_color_noise_input_validation():
    y = sin_wave(np.linspace(0, 100, 100))
    with pytest.raises(ValueError):
        add_color_noise(y, sigma=-0.01)
    with pytest.raises(ValueError):
        add_color_noise(y, dt=0.0)
    with pytest.raises(ValueError):
        add_color_noise(np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        add_color_noise(np.full(7, 0.3), sigma=0.05)


def test_add_color_noise_white_vs_red_autocorrelation():
    n = 2000
    t = np.linspace(0, 100, n)
    y = sin_wave(t)

    w = add_color_noise(y, sigma=0.1, beta=0.0, rng=np.random.default_rng(42), oversample=1) - y
    r = add_color_noise(y, sigma=0.1, beta=2.0, rng=np.random.default_rng(99), oversample=1) - y

    r1_white = np.dot(w, np.roll(w, -1)) / np.dot(w, w)
    r1_red = np.dot(r, np.roll(r, -1)) / np.dot(r, r)
    k = np.arange(1, n // 2 + 1)
    p = k ** (-2.0)
    r1_expected_red = np.sum(p * np.cos(2 * np.pi * k / n)) / np.sum(p)

    assert abs(r1_white) < 4 / np.sqrt(n)
    assert abs(r1_red - r1_expected_red) < 0.02
    
def test_colored_unit_noise_leakage_with_control():
    n = 1024
    dt = 1.0
    m = 100
    beta = 3.0
    freqs = np.fft.rfftfreq(n, d=dt)[1:]

    rng1 = np.random.default_rng(100)
    rng10 = np.random.default_rng(200)

    psd_ov1 = np.mean(
        [np.abs(np.fft.rfft(_colored_unit_noise(n, beta=beta, dt=dt, rng=rng1, oversample=1))[1:]) ** 2 for _ in range(m)],
        axis=0,
    )
    psd_ov10 = np.mean(
        [np.abs(np.fft.rfft(_colored_unit_noise(n, beta=beta, dt=dt, rng=rng10, oversample=10))[1:]) ** 2 for _ in range(m)],
        axis=0,
    )

    fb1, pb1 = _log_bin(freqs, psd_ov1, n_bins=20)
    fb10, pb10 = _log_bin(freqs, psd_ov10, n_bins=20)

    slope_ov1 = np.polyfit(np.log10(fb1), np.log10(pb1), 1)[0]
    slope_ov10 = np.polyfit(np.log10(fb10), np.log10(pb10), 1)[0]
    assert abs(slope_ov1 - (-beta)) < 0.05
    assert abs((slope_ov10 - slope_ov1) - 1.0) < 0.1


@pytest.mark.parametrize("beta", [1.0, 2.0, 3.0])
def test_colored_unit_noise_psd_slope_bias_corrected(beta):
    n = 1024
    dt = 1.0
    m = 300
    rng = np.random.default_rng(123)
    freqs = np.fft.rfftfreq(n, d=dt)[1:]

    fb_det, pb_det = _log_bin(freqs, freqs ** (-beta), n_bins=20)
    bias = np.polyfit(np.log10(fb_det), np.log10(pb_det), 1)[0] - (-beta)

    psd_sum = np.zeros_like(freqs)
    for _ in range(m):
        x = _colored_unit_noise(n, beta=beta, dt=dt, rng=rng, oversample=1)
        psd_sum += np.abs(np.fft.rfft(x)[1:]) ** 2

    fb, pb = _log_bin(freqs, psd_sum / m, n_bins=20)
    slope = np.polyfit(np.log10(fb), np.log10(pb), 1)[0]

    assert abs((slope - bias) - (-beta)) < 0.025


@pytest.mark.parametrize("beta", [1.0, 1.5, 2.0])
def test_colored_unit_noise_circular_r1_ratio_of_means(beta):
    n = 2000
    m = 200
    rng = np.random.default_rng(42 + int(beta * 10))

    k = np.arange(1, n // 2 + 1)
    p_th = k ** (-beta)
    r1_exact = np.sum(p_th * np.cos(2 * np.pi * k / n)) / np.sum(p_th)

    nums = np.empty(m)
    dens = np.empty(m)
    for i in range(m):
        x = _colored_unit_noise(n, beta=beta, dt=1.0, rng=rng, oversample=1)
        nums[i] = np.dot(x, np.roll(x, -1))
        dens[i] = np.dot(x, x)

    num_mean, den_mean = np.mean(nums), np.mean(dens)
    r1_est = num_mean / den_mean
    residuals = nums - r1_est * dens
    sem = np.std(residuals, ddof=1) / (np.sqrt(m) * den_mean)

    assert abs(r1_est - r1_exact) < 4 * sem
    
def test_add_heteroscedastic_noise_stats():
    m = 5000
    rng = np.random.default_rng(42)
    y = np.array([1.0, 2.0, -3.0, 0.5])
    errors = np.array([0.0, 0.5, 2.0, 1.0])
    y_orig = y.copy()

    residuals = np.array([
        add_heteroscedastic_noise(y, errors, rng=rng) - y
        for _ in range(m)
    ])

    np.testing.assert_array_equal(y, y_orig)
    assert np.all(residuals[:, 0] == 0.0)

    pos = errors > 0
    se_mean = errors[pos] / np.sqrt(m)
    se_var = (errors[pos] ** 2) * np.sqrt(2.0 / m)

    assert np.all(np.abs(np.mean(residuals[:, pos], axis=0)) < 4 * se_mean)
    assert np.all(np.abs(np.var(residuals[:, pos], axis=0, ddof=1) - errors[pos] ** 2) < 4 * se_var)