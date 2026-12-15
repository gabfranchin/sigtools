import numpy as np

def sin(t:np.ndarray, amp: float = 2.0, periodo:float = 10.0 , fase:float = 0.0) -> np.ndarray:
    """generates a pure sin wave"""
    omega = 2 * np.pi/periodo
    return amp * np.sin(omega * t + fase)

def DRW(t:np.ndarray, tau:float, sigma_sf:float) -> np.ndarray:
    """generates a estochastic process Damped Random Walk(Ornstein-Uhlenbeck process)"""
    y=np.zeros(len(t))
    for i in range (1,len(t)):
        dt = t[i] - t[i - 1]
        damp_factor = np.exp(-dt/tau)
        sigma_step = sigma_sf * np.sqrt(1.0 - np.exp(-2.0 * dt / tau))
        y[i] = y[i - 1] * damp_factor + np.random.normal(0,sigma_step)
        return y
        