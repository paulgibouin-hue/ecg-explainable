"""Prétraitement des signaux ECG."""
import numpy as np
from scipy.signal import butter, sosfiltfilt


def bandpass_filter(signal: np.ndarray, fs: int = 100, low: float = 0.5,
                    high: float = 40.0, order: int = 2) -> np.ndarray:
    """Passe-bande Butterworth à phase nulle, appliqué à chaque dérivation (axe 0 = temps)."""
    sos = butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, signal, axis=0)