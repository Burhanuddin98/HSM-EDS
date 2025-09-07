from __future__ import annotations
import numpy as np
from .constants import Z0

# --- Wall/porous impedance model (Delany–Bazley approx) ---
def Zs_delany_bazley(f, sigma):
    f = np.asarray(f, dtype=float)
    fr = np.maximum(f / (sigma + 1e-9), 1e-6)
    Rr = 1 + 0.0571 * (fr**-0.754)
    Ri = -0.087   * (fr**-0.732)
    return Z0 * (Rr + 1j * Ri)

# --- Simple magnitude-vs-frequency curve (for table_mag) ---
def R_mag_vs_freq(f):
    knots = np.array([125, 250, 500, 1000, 2000, 4000, 8000], dtype=float)
    mags  = np.array([0.95, 0.92, 0.90, 0.85, 0.78, 0.65, 0.55], dtype=float)
    f = np.maximum(1.0, f)
    return np.interp(np.log(f), np.log(knots), mags, left=mags[0], right=mags[-1])

# --- Min-phase helpers ---
def minphase_from_mag_grid(f_bins, Rmag):
    # crude min-phase from log-magnitude via Hilbert on mirrored spectrum
    if len(Rmag) < 4:
        return np.asarray(Rmag, dtype=float) * np.exp(1j*0.0)
    mag = np.maximum(Rmag, 1e-6)
    logM = np.log(mag)
    full = np.concatenate([logM, logM[-2:0:-1]])
    H = np.fft.fft(full)
    wsign = np.sign(np.arange(len(full)) - len(full)//2)
    H = H * (-1j * wsign)
    phi_full = np.fft.ifft(H).real
    return np.exp(logM + 1j * phi_full[:len(logM)])

def minphase_scalar_from_mag(freq_hz, mag):
    m = max(1e-6, float(mag))
    return m * np.exp(1j*0.0)
