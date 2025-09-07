from __future__ import annotations
import numpy as np

def alpha_air_dbpm(f, T: float = 20.0, RH: float = 50.0, p: float = 101325.0):
    f = np.maximum(1.0, np.asarray(f, dtype=float))
    return 0.1 * (f / 1000.0)  # toy curve

def air_att_linear(f, dist_m, T: float = 20.0, RH: float = 50.0, p: float = 101325.0):
    alpha = alpha_air_dbpm(f, T=T, RH=RH, p=p)  # dB per meter
    return 10.0 ** (-alpha * np.asarray(dist_m, dtype=float) / 20.0)
