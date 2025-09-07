from __future__ import annotations
import numpy as np
from .constants import Z0
from .utils import unit

def ray_incidence_angle(r_point, s_point, plane_normal):
    kvec = unit(np.asarray(r_point, float) - np.asarray(s_point, float))
    return np.arccos(np.clip(abs(np.dot(kvec, unit(plane_normal))), 0.0, 1.0))

def reflection_coeff_locally_reacting(f, theta, Zs, Z0_val=None):
    Z0eff = Z0 if Z0_val is None else float(Z0_val)
    ct = np.cos(theta)
    return (Zs * ct - Z0eff) / (Zs * ct + Z0eff + 1e-12)
