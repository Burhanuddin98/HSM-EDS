from __future__ import annotations
import numpy as np
from .utils import F_transition

def D_utd_wedge(phi_i, phi_d, k, rho_s, rho_r, n_wedge=4.0):
    phi_i = np.asarray(phi_i); phi_d = np.asarray(phi_d)
    rho_s = np.asarray(rho_s); rho_r = np.asarray(rho_r)
    base = np.sqrt(np.maximum(2 * k * rho_s * rho_r / (rho_s + rho_r + 1e-12), 1e-16))
    out = 0j
    for m in (+1, -1):
        ang = (np.pi + m * (phi_d - phi_i)) / (2 * n_wedge)
        mask = np.abs(np.abs(ang) - (np.pi/2)) < 1e-4
        ang_safe = np.where(mask, (np.pi/2 - 1e-4) * np.sign(ang), ang)
        cot = 1/np.tan(ang_safe)
        v = base * np.sin((np.pi + m * (phi_d - phi_i)) / 2)
        term = cot * F_transition(v)
        if np.any(mask): term = np.where(mask, 0.0, term)
        out = out + term
    denom = (2 * n_wedge * np.sqrt(2 * np.pi * k + 1e-12))
    return -np.exp(-1j * np.pi / 4) * out / denom

def segment_intersects_90deg_wedge_faces(s, r, margin=1e-6):
    d = r - s
    hit = False
    if abs(d[0]) > 1e-12:
        t = -s[0] / d[0]
        if 0.0 < t < 1.0:
            y_at = s[1] + t * d[1]
            if y_at <= 0 + margin: hit = True
    if abs(d[1]) > 1e-12:
        t = -s[1] / d[1]
        if 0.0 < t < 1.0:
            x_at = s[0] + t * d[0]
            if x_at <= 0 + margin: hit = True
    return hit
