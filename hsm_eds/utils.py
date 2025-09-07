from __future__ import annotations
import numpy as np
from scipy.special import fresnel
from .constants import EPS

def unit(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / (n + EPS)

def ortho_basis_from_tangent(t_hat):
    t_hat = unit(np.asarray(t_hat, dtype=float)).reshape(3)
    a = np.array([1.0, 0.0, 0.0]) if abs(t_hat[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u_hat = unit(a - np.dot(a, t_hat) * t_hat)
    v_hat = unit(np.cross(t_hat, u_hat))
    return u_hat, v_hat, t_hat

def G0(x, y, k):
    r = np.linalg.norm(x - y); r = max(r, 1e-9)
    return np.exp(-1j * k * r) / (4 * np.pi * r)

def reflect_point_across_plane(x, p0, n_hat):
    n_hat = unit(n_hat)
    v = x - p0
    return x - 2.0 * np.dot(v, n_hat) * n_hat

def F_transition(x):
    X = np.sqrt(2/np.pi) * x
    C, S = fresnel(X)
    return 2j * np.sqrt(np.pi) * np.exp(-1j * x * x) * (C + 1j * S)
