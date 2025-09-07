from __future__ import annotations
import numpy as np
from .constants import EPS, C0
from .utd import D_utd_wedge
from .utils import unit

def compute_diffraction_from_edges(edges, s, r, k, Nsamples, f_absorb=None, air_att_linear=None):
    P_sum = 0j
    all_paths, all_weights = [], []
    for edge in edges:
        pts = edge.sample_points(Nsamples)
        seg_len = np.linalg.norm(edge.p1 - edge.p0)
        ds = seg_len / (Nsamples - 1 + EPS)
        rho_s = np.linalg.norm(pts - s[None, :], axis=1)
        rho_r = np.linalg.norm(r[None, :] - pts, axis=1)
        phi_i = np.arctan2(np.einsum('ij,j->i', pts - s, edge.v_hat),
                           np.einsum('ij,j->i', pts - s, edge.u_hat))
        phi_d = np.arctan2(np.einsum('ij,j->i', r - pts, edge.v_hat),
                           np.einsum('ij,j->i', r - pts, edge.u_hat))
        Dvals = D_utd_wedge(phi_i, phi_d, k, rho_s, rho_r, edge.n_wedge)
        phase = np.exp(-1j * k * (rho_s + rho_r))
        taper = 0.5 * (1 - np.cos(2 * np.pi * np.linspace(0,1,Nsamples)))
        if f_absorb is not None and air_att_linear is not None:
            att = air_att_linear(f_absorb, rho_s + rho_r)
        else:
            att = 1.0
        node = Dvals * phase * att / (4 * np.pi * np.sqrt(np.maximum(rho_s * rho_r, 1e-9))) * taper * ds
        P_sum += np.sum(node)
        w = np.abs(Dvals) * taper / np.sqrt(np.maximum(rho_s * rho_r, 1e-9))
        all_paths.append(rho_s + rho_r); all_weights.append(w)
    if not all_paths:
        return 0j, np.array([]), np.array([])
    return P_sum, np.concatenate(all_paths), np.concatenate(all_weights)

def stationary_time_on_edge(edge, s, r, c=C0):
    p0, p1 = edge.p0, edge.p1
    d = p1 - p0
    def L(t):
        p = p0 + t*d
        return np.linalg.norm(p - s) + np.linalg.norm(r - p)
    a, b = 0.0, 1.0
    gr = (np.sqrt(5)-1)/2
    c1, c2 = b - gr*(b-a), a + gr*(b-a)
    f1, f2 = L(c1), L(c2)
    for _ in range(50):
        if f1 > f2:
            a, c1, f1 = c1, c2, f2
            c2 = a + gr*(b-a); f2 = L(c2)
        else:
            b, c2, f2 = c2, c1, f1
            c1 = b - gr*(b-a); f1 = L(c1)
    tstar = 0.5*(a+b)
    return L(tstar) / c
