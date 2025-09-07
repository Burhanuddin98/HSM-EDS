from __future__ import annotations
import numpy as np
from typing import Tuple, List, Optional

from .constants import C0, Z0
from .utils import reflect_point_across_plane, unit
from .air import air_att_linear
from .acoustics import Zs_delany_bazley, R_mag_vs_freq, minphase_scalar_from_mag
from .edges import Edge
from .utd import D_utd_wedge  # assuming your UTD now lives here; if not, import from its file
from .mesh_reflections import compute_mesh_reflections_for_points
from .materials import MaterialLib

def compute_tile_P(
    R_tile: np.ndarray, s: np.ndarray, freq: float, planes_enabled: tuple,
    use_air: bool, use_minphase_Rmag: bool, sigma: float,
    edges: list, include_D: bool, Nsamp_edge: int,
    reflectors=None, rmi=None, materials=None
):
    

    """
    R_tile: (Nx,Ny,tz,3) points — returns complex (Nx,Ny,tz)
    Adds: optional mesh-based first-order reflections via `reflectors` and `rmi`.
    """
    k = 2 * np.pi * freq / C0

    # Direct
    rvec = R_tile - s
    rnorm = np.maximum(np.linalg.norm(rvec, axis=-1), 1e-9)
    P = np.exp(-1j * k * rnorm) / (4 * np.pi * rnorm)
    if use_air:
        P *= air_att_linear(freq, rnorm)

    # Canonical plane reflections (x=0, y=0) preserved
    for which, n_hat in (("x", np.array([1.0,0.0,0.0])), ("y", np.array([0.0,1.0,0.0]))):
        if which not in planes_enabled: 
            continue
        s_img = reflect_point_across_plane(s, np.array([0,0,0]), n_hat)
        rvec = R_tile - s_img
        rnorm = np.maximum(np.linalg.norm(rvec, axis=-1), 1e-9)
        kvec = rvec / rnorm[..., None]
        ct = np.clip(np.abs(np.tensordot(kvec, n_hat, axes=([kvec.ndim-1],[0]))), 0.0, 1.0)
        if use_minphase_Rmag:
            Rcoef = minphase_scalar_from_mag(freq, R_mag_vs_freq(freq))
        else:
            Zs = Zs_delany_bazley(freq, sigma)
            Rcoef = (Zs * ct - Z0) / (Zs * ct + Z0 + 1e-12)
        PR = Rcoef * np.exp(-1j * k * rnorm) / (4 * np.pi * rnorm)
        if use_air:
            PR *= air_att_linear(freq, rnorm)
        P += PR

    # Mesh-based first-order reflections (if provided)
    if reflectors is not None and rmi is not None:
        PR_mesh = compute_mesh_reflections_for_points(
            R_tile, s, freq, reflectors, rmi,
            materials=materials,
            use_air=use_air
        )
        P += PR_mesh


    # Diffraction along edges
    if include_D and len(edges) > 0:
        Ns = max(21, int(Nsamp_edge))
        P_d = np.zeros_like(P, dtype=np.complex128)
        for edge in edges:
            pts = edge.sample_points(Ns)  # (Ns,3)
            seg_len = np.linalg.norm(edge.p1 - edge.p0)
            ds = seg_len / (Ns - 1 + 1e-12)

            pts_b = pts[:, None, None, None, :]     # (Ns,1,1,1,3)
            R_b   = R_tile[None, ...]               # (1,Nx,Ny,tz,3)
            s_b   = s[None, None, None, None, :]    # (1,1,1,1,3)

            d_s = np.linalg.norm(pts_b - s_b, axis=-1)
            d_r = np.linalg.norm(R_b - pts_b, axis=-1)

            up, vp = edge.u_hat, edge.v_hat
            vec_i = pts_b - s_b
            vec_d = R_b   - pts_b

            num_i = np.tensordot(vec_i, vp, axes=([-1],[0]))
            den_i = np.tensordot(vec_i, up, axes=([-1],[0]))
            phi_i = np.arctan2(num_i, den_i)

            num_d = np.tensordot(vec_d, vp, axes=([-1],[0]))
            den_d = np.tensordot(vec_d, up, axes=([-1],[0]))
            phi_d = np.arctan2(num_d, den_d)

            Dv = D_utd_wedge(phi_i, phi_d, k, d_s, d_r, edge.n_wedge)
            phase = np.exp(-1j * k * (d_s + d_r))
            taper = 0.5 * (1 - np.cos(2 * np.pi * np.linspace(0, 1, Ns)))[:, None, None, None]
            denom = 4 * np.pi * np.sqrt(np.maximum(d_s * d_r, 1e-9))
            att   = air_att_linear(freq, d_s + d_r) if use_air else 1.0

            node = Dv * phase * att / denom * taper * ds
            P_d += np.sum(node, axis=0)

        P += P_d

    return np.where(np.isfinite(P), P, 0.0)
