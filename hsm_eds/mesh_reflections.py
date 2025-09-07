from __future__ import annotations
import numpy as np

from .constants import C0, Z0
from .utils import unit, reflect_point_across_plane
from .phase1_placeholders.los import has_line_of_sight_segment
from .phase1_placeholders.facets import PlaneReflector, TriReflector

# Optional helpers; we'll fall back if materials lib isn't provided
from .acoustics import Zs_delany_bazley, R_mag_vs_freq, minphase_scalar_from_mag
from .air import air_att_linear  # optional attenuation

# ----------------- small geom helpers -----------------
def _G0(r, s, k):
    d = np.linalg.norm(r - s, axis=-1)
    d = np.maximum(d, 1e-9)
    return np.exp(-1j * k * d) / (4 * np.pi * d)

def _intersect_line_plane(p0, p1, p_plane, n_plane):
    d = p1 - p0
    denom = float(np.dot(d, n_plane))
    if abs(denom) < 1e-12:
        return None, None
    t = float(np.dot(p_plane - p0, n_plane) / denom)
    return p0 + t * d, t

def _barycentric_inside(p, v0, v1, v2):
    v0v1 = v1 - v0; v0v2 = v2 - v0; v0p = p - v0
    d00 = np.dot(v0v1, v0v1); d01 = np.dot(v0v1, v0v2); d11 = np.dot(v0v2, v0v2)
    d20 = np.dot(v0p,  v0v1); d21 = np.dot(v0p,  v0v2)
    denom = d00 * d11 - d01 * d01
    if abs(denom) < 1e-12:
        return False
    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    u = 1.0 - v - w
    return (u >= -1e-6) and (v >= -1e-6) and (w >= -1e-6)

# ----------------- reflection coefficient helpers -----------------
def _R_from_materials(materials, mat_name, f_hz, theta_rad):
    """Use MaterialLib if available; else fallback to a basic model."""
    if materials is not None:
        try:
            return materials.get_R(mat_name, f_hz, theta_rad)
        except Exception:
            pass
    # Fallback: Delany–Bazley-ish locally reacting with default sigma
    sigma = 25000.0
    ct = np.cos(theta_rad)
    Zs = Zs_delany_bazley(f_hz, sigma)
    return (Zs * ct - Z0) / (Zs * ct + Z0 + 1e-12)

# ----------------- main API -----------------
def compute_mesh_reflections_for_points(
    R_pts: np.ndarray,
    s: np.ndarray,
    freq: float,
    reflectors: list,
    rmi,
    *,
    materials=None,
    use_air: bool = False,
) -> np.ndarray:
    """
    Evaluate first-order specular reflections from mesh-derived reflectors
    for a set of receiver points.

    Parameters
    ----------
    R_pts : (..., 3) ndarray
        Receiver points (any leading shape).
    s : (3,) ndarray
        Source position.
    freq : float
        Frequency (Hz).
    reflectors : list[PlaneReflector | TriReflector]
        Reflectors built from the mesh (dominant planes or big triangles).
    rmi : object
        Ray intersector (Embree or triangle fallback), used for LOS checks.
    materials : MaterialLib | None, optional (keyword-only)
        Material library to fetch frequency- and angle-dependent R.
    use_air : bool, optional (keyword-only)
        If True, applies air attenuation on each path segment.

    Returns
    -------
    out : ndarray (same leading shape as R_pts[...,0])
        Complex pressure from all first-order reflections.
    """
    k = 2 * np.pi * freq / C0
    out = np.zeros(R_pts.shape[:-1], dtype=np.complex128)
    R_pts_flat = R_pts.reshape(-1, 3)

    if not reflectors:
        return out.reshape(R_pts.shape[:-1])

    for refl in reflectors:
        # Plane reflectors cover infinite plane
        if getattr(refl, "kind", "") == "plane":
            n = unit(refl.n).reshape(3)
            p0 = np.asarray(refl.p0, float).reshape(3)
            s_img = reflect_point_across_plane(s, p0, n)

            for i, r in enumerate(R_pts_flat):
                hit, t = _intersect_line_plane(s_img, r, p0, n)
                if hit is None:
                    continue
                # LOS both legs
                if not has_line_of_sight_segment(rmi, s, hit):
                    continue
                if not has_line_of_sight_segment(rmi, hit, r):
                    continue

                # incidence angle at the plane point
                theta = np.arccos(np.clip(abs(np.dot(unit(hit - s), n)), 0.0, 1.0))
                Rcoef = _R_from_materials(materials, getattr(refl, "material", None), freq, theta)

                # Green's + optional air absorption on total path
                G = _G0(r, s_img, k)
                if use_air:
                    dist = np.linalg.norm(hit - s) + np.linalg.norm(r - hit)
                    G *= air_att_linear(freq, dist)
                out.flat[i] += Rcoef * G

        else:
            # Finite triangle reflector
            v0, v1, v2 = refl.v0, refl.v1, refl.v2
            n = unit(refl.n).reshape(3)
            p0 = (v0 + v1 + v2) / 3.0
            s_img = reflect_point_across_plane(s, p0, n)

            for i, r in enumerate(R_pts_flat):
                hit, t = _intersect_line_plane(s_img, r, p0, n)
                if hit is None:
                    continue
                if not _barycentric_inside(hit, v0, v1, v2):
                    continue
                if not has_line_of_sight_segment(rmi, s, hit):
                    continue
                if not has_line_of_sight_segment(rmi, hit, r):
                    continue

                theta = np.arccos(np.clip(abs(np.dot(unit(hit - s), n)), 0.0, 1.0))
                Rcoef = _R_from_materials(materials, getattr(refl, "material", None), freq, theta)

                G = _G0(r, s_img, k)
                if use_air:
                    dist = np.linalg.norm(hit - s) + np.linalg.norm(r - hit)
                    G *= air_att_linear(freq, dist)
                out.flat[i] += Rcoef * G

    return out.reshape(R_pts.shape[:-1])

def compute_mesh_reflection_single(
    r: np.ndarray,
    s: np.ndarray,
    freq: float,
    reflectors: list,
    rmi,
    *,
    materials=None,
    use_air: bool = False,
) -> complex:
    val = compute_mesh_reflections_for_points(
        r.reshape(1, 3), s, freq, reflectors, rmi,
        materials=materials, use_air=use_air
    )
    return complex(val[0])
