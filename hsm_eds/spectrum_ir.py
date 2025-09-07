from __future__ import annotations
import numpy as np

from .constants import C0
from .acoustics import Zs_delany_bazley, R_mag_vs_freq, minphase_from_mag_grid
from .air import air_att_linear
from .mesh_reflections import compute_mesh_reflection_single

# Try to reuse your canonical wedge LOS; if unavailable, default to "not blocked"
try:
    from .wedge import segment_intersects_90deg_wedge_faces  # your original helper
except Exception:
    def segment_intersects_90deg_wedge_faces(s, r):  # fallback
        return False

# --- small helpers ---
def G0(x, y, k):
    r = np.linalg.norm(x - y)
    r = max(r, 1e-9)
    return np.exp(-1j * k * r) / (4 * np.pi * r)

def reflect_point_across_plane(x, p0, n_hat):
    n_hat = np.asarray(n_hat, float)
    n_hat = n_hat / (np.linalg.norm(n_hat) + 1e-12)
    v = x - p0
    return x - 2.0 * np.dot(v, n_hat) * n_hat

def ray_incidence_angle(r_point, s_point, plane_normal):
    plane_normal = np.asarray(plane_normal, float)
    plane_normal = plane_normal / (np.linalg.norm(plane_normal) + 1e-12)
    kvec = r_point - s_point
    kvec = kvec / (np.linalg.norm(kvec) + 1e-12)
    return np.arccos(np.clip(abs(np.dot(kvec, plane_normal)), 0.0, 1.0))

def taper_high_f(Hpos, frac):
    H = Hpos.copy()
    n = len(H)
    k0 = int((1.0 - float(frac)) * n)
    if 0 <= k0 < n:
        win = 0.5*(1 - np.cos(np.linspace(0, np.pi, n-k0)))
        H[k0:] *= win
    return H

def build_two_sided_from_pos(Hpos, N):
    H = np.zeros(N, dtype=np.complex128)
    H[:N//2+1] = Hpos
    H[N//2+1:] = np.conj(H[1:N//2][::-1])
    return np.fft.ifft(H).real


def run_ir(
    s, r, edges,
    *,
    planes_enabled=("x", "y"),
    shadow_direct=False,
    fs=48_000,
    T_ir=0.25,
    fmax_phys=8_000.0,
    Nsamples_edge=401,
    solo=None,
    mute=set(),
    porous_sigma=25000.0,
    use_air_abs=True,
    use_minphase_Rmag=False,
    taper_frac=0.05,
    # NEW: mesh-based reflections/LOS context
    reflectors=None,
    rmi=None,
    materials=None,
):
    """
    Returns:
      (h_S, h_Rx, h_Ry, h_Rm, h_D, h_total), f_bins, (H_S, H_Rx, H_Ry, H_Rm, H_D, H_total), LOS_blocked
    """
    c = C0
    N = int(2 ** np.ceil(np.log2(max(64, T_ir * fs))))
    df = fs / N
    f_bins = np.arange(0, N // 2 + 1) * df
    active = f_bins <= min(fmax_phys, fs/2)

    Hpos_S  = np.zeros_like(f_bins, dtype=np.complex128)
    Hpos_Rx = np.zeros_like(f_bins, dtype=np.complex128)
    Hpos_Ry = np.zeros_like(f_bins, dtype=np.complex128)
    Hpos_Rm = np.zeros_like(f_bins, dtype=np.complex128)  # mesh reflect
    Hpos_D  = np.zeros_like(f_bins, dtype=np.complex128)

    # Legacy LOS (canonical wedge) — retained for --shadow behavior
    LOS_blocked = segment_intersects_90deg_wedge_faces(s, r)

    # canonical "planes" list (your previous behavior)
    planes = []
    if "x" in planes_enabled:
        planes.append(("x", np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])))
    if "y" in planes_enabled:
        planes.append(("y", np.array([0.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])))

    Rmin = None
    if use_minphase_Rmag:
        Rmin = minphase_from_mag_grid(f_bins, R_mag_vs_freq(np.maximum(f_bins, 1.0)))

    # main frequency loop
    for idx, f in enumerate(f_bins):
        if not active[idx] or f == 0.0:
            continue

        k = 2 * np.pi * f / c

        # --- Direct ---
        P_S = G0(r, s, k)
        if shadow_direct and LOS_blocked:
            P_S = 0.0 + 0.0j
        if use_air_abs:
            P_S *= air_att_linear(f, np.linalg.norm(r - s))
        Hpos_S[idx] = P_S

        # --- Canonical plane reflections (x/y) ---
        for which, p0, n_hat in planes:
            s_img = reflect_point_across_plane(s, p0, n_hat)
            theta = ray_incidence_angle(r, s_img, n_hat)
            if use_minphase_Rmag:
                R = Rmin[idx]
            else:
                Zs = Zs_delany_bazley(f, porous_sigma)
                ct = np.cos(theta)
                R = (Zs * ct - C0*1.21) / (Zs * ct + C0*1.21 + 1e-12)  # Z0 = rho0*c; inline to avoid extra import
            P_R = R * G0(r, s_img, k)
            if use_air_abs:
                P_R *= air_att_linear(f, np.linalg.norm(r - s_img))
            if which == "x":
                Hpos_Rx[idx] += P_R
            elif which == "y":
                Hpos_Ry[idx] += P_R

        # --- Mesh-based first-order reflections (optional) ---
        if reflectors is not None and rmi is not None and len(reflectors) > 0:
            Hpos_Rm[idx] = compute_mesh_reflection_single(
                r, s, f, reflectors, rmi,
                materials=materials,
                use_air=use_air_abs
            )

        # --- Diffraction (finite-edge UTD integral) ---
        if edges:
            # Compute at single receiver (IR path)
            # Reuse your existing helper from main script if available; to keep this file focused,
            # we assume caller provided diffraction elsewhere for grid; IR uses your previous code path.
            from .diffraction import compute_diffraction_from_edges as _cdf  # small dependency, no cycles
            P_D, _, _ = _cdf(edges, s, r, k, Nsamples_edge, f_absorb=f if use_air_abs else None)
        else:
            P_D = 0.0 + 0.0j
        Hpos_D[idx] = P_D

    # --- Assemble total and apply mutes/solo ---
    components = {"S": Hpos_S, "Rx": Hpos_Rx, "Ry": Hpos_Ry, "Rm": Hpos_Rm, "D": Hpos_D}
    if solo is not None and solo != "total":
        Hpos_total = np.zeros_like(f_bins, dtype=np.complex128)
        Hpos_total += components.get(solo, 0.0)
    else:
        Hpos_total = Hpos_S + Hpos_Rx + Hpos_Ry + Hpos_Rm + Hpos_D
        for m in mute:
            Hpos_total -= components.get(m, 0.0)

    # --- Taper & IFFT ---
    Hpos_S      = taper_high_f(Hpos_S,     taper_frac)
    Hpos_Rx     = taper_high_f(Hpos_Rx,    taper_frac)
    Hpos_Ry     = taper_high_f(Hpos_Ry,    taper_frac)
    Hpos_Rm     = taper_high_f(Hpos_Rm,    taper_frac)
    Hpos_D      = taper_high_f(Hpos_D,     taper_frac)
    Hpos_total  = taper_high_f(Hpos_total, taper_frac)

    h_S     = build_two_sided_from_pos(Hpos_S,     N)
    h_Rx    = build_two_sided_from_pos(Hpos_Rx,    N)
    h_Ry    = build_two_sided_from_pos(Hpos_Ry,    N)
    h_Rm    = build_two_sided_from_pos(Hpos_Rm,    N)
    h_D     = build_two_sided_from_pos(Hpos_D,     N)
    h_total = build_two_sided_from_pos(Hpos_total, N)

    peak = max(np.max(np.abs(h_S)),
               np.max(np.abs(h_Rx)),
               np.max(np.abs(h_Ry)),
               np.max(np.abs(h_Rm)),
               np.max(np.abs(h_D)),
               np.max(np.abs(h_total)), 1e-12)
    scale = 0.98 / peak if peak >= 1e-6 else 1.0

    Htuple = (Hpos_S, Hpos_Rx, Hpos_Ry, Hpos_Rm, Hpos_D, Hpos_total)
    htuple = (h_S*scale, h_Rx*scale, h_Ry*scale, h_Rm*scale, h_D*scale, h_total*scale)
    return htuple, f_bins, Htuple, LOS_blocked
