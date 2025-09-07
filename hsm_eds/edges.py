from __future__ import annotations
import sys, numpy as np
from typing import List, Optional
from .utils import unit, ortho_basis_from_tangent
from .constants import EPS

try:
    import trimesh
except Exception:
    trimesh = None

class Edge:
    def __init__(self, p0, p1, n_wedge=4.0):
        self.p0 = np.array(p0, dtype=float)
        self.p1 = np.array(p1, dtype=float)
        self.t_hat = unit(self.p1 - self.p0)
        self.u_hat, self.v_hat, self.t_hat = ortho_basis_from_tangent(self.t_hat)
        self.n_wedge = float(n_wedge)

    def sample_points(self, N):
        s = np.linspace(0.0, 1.0, N)
        return self.p0[None, :] + s[:, None] * (self.p1 - self.p0)[None, :]

def build_default_scene_edges() -> List[Edge]:
    return [Edge([0, 0, -1], [0, 0, 1], n_wedge=4.0)]

def _units_to_scale(units: str) -> float:
    return {"m":1.0, "cm":0.01, "mm":0.001}.get(units, 1.0)

def edges_from_obj(path, max_edges=2, dihedral_thresh_deg=70.0,
                   min_len=0.20, use_aabb_if_empty=True, debug=False,
                   units="m", extra_scale: Optional[float]=None) -> List[Edge]:
    if trimesh is None:
        print("trimesh not installed; using default analytic edge.", file=sys.stderr)
        return build_default_scene_edges()

    scene_or_mesh = trimesh.load(path, force='mesh', process=True)
    mesh = (trimesh.util.concatenate(tuple(
        g for g in scene_or_mesh.geometry.values() if isinstance(g, trimesh.Trimesh)
    )) if isinstance(scene_or_mesh, trimesh.Scene) else scene_or_mesh)

    u_scale = _units_to_scale(units)
    if u_scale != 1.0: mesh.apply_scale(u_scale)
    if extra_scale not in (None, 1.0): mesh.apply_scale(float(extra_scale))

    mesh.update_faces(mesh.unique_faces())
    mesh.update_faces(mesh.nondegenerate_faces(height=0))
    mesh.remove_unreferenced_vertices()
    mesh.merge_vertices(1e-6)
    mesh.fix_normals()
    if mesh.face_adjacency.shape[0] == 0:
        if debug: print("[edges] no face adjacency; using convex hull …")
        mesh = mesh.convex_hull

    extent = (mesh.bounds[1] - mesh.bounds[0])
    bbox_max = float(np.max(extent)) if np.all(np.isfinite(extent)) else 1.0
    if bbox_max <= 0 or not np.isfinite(bbox_max): bbox_max = 1.0
    min_len_eff = max(0.02 * bbox_max, min_len)

    sharp = []
    for (f1, f2), (v0, v1) in zip(mesh.face_adjacency, mesh.face_adjacency_edges):
        n1 = unit(mesh.face_normals[f1]); n2 = unit(mesh.face_normals[f2])
        cosang = np.clip(np.dot(n1, n2), -1.0, 1.0)
        ang_ext = np.degrees(np.arccos(cosang))
        if ang_ext >= dihedral_thresh_deg:
            p0 = mesh.vertices[v0]; p1 = mesh.vertices[v1]
            L = np.linalg.norm(p1 - p0)
            if L >= min_len_eff:
                theta_w = np.radians(max(5.0, 180.0 - ang_ext))
                n_wed = 2*np.pi / np.clip(theta_w, 1e-3, np.pi-1e-3)
                n_wed = float(np.clip(n_wed, 2.5, 8.0))
                sharp.append((L, p0, p1, n_wed))

    if not sharp and use_aabb_if_empty:
        minc = mesh.bounds[0]; maxc = mesh.bounds[1]
        if (not np.all(np.isfinite(minc)) or not np.all(np.isfinite(maxc)) or np.allclose(minc, maxc)):
            minc = np.array([-0.5, -0.5, -0.5]); maxc = np.array([0.5, 0.5, 0.5])
        x0,y0,z0 = minc; x1,y1,z1 = maxc
        corners = [np.array([x0,y0,z0]), np.array([x0,y1,z0]), np.array([x1,y0,z0]), np.array([x1,y1,z0]),
                   np.array([x0,y0,z1]), np.array([x0,y1,z1]), np.array([x1,y0,z1]), np.array([x1,y1,z1])]
        aabb_edges = [(corners[0], corners[4]), (corners[1], corners[5]), (corners[2], corners[6]), (corners[3], corners[7])]
        for p0, p1 in aabb_edges:
            L = np.linalg.norm(p1 - p0)
            if L >= 0.01 * bbox_max:
                sharp.append((L, p0, p1, 4.0))

    if not sharp:
        print("No sharp/AABB edges found; using default analytic edge.", file=sys.stderr)
        return build_default_scene_edges()

    sharp.sort(reverse=True, key=lambda x: x[0])
    chosen = sharp[:max(1, max_edges)]
    return [Edge(p0, p1, n_wedge=nw) for (L, p0, p1, nw) in chosen]
